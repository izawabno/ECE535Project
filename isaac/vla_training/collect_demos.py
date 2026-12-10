r"""
collect_demos.py
Scripted pick-and-place demonstrations for fine-tuning OpenVLA (Isaac Sim 6.2, Franka).

A scripted expert drives the arm with the same 7-number actions OpenVLA outputs, and they are
executed exactly as eval_policy.py executes the model's actions. So each saved action is the
command that produced the next image. Only successful episodes are saved.

Run from the Isaac Sim folder in PowerShell. The OpenVLA server is not needed.

  1) Check run: one episode with the window open. Saves a picture at each phase. Writes no data.
       .\python.bat vla_training\collect_demos.py --check

  2) Collect 200 successful episodes without a window:
       .\python.bat vla_training\collect_demos.py --episodes 200 --headless

  To add more later, rerun with the same --out and a new --seed. Numbering continues.

Output folder (default vla_training\demos):
  episode_00000.npz, ...   one episode each: arrays images (N,256,256,3 uint8), states (N,8),
                           actions (N,7) and the instruction text
  collection_info.json     settings and results, for your report
  check\                   pictures from --check

Each episode:
  1. Stop the simulation, place the plate, the red block and the other blocks at random
     non-overlapping spots, then Play.
  2. Move the arm to Isaac Sim's default Franka pose, with small random joint offsets.
  3. Expert phases: above the block, down, close, lift, above the plate, down, open, up.
     The hand moves at most --max-move metres and --max-turn radians per action (5 actions per second).
  4. Success: the block rests on the plate, within 5 cm of its centre.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description="Collect scripted pick-and-place demonstrations for OpenVLA.")
parser.add_argument("--scene", default=os.path.join(HERE, "..", "scene", "franka_blocks_train.usda"))
parser.add_argument("--robot-path", default=None, help="Franka prim path. Found automatically if omitted.")
parser.add_argument("--camera-path", default=None, help="Camera prim path. The scene's first camera if omitted.")
parser.add_argument("--object", default="/World/Blocks/Red_1", help="Block to pick up. Needs Rigid Body + Collider.")
parser.add_argument("--target", default="/World/Plate", help="Where to put the block.")
parser.add_argument("--keep-distractors", action="store_true", help="Leave the other blocks where the scene has them.")
parser.add_argument("--instruction", default="put the red block on the plate")
parser.add_argument("--episodes", type=int, default=200, help="Successful episodes to save.")
parser.add_argument("--max-attempts", type=int, default=0, help="Give up after this many tries. Default 3 x episodes.")
parser.add_argument("--out", default=os.path.join(HERE, "demos"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--check", action="store_true", help="One episode, pictures at each phase, no data saved.")
# Where things are placed: metres from the robot base, along the world axes.
parser.add_argument("--object-x", type=float, nargs=2, default=[0.30, 0.60])
parser.add_argument("--object-y", type=float, nargs=2, default=[-0.22, 0.22])
parser.add_argument("--target-x", type=float, nargs=2, default=[0.33, 0.58])
parser.add_argument("--target-y", type=float, nargs=2, default=[-0.20, 0.20])
parser.add_argument("--yaw-range", type=float, default=15.0, help="Block turn range, +/- degrees.")
# Expert motion
parser.add_argument("--travel-height", type=float, default=0.20, help="Grasp-point height above the table when moving (m).")
parser.add_argument("--max-move", type=float, default=0.03, help="Largest hand move per action (m).")
parser.add_argument("--max-turn", type=float, default=0.15, help="Largest hand turn per action (rad).")
parser.add_argument("--waypoint-noise", type=float, default=0.004, help="Random offset of the grasp point (m, std dev).")
parser.add_argument("--home-noise", type=float, default=0.05, help="Random start-pose offset per arm joint (rad).")
parser.add_argument("--max-phase-steps", type=int, default=40, help="Actions allowed per phase before giving up.")
args, _ = parser.parse_known_args()

SCENE_PATH = os.path.abspath(args.scene)
if not os.path.isfile(SCENE_PATH):
    sys.exit(f"Scene file not found: {SCENE_PATH}")

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402

sys.path.insert(0, HERE)
import vla_actions as va  # noqa: E402
import vla_sim as vs  # noqa: E402

ROTATION_TOLERANCE = 0.08  # rad (Isaac Sim's PickPlaceController uses 0.12)


class EpisodeFailed(Exception):
    pass


def save_picture(image, path: str) -> None:
    try:
        from PIL import Image

        Image.fromarray(image).save(path)
    except ImportError:
        np.save(path.replace(".png", ".npy"), image)


def run_episode(rng, arm, sensor, placements, geometry, check_dir=None):
    """Run the expert once. Returns (steps, success, message)."""
    base_position, base_orientation = arm.base_pose()
    object_position, object_orientation = vs.object_pose(args.object)
    object_yaw = va.to_rotation(object_orientation).as_euler("xyz")[2]
    grasp_orientation = va.top_down_grasp(va.block_grasp_yaw(object_yaw), vs.TOP_DOWN_GRASP)

    tx, ty, _ = placements[args.target]
    travel_z = geometry["table_z"] + args.travel_height
    pick_xy = object_position[:2] + rng.normal(0.0, args.waypoint_noise, 2)
    place_xy = np.array([tx, ty]) + np.clip(rng.normal(0.0, 0.01, 2), -0.02, 0.02)
    place_z = geometry["target_top"] + geometry["object_half"] + 0.012
    # (name, grasp-point goal or None for a gripper command, gripper open?, position tolerance)
    phases = [
        ("approach_pick", (*pick_xy, travel_z), True, 0.015),
        ("descend_pick", (*pick_xy, object_position[2]), True, 0.01),
        ("close", None, False, None),
        ("lift", (*pick_xy, travel_z), False, 0.015),
        ("approach_place", (*place_xy, travel_z), False, 0.015),
        ("descend_place", (*place_xy, place_z), False, 0.01),
        ("open", None, True, None),
        ("retreat", (*place_xy, place_z + 0.15), True, 0.02),
    ]

    steps, previous_gripper, dropped = [], None, 0

    def record(hand_position, hand_orientation, action):
        nonlocal previous_gripper, dropped
        image = vs.read_image(sensor)
        if image is None:
            raise EpisodeFailed("camera returned no image")
        noop = va.is_noop(action, previous_gripper)
        previous_gripper = float(action[6])
        if noop:
            dropped += 1
            return
        state = va.hand_state(hand_position, hand_orientation, base_position, base_orientation, arm.finger_positions())
        steps.append({"image": image, "state": state, "action": action, "language_instruction": args.instruction})

    for name, goal, want_open, tolerance in phases:
        if check_dir:
            image = vs.read_image(sensor)
            if image is not None:
                save_picture(image, os.path.join(check_dir, f"{len(steps):03d}_{name}.png"))
        if goal is None:
            hand_position, hand_orientation = arm.hand_pose()
            action = va.compute_action(hand_position, hand_orientation, hand_position, hand_orientation,
                                       base_orientation, want_open)
            record(hand_position, hand_orientation, action)
            if not arm.execute(action):
                raise EpisodeFailed("window closed or simulation stopped")
            if name == "close" and np.all(arm.finger_positions() < 0.004):
                raise EpisodeFailed("gripper closed on nothing (missed the block)")
            continue

        goal_hand_position, goal_hand_orientation = va.grasp_to_hand(
            goal, grasp_orientation, vs.HAND_TO_GRASP_POSITION, vs.HAND_TO_GRASP_ORIENTATION
        )
        for _ in range(args.max_phase_steps):
            hand_position, hand_orientation = arm.hand_pose()
            distance, angle = va.pose_error(hand_position, hand_orientation, goal_hand_position, goal_hand_orientation)
            if distance <= tolerance and angle <= ROTATION_TOLERANCE:
                break
            target_position, target_orientation = va.step_toward(
                hand_position, hand_orientation, goal_hand_position, goal_hand_orientation, args.max_move, args.max_turn
            )
            action = va.compute_action(hand_position, hand_orientation, target_position, target_orientation,
                                       base_orientation, want_open)
            record(hand_position, hand_orientation, action)
            if not arm.execute(action):
                raise EpisodeFailed("window closed or simulation stopped")
        else:
            raise EpisodeFailed(f"{name}: hand did not reach its goal (off by {distance:.3f} m, {angle:.2f} rad)")
        if name == "lift":
            lifted, _ = vs.object_pose(args.object)
            if lifted[2] < object_position[2] + 0.05:
                raise EpisodeFailed("block was not lifted")

    arm.hold(30)
    final_position, _ = vs.object_pose(args.object)
    success = vs.on_target(final_position, (tx, ty), geometry["target_top"], geometry["object_half"])
    if check_dir:
        image = vs.read_image(sensor)
        if image is not None:
            save_picture(image, os.path.join(check_dir, f"{len(steps):03d}_final.png"))
    message = f"block at {np.round(final_position, 3)}, plate at ({tx:.3f}, {ty:.3f}); {dropped} still steps dropped"
    return steps, success, message


def main() -> None:
    rng = np.random.default_rng(args.seed)
    stage = vs.open_scene(simulation_app, SCENE_PATH)

    robot_path = args.robot_path or vs.find_robot_path(stage)
    camera_path = args.camera_path or vs.find_camera(stage, robot_path)
    vs.require_prim(stage, args.object, "block to pick up (--object)")
    vs.require_prim(stage, args.target, "target (--target)")
    movable = vs.find_movable_objects(stage, robot_path)
    if args.object not in movable:
        raise RuntimeError(f"{args.object} needs Rigid Body + Collider physics. Movable objects found: {movable}")
    distractors = [] if args.keep_distractors else [p for p in movable if p != args.object]
    print(f"Robot: {robot_path}\nCamera: {camera_path}\nPick: {args.object}\nTarget: {args.target}")
    print(f"Other blocks (placed at random): {distractors or 'none'}")

    layout = vs.Layout(stage, [args.target, args.object] + distractors)
    arm = vs.Arm(simulation_app, stage, robot_path, allowed_contacts=movable + [args.target])
    sensor = vs.make_camera(camera_path)
    base_position, base_orientation = arm.base_pose()
    if abs(va.to_rotation(base_orientation).as_euler("xyz")[2]) > 1e-3:
        print("Note: the robot base is turned. Actions are saved in the robot's own axes.")

    object_half = layout.size[args.object][2] / 2.0
    geometry = {
        "object_half": object_half,
        "table_z": layout.start[args.object][0][2] - object_half,
        "target_top": layout.start[args.target][0][2] + layout.size[args.target][2] / 2.0,
    }
    regions = {"object": (args.object_x, args.object_y), "target": (args.target_x, args.target_y)}
    yaw_range = np.radians(args.yaw_range)

    os.makedirs(args.out, exist_ok=True)
    check_dir = os.path.join(args.out, "check") if args.check else None
    if check_dir:
        os.makedirs(check_dir, exist_ok=True)
    next_index = len([f for f in os.listdir(args.out) if f.startswith("episode_") and f.endswith((".npz", ".npy"))])
    wanted = 1 if args.check else args.episodes
    max_attempts = args.max_attempts or 3 * wanted
    saved = attempts = 0
    step_counts, failures = [], {}
    started = time.time()
    first = True

    while saved < wanted and attempts < max_attempts and simulation_app.is_running():
        attempts += 1
        t0 = time.time()
        placements = vs.sample_layout(rng, base_position[:2], args.object, args.target, distractors, layout,
                                      regions, yaw_range)
        if not first:
            vs.stop_sim(simulation_app)
        layout.apply(placements)
        vs.play_sim(simulation_app, arm)
        first = False
        arm.go_home(rng, args.home_noise)
        vs.wait_for_image(simulation_app, sensor)
        arm.reset_controller()

        try:
            steps, success, message = run_episode(rng, arm, sensor, placements, geometry, check_dir)
        except (EpisodeFailed, RuntimeError) as error:
            reason = str(error).split("(")[0].strip()
            failures[reason] = failures.get(reason, 0) + 1
            print(f"[try {attempts}] failed: {error}")
            if arm.interrupted or args.check:
                break
            continue

        print(f"[try {attempts}] success={success} steps={len(steps)} {message} ({time.time() - t0:.0f} s)")
        if args.check:
            print(f"Check pictures saved in {check_dir}. No episode data written.")
            saved += 1
            continue
        if not success or len(steps) < 10:
            failures["block not on plate"] = failures.get("block not on plate", 0) + 1
            continue
        path = os.path.join(args.out, f"episode_{next_index:05d}.npz")
        np.savez_compressed(  # plain arrays, so NumPy 1 (OpenVLA, TensorFlow) and NumPy 2 can both read it
            path,
            images=np.stack([s["image"] for s in steps]).astype(np.uint8),
            states=np.stack([s["state"] for s in steps]).astype(np.float32),
            actions=np.stack([s["action"] for s in steps]).astype(np.float32),
            instruction=np.array(args.instruction),
        )
        next_index += 1
        saved += 1
        step_counts.append(len(steps))
        print(f"[saved] {path}  ({saved}/{wanted}, success rate so far {saved / attempts:.0%})")

    if not args.check:
        info = {
            "scene": SCENE_PATH, "robot": robot_path, "camera": camera_path, "object": args.object,
            "target": args.target, "distractors": distractors, "instruction": args.instruction,
            "image_size": list(vs.IMG_RES), "policy_hz": vs.POLICY_HZ, "physics_hz": round(1 / vs.PHYSICS_DT),
            "action": "[dx,dy,dz,droll,dpitch,dyaw,gripper]; panda_hand move in the robot base frame; "
                      "rotation as extrinsic xyz Euler, applied on the left; gripper 1=open 0=close",
            "state": "[x,y,z,roll,pitch,yaw] of panda_hand in the base frame + 2 finger positions",
            "seed": args.seed, "attempts": attempts, "saved": saved, "failures": failures,
            "steps_per_episode_mean": float(np.mean(step_counts)) if step_counts else None,
            "minutes": round((time.time() - started) / 60, 1), "settings": vars(args),
        }
        with open(os.path.join(args.out, f"collection_info_seed{args.seed}.json"), "w") as f:
            json.dump(info, f, indent=2)
        print(f"Done: {saved} episodes saved from {attempts} tries in {info['minutes']} min. Failures: {failures}")


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close()
    if exit_code:
        raise SystemExit(exit_code)

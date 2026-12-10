r"""
collect_demos_tasks.py
The custom scripted expert from collect_demos.py, extended to three tasks: red, blue and one green.

collect_demos.py is unchanged. This copy keeps its expert exactly: the same phases, step limits,
tolerances and action execution (vla_sim.Arm.execute). What is new:
  - --tasks red blue green   one run collects all the tasks named, interleaved so they stay balanced
  - green: the expert picks the green block nearer the robot base; success = exactly one green
           block on the plate
  - every block is placed at random in every episode, as before
  - each episode also gets layouts\episode_XXXXX.json (layout and start pose) for replay_demos.py
  - new episodes are numbered after the highest existing one; no file is overwritten
  - default output folder vla_training\demos_custom_tasks (vla_training\demos is not touched)

Run from the Isaac Sim folder in PowerShell. The OpenVLA server is not needed.

  1) Check run: one episode per task, window open, pictures at each phase, no data saved:
       .\python.bat vla_training\collect_demos_tasks.py --tasks red blue green --check

  2) Collect 100 successful episodes per task:
       .\python.bat vla_training\collect_demos_tasks.py --tasks red blue green --episodes 100 --headless

  To add green to the 300 red and blue episodes you already have, without changing vla_training\demos:
       New-Item -ItemType Directory -Force vla_training\demos_custom_tasks | Out-Null
       Copy-Item vla_training\demos\episode_*.npz vla_training\demos_custom_tasks\
       .\python.bat vla_training\collect_demos_tasks.py --tasks green --episodes 100 --seed 2 --headless
  Green episodes are then numbered from 00300.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description="Collect custom-expert demonstrations for red, blue and one-green tasks.")
parser.add_argument("--scene", default=os.path.join(HERE, "..", "scene", "franka_blocks_train.usda"))
parser.add_argument("--robot-path", default=None, help="Franka prim path. Found automatically if omitted.")
parser.add_argument("--camera-path", default=None, help="Camera prim path. The scene's first camera if omitted.")
parser.add_argument("--tasks", nargs="+", default=["red", "blue", "green"], help="Any of: red blue green.")
parser.add_argument("--green-instruction", default=None, help='Default: "put one green block on the plate".')
parser.add_argument("--episodes", type=int, default=100, help="Successful episodes to save per task.")
parser.add_argument("--max-attempts", type=int, default=0, help="Tries per task before giving up. Default 3 x episodes.")
parser.add_argument("--out", default=os.path.join(HERE, "demos_custom_tasks"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--check", action="store_true", help="One episode per task, pictures at each phase, no data saved.")
# Where things are placed: metres from the robot base, along the world axes (same as collect_demos.py).
parser.add_argument("--object-x", type=float, nargs=2, default=[0.30, 0.60])
parser.add_argument("--object-y", type=float, nargs=2, default=[-0.22, 0.22])
parser.add_argument("--target-x", type=float, nargs=2, default=[0.33, 0.58])
parser.add_argument("--target-y", type=float, nargs=2, default=[-0.20, 0.20])
parser.add_argument("--yaw-range", type=float, default=15.0, help="Pick-block turn range, +/- degrees.")
# Expert motion (same defaults as collect_demos.py)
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
import vla_collect_common as vc  # noqa: E402
import vla_sim as vs  # noqa: E402
import vla_tasks as vt  # noqa: E402

ROTATION_TOLERANCE = 0.08  # rad, same as collect_demos.py
EXPERT = "custom"


class EpisodeFailed(Exception):
    pass


def run_episode(rng, arm, sensor, task, pick, placements, layout, check_dir=None):
    """Run the custom expert once on `pick`. Same phases and limits as collect_demos.py.

    Returns (steps, success, message).
    """
    geometry = vc.geometry(layout, pick)
    base_position, base_orientation = arm.base_pose()
    object_position, _ = vs.object_pose(pick)
    grasp_orientation = vc.grasp_orientation_for(pick)

    tx, ty, _ = placements[vt.TARGET]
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
        steps.append({"image": image, "state": state, "action": action})

    distance = angle = float("nan")
    for name, goal, want_open, tolerance in phases:
        if check_dir:
            image = vs.read_image(sensor)
            if image is not None:
                vc.save_picture(image, os.path.join(check_dir, f"{len(steps):03d}_{name}.png"))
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
            lifted, _ = vs.object_pose(pick)
            if lifted[2] < object_position[2] + 0.05:
                raise EpisodeFailed("block was not lifted")

    arm.hold(30)
    on_target = vc.blocks_on_target(task, placements, layout)
    success = vt.task_success(task, on_target)
    if check_dir:
        image = vs.read_image(sensor)
        if image is not None:
            vc.save_picture(image, os.path.join(check_dir, f"{len(steps):03d}_final.png"))
    final_position, _ = vs.object_pose(pick)
    message = (f"{pick.rsplit('/', 1)[-1]} at {np.round(final_position, 3)}, plate at ({tx:.3f}, {ty:.3f}); "
               f"on plate: {[p.rsplit('/', 1)[-1] for p, v in on_target.items() if v]}; {dropped} still steps dropped")
    return steps, success, message


def main() -> None:
    tasks = vt.get_tasks(args.tasks, args.green_instruction)
    rng = np.random.default_rng(args.seed)
    stage = vs.open_scene(simulation_app, SCENE_PATH)

    robot_path = args.robot_path or vs.find_robot_path(stage)
    camera_path = args.camera_path or vs.find_camera(stage, robot_path)
    vs.require_prim(stage, vt.TARGET, "plate")
    movable = vs.find_movable_objects(stage, robot_path)
    for task in tasks:
        for path in task.candidates:
            vs.require_prim(stage, path, f"block for task {task.name}")
            if path not in movable:
                raise RuntimeError(f"{path} needs Rigid Body + Collider physics. Movable objects found: {movable}")
    print(f"Robot: {robot_path}\nCamera: {camera_path}\nExpert: custom (collect_demos.py phases)")
    for task in tasks:
        print(f"Task {task.name}: \"{task.instruction}\" from {[p.rsplit('/', 1)[-1] for p in task.candidates]}")

    layout = vs.Layout(stage, [vt.TARGET] + movable)
    arm = vs.Arm(simulation_app, stage, robot_path, allowed_contacts=movable + [vt.TARGET])
    sensor = vs.make_camera(camera_path)
    base_position, base_orientation = arm.base_pose()
    if abs(va.to_rotation(base_orientation).as_euler("xyz")[2]) > 1e-3:
        print("Note: the robot base is turned. Actions are saved in the robot's own axes.")
    regions = {"object": (args.object_x, args.object_y), "target": (args.target_x, args.target_y)}
    yaw_range = np.radians(args.yaw_range)

    os.makedirs(args.out, exist_ok=True)
    next_index = vc.next_episode_index(args.out)
    if next_index:
        print(f"{args.out} already holds episodes up to {next_index - 1:05d}. New ones start at {next_index:05d}.")
    wanted = 1 if args.check else args.episodes
    max_attempts = args.max_attempts or 3 * wanted
    saved = {t.name: 0 for t in tasks}
    attempts = {t.name: 0 for t in tasks}
    step_counts = {t.name: [] for t in tasks}
    failures = {t.name: {} for t in tasks}
    picks = {t.name: {} for t in tasks}
    started, first = time.time(), True

    while simulation_app.is_running():
        task = vt.next_task(tasks, saved, attempts, wanted, max_attempts)
        if task is None:
            break
        attempts[task.name] += 1
        t0 = time.time()
        placements, pick = vc.sample_task_layout(rng, base_position[:2], task, movable, layout, regions, yaw_range)
        joint_values = vc.start_pose_values(rng, args.home_noise)
        vc.start_episode(simulation_app, arm, sensor, layout, placements, joint_values, first)
        first = False
        check_dir = None
        if args.check:
            check_dir = os.path.join(args.out, "check_custom", task.name)
            os.makedirs(check_dir, exist_ok=True)

        label = f"[{task.name} try {attempts[task.name]}]"
        try:
            steps, success, message = run_episode(rng, arm, sensor, task, pick, placements, layout, check_dir)
        except (EpisodeFailed, RuntimeError) as error:
            reason = str(error).split("(")[0].strip()
            failures[task.name][reason] = failures[task.name].get(reason, 0) + 1
            print(f"{label} failed: {error}")
            if arm.interrupted:
                break
            if args.check:
                saved[task.name] += 1  # move on to the next task's check episode
            continue

        print(f"{label} success={success} steps={len(steps)} {message} ({time.time() - t0:.0f} s)")
        if args.check:
            print(f"Check pictures saved in {check_dir}. No episode data written.")
            saved[task.name] += 1
            continue
        if not success or len(steps) < 10:
            failures[task.name]["task not completed"] = failures[task.name].get("task not completed", 0) + 1
            continue
        record = vt.layout_record(task, pick, placements, vc.joints_dict(joint_values), EXPERT, args.seed, "")
        path = vc.save_episode(args.out, next_index, steps, task.instruction, record)
        next_index = int(os.path.basename(path)[8:13]) + 1
        saved[task.name] += 1
        step_counts[task.name].append(len(steps))
        picks[task.name][pick] = picks[task.name].get(pick, 0) + 1
        print(f"{label} [saved] {path}  ({saved[task.name]}/{wanted}, "
              f"success rate so far {saved[task.name] / attempts[task.name]:.0%})")

    if not args.check:
        info = {
            "expert": EXPERT, "scene": SCENE_PATH, "robot": robot_path, "camera": camera_path,
            "target": vt.TARGET, "image_size": list(vs.IMG_RES), "policy_hz": vs.POLICY_HZ,
            "physics_hz": round(1 / vs.PHYSICS_DT),
            "action": "[dx,dy,dz,droll,dpitch,dyaw,gripper]; panda_hand move in the robot base frame; "
                      "rotation as extrinsic xyz Euler, applied on the left; gripper 1=open 0=close",
            "state": "[x,y,z,roll,pitch,yaw] of panda_hand in the base frame + 2 finger positions",
            "seed": args.seed,
            "tasks": {
                t.name: {
                    "instruction": t.instruction, "candidates": list(t.candidates), "attempts": attempts[t.name],
                    "saved": saved[t.name], "failures": failures[t.name], "picked": picks[t.name],
                    "steps_per_episode_mean": float(np.mean(step_counts[t.name])) if step_counts[t.name] else None,
                } for t in tasks
            },
            "minutes": round((time.time() - started) / 60, 1), "settings": vars(args),
        }
        name = f"collection_info_{EXPERT}_{'_'.join(t.name for t in tasks)}_seed{args.seed}.json"
        with open(os.path.join(args.out, name), "w") as f:
            json.dump(info, f, indent=2)
        print(f"Done in {info['minutes']} min. " + "; ".join(
            f"{t.name}: {saved[t.name]} saved from {attempts[t.name]} tries" for t in tasks))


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

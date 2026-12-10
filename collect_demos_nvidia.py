r"""
collect_demos_nvidia.py
Demonstrations from Isaac Sim 6.2's built-in PickPlaceController, for red, blue and one green.

NVIDIA's controller drives the arm, built the same way as NVIDIA's 6.2 example
(standalone_examples\api\isaacsim.robot_motion.examples\manipulation\pick_place.py): cuMotion
RMPflow for the arm, JointGripperController to open and close, PickPlaceController to sequence
approach, descend, grasp, lift, approach, descend, release, retreat.

How the training labels are made:
  - Every 12 physics steps (5 per second, the model's rate) the camera image and the hand pose are saved.
  - The label for each image is vla_actions.compute_action() from that hand pose to the next one,
    in the robot's own axes. This is the inverse of apply_action(), which turns the model's
    actions into hand targets at test time.
  - The gripper part is the command NVIDIA's controller is giving at the next sample
    (open in approach/descend-to-pick/release/retreat, closed in grasp/lift/carry/descend-to-place).
  - Steps where the hand barely moves and the gripper command doesn't change are dropped, as in
    collect_demos.py.

Testing is unchanged: eval_policy.py runs the model's actions with vla_sim.Arm.execute(). NVIDIA's
controller cannot run them, because it takes fixed pick and place goals at reset.
Run replay_demos.py on a few episodes before collecting many. It shows whether these labels
reproduce the task when Arm.execute() runs them.

Same scene, layouts, start pose, camera and 5 Hz as collect_demos.py. Differences that come from
NVIDIA's controller: no limit on hand travel per step, approach 0.20 m above the block,
lift and retreat 0.30 m above it (NVIDIA's defaults; change with --approach-height, --lift-height).

Run from the Isaac Sim folder in PowerShell. The OpenVLA server is not needed.

  1) Check run: one episode per task, window open, a picture at each controller phase, no data saved:
       .\python.bat vla_training\collect_demos_nvidia.py --tasks red blue green --check

  2) A few episodes for the replay check:
       .\python.bat vla_training\collect_demos_nvidia.py --tasks red --episodes 20 --out vla_training\replay_check_nvidia --headless

  3) Collect 100 successful episodes per task:
       .\python.bat vla_training\collect_demos_nvidia.py --tasks red blue green --episodes 100 --headless

Output folder (default vla_training\demos_nvidia): episode_XXXXX.npz in the same format as
collect_demos.py, layouts\episode_XXXXX.json for replay_demos.py, and a collection_info json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description="Collect demonstrations with Isaac Sim's PickPlaceController.")
parser.add_argument("--scene", default=os.path.join(HERE, "..", "scene", "franka_blocks_train.usda"))
parser.add_argument("--robot-path", default=None, help="Franka prim path. Found automatically if omitted.")
parser.add_argument("--camera-path", default=None, help="Camera prim path. The scene's first camera if omitted.")
parser.add_argument("--tasks", nargs="+", default=["red", "blue", "green"], help="Any of: red blue green.")
parser.add_argument("--green-instruction", default=None, help='Default: "put one green block on the plate".')
parser.add_argument("--episodes", type=int, default=100, help="Successful episodes to save per task.")
parser.add_argument("--max-attempts", type=int, default=0, help="Tries per task before giving up. Default 3 x episodes.")
parser.add_argument("--out", default=os.path.join(HERE, "demos_nvidia"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--check", action="store_true", help="One episode per task, a picture per phase, no data saved.")
# Where things are placed: same as collect_demos.py.
parser.add_argument("--object-x", type=float, nargs=2, default=[0.30, 0.60])
parser.add_argument("--object-y", type=float, nargs=2, default=[-0.22, 0.22])
parser.add_argument("--target-x", type=float, nargs=2, default=[0.33, 0.58])
parser.add_argument("--target-y", type=float, nargs=2, default=[-0.20, 0.20])
parser.add_argument("--yaw-range", type=float, default=15.0, help="Pick-block turn range, +/- degrees.")
parser.add_argument("--home-noise", type=float, default=0.05, help="Random start-pose offset per arm joint (rad).")
# Goals given to NVIDIA's controller. Noise and place height match collect_demos.py.
parser.add_argument("--waypoint-noise", type=float, default=0.004, help="Random offset of the pick point (m, std dev).")
parser.add_argument("--place-clearance", type=float, default=0.012, help="Release height above resting on the plate (m).")
parser.add_argument("--approach-height", type=float, default=0.20, help="NVIDIA default: 0.20 m above the goal.")
parser.add_argument("--lift-height", type=float, default=0.30, help="NVIDIA default: 0.30 m above the goal.")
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
import vla_sim as vs  # noqa: E402  (also enables isaacsim.robot_motion.examples)
import vla_tasks as vt  # noqa: E402

import isaacsim.robot_motion.experimental.motion_generation as mg  # noqa: E402
import warp as wp  # noqa: E402
from isaacsim.robot_motion.examples.manipulation import (  # noqa: E402
    GripperCommand,
    JointGripperController,
    PickPlaceController,
    PickPlacePhase,
)

EXPERT = "nvidia"
# Phases where NVIDIA's controller commands the gripper open (from controllers/pick_place.py, 6.2).
OPEN_PHASES = {
    PickPlacePhase.APPROACH_PICK,
    PickPlacePhase.DESCEND_PICK,
    PickPlacePhase.RELEASE,
    PickPlacePhase.RETREAT,
    PickPlacePhase.DONE,
}
LIFT_GATE = 0.05  # m, the same lift check as NVIDIA's example and collect_demos.py


class EpisodeFailed(Exception):
    pass


class NvidiaExpert:
    """Builds NVIDIA's controller as the 6.2 example does, on the robot that vla_sim.Arm already binds.

    One RMPflow arm controller is built once (loading the robot model is slow). A fresh
    PickPlaceController and gripper controllers are built for each episode, so no phase state
    carries over from the previous episode.
    """

    def __init__(self, arm: vs.Arm):
        self.arm = arm
        self.rmpflow = vs.RmpFlowController(
            cumotion_robot=vs.load_cumotion_supported_robot(vs.ROBOT),
            cumotion_world_interface=arm.scenario.world_interface,
            robot_joint_space=arm.scenario.joint_space,
            robot_site_space=arm.scenario.site_space,
            tool_frame=arm.tool_frame,
        )

    def new_controller(self) -> PickPlaceController:
        gripper = vs.ROBOT_CONFIG.gripper
        settings = {
            "robot_joint_space": self.arm.scenario.joint_space,
            "joint_names": gripper.joint_names,
            "open_positions": gripper.open_positions,
            "closed_positions": gripper.closed_positions,
            "position_tolerance": gripper.position_tolerance,
            "velocity_tolerance": gripper.velocity_tolerance,
            "minimum_close_fraction": gripper.minimum_close_fraction,
        }
        tool = vs.ROBOT_CONFIG.tool
        return PickPlaceController(
            arm_controller=self.rmpflow,
            gripper_open_controller=JointGripperController(**settings, command=GripperCommand.OPEN),
            gripper_close_controller=JointGripperController(**settings, command=GripperCommand.CLOSE),
            robot_site_space=self.arm.scenario.site_space,
            tool_frame=self.arm.tool_frame,
            controller_to_grasp_position=tool.controller_to_grasp_position,
            controller_to_grasp_orientation=tool.controller_to_grasp_orientation,
            grasp_orientation=vs.ROBOT_CONFIG.grasp_orientation,
            approach_height=args.approach_height,
            lift_height=args.lift_height,
        )


def make_goal(pick_position, place_position, grasp_orientation) -> mg.RobotState:
    """Named pick and place goals (grasp-point positions, with the grasp orientation for both)."""
    names = [PickPlaceController.PICK_SITE, PickPlaceController.PLACE_SITE]
    positions = np.array([pick_position, place_position], dtype=np.float32)
    orientations = np.array([grasp_orientation, grasp_orientation], dtype=np.float32)
    return mg.RobotState(
        sites=mg.SpatialState.from_name(
            spatial_space=names,
            positions=(names, wp.array(positions, dtype=wp.float32, device="cpu")),
            orientations=(names, wp.array(orientations, dtype=wp.float32, device="cpu")),
        )
    )


def physics_step(arm: vs.Arm, controller: PickPlaceController, goal, t: float) -> bool:
    """One 60 Hz step with NVIDIA's controller in charge. Same order as vla_sim.Arm._physics_step()."""
    if not arm.app.is_running():
        arm.interrupted = True
        return False
    arm.app.update()
    if not (vs.app_utils.is_playing() and vs.SimulationManager.is_simulating()):
        arm.interrupted = True
        return False
    arm.scenario.sync_world()
    desired = controller.forward(arm.scenario.read_robot_state(), goal, t)
    if desired is None:
        raise EpisodeFailed(f"NVIDIA controller failed: {controller.failure_reason}")
    arm.scenario.apply_robot_state(desired)
    return True


def labels_from_samples(samples: list[dict], base_position, base_orientation) -> tuple[list[dict], int]:
    """Training steps from 5 Hz samples: image i is labelled with the move from pose i to pose i+1.

    Pure NumPy, so it can be tested without Isaac Sim. Returns (steps, number of still steps dropped).
    """
    steps, previous_gripper, dropped = [], None, 0
    for current, following in zip(samples[:-1], samples[1:]):
        action = va.compute_action(current["position"], current["orientation"], following["position"],
                                   following["orientation"], base_orientation, following["gripper_open"])
        noop = va.is_noop(action, previous_gripper)
        previous_gripper = float(action[6])
        if noop:
            dropped += 1
            continue
        state = va.hand_state(current["position"], current["orientation"], base_position, base_orientation,
                              current["fingers"])
        steps.append({"image": current["image"], "state": state, "action": action})
    return steps, dropped


def run_episode(rng, arm, expert, sensor, task, pick, placements, layout, check_dir=None):
    """Let NVIDIA's controller do one pick and place on `pick`. Returns (steps, success, message)."""
    geometry = vc.geometry(layout, pick)
    base_position, base_orientation = arm.base_pose()
    object_position, _ = vs.object_pose(pick)
    grasp_orientation = vc.grasp_orientation_for(pick)
    tx, ty, _ = placements[vt.TARGET]

    pick_goal = np.array([*(object_position[:2] + rng.normal(0.0, args.waypoint_noise, 2)), object_position[2]])
    place_xy = np.array([tx, ty]) + np.clip(rng.normal(0.0, 0.01, 2), -0.02, 0.02)
    place_goal = np.array([*place_xy, geometry["target_top"] + geometry["object_half"] + args.place_clearance])
    goal = make_goal(pick_goal, place_goal, grasp_orientation)

    controller = expert.new_controller()
    t = 0.0
    if not controller.reset(arm.scenario.read_robot_state(), goal, t=t):
        raise EpisodeFailed(f"NVIDIA controller reset failed: {controller.failure_reason}")
    time_limit = sum(controller.phase_timeouts.values()) + 5.0

    samples = []

    def take_sample():
        image = vs.read_image(sensor)
        if image is None:
            raise EpisodeFailed("camera returned no image")
        position, orientation = arm.hand_pose()
        samples.append({"image": image, "position": position, "orientation": orientation,
                        "fingers": np.array(arm.finger_positions(), dtype=np.float64),
                        "gripper_open": controller.phase in OPEN_PHASES})

    take_sample()
    highest = object_position[2]
    last_phase, physics_steps = controller.phase, 0
    while not controller.is_done:
        t += vs.PHYSICS_DT
        if not physics_step(arm, controller, goal, t):
            raise EpisodeFailed("window closed or simulation stopped")
        physics_steps += 1
        highest = max(highest, vs.object_pose(pick)[0][2])
        if physics_steps % vs.STEPS_PER_ACTION == 0 or controller.is_done:
            take_sample()
        if check_dir and controller.phase is not last_phase:
            image = vs.read_image(sensor)
            if image is not None:
                vc.save_picture(image, os.path.join(check_dir, f"{len(samples):03d}_{controller.phase.name.lower()}.png"))
        last_phase = controller.phase
        if t > time_limit:
            raise EpisodeFailed(f"no finish within {time_limit:.0f} s (phase {controller.phase.name})")

    if highest < object_position[2] + LIFT_GATE:
        raise EpisodeFailed("block was not lifted")
    for _ in range(30):  # let the block settle; the arm holds its last joint targets
        arm.app.update()

    on_target = vc.blocks_on_target(task, placements, layout)
    success = vt.task_success(task, on_target)
    steps, dropped = labels_from_samples(samples, base_position, base_orientation)
    if check_dir:
        image = vs.read_image(sensor)
        if image is not None:
            vc.save_picture(image, os.path.join(check_dir, f"{len(samples):03d}_final.png"))
    moves = np.linalg.norm(np.stack([s["action"][:3] for s in steps]), axis=1) if steps else np.zeros(1)
    final_position, _ = vs.object_pose(pick)
    message = (f"{pick.rsplit('/', 1)[-1]} at {np.round(final_position, 3)}, plate at ({tx:.3f}, {ty:.3f}); "
               f"on plate: {[p.rsplit('/', 1)[-1] for p, v in on_target.items() if v]}; "
               f"largest hand move per step {moves.max() * 100:.1f} cm; {dropped} still steps dropped; "
               f"{t:.1f} s simulated")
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
    print(f"Robot: {robot_path}\nCamera: {camera_path}\nExpert: Isaac Sim PickPlaceController")
    for task in tasks:
        print(f"Task {task.name}: \"{task.instruction}\" from {[p.rsplit('/', 1)[-1] for p in task.candidates]}")

    layout = vs.Layout(stage, [vt.TARGET] + movable)
    # Same robot binding as testing: blocks and plate are not planning obstacles (as in collect_demos.py).
    arm = vs.Arm(simulation_app, stage, robot_path, allowed_contacts=movable + [vt.TARGET])
    expert = NvidiaExpert(arm)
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
    largest_moves = {t.name: [] for t in tasks}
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
            check_dir = os.path.join(args.out, "check_nvidia", task.name)
            os.makedirs(check_dir, exist_ok=True)

        label = f"[{task.name} try {attempts[task.name]}]"
        try:
            steps, success, message = run_episode(rng, arm, expert, sensor, task, pick, placements, layout, check_dir)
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
        largest_moves[task.name].append(float(max(np.linalg.norm(s["action"][:3]) for s in steps)))
        print(f"{label} [saved] {path}  ({saved[task.name]}/{wanted}, "
              f"success rate so far {saved[task.name] / attempts[task.name]:.0%})")

    if not args.check:
        info = {
            "expert": EXPERT, "scene": SCENE_PATH, "robot": robot_path, "camera": camera_path,
            "target": vt.TARGET, "image_size": list(vs.IMG_RES), "policy_hz": vs.POLICY_HZ,
            "physics_hz": round(1 / vs.PHYSICS_DT),
            "action": "[dx,dy,dz,droll,dpitch,dyaw,gripper]; panda_hand move in the robot base frame between "
                      "5 Hz samples of NVIDIA's controller; rotation as extrinsic xyz Euler, applied on the left; "
                      "gripper 1=open 0=close, the controller's command at the next sample",
            "state": "[x,y,z,roll,pitch,yaw] of panda_hand in the base frame + 2 finger positions",
            "seed": args.seed,
            "tasks": {
                t.name: {
                    "instruction": t.instruction, "candidates": list(t.candidates), "attempts": attempts[t.name],
                    "saved": saved[t.name], "failures": failures[t.name], "picked": picks[t.name],
                    "steps_per_episode_mean": float(np.mean(step_counts[t.name])) if step_counts[t.name] else None,
                    "largest_hand_move_per_step_m": max(largest_moves[t.name]) if largest_moves[t.name] else None,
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

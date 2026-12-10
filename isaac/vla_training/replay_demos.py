r"""
replay_demos.py
Replay saved episodes through the test-time action code and check that they still complete the task.

For each episode that has a layouts\episode_XXXXX.json (written by collect_demos_tasks.py and
collect_demos_nvidia.py), this script:
  1. Restores the episode's layout and start pose.
  2. Runs the saved actions, in order, with vla_sim.Arm.execute(): the same code eval_policy.py uses
     for the model's actions. No expert and no model are involved.
  3. Measures
       - success: the task's rule (red/blue on the plate, or exactly one green block on the plate)
       - tracking error: how far the hand ends up from the target each action asked for
       - path drift: how far the replayed hand is from the hand position saved in the episode
  4. Appends a summary to replay_results.json in the data folder.

If a dataset's labels are what moved the arm, replay success should be close to 100%, and the
tracking error should be small. The custom expert's episodes show the noise floor of the simulator;
the NVIDIA controller's episodes show whether labels sampled from its motion can be reproduced.

Run from the Isaac Sim folder in PowerShell (the OpenVLA server is not needed):
    .\python.bat vla_training\replay_demos.py --data vla_training\replay_check_nvidia --episodes 20 --headless
    .\python.bat vla_training\replay_demos.py --data vla_training\replay_check_custom --episodes 20 --headless

Episodes collected by collect_demos.py (vla_training\demos) have no layout files and are skipped.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description="Replay saved actions through Arm.execute() and measure success.")
parser.add_argument("--data", required=True, help="Folder with episode_*.npz and layouts\\episode_*.json.")
parser.add_argument("--episodes", type=int, default=20, help="How many episodes to replay (first ones by number).")
parser.add_argument("--scene", default=os.path.join(HERE, "..", "scene", "franka_blocks_train.usda"))
parser.add_argument("--robot-path", default=None)
parser.add_argument("--camera-path", default=None)
parser.add_argument("--label", default="", help="Name for this run in replay_results.json.")
parser.add_argument("--headless", action="store_true")
args, _ = parser.parse_known_args()

SCENE_PATH = os.path.abspath(args.scene)
DATA = os.path.abspath(args.data)
records = []
for path in sorted(glob.glob(os.path.join(DATA, "layouts", "episode_*.json"))):
    with open(path) as f:
        record = json.load(f)
    if os.path.isfile(os.path.join(DATA, record["episode_file"])):
        records.append(record)
records = records[:args.episodes]
if not records:
    sys.exit(f"No episodes with layout files in {DATA}. Collect with collect_demos_tasks.py or collect_demos_nvidia.py.")

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402

sys.path.insert(0, HERE)
import vla_actions as va  # noqa: E402
import vla_collect_common as vc  # noqa: E402
import vla_sim as vs  # noqa: E402
import vla_tasks as vt  # noqa: E402


def main() -> None:
    stage = vs.open_scene(simulation_app, SCENE_PATH)
    robot_path = args.robot_path or vs.find_robot_path(stage)
    camera_path = args.camera_path or vs.find_camera(stage, robot_path)
    movable = vs.find_movable_objects(stage, robot_path)
    layout = vs.Layout(stage, [vt.TARGET] + movable)
    arm = vs.Arm(simulation_app, stage, robot_path, allowed_contacts=movable + [vt.TARGET])
    sensor = vs.make_camera(camera_path)
    print(f"Replaying {len(records)} episodes from {DATA}")

    results, first = [], True
    for record in records:
        task = vt.task_from_record(record)
        placements = {path: tuple(values) for path, values in record["placements"].items()}
        missing = [p for p in placements if p not in layout.paths]
        if missing:
            raise RuntimeError(f"{record['episode_file']}: objects not in this scene: {missing}")
        vc.start_episode(simulation_app, arm, sensor, layout, placements, vc.joints_array(record["start_joints"]),
                         first)
        first = False
        with np.load(os.path.join(DATA, record["episode_file"]), allow_pickle=False) as episode:
            actions = episode["actions"].astype(np.float64)
            states = episode["states"].astype(np.float64)

        base_position, base_orientation = arm.base_pose()
        tracking, drift = [], []
        for i, action in enumerate(actions):
            position, orientation = arm.hand_pose()
            target_position, _, _ = va.apply_action(position, orientation, base_orientation, action)
            if not arm.execute(action):
                break
            position, orientation = arm.hand_pose()
            tracking.append(float(np.linalg.norm(position - target_position)))
            if i + 1 < len(states):
                now = va.hand_state(position, orientation, base_position, base_orientation, arm.finger_positions())
                drift.append(float(np.linalg.norm(now[:3] - states[i + 1][:3])))
        if arm.interrupted:
            break
        arm.hold(30)
        on_target = vc.blocks_on_target(task, placements, layout)
        success = vt.task_success(task, on_target)
        result = {
            "episode": record["episode_file"], "task": task.name, "success": success,
            "tracking_mean_cm": 100 * float(np.mean(tracking)) if tracking else None,
            "tracking_max_cm": 100 * float(np.max(tracking)) if tracking else None,
            "drift_mean_cm": 100 * float(np.mean(drift)) if drift else None,
            "drift_max_cm": 100 * float(np.max(drift)) if drift else None,
        }
        results.append(result)
        print(f"[{record['episode_file']}] {task.name} success={success} "
              f"tracking error mean {result['tracking_mean_cm']:.2f} cm (max {result['tracking_max_cm']:.2f}), "
              f"path drift mean {result['drift_mean_cm']:.2f} cm (max {result['drift_max_cm']:.2f})")

    if results:
        n = len(results)
        experts = sorted({r.get("expert", "?") for r in records[:n]})
        summary = {
            "label": args.label, "data": DATA, "experts": experts, "episodes": n,
            "replay_success_rate": sum(r["success"] for r in results) / n,
            "tracking_mean_cm": float(np.mean([r["tracking_mean_cm"] for r in results if r["tracking_mean_cm"] is not None])),
            "drift_mean_cm": float(np.mean([r["drift_mean_cm"] for r in results if r["drift_mean_cm"] is not None])),
            "drift_max_cm": float(np.max([r["drift_max_cm"] for r in results if r["drift_max_cm"] is not None])),
            "per_episode": results, "time": time.strftime("%Y-%m-%d %H:%M"),
        }
        print(f"Replay success {summary['replay_success_rate']:.0%} over {n} episodes ({', '.join(experts)} expert); "
              f"tracking error {summary['tracking_mean_cm']:.2f} cm; path drift mean {summary['drift_mean_cm']:.2f} cm, "
              f"max {summary['drift_max_cm']:.2f} cm")
        path = os.path.join(DATA, "replay_results.json")
        history = []
        if os.path.isfile(path):
            with open(path) as f:
                history = json.load(f)
        history.append(summary)
        with open(path, "w") as f:
            json.dump(history, f, indent=2)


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

r"""
eval_tasks.py
Measure one OpenVLA model's success rate on the red, blue and one-green tasks (Isaac Sim 6.2).

The same file runs on every machine. Everything that decides what is tested is fixed here or in
the run settings: the scene, the layouts (one seed per episode), the start pose, the 80-action limit,
the instructions (from vla_tasks.py, the training wording) and the success rule. So the 4-bit run on
one PC and the 8-bit run on another test the same starting situations.

Episode setup is the one used to collect the training data (vla_collect_common.py). The control loop
and the image crop are the ones in eval_policy.py.

Success, checked after every action as in eval_policy.py:
  red, blue   the gripper is open and that block rests on the plate
  green       the gripper is open and exactly one green block rests on the plate (either one)

Needs openvla\openvla_server_eval.py from this folder running in another window. Example, from this
folder's isaac\vla_training in PowerShell (ISAACSIM is the Isaac Sim install folder):
    & ISAACSIM\python.bat eval_tasks.py --label 4bit_rbg_1500 --precision 4bit --expect-step 1500 --episodes 20 --headless

Writes, in ..\..\results:
    episodes_<label>.csv     one row per episode
    run_info_<label>.json    settings and server details
    <label>.complete         written when every episode is done
Rerun the same command after a crash: finished episodes are skipped. To add episodes later, rerun
with a larger --episodes and the same label: episodes 0 to N-1 keep their layouts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_common as ec  # noqa: E402  (no Isaac Sim imports)
import vla_tasks as vt  # noqa: E402  (no Isaac Sim imports)

parser = argparse.ArgumentParser(description="Success rate of one OpenVLA model on the red, blue and one-green tasks.")
parser.add_argument("--label", required=True, help="Name of this model in the results, e.g. 4bit_rbg_1500.")
parser.add_argument("--precision", required=True, choices=["4bit", "8bit"],
                    help="Must match the server's loading flag and the adapter's training precision.")
parser.add_argument("--expect-step", type=int, default=None, help="Refuse to run unless the adapter is from this step.")
parser.add_argument("--tasks", nargs="+", default=["red", "blue", "green"], choices=["red", "blue", "green"])
parser.add_argument("--episodes", type=int, default=20, help="Episodes per task.")
parser.add_argument("--seed", type=int, default=1000, help="Base seed for the layouts. Keep the same on every machine.")
parser.add_argument("--max-steps", type=int, default=80, help="Actions per episode before it counts as a failure.")
parser.add_argument("--unnorm-key", default="isaac_pickplace")
parser.add_argument("--no-center-crop", action="store_true", help="Only for a model trained without image augmentation.")
parser.add_argument("--server", default="http://127.0.0.1:8000/act")
parser.add_argument("--out", default=os.path.join(HERE, "..", "..", "results"))
parser.add_argument("--scene", default=os.path.join(HERE, "..", "scene", "franka_blocks_train.usda"))
parser.add_argument("--headless", action="store_true", help="No window. Same results, less screen use.")
# Layout regions, turn range and start-pose noise: the training-data defaults. Not meant to be changed.
OBJECT_X, OBJECT_Y = (0.30, 0.60), (-0.22, 0.22)
TARGET_X, TARGET_Y = (0.33, 0.58), (-0.20, 0.20)
YAW_RANGE_DEG, HOME_NOISE = 15.0, 0.05
args, _ = parser.parse_known_args()

SCENE_PATH = os.path.abspath(args.scene)
OUT_DIR = os.path.abspath(args.out)
CODE_FILES = [os.path.join(HERE, name) for name in
              ("eval_tasks.py", "eval_common.py", "vla_tasks.py", "vla_collect_common.py", "vla_sim.py",
               "vla_actions.py")] + [SCENE_PATH]


def preflight():
    """Everything that can be checked before Isaac Sim starts (which takes minutes)."""
    for path in CODE_FILES:
        if not os.path.isfile(path):
            sys.exit(f"Missing file: {path}")
    try:
        info = ec.get_server_info(args.server)
    except ConnectionError as error:
        sys.exit(str(error))
    problems = ec.server_problems(info, args.precision, args.expect_step)
    if problems:
        sys.exit("The server is not serving the model this run is for:\n  - " + "\n  - ".join(problems))

    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path, info_path, done_marker = ec.results_paths(OUT_DIR, args.label)
    settings = {
        "label": args.label, "precision": args.precision, "seed": args.seed, "max_steps": args.max_steps,
        "center_crop": not args.no_center_crop, "unnorm_key": args.unnorm_key,
        "code_hash": ec.files_hash(CODE_FILES),
        "adapter_step": info.get("adapter_step"), "adapter_precision": info.get("adapter_precision"),
        "data_fingerprint": info.get("data_fingerprint"),
    }
    if os.path.isfile(info_path):
        with open(info_path) as f:
            saved = json.load(f)
        conflicts = ec.settings_conflicts(saved.get("settings", {}), settings)
        if conflicts:
            sys.exit(f"{csv_path} was made with different settings. Use a new --label, or move the old "
                     "results away.\n  - " + "\n  - ".join(conflicts))
    with open(info_path, "w") as f:
        json.dump({"settings": settings, "episodes_per_task": args.episodes, "tasks": args.tasks,
                   "server": info, "scene": SCENE_PATH, "written_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())},
                  f, indent=2)

    rows = ec.read_rows(csv_path)
    todo = ec.work_order(args.tasks, args.episodes, ec.done_episodes(rows))
    if todo and os.path.isfile(done_marker):
        os.remove(done_marker)
    return info, settings, csv_path, done_marker, todo


def print_tally(csv_path: str) -> None:
    rows = ec.read_rows(csv_path)
    for name in args.tasks:
        results = [r["success"] == "True" for r in rows if r["task"] == name and int(r["episode"]) < args.episodes]
        if results:
            print(f"  {name}: {sum(results)}/{len(results)} = {sum(results) / len(results):.0%}")


SERVER_INFO, SETTINGS, CSV_PATH, DONE_MARKER, TODO = preflight()
print(f"Server: {SERVER_INFO.get('precision')}, adapter step {SERVER_INFO.get('adapter_step')}, "
      f"GPU {SERVER_INFO.get('gpu')}. Code fingerprint {SETTINGS['code_hash']}.")
if not TODO:
    print(f"All {args.episodes} episodes per task are already in {CSV_PATH}:")
    print_tally(CSV_PATH)
    open(DONE_MARKER, "w").close()
    sys.exit(0)
print(f"{len(TODO)} episodes to run. Results: {CSV_PATH}")

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import json_numpy  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402

import vla_collect_common as vc  # noqa: E402
import vla_sim as vs  # noqa: E402

CROP_SCALE = 0.9  # Same as eval_policy.py: training used random 90% crops, so test with the centre 90%.


def center_crop(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    side_h, side_w = int(round(h * np.sqrt(CROP_SCALE))), int(round(w * np.sqrt(CROP_SCALE)))
    top, left = (h - side_h) // 2, (w - side_w) // 2
    return np.ascontiguousarray(image[top:top + side_h, left:left + side_w])


def query_openvla(image: np.ndarray, instruction: str) -> np.ndarray:
    payload = {"image": image, "instruction": instruction, "unnorm_key": args.unnorm_key}
    response = requests.post(args.server, data=json_numpy.dumps(payload),
                             headers={"Content-Type": "application/json"}, timeout=120)
    result = json_numpy.loads(response.text)
    if isinstance(result, str):
        raise RuntimeError("The OpenVLA server returned an error. Check the server window.")
    return np.array(result, dtype=np.float64)


def main() -> bool:
    """Run the remaining episodes. Returns True when every episode is done."""
    tasks = {t.name: t for t in vt.get_tasks(args.tasks)}
    stage = vs.open_scene(simulation_app, SCENE_PATH)
    robot_path = vs.find_robot_path(stage)
    camera_path = vs.find_camera(stage, robot_path)
    vs.require_prim(stage, vt.TARGET, "plate")
    movable = vs.find_movable_objects(stage, robot_path)
    for task in tasks.values():
        for path in task.candidates:
            vs.require_prim(stage, path, f"block for task {task.name}")
            if path not in movable:
                raise RuntimeError(f"{path} needs Rigid Body + Collider physics. Movable objects: {movable}")
    blocks = [p for p in movable if p != vt.TARGET]

    layout = vs.Layout(stage, [vt.TARGET] + movable)
    arm = vs.Arm(simulation_app, stage, robot_path, allowed_contacts=movable + [vt.TARGET])
    sensor = vs.make_camera(camera_path)
    base_position, _ = arm.base_pose()
    regions = {"object": (OBJECT_X, OBJECT_Y), "target": (TARGET_X, TARGET_Y)}
    yaw_range = np.radians(YAW_RANGE_DEG)
    for task in tasks.values():
        print(f"Task {task.name}: \"{task.instruction}\"")

    first, finished = True, 0
    for episode, name in TODO:
        if not simulation_app.is_running():
            break
        task = tasks[name]
        rng = np.random.default_rng(ec.episode_seed(args.seed, name, episode))
        placements, _ = vc.sample_task_layout(rng, base_position[:2], task, movable, layout, regions, yaw_range)
        joint_values = vc.start_pose_values(rng, HOME_NOISE)
        vc.start_episode(simulation_app, arm, sensor, layout, placements, joint_values, first)
        first = False

        tx, ty, _ = placements[vt.TARGET]
        start_z = {p: vs.object_pose(p)[0][2] for p in task.candidates}
        success, lifted, interrupted, steps, latencies = False, False, False, 0, []
        t_start = time.time()
        for steps in range(1, args.max_steps + 1):
            image = vs.read_image(sensor)
            if image is None:
                simulation_app.update()
                continue
            if not args.no_center_crop:
                image = center_crop(image)
            t0 = time.time()
            action = query_openvla(image, task.instruction)
            latencies.append(time.time() - t0)
            if not arm.execute(action):
                interrupted = True
                break
            lifted = lifted or any(vs.object_pose(p)[0][2] > start_z[p] + 0.05 for p in task.candidates)
            if arm.gripper_open and vt.task_success(task, vc.blocks_on_target(task, placements, layout)):
                success = True
                break
        if interrupted or arm.interrupted:
            print("Window closed or simulation stopped. This episode is not saved.")
            break

        on_plate = []
        for p in blocks:
            g = vc.geometry(layout, p)
            if vs.on_target(vs.object_pose(p)[0], (tx, ty), g["target_top"], g["object_half"]):
                on_plate.append(p)
        ec.append_row(CSV_PATH, {
            "label": args.label, "precision": args.precision, "adapter_step": SETTINGS["adapter_step"],
            "data_fingerprint": SETTINGS["data_fingerprint"], "gpu": SERVER_INFO.get("gpu"),
            "task": name, "instruction": task.instruction, "episode": episode, "seed": args.seed,
            "layout_hash": ec.layout_hash(placements, joint_values),
            "success": success, "lifted": lifted,
            "on_plate": ";".join(p.rsplit("/", 1)[-1] for p in on_plate),
            "wrong_block_on_plate": any(p not in task.candidates for p in on_plate),
            "actions": steps, "mean_query_s": round(float(np.mean(latencies)), 4) if latencies else "",
            "episode_s": round(time.time() - t_start, 1), "code_hash": SETTINGS["code_hash"],
            "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        })
        finished += 1
        print(f"[{name} {episode + 1}/{args.episodes}] success={success} lifted={lifted} actions={steps} "
              f"on plate: {[p.rsplit('/', 1)[-1] for p in on_plate]} ({time.time() - t_start:.0f} s) "
              f"[{finished}/{len(TODO)} this run]")

    print(f"Results so far ({CSV_PATH}):")
    print_tally(CSV_PATH)
    complete = not ec.work_order(args.tasks, args.episodes, ec.done_episodes(ec.read_rows(CSV_PATH)))
    if complete:
        open(DONE_MARKER, "w").close()
        print("All episodes done.")
    else:
        print("Not finished. Run the same command again to continue.")
    return complete


if __name__ == "__main__":
    exit_code = 0
    try:
        exit_code = 0 if main() else 3
    except BaseException:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close()
    if exit_code:
        raise SystemExit(exit_code)

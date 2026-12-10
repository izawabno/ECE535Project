r"""
eval_policy.py
Run an OpenVLA model on the pick-and-place task and measure its success rate (Isaac Sim 6.2).

Uses the same scene, random layouts, start pose and action execution as collect_demos.py, so the
model is tested under the conditions it was trained on. Layouts come from a different random seed
than the training data.

Needs the OpenVLA server running in another window (Anaconda Prompt):
    python openvla_server_fixed.py --model <fine-tuned model folder> --load_4bit

Then, from the Isaac Sim folder in PowerShell:
    .\python.bat vla_training\eval_policy.py --episodes 20 --label 4bit

Baseline with the original model (server started without --model):
    .\python.bat vla_training\eval_policy.py --episodes 5 --unnorm-key bridge_orig --no-center-crop --label zero_shot

Prints the result of each episode and the success rate, and appends a summary to eval_results.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description="Measure an OpenVLA model's pick-and-place success rate.")
parser.add_argument("--scene", default=os.path.join(HERE, "..", "scene", "franka_blocks_train.usda"))
parser.add_argument("--robot-path", default=None)
parser.add_argument("--camera-path", default=None)
parser.add_argument("--object", default="/World/Blocks/Red_1")
parser.add_argument("--target", default="/World/Plate")
parser.add_argument("--keep-distractors", action="store_true")
parser.add_argument("--fixed-layout", action="store_true", help="Use the scene's own layout instead of random ones.")
parser.add_argument("--instruction", default="put the red block on the plate", help="Use the training wording.")
parser.add_argument("--episodes", type=int, default=20)
parser.add_argument("--max-steps", type=int, default=80, help="Actions per episode before it counts as a failure.")
parser.add_argument("--seed", type=int, default=1000, help="Keep different from the training seeds.")
parser.add_argument("--unnorm-key", default="isaac_pickplace", help="Dataset name used in training.")
parser.add_argument("--no-center-crop", action="store_true", help="Use if the model was trained without --image_aug.")
parser.add_argument("--server", default="http://127.0.0.1:8000/act")
parser.add_argument("--label", default="", help="Name for this run in eval_results.json, e.g. 4bit or bf16.")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--object-x", type=float, nargs=2, default=[0.30, 0.60])
parser.add_argument("--object-y", type=float, nargs=2, default=[-0.22, 0.22])
parser.add_argument("--target-x", type=float, nargs=2, default=[0.33, 0.58])
parser.add_argument("--target-y", type=float, nargs=2, default=[-0.20, 0.20])
parser.add_argument("--yaw-range", type=float, default=15.0)
parser.add_argument("--home-noise", type=float, default=0.05)
args, _ = parser.parse_known_args()

SCENE_PATH = os.path.abspath(args.scene)
if not os.path.isfile(SCENE_PATH):
    sys.exit(f"Scene file not found: {SCENE_PATH}")

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import json_numpy  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402

sys.path.insert(0, HERE)
import vla_actions as va  # noqa: E402
import vla_sim as vs  # noqa: E402

CROP_SCALE = 0.9  # OpenVLA trains with random crops of 90% of the image area; test with the centre 90%.


def center_crop(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    side_h, side_w = int(round(h * np.sqrt(CROP_SCALE))), int(round(w * np.sqrt(CROP_SCALE)))
    top, left = (h - side_h) // 2, (w - side_w) // 2
    return np.ascontiguousarray(image[top:top + side_h, left:left + side_w])


def query_openvla(image: np.ndarray) -> np.ndarray:
    """Same request format as openvla_isaac_scene_client.py."""
    payload = {"image": image, "instruction": args.instruction, "unnorm_key": args.unnorm_key}
    response = requests.post(args.server, data=json_numpy.dumps(payload),
                             headers={"Content-Type": "application/json"}, timeout=120)
    result = json_numpy.loads(response.text)
    if isinstance(result, str):
        raise RuntimeError("OpenVLA server returned an error. Check the server window "
                           f"(is '{args.unnorm_key}' a dataset the loaded model knows?).")
    return np.array(result, dtype=np.float64)


def main() -> None:
    rng = np.random.default_rng(args.seed)
    stage = vs.open_scene(simulation_app, SCENE_PATH)
    robot_path = args.robot_path or vs.find_robot_path(stage)
    camera_path = args.camera_path or vs.find_camera(stage, robot_path)
    vs.require_prim(stage, args.object, "block to pick up (--object)")
    vs.require_prim(stage, args.target, "target (--target)")
    movable = vs.find_movable_objects(stage, robot_path)
    distractors = [] if args.keep_distractors else [p for p in movable if p != args.object]

    layout = vs.Layout(stage, [args.target, args.object] + distractors)
    arm = vs.Arm(simulation_app, stage, robot_path, allowed_contacts=movable + [args.target])
    sensor = vs.make_camera(camera_path)
    base_position, _ = arm.base_pose()
    object_half = layout.size[args.object][2] / 2.0
    target_top = layout.start[args.target][0][2] + layout.size[args.target][2] / 2.0
    regions = {"object": (args.object_x, args.object_y), "target": (args.target_x, args.target_y)}
    print(f"Robot: {robot_path}\nCamera: {camera_path}\nInstruction: \"{args.instruction}\"\n"
          f"unnorm_key: {args.unnorm_key}, center crop: {not args.no_center_crop}")

    results, latencies, first = [], [], True
    for episode in range(args.episodes):
        if not simulation_app.is_running():
            break
        if args.fixed_layout:
            placements = {p: (*layout.start[p][0][:2], va.to_rotation(layout.start[p][1]).as_euler("xyz")[2])
                          for p in layout.paths}
        else:
            placements = vs.sample_layout(rng, base_position[:2], args.object, args.target, distractors, layout,
                                          regions, np.radians(args.yaw_range))
        if not first:
            vs.stop_sim(simulation_app)
        layout.apply(placements)
        vs.play_sim(simulation_app, arm)
        first = False
        arm.go_home(rng, args.home_noise)
        vs.wait_for_image(simulation_app, sensor)
        arm.reset_controller()

        start_position, _ = vs.object_pose(args.object)
        tx, ty, _ = placements[args.target]
        success, lifted, steps = False, False, 0
        for steps in range(1, args.max_steps + 1):
            image = vs.read_image(sensor)
            if image is None:
                simulation_app.update()
                continue
            if not args.no_center_crop:
                image = center_crop(image)
            t0 = time.time()
            action = query_openvla(image)
            latencies.append(time.time() - t0)
            if not arm.execute(action):
                break
            position, _ = vs.object_pose(args.object)
            lifted = lifted or position[2] > start_position[2] + 0.05
            if arm.gripper_open and vs.on_target(position, (tx, ty), target_top, object_half):
                success = True
                break
        if arm.interrupted:
            break
        results.append({"success": success, "lifted": lifted, "steps": steps})
        print(f"[episode {episode + 1}] success={success} block_lifted={lifted} actions={steps}")

    if results:
        n = len(results)
        summary = {
            "label": args.label, "episodes": n,
            "success_rate": sum(r["success"] for r in results) / n,
            "lift_rate": sum(r["lifted"] for r in results) / n,
            "mean_query_seconds": float(np.mean(latencies)) if latencies else None,
            "unnorm_key": args.unnorm_key, "center_crop": not args.no_center_crop, "seed": args.seed,
            "instruction": args.instruction, "scene": SCENE_PATH, "time": time.strftime("%Y-%m-%d %H:%M"),
        }
        print(f"Success rate {summary['success_rate']:.0%} over {n} episodes; block lifted in "
              f"{summary['lift_rate']:.0%}; mean model query {summary['mean_query_seconds']:.2f} s")
        path = os.path.join(HERE, "eval_results.json")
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

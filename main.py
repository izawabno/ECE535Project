import argparse
import base64
import csv
import glob
import io
import os
import sys
import time
from itertools import product

MODEL_ID = "openvla/openvla-7b"
URL = "http://localhost:8000/act"
GB = 1024 ** 3
KEEP_FP16 = {"": None, "llm": ["vision_backbone", "projector"], "vision": ["language_model", "projector"]}
ORDER = ["fp16", "int8", "int4", "int8-llm", "int4-llm", "int8-vision", "int4-vision"]
QUANTIZATION_MODES = {"fp16": ("fp16", ""), "int8": ("int8", ""), "int4": ("int4", ""),
                      "int8-llm": ("int8", "llm"), "int4-llm": ("int4", "llm"),
                      "int8-vision": ("int8", "vision"), "int4-vision": ("int4", "vision")}
DIMS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
TASKS = [
    "pick up the red block",
    "pick up the blue block",
    "put the red block on the plate",
    "move the green block to the left",
]
POSITIONS = [0, 1, 2]
REPEATS = 1


def load_model(mode):
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

    if mode not in QUANTIZATION_MODES:
        raise SystemExit("Unknown mode: " + mode)
    bits, part = QUANTIZATION_MODES[mode]
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU")

    if bits == "fp16":
        quant = None
    elif bits == "int8":
        quant = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=KEEP_FP16[part])
    else:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16,
                                   llm_int8_skip_modules=KEEP_FP16[part])

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        MODEL_ID, quantization_config=quant, torch_dtype=torch.float16,
        low_cpu_mem_usage=True, trust_remote_code=True, device_map={"": 0})
    return processor, model


def make_prompt(instruction):
    return f"In: What action should the robot take to {instruction}?\nOut:"


def predict(model, processor, image, instruction):
    import torch

    inputs = processor(make_prompt(instruction), image).to("cuda:0", dtype=torch.float16)
    with torch.inference_mode():
        action = model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
    return [float(x) for x in action]


def get_action(image, instruction, url=URL):
    import requests
    from PIL import Image

    if isinstance(image, str):
        image = Image.open(image)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    payload = {"instruction": instruction, "image_b64": base64.b64encode(buffer.getvalue()).decode()}
    reply = requests.post(url, json=payload)
    reply.raise_for_status()
    return reply.json()["action"]


def run_trial(instruction, position_id, get_action):
    """Reset the scene to position_id, loop camera image -> get_action -> apply action.
    Return {"success": bool, "steps": int}."""
    raise NotImplementedError("Fill run_trial() in main.py (see README).")


def write_csv(path, header, rows, append=False):
    """Write rows, preserving the existing header when appending."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    if append and exists:
        with open(path, newline="", encoding="utf-8") as f:
            if next(csv.reader(f), None) != header:
                raise ValueError(f"Unexpected CSV header in {path}")
    with open(path, "a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not append or not exists:
            writer.writerow(header)
        writer.writerows(rows)


def latency_statistics(times):
    import numpy as np
    values = np.asarray(times, dtype=float)
    if not values.size:
        raise ValueError("At least one timing is required")
    return [float(np.mean(values)), float(np.median(values)), float(np.std(values)),
            float(np.percentile(values, 95)), float(np.min(values)), float(np.max(values))]


def action_errors(base, actions):
    import numpy as np
    base, actions = np.asarray(base), np.asarray(actions)
    if base.shape != actions.shape or base.ndim != 2 or base.shape[1] != len(DIMS) or not len(base):
        raise ValueError("Actions must have matching non-empty shape (n, 7)")
    diff = np.abs(actions - base)
    return [float(diff[:, :3].mean()), float(diff[:, 3:6].mean()),
            float(diff[:, 6].mean()), float(diff.mean()),
            float(((actions[:, 6] > 0.5) != (base[:, 6] > 0.5)).mean())]


def cmd_memory(mode):
    import torch

    processor, model = load_model(mode)
    print(f"Loaded in {mode} mode, weights on GPU = {torch.cuda.memory_allocated() / GB:.2f} GB")


def cmd_benchmark(mode):
    import numpy as np
    import torch
    from PIL import Image

    instruction = "pick up the red block"
    image = Image.new("RGB", (224, 224), "gray")

    processor, model = load_model(mode)
    weights = torch.cuda.memory_allocated() / GB
    predict(model, processor, image, instruction)
    torch.cuda.reset_peak_memory_stats()

    times = []
    for _ in range(10):
        torch.cuda.synchronize()
        start = time.perf_counter()
        predict(model, processor, image, instruction)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    peak = torch.cuda.max_memory_allocated() / GB
    diff = ""

    write_csv("results/benchmark.csv", ["mode", "weights_gb", "peak_gb", "ms_per_action", "action_diff_vs_fp16"],
              [[mode, round(weights, 2), round(peak, 2), round(float(np.mean(times))), diff]], append=True)
    write_csv("results/latency_statistics.csv", ["mode", "samples", "mean_ms", "median_ms", "std_ms", "p95_ms", "min_ms", "max_ms"],
              [[mode, len(times)] + latency_statistics(times)], append=True)

    print(f"{mode}: weights {weights:.2f} GB, peak {peak:.2f} GB, {np.mean(times):.0f} ms per action"
          + (f" | action difference from fp16 {diff}" if diff != "" else ""))


def cmd_serve(mode):
    import uvicorn
    from fastapi import FastAPI, Request
    from PIL import Image

    if mode != "stub":
        processor, model = load_model(mode)
    app = FastAPI()

    @app.post("/act")
    async def act(request: Request):
        body = await request.json()
        if mode == "stub":
            return {"action": [0, 0, 0, 0, 0, 0, 1]}
        image = Image.open(io.BytesIO(base64.b64decode(body["image_b64"]))).convert("RGB")
        return {"action": predict(model, processor, image, body["instruction"])}

    uvicorn.run(app, host="0.0.0.0", port=8000)


def cmd_evaluate(mode):
    print("Evaluation mode is a label; verify the server uses that mode.")
    for task, position, repeat in product(TASKS, POSITIONS, range(REPEATS)):
        start = time.perf_counter()
        result = run_trial(task, position, get_action)
        seconds = round(time.perf_counter() - start, 1)
        write_csv("results/trials.csv", ["mode", "instruction", "position", "repeat", "success", "steps", "seconds"],
                  [[mode, task, position, repeat, int(result["success"]), result["steps"], seconds]], append=True)
        print(f"{mode}, {task}, pos {position}, {'success' if result['success'] else 'fail'}")


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def cmd_results():
    import numpy as np

    bench = {row["mode"]: row for row in read_csv("results/benchmark.csv")}
    trials = {}
    for row in read_csv("results/trials.csv"):
        trials.setdefault(row["mode"], []).append(int(row["success"]))

    table = []
    for mode in ORDER:
        if mode not in bench and mode not in trials:
            continue
        b, t = bench.get(mode, {}), trials.get(mode, [])
        table.append({
            "mode": mode,
            "weights_gb": b.get("weights_gb", "n/a"),
            "peak_gb": b.get("peak_gb", "n/a"),
            "ms_per_action": b.get("ms_per_action", "n/a"),
            "action_diff_vs_fp16": b.get("action_diff_vs_fp16") or "n/a",
            "task_success": f"{100 * sum(t) / len(t):.0f}% ({sum(t)}/{len(t)})" if t else "n/a",
        })
    if not table:
        raise SystemExit("No results found")

    cols = list(table[0])
    print("Memory, speed, task success")
    print("".join(f"{c:>22}" for c in cols))
    for row in table:
        print("".join(f"{str(row[c]):>22}" for c in cols))
    with open("results/summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(table)

    if os.path.exists("results/actions_fp16.npy"):
        base = np.load("results/actions_fp16.npy")
        rows = []
        grouped = []
        for mode in ORDER:
            path = f"results/actions_{mode}.npy"
            if mode == "fp16" or not os.path.exists(path):
                continue
            acts = np.load(path)
            if acts.shape != base.shape:
                print(f"(skipping {mode}: action shapes differ)")
                continue
            try:
                groups = action_errors(base, acts)
            except ValueError as exc:
                print(f"(skipping {mode}: {exc})")
                continue
            grouped.append([mode] + groups)
            err = np.abs(acts - base).mean(axis=0)
            flips = float(((acts[:, 6] > 0.5) != (base[:, 6] > 0.5)).mean())
            rows.append([mode] + [round(float(e), 4) for e in err] + [f"{100 * flips:.0f}%"])
        if grouped:
            write_csv("results/action_error_groups.csv", ["mode", "translation_error", "rotation_error", "gripper_error", "overall_error", "gripper_flip_fraction"], grouped)
        if rows:
            header = ["mode"] + DIMS + ["gripper_flips"]
            print("\nAverage action error vs fp16, per dimension")
            print("".join(f"{h:>14}" for h in header))
            for r in rows:
                print("".join(f"{str(v):>14}" for v in r))
            with open("results/per_dimension.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(rows)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nSaved CSV files")
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, key, title in zip(axes, ["weights_gb", "peak_gb", "ms_per_action"],
                              ["Weights (GB)", "Peak memory (GB)", "Time per action (ms)"]):
        ax.bar([r["mode"] for r in table], [float(r[key]) if r[key] != "n/a" else 0 for r in table])
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=45)
    if any(r["peak_gb"] != "n/a" for r in table):
        axes[1].axhline(16, linestyle="--", color="gray")
        axes[1].text(0, 16.2, "16 GB limit", color="gray", fontsize=8)
    plt.tight_layout()
    plt.savefig("results/summary.png", dpi=150)
    saved = [f for f in ("summary.csv", "per_dimension.csv", "action_error_groups.csv", "summary.png") if os.path.exists("results/" + f)]
    print("\nSaved in results/: " + ", ".join(saved))


COMMANDS = {"memory": cmd_memory, "benchmark": cmd_benchmark, "serve": cmd_serve, "evaluate": cmd_evaluate}

def main():
    parser = argparse.ArgumentParser(description="OpenVLA quantization experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        item = sub.add_parser(name)
        item.add_argument("mode", choices=ORDER + (["stub"] if name == "serve" else []))
    sub.add_parser("results")
    args = parser.parse_args()
    if args.command == "results":
        cmd_results()
    else:
        COMMANDS[args.command](args.mode)


if __name__ == "__main__":
    main()

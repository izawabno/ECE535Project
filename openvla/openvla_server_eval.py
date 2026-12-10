"""
openvla_server_eval.py
Copy of openvla_server_fixed.py for eval_tasks.py. The model loading and /act inference code are
unchanged. Added:
  - GET /info: precision, adapter path and step, the adapter's training precision and data
    fingerprint, GPU name and package versions. eval_tasks.py reads it before testing and refuses to
    run against the wrong model.
  - Refuses an adapter whose trainer_state.json says it was trained in another precision
    (a 4bit adapter needs --load_4bit, an 8bit adapter needs --load_8bit).

Run from an Anaconda Prompt with the openvla environment active, for example:
    python openvla_server_eval.py --load_4bit --adapter C:\\path\\to\\custom_rbg\\step_001500
    python openvla_server_eval.py --load_8bit --adapter C:\\path\\to\\8bit_rgb_step_001500

Notes from openvla_server_fixed.py follow.

openvla_server.py
OpenVLA inference server for openvla_isaac_client.py, openvla_isaac_scene_client.py and eval_policy.py.
Adapted from openvla/vla-scripts/deploy.py (MIT license).

Changes from deploy.py:
  - Attention defaults to "eager". flash-attn does not install easily on Windows.
  - Optional 4-bit (--load_4bit, nf4) or 8-bit (--load_8bit) loading for the 16 GB memory deliverable.
  - Optional LoRA adapter from finetune_local.py (--adapter), loaded on top of the base model.
  - Prints GPU memory after loading, and peak GPU memory and mean time per action every 20 requests.
  - Listens on 127.0.0.1 only (local machine).
  - Adds token 29871 to both input_ids and attention_mask before predict_action()
    (fixes a size-mismatch error with eager attention).

Run from an Anaconda Prompt with the openvla environment active:
    python openvla_server_fixed.py --load_4bit                                         (original model)
    python openvla_server_fixed.py --load_4bit --adapter runs\\isaac_pickplace\\latest   (fine-tuned)

The adapter was trained on the 4-bit (nf4) base, so use --load_4bit with it. The first run downloads
about 15 GB of model weights to the Hugging Face cache. The previous version is saved as
openvla_server_fixed_backup.py.
"""
import argparse
import json
import logging
import os
import time
import traceback
from pathlib import Path

import json_numpy

json_numpy.patch()

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig


def build_prompt(instruction: str) -> str:
    return f"In: What action should the robot take to {instruction.lower()}?\nOut:"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openvla/openvla-7b", help="HF Hub ID or local merged run directory")
    parser.add_argument("--adapter", default=None, help="LoRA adapter folder from finetune_local.py")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--load_4bit", action="store_true", help="Load weights in 4-bit nf4 (bitsandbytes)")
    parser.add_argument("--load_8bit", action="store_true", help="Load weights in 8-bit (bitsandbytes)")
    args = parser.parse_args()
    if args.load_4bit and args.load_8bit:
        raise SystemExit("Choose one of --load_4bit and --load_8bit.")
    precision_flag = "4bit" if args.load_4bit else "8bit" if args.load_8bit else "bf16"
    adapter_state = {}
    if args.adapter:
        state_path = Path(args.adapter) / "trainer_state.json"
        if state_path.is_file():
            with open(state_path, "r") as f:
                adapter_state = json.load(f)
        trained = adapter_state.get("precision")
        if trained and trained != precision_flag:
            raise SystemExit(f"This adapter was trained in {trained}. Start the server with --load_{trained}.")
        if not trained:
            print("Note: no precision found in the adapter's trainer_state.json. Check the loading flag yourself.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check that the CUDA build of torch is installed.")
    device = torch.device("cuda:0")

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    load_kwargs = dict(
        attn_implementation="eager",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if args.load_4bit or args.load_8bit:
        if args.load_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
            )
        else:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        # bitsandbytes places the quantized weights on the GPU itself; do not call .to().
        vla = AutoModelForVision2Seq.from_pretrained(args.model, **load_kwargs)
    else:
        vla = AutoModelForVision2Seq.from_pretrained(args.model, **load_kwargs).to(device)

    # A merged fine-tuned run directory carries its own action normalization statistics.
    if os.path.isdir(args.model):
        with open(Path(args.model) / "dataset_statistics.json", "r") as f:
            vla.norm_stats = json.load(f)

    if args.adapter:
        from peft import PeftModel

        with open(Path(args.adapter) / "dataset_statistics.json", "r") as f:
            # Keep the original datasets (e.g. bridge_orig) and add the fine-tuning dataset.
            vla.norm_stats = {**vla.norm_stats, **json.load(f)}
        vla = PeftModel.from_pretrained(vla, args.adapter)
        print(f"Adapter loaded from {args.adapter}. Datasets: {list(json.load(open(Path(args.adapter) / 'dataset_statistics.json')))}")
    vla.eval()

    precision = "4-bit nf4" if args.load_4bit else "8-bit" if args.load_8bit else "bf16"
    print(f"Model loaded ({precision}). GPU memory allocated by PyTorch: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    loaded_gb = torch.cuda.memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    timing = {"count": 0, "seconds": 0.0}

    def package_version(name):
        try:
            from importlib.metadata import version

            return version(name)
        except Exception:
            return None

    info = {
        "precision": precision_flag,
        "adapter": os.path.abspath(args.adapter) if args.adapter else None,
        "adapter_step": adapter_state.get("step"),
        "adapter_precision": adapter_state.get("precision"),
        "data_fingerprint": adapter_state.get("data", {}).get("fingerprint"),
        "gpu": torch.cuda.get_device_name(0),
        "versions": {name: package_version(name) for name in ("torch", "transformers", "peft", "bitsandbytes")},
        "memory_after_load_gb": round(loaded_gb, 2),
    }

    app = FastAPI()

    @app.get("/info")
    def get_info():
        mean = timing["seconds"] / timing["count"] if timing["count"] else None
        return JSONResponse({**info, "actions_served": timing["count"], "mean_seconds_per_action": mean,
                             "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})

    @app.post("/act")
    def act(payload: dict):
        try:
            if "encoded" in payload:  # same fallback format as deploy.py
                payload = json.loads(payload["encoded"])
            t0 = time.time()
            image = Image.fromarray(payload["image"]).convert("RGB")
            prompt = build_prompt(payload["instruction"])
            inputs = processor(prompt, image).to(device, dtype=torch.bfloat16)
            # predict_action() appends token 29871 to input_ids but not to attention_mask.
            # With eager attention the mask is then one position short (276 vs 275 error).
            # Add the token to both here, so predict_action() skips its own append.
            if not torch.all(inputs["input_ids"][:, -1] == 29871):
                extra = torch.full_like(inputs["input_ids"][:, :1], 29871)
                inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], dim=1)
                inputs["attention_mask"] = torch.cat(
                    [inputs["attention_mask"], torch.ones_like(inputs["attention_mask"][:, :1])], dim=1
                )
            with torch.no_grad():
                action = vla.predict_action(**inputs, unnorm_key=payload.get("unnorm_key"), do_sample=False)
            timing["count"] += 1
            timing["seconds"] += time.time() - t0
            if timing["count"] % 20 == 0:
                print(f"[{precision}] {timing['count']} actions: peak GPU memory "
                      f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB, "
                      f"mean {timing['seconds'] / timing['count']:.3f} s per action")
            return JSONResponse(action)
        except Exception:
            logging.error(traceback.format_exc())
            return "error"

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

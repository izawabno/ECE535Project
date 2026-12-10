"""
openvla_server.py
OpenVLA inference server for openvla_isaac_client.py.
Adapted from openvla/vla-scripts/deploy.py (MIT license).

Changes from deploy.py:
  - Attention defaults to "eager". flash-attn does not install easily on Windows.
  - Optional 4-bit loading (--load_4bit) for the 16 GB memory deliverable.
  - Prints GPU memory after the model loads.
  - Listens on 127.0.0.1 only (local machine).
  - Adds token 29871 to both input_ids and attention_mask before predict_action()
    (fixes a size-mismatch error with eager attention).

Run from an Anaconda Prompt with the openvla environment active:
    python openvla_server_fixed.py --load_4bit

The first run downloads about 15 GB of model weights to the Hugging Face cache.
"""
import argparse
import json
import logging
import os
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
    parser.add_argument("--model", default="openvla/openvla-7b", help="HF Hub ID or local fine-tuned run directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--load_4bit", action="store_true", help="Load weights in 4-bit (bitsandbytes)")
    args = parser.parse_args()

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
    if args.load_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        # bitsandbytes places the quantized weights on the GPU itself; do not call .to().
        vla = AutoModelForVision2Seq.from_pretrained(args.model, **load_kwargs)
    else:
        vla = AutoModelForVision2Seq.from_pretrained(args.model, **load_kwargs).to(device)

    # A fine-tuned run directory carries its own action normalization statistics.
    if os.path.isdir(args.model):
        with open(Path(args.model) / "dataset_statistics.json", "r") as f:
            vla.norm_stats = json.load(f)

    print(f"Model loaded. GPU memory allocated by PyTorch: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    app = FastAPI()

    @app.post("/act")
    def act(payload: dict):
        try:
            if "encoded" in payload:  # same fallback format as deploy.py
                payload = json.loads(payload["encoded"])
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
            action = vla.predict_action(**inputs, unnorm_key=payload.get("unnorm_key"), do_sample=False)
            return JSONResponse(action)
        except Exception:
            logging.error(traceback.format_exc())
            return "error"

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

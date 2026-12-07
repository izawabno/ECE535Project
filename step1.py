
import sys

import torch
from transformers import AutoModelForVision2Seq, BitsAndBytesConfig


def load_model(mode):
    if mode == "int4":
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    elif mode == "int8":
        quantization = BitsAndBytesConfig(load_in_8bit=True)
    elif mode == "fp16":
        quantization = None  # no compression: full-size baseline
    else:
        raise SystemExit("Mode must be int4, int8, or fp16.")

    return AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b",
        quantization_config=quantization,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map={"": 0},
    )


if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU found")

mode = sys.argv[1] if len(sys.argv) > 1 else "int4"
model = load_model(mode)

print(f"Model loaded in {mode}, weights on GPU = {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

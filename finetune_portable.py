r"""
finetune_portable.py
LoRA fine-tuning of OpenVLA-7B on a 4-bit or 8-bit base, on any single NVIDIA GPU with enough memory.

Made for a fair 4-bit vs 8-bit comparison with v1. It is finetune_local.py (the script that trained v1)
with these changes:
  - --precision 4bit|8bit. 8bit uses the same BitsAndBytesConfig as openvla_server_fixed.py --load_8bit.
  - The base model is pinned to the Hugging Face revision v1 was trained on.
  - --data is required. No paths from the PC that trained v1.
  - The number of images per forward pass is chosen to fit the GPU (--batch-size auto).
    Gradient accumulation keeps 16 images per optimizer step, so each step is the same math as v1's 2 x 8.
  - Images come from one shuffled stream, so their order does not depend on the batch size that fits.
    For an even number of images, this is the same order v1 used.
  - --reference checks the settings and the data against v1's checkpoint before training starts.
  - Checkpoints also save the shuffle position and random state, so a resumed run continues the same sequence.
  - trainer_state.json records the precision, GPU, batch actually used and library versions.
Unchanged from v1: LoRA rank 32 on all linear layers (alpha 16, gaussian init), AdamW at a constant 5e-4,
bf16 autocast, loss on the 7 action tokens and the end token, 90%-area crops and colour jitter, seed 0.

Memory and speed test (3 steps):
    python finetune_portable.py --precision 8bit --data demos_red --reference v1_reference\step_001500 --max-steps 3 --save-every 3 --out runs\test8
Full run (1,500 steps, same as v1):
    python finetune_portable.py --precision 8bit --data demos_red --reference v1_reference\step_001500
Continue after a stop (Ctrl+C saves first):
    python finetune_portable.py --precision 8bit --data demos_red --reference v1_reference\step_001500 --resume runs\isaac_pickplace_8bit\latest
Check a data folder without a GPU (prints a fingerprint to compare between PCs):
    python finetune_portable.py --precision 8bit --data demos_red --fingerprint-only

Dec 8 additions (defaults leave the red-only commands above unchanged):
  - --accuracy-every N: accuracy_log.csv gets one row every N steps, averaged over those N steps.
  - --snapshot-every N: step_XXXXXX weight folders every N steps, never deleted. latest still saves every --save-every.
  - --expect-fingerprint and --expect-per-instruction / --expect-instructions: stop if the data is not exactly what you expect.
Red + blue + green comparison run (same command on both PCs, only --precision and --out differ):
    python finetune_portable.py --precision 4bit --data <folder> --out runs\rgb_4bit --max-steps 2000 --save-every 250 --snapshot-every 500 --accuracy-every 100 --expect-instructions 3 --expect-per-instruction 200 --expect-fingerprint <value>

Test the result (on the PC that tests v1, so time per action is comparable):
    python openvla_server_fixed.py --load_8bit --adapter runs\isaac_pickplace_8bit\step_001500
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import gc
import glob
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IGNORE_INDEX = -100
N_BINS = 256
EMPTY_TOKEN = 29871  # "▁": OpenVLA's predict_action() inserts it after "Out:" before the action tokens
V1_REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"  # openvla/openvla-7b snapshot v1 was trained on
V1_VERSIONS = {"torch": "2.2.0", "transformers": "4.40.1", "peft": "0.11.1"}


# ---------------------------------------------------------------- pure helpers (NumPy only), same as v1
def prompt_text(instruction: str) -> str:
    """The exact prompt openvla_server_fixed.py sends at test time."""
    return f"In: What action should the robot take to {instruction.lower()}?\nOut:"


def action_statistics(actions: np.ndarray, states: np.ndarray, n_episodes: int) -> dict:
    """Same keys as the bridge_orig entry in OpenVLA's config: q01/q99 bounds, gripper not normalized."""
    def describe(x):
        return {
            "mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "max": x.max(0).tolist(), "min": x.min(0).tolist(),
            "q01": np.quantile(x, 0.01, axis=0).tolist(), "q99": np.quantile(x, 0.99, axis=0).tolist(),
        }

    action = describe(actions)
    action["mask"] = [True] * (actions.shape[1] - 1) + [False]
    return {"action": action, "proprio": describe(states),
            "num_transitions": int(actions.shape[0]), "num_trajectories": int(n_episodes)}


def normalize_actions(actions: np.ndarray, stats: dict) -> np.ndarray:
    """OpenVLA BOUNDS_Q99: map [q01, q99] to [-1, 1] and clip; masked-out dimensions (gripper) stay as they are."""
    low, high = np.asarray(stats["q01"]), np.asarray(stats["q99"])
    mask = np.asarray(stats["mask"], dtype=bool)
    scaled = np.clip(2.0 * (actions - low) / (high - low + 1e-8) - 1.0, -1.0, 1.0)
    return np.where(mask, scaled, actions)


def actions_to_token_ids(normalized: np.ndarray, vocab_size: int) -> np.ndarray:
    """OpenVLA ActionTokenizer: 256 bins on [-1, 1], token id = vocab_size - bin number."""
    bins = np.linspace(-1.0, 1.0, N_BINS)
    return vocab_size - np.digitize(np.clip(normalized, -1.0, 1.0), bins)


def sequence(prompt_ids: list[int], action_ids, eos_id: int) -> tuple[list[int], list[int]]:
    """input_ids and labels for one step: loss only on the action tokens and the end token."""
    input_ids = list(prompt_ids) + [EMPTY_TOKEN] + [int(t) for t in action_ids] + [eos_id]
    labels = [IGNORE_INDEX] * (len(prompt_ids) + 1) + [int(t) for t in action_ids] + [eos_id]
    return input_ids, labels


def load_episodes(folder: str):
    paths = sorted(glob.glob(os.path.join(folder, "episode_*.npz")))
    if not paths:
        sys.exit(f"No episode_*.npz files in {folder}")
    images, actions, states, instructions = [], [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as episode:
            images.append(episode["images"])
            actions.append(episode["actions"].astype(np.float32))
            states.append(episode["states"].astype(np.float32))
            instructions.append(str(episode["instruction"]).lower())
    return images, actions, states, instructions


# ---------------------------------------------------------------- new helpers (NumPy only)
class ImageStream:
    """Shuffled image order, taken one image at a time. Reshuffles once every image has been used.

    v1 took 2 at a time and reshuffled when fewer than 2 were left. With an even number of images
    that gives the same sequence as this class, for any batch size.
    """

    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(n)
        self.cursor = 0

    def take(self, k: int) -> list[int]:
        out = []
        for _ in range(k):
            if self.cursor >= self.n:
                self.order, self.cursor = self.rng.permutation(self.n), 0
            out.append(int(self.order[self.cursor]))
            self.cursor += 1
        return out

    def state(self) -> dict:
        return {"rng": copy.deepcopy(self.rng.bit_generator.state),
                "order": [int(i) for i in self.order], "cursor": int(self.cursor)}

    def restore(self, state: dict) -> None:
        self.rng.bit_generator.state = copy.deepcopy(state["rng"])
        self.order = np.asarray(state["order"], dtype=np.int64)
        self.cursor = int(state["cursor"])


def batch_sizes_to_try(effective: int, requested: str, largest_auto: int) -> list[int]:
    """Images per forward pass, largest first. Each must divide the effective batch."""
    if requested != "auto":
        size = int(requested)
        if size < 1 or effective % size:
            sys.exit(f"--batch-size {size} must divide --effective-batch {effective}.")
        return [size]
    return [b for b in range(min(largest_auto, effective), 0, -1) if effective % b == 0]


def data_fingerprint(images, actions, instructions) -> str:
    """SHA-256 over every image, action and instruction, in file order. Same data on two PCs, same value."""
    h = hashlib.sha256()
    for image, action, text in zip(images, actions, instructions):
        h.update(np.ascontiguousarray(image).tobytes())
        h.update(np.ascontiguousarray(action, dtype=np.float32).tobytes())
        h.update(text.encode())
    return h.hexdigest()[:16]


def compare_with_reference(ref_dir: str, args, stats_now: dict) -> tuple[list[str], list[str]]:
    """Problems (block training) and notes (printed only) from comparing this run with v1's checkpoint."""
    problems, notes = [], []
    with open(os.path.join(ref_dir, "trainer_state.json")) as f:
        ref = json.load(f)
    with open(os.path.join(ref_dir, "dataset_statistics.json")) as f:
        ref_stats = json.load(f)
    s = ref.get("settings", {})

    ref_effective = s.get("effective_batch") or s.get("batch_size", 0) * s.get("grad_accum", 0)
    if ref_effective != args.effective_batch:
        problems.append(f"images per step: reference {ref_effective}, this run {args.effective_batch}")
    for key in ["lr", "lora_rank", "seed", "no_image_aug", "model", "dataset_name"]:
        if key in s and s[key] != getattr(args, key):
            problems.append(f"{key}: reference {s[key]!r}, this run {getattr(args, key)!r}")
    if ref.get("step") != args.max_steps:
        notes.append(f"steps: reference stopped at {ref.get('step')}, this run goes to {args.max_steps}")

    if args.dataset_name not in ref_stats:
        problems.append(f"reference statistics have no {args.dataset_name!r} entry")
        return problems, notes
    a, b = ref_stats[args.dataset_name], stats_now[args.dataset_name]
    for key in ["num_trajectories", "num_transitions"]:
        if a.get(key) != b.get(key):
            problems.append(f"data {key}: reference {a.get(key)}, this data {b.get(key)}")
    for key in ["q01", "q99", "mean", "std", "min", "max"]:
        if not np.allclose(a["action"][key], b["action"][key], rtol=1e-5, atol=1e-7):
            problems.append(f"data action {key} differs from the reference")
    return problems, notes


def version_notes(versions: dict) -> list[str]:
    return [f"{name} {versions.get(name, 'missing')} (v1 used {want})"
            for name, want in V1_VERSIONS.items() if versions.get(name, "missing").split("+")[0] != want]


def is_out_of_memory(error: BaseException) -> bool:
    text = str(error)
    return "out of memory" in text.lower() or "CUBLAS_STATUS_ALLOC_FAILED" in text


# ---------------------------------------------------------------- training
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="LoRA fine-tuning of OpenVLA-7B on a 4-bit or 8-bit base (single NVIDIA GPU).")
    p.add_argument("--precision", choices=["4bit", "8bit"], required=True, help="Base model precision during training.")
    p.add_argument("--data", required=True, help="Folder with the episode_*.npz files (v1: the 200 red episodes).")
    p.add_argument("--out", default=None, help="Default: runs\\isaac_pickplace_<precision> next to this script.")
    p.add_argument("--reference", default=None,
                   help="v1 checkpoint folder with trainer_state.json and dataset_statistics.json. Training stops if settings or data differ.")
    p.add_argument("--allow-mismatch", action="store_true", help="Train even if the --reference check finds differences.")
    p.add_argument("--fingerprint-only", action="store_true", help="Load the data, print its fingerprint and statistics, and exit. No GPU needed.")
    p.add_argument("--dataset-name", default="isaac_pickplace", help="The unnorm_key used at test time.")
    p.add_argument("--model", default="openvla/openvla-7b")
    p.add_argument("--revision", default=V1_REVISION, help="Hugging Face revision of the base model. Default: the one v1 used.")
    p.add_argument("--effective-batch", type=int, default=16, help="Images per optimizer step. v1: 16.")
    p.add_argument("--batch-size", default="auto", help="Images per forward pass: 'auto' (largest that fits, up to --largest-auto-batch) or a number.")
    p.add_argument("--largest-auto-batch", type=int, default=2, help="v1 used 2. Larger is faster on big GPUs and gives the same result.")
    p.add_argument("--memory-margin-gb", type=float, default=0.5,
                   help="GPU memory left free. PyTorch is capped below what is free, so a too-large batch errors and is retried smaller "
                        "instead of spilling into slow shared memory (Windows).")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=1500, help="Optimizer steps. v1: 1500.")
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--keep", type=int, default=3, help="Step checkpoints to keep besides latest (ignored with --snapshot-every).")
    p.add_argument("--snapshot-every", type=int, default=0,
                   help="Save step_XXXXXX weights every N steps and never delete them. 0: old behaviour (every --save-every, keep --keep).")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--accuracy-every", type=int, default=0,
                   help="Write accuracy_log.csv every N steps: loss, action accuracy and L1 averaged over the last N steps. 0: off.")
    p.add_argument("--expect-fingerprint", default=None, help="Stop if the data fingerprint differs (use the value printed on the other PC).")
    p.add_argument("--expect-per-instruction", type=int, default=0, help="Stop unless every instruction has exactly this many episodes.")
    p.add_argument("--expect-instructions", type=int, default=0, help="Stop unless the data has exactly this many different instructions.")
    p.add_argument("--no-image-aug", action="store_true")
    p.add_argument("--no-grad-checkpointing", action="store_true", help="Faster, but needs much more memory.")
    p.add_argument("--resume", default=None, help="latest folder of a run with the same --precision.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args(argv)
    if args.out is None:
        args.out = os.path.join(HERE, "runs", f"isaac_pickplace_{args.precision}")
    return args


def main() -> None:
    args = parse_args()

    # ---- data (before torch, so --fingerprint-only works anywhere NumPy does) ----
    t0 = time.time()
    images, actions, states, instructions = load_episodes(args.data)
    all_actions, all_states = np.concatenate(actions), np.concatenate(states)
    stats = {args.dataset_name: action_statistics(all_actions, all_states, len(actions))}
    action_stats = stats[args.dataset_name]["action"]
    index = [(e, t) for e in range(len(actions)) for t in range(len(actions[e]))]
    fingerprint = data_fingerprint(images, actions, instructions)
    print(f"Loaded {len(actions)} episodes, {len(index)} images in {time.time() - t0:.0f} s. "
          f"Instructions: {sorted(set(instructions))}. Data fingerprint: {fingerprint}")
    episodes_per = collections.Counter(instructions)
    images_per = collections.Counter()
    for text, a in zip(instructions, actions):
        images_per[text] += len(a)
    for text in sorted(episodes_per):
        print(f"  {episodes_per[text]:4d} episodes, {images_per[text]:6d} images: {text!r}")
    data_problems = []
    if args.expect_instructions and len(episodes_per) != args.expect_instructions:
        data_problems.append(f"{len(episodes_per)} instructions, expected {args.expect_instructions}")
    if args.expect_per_instruction:
        data_problems += [f"{n} episodes of {text!r}, expected {args.expect_per_instruction}"
                          for text, n in sorted(episodes_per.items()) if n != args.expect_per_instruction]
    if args.expect_fingerprint and args.expect_fingerprint != fingerprint:
        data_problems.append(f"fingerprint {fingerprint}, expected {args.expect_fingerprint}")
    if data_problems:
        sys.exit("Data check FAILED:\n  " + "\n  ".join(data_problems))
    if args.expect_instructions or args.expect_per_instruction or args.expect_fingerprint:
        print("Data check passed.")
    if args.fingerprint_only:
        print("Action q01:", np.round(action_stats["q01"], 5).tolist())
        print("Action q99:", np.round(action_stats["q99"], 5).tolist())
        return
    if len(index) % 2:
        print("Note: the number of images is odd, so the image order differs slightly from v1's after each pass.")

    if args.reference:
        problems, notes = compare_with_reference(args.reference, args, stats)
        for note in notes:
            print(f"Reference note: {note}")
        if problems:
            print("Reference check FAILED:\n  " + "\n  ".join(problems))
            if not args.allow_mismatch:
                sys.exit("Not training. Fix the data or settings, or add --allow-mismatch.")
        else:
            print(f"Reference check passed against {args.reference}: same settings and same action statistics.")

    if args.resume:
        with open(os.path.join(args.resume, "trainer_state.json")) as f:
            resume_state = json.load(f)
        resume_precision = resume_state.get("precision", "4bit")  # v1's checkpoints predate this field: 4-bit
        if resume_precision != args.precision:
            sys.exit(f"{args.resume} was trained on the {resume_precision} base. Continuing it with --precision "
                     f"{args.precision} would mix precisions. Start a new run without --resume.")

    import torch
    import peft
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
    try:
        import bitsandbytes
        versions["bitsandbytes"] = bitsandbytes.__version__
    except Exception as error:  # reported here; loading the model fails with the full message
        versions["bitsandbytes"] = f"not importable ({error})"
    print("Versions: " + ", ".join(f"{k} {v}" for k, v in versions.items()))
    for note in version_notes(versions):
        print(f"Version note: {note}. Small numeric differences from v1 are possible.")

    # ---- GPU checks ----
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found. This needs an NVIDIA GPU and a CUDA build of PyTorch "
                 "(bitsandbytes 4-bit and 8-bit run on CUDA here).")
    device = torch.device(args.device)
    torch.cuda.set_device(device)  # bitsandbytes loads the model onto the current device
    gpu_name = torch.cuda.get_device_name(device)
    major, minor = torch.cuda.get_device_capability(device)
    try:
        probe = torch.ones(64, 64, device=device, dtype=torch.bfloat16)
        (probe @ probe).sum().item()
        del probe
    except RuntimeError as error:
        sys.exit(f"{gpu_name} (compute {major}.{minor}) cannot run this PyTorch build ({torch.__version__}): {error}\n"
                 f"GPUs newer than this PyTorch (for example RTX 50 series) need a newer PyTorch.")
    if major < 8:
        sys.exit(f"{gpu_name} (compute {major}.{minor}) has no native bfloat16. v1 trained in bfloat16, so this GPU "
                 f"would not give a fair comparison. An RTX 30 series or newer GPU is needed.")
    total = torch.cuda.get_device_properties(device).total_memory
    free, _ = torch.cuda.mem_get_info(device)
    cap_fraction = max(0.05, min(1.0, (free - args.memory_margin_gb * 1e9) / total))
    torch.cuda.set_per_process_memory_fraction(cap_fraction, device)
    print(f"GPU: {gpu_name}, {total / 1e9:.1f} GB, {free / 1e9:.1f} GB free. PyTorch capped at {cap_fraction * total / 1e9:.1f} GB.")

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    if args.resume:  # keep the normalization the adapter was trained with
        with open(os.path.join(args.resume, "dataset_statistics.json")) as f:
            stats = json.load(f)
        action_stats = stats[args.dataset_name]["action"]

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    tokenizer = processor.tokenizer
    vocab_size = tokenizer.vocab_size  # 32000; the action tokens are its last 256 ids
    prompt_ids = {text: tokenizer(prompt_text(text), add_special_tokens=True).input_ids for text in set(instructions)}
    token_ids = [actions_to_token_ids(normalize_actions(a, action_stats), vocab_size) for a in actions]

    augment = None
    if not args.no_image_aug:
        size = images[0].shape[1:3]
        augment = transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.9, 0.9), ratio=(1.0, 1.0), antialias=True),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        ])

    def make_batch(items):
        pixel_values, sequences = [], []
        for e, t in items:
            image = Image.fromarray(images[e][t])
            if augment is not None:
                image = augment(image)
            pixel_values.append(processor.image_processor.apply_transform(image))
            sequences.append(sequence(prompt_ids[instructions[e]], token_ids[e][t], tokenizer.eos_token_id))
        length = max(len(ids) for ids, _ in sequences)
        input_ids = torch.full((len(items), length), tokenizer.pad_token_id, dtype=torch.long)
        labels = torch.full((len(items), length), IGNORE_INDEX, dtype=torch.long)
        attention = torch.zeros((len(items), length), dtype=torch.long)
        for i, (ids, lab) in enumerate(sequences):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            labels[i, :len(lab)] = torch.tensor(lab)
            attention[i, :len(ids)] = 1
        return input_ids, attention, torch.stack(pixel_values), labels

    # ---- model: quantized base + LoRA ----
    if args.precision == "4bit":  # same as v1 and openvla_server_fixed.py --load_4bit
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                          bnb_4bit_quant_type="nf4")
    else:  # same as openvla_server_fixed.py --load_8bit
        quantization = BitsAndBytesConfig(load_in_8bit=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.bfloat16, quantization_config=quantization,
        low_cpu_mem_usage=True, trust_remote_code=True, attn_implementation="eager",
    )
    if vla.vocab_size != vocab_size:
        sys.exit(f"Tokenizer vocab {vocab_size} != model action vocab {vla.vocab_size}")
    vla = prepare_model_for_kbit_training(vla, use_gradient_checkpointing=not args.no_grad_checkpointing)
    if args.resume:
        vla = PeftModel.from_pretrained(vla, args.resume, is_trainable=True)
    else:
        lora = LoraConfig(r=args.lora_rank, lora_alpha=min(args.lora_rank, 16), lora_dropout=0.0,
                          target_modules="all-linear", init_lora_weights="gaussian")
        vla = get_peft_model(vla, lora)
    vla.print_trainable_parameters()
    vla.train()
    print(f"Model loaded in {args.precision}. GPU memory allocated: {torch.cuda.memory_allocated(device) / 1e9:.2f} GB")

    trainable = [p for p in vla.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    stream = ImageStream(len(index), args.seed)
    step = 0
    if args.resume:
        step = resume_state["step"]
        opt_path = os.path.join(args.resume, "optimizer.pt")
        if os.path.isfile(opt_path):
            optimizer.load_state_dict(torch.load(opt_path, map_location=device))
        if "sampler" in resume_state:
            stream.restore(resume_state["sampler"])
        rng_path = os.path.join(args.resume, "rng_state.pt")
        if os.path.isfile(rng_path):
            rng = torch.load(rng_path)
            torch.set_rng_state(rng["cpu"])
            torch.cuda.set_rng_state(rng["cuda"], device)
        print(f"Resuming from {args.resume} at step {step}")

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.csv")
    new_log = not os.path.isfile(log_path)
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "loss", "action_accuracy", "l1_normalized", "seconds_per_step", "peak_gpu_gb"])

    acc_file = acc_log = None
    if args.accuracy_every:
        acc_path = os.path.join(args.out, "accuracy_log.csv")
        new_acc = not os.path.isfile(acc_path)
        acc_file = open(acc_path, "a", newline="")
        acc_log = csv.writer(acc_file)
        if new_acc:
            acc_log.writerow(["step", "steps_averaged", "loss", "action_accuracy", "l1_normalized", "hours_since_start"])
    run_start = time.time()

    sizes = batch_sizes_to_try(args.effective_batch, args.batch_size, args.largest_auto_batch)
    micro = sizes.pop(0)

    def save(name: str, with_optimizer: bool) -> None:
        folder = os.path.join(args.out, name)
        vla.save_pretrained(folder)
        with open(os.path.join(folder, "dataset_statistics.json"), "w") as f:
            json.dump(stats, f, indent=2)
        state = {"step": step, "precision": args.precision, "settings": vars(args),
                 "batch_used": {"images_per_pass": micro, "accumulation": args.effective_batch // micro},
                 "gpu": gpu_name, "versions": versions,
                 "data": {"episodes": len(actions), "images": len(index), "fingerprint": fingerprint,
                          "episodes_per_instruction": dict(episodes_per), "images_per_instruction": dict(images_per)},
                 "sampler": stream.state()}
        with open(os.path.join(folder, "trainer_state.json"), "w") as f:
            json.dump(state, f, indent=2)
        if with_optimizer:
            torch.save(optimizer.state_dict(), os.path.join(folder, "optimizer.pt"))
            torch.save({"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device)},
                       os.path.join(folder, "rng_state.pt"))
        print(f"Saved {folder}")

    def prune() -> None:
        olds = sorted(glob.glob(os.path.join(args.out, "step_*")))
        for folder in olds[:-args.keep]:
            shutil.rmtree(folder, ignore_errors=True)

    begin_idx = vocab_size - (N_BINS + 1)
    centers = (np.linspace(-1, 1, N_BINS)[:-1] + np.linspace(-1, 1, N_BINS)[1:]) / 2

    def to_norm(ids):
        return centers[np.clip(vocab_size - ids - 1, 0, centers.shape[0] - 1)]

    def train_pass(items, accumulation: int) -> tuple[float, float, float]:
        """Forward and backward on one group of images. Returns loss, action accuracy, L1 (same as v1)."""
        input_ids, attention, pixel_values, labels = make_batch(items)
        input_ids, attention, labels = input_ids.to(device), attention.to(device), labels.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = vla(input_ids=input_ids, attention_mask=attention,
                         pixel_values=pixel_values.to(device, dtype=torch.bfloat16),
                         labels=labels, use_cache=False)
        (output.loss / accumulation).backward()
        with torch.no_grad():  # same accuracy and L1 as finetune.py, on action tokens only
            patches = output.logits.shape[1] - input_ids.shape[1]
            predicted = output.logits[:, patches:-1].argmax(dim=2)
            target = labels[:, 1:]
            mask = target > begin_idx
            accuracy = ((predicted == target) & mask).sum().item() / max(mask.sum().item(), 1)
            pred_ids, true_ids = predicted[mask].cpu().numpy(), target[mask].cpu().numpy()
            l1 = float(np.abs(to_norm(pred_ids) - to_norm(true_ids)).mean()) if len(pred_ids) else 0.0
            return output.loss.item(), accuracy, l1

    # ---- loop ----
    sums = {"loss": 0.0, "acc": 0.0, "l1": 0.0, "n": 0}
    window, window_steps = dict(sums), 0  # for accuracy_log.csv; restarts after a resume
    torch.cuda.reset_peak_memory_stats(device)
    step_start, steps_since_log = time.time(), 0
    optimizer.zero_grad(set_to_none=True)
    passes = args.max_steps * args.effective_batch / len(index)
    print(f"Training {args.precision} to step {args.max_steps}: {args.effective_batch} images per step "
          f"({micro} per pass x {args.effective_batch // micro}), {len(index)} images per pass over the data, "
          f"{passes:.2f} passes in total.")
    before, before_step = None, step
    try:
        while step < args.max_steps:
            before = (stream.state(), torch.get_rng_state(), torch.cuda.get_rng_state(device), dict(sums))
            before_step = step
            accumulation = args.effective_batch // micro
            failed = None
            step_sums = {"loss": 0.0, "acc": 0.0, "l1": 0.0, "n": 0}  # added to sums only if the step completes
            try:
                for _ in range(accumulation):
                    loss, accuracy, l1 = train_pass([index[i] for i in stream.take(micro)], accumulation)
                    step_sums["loss"] += loss
                    step_sums["acc"] += accuracy
                    step_sums["l1"] += l1
                    step_sums["n"] += 1
            except RuntimeError as error:  # torch.cuda.OutOfMemoryError is a RuntimeError
                if not is_out_of_memory(error):
                    raise
                failed = str(error).splitlines()[0]
            if failed is not None:  # undo the partial step and redo it with fewer images per pass
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                if not sizes:
                    sys.exit(f"Out of GPU memory at {micro} image per pass ({failed}).\n"
                             f"{gpu_name} does not have enough free memory for {args.precision} training. "
                             f"Close other programs that use the GPU, or use a GPU with more memory.")
                print(f"Out of memory at {micro} images per pass. Redoing step {step + 1} with {sizes[0]} "
                      f"x {args.effective_batch // sizes[0]} (same images, same result).")
                micro = sizes.pop(0)
                stream.restore(before[0])
                torch.set_rng_state(before[1])
                torch.cuda.set_rng_state(before[2], device)
                sums = before[3]
                torch.cuda.reset_peak_memory_stats(device)
                if steps_since_log == 0:
                    step_start = time.time()
                continue

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            steps_since_log += 1
            for key in sums:
                sums[key] += step_sums[key]
                window[key] += step_sums[key]
            window_steps += 1

            if step % args.log_every == 0 or step == args.max_steps or step <= 3:
                seconds = (time.time() - step_start) / steps_since_log
                peak = torch.cuda.max_memory_allocated(device) / 1e9
                n = max(sums["n"], 1)
                row = [step, sums["loss"] / n, sums["acc"] / n, sums["l1"] / n, seconds, peak]
                log.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in row])
                log_file.flush()
                eta_h = seconds * (args.max_steps - step) / 3600
                print(f"step {step}/{args.max_steps}  loss {row[1]:.3f}  action acc {row[2]:.1%}  "
                      f"L1 {row[3]:.3f}  {seconds:.1f} s/step  peak GPU {peak:.1f} GB  about {eta_h:.1f} h left")
                sums = {"loss": 0.0, "acc": 0.0, "l1": 0.0, "n": 0}
                step_start, steps_since_log = time.time(), 0
            if acc_log is not None and (step % args.accuracy_every == 0 or step == args.max_steps) and window_steps:
                n = max(window["n"], 1)
                acc_log.writerow([step, window_steps, f"{window['loss'] / n:.4f}", f"{window['acc'] / n:.4f}",
                                  f"{window['l1'] / n:.4f}", f"{(time.time() - run_start) / 3600:.2f}"])
                acc_file.flush()
                print(f"== steps {step - window_steps + 1}-{step}: action acc {window['acc'] / n:.1%}  "
                      f"loss {window['loss'] / n:.3f}  L1 {window['l1'] / n:.3f}")
                window, window_steps = {"loss": 0.0, "acc": 0.0, "l1": 0.0, "n": 0}, 0
            end = step == args.max_steps
            if args.snapshot_every > 0:
                keep_step = step % args.snapshot_every == 0 or end
            else:
                keep_step = step % args.save_every == 0 or end
            if keep_step:
                save(f"step_{step:06d}", with_optimizer=False)
            if keep_step or step % args.save_every == 0:
                save("latest", with_optimizer=True)
            if keep_step and args.snapshot_every <= 0:
                prune()
    except KeyboardInterrupt:
        print("Stopping: saving latest before exit.")
        if before is not None and step == before_step:  # stopped mid-step: rewind to the start of that step
            stream.restore(before[0])
            torch.set_rng_state(before[1])
            torch.cuda.set_rng_state(before[2], device)
        save("latest", with_optimizer=True)
    finally:
        log_file.close()
        if acc_file is not None:
            acc_file.close()


if __name__ == "__main__":
    main()

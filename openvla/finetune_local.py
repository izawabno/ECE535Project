r"""
finetune_local.py
Fine-tune OpenVLA-7B on your Isaac Sim episodes with one 12 GB GPU, on Windows.

Same recipe as OpenVLA's vla-scripts/finetune.py with --use_quantization True:
  4-bit (nf4) base model, LoRA rank 32 on all linear layers (alpha 16, gaussian init),
  AdamW at a constant 5e-4, bf16 autocast, loss on the 7 action tokens and the end token,
  random 90%-area crops and colour jitter on the images.
Changes so it fits and runs here:
  - reads the episode .npz files directly (no TensorFlow / RLDS conversion)
  - recomputes activations during the backward pass (gradient checkpointing) to save memory
  - a plain single-GPU PyTorch loop (no torchrun or NCCL, which Windows does not have)

Run in Anaconda Prompt with Isaac Sim and the OpenVLA server closed:
    conda activate openvla
    pip install peft==0.11.1
    cd %USERPROFILE%\OpenVLA

  1) Memory and speed test, 3 optimizer steps:
       python finetune_local.py --max-steps 3 --save-every 3 --out runs\test
  2) Training:
       python finetune_local.py --max-steps 1500
  To continue after stopping (Ctrl+C saves first) or to train longer:
       python finetune_local.py --max-steps 3000 --resume runs\isaac_pickplace\latest

Output folder (default runs\isaac_pickplace):
  step_000250\, step_000500\, ...   LoRA adapter (about 400 MB) + dataset_statistics.json
  latest\                           newest adapter + optimizer state, for --resume
  train_log.csv                     step, loss, action-token accuracy, L1, seconds per step, peak memory

Use an adapter with the server:
    python openvla_server_fixed.py --load_4bit --adapter runs\isaac_pickplace\latest
"""
from __future__ import annotations

import argparse
import csv
import glob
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


# ---------------------------------------------------------------- pure helpers (NumPy only)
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


def token_ids_to_actions(token_ids: np.ndarray, vocab_size: int, stats: dict) -> np.ndarray:
    """Copy of the decoding in OpenVLAForActionPrediction.predict_action() (modeling_prismatic.py)."""
    bins = np.linspace(-1.0, 1.0, N_BINS)
    centers = (bins[:-1] + bins[1:]) / 2.0
    discretized = np.clip(vocab_size - np.asarray(token_ids) - 1, 0, centers.shape[0] - 1)
    normalized = centers[discretized]
    mask = np.asarray(stats["mask"], dtype=bool)
    high, low = np.asarray(stats["q99"]), np.asarray(stats["q01"])
    return np.where(mask, 0.5 * (normalized + 1) * (high - low) + low, normalized)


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


# ---------------------------------------------------------------- training
def parse_args():
    p = argparse.ArgumentParser(description="QLoRA fine-tuning of OpenVLA-7B on Isaac Sim episodes (single GPU).")
    p.add_argument("--data", default=os.path.expanduser(os.path.join("~", "isaacsim", "vla_training", "demos")))
    p.add_argument("--out", default=os.path.join(HERE, "runs", "isaac_pickplace"))
    p.add_argument("--dataset-name", default="isaac_pickplace", help="The unnorm_key used at test time.")
    p.add_argument("--model", default="openvla/openvla-7b")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8, help="Batches per optimizer step. Effective batch = 16.")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=1500, help="Optimizer steps (each uses batch-size x grad-accum images).")
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--keep", type=int, default=3, help="Step checkpoints to keep besides latest.")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--no-image-aug", action="store_true")
    p.add_argument("--no-grad-checkpointing", action="store_true", help="Faster, but needs much more memory.")
    p.add_argument("--resume", default=None, help="Adapter folder to continue from, e.g. runs\\isaac_pickplace\\latest")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available. Use the openvla conda environment.")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda:0")

    # ---- data ----
    t0 = time.time()
    images, actions, states, instructions = load_episodes(args.data)
    all_actions, all_states = np.concatenate(actions), np.concatenate(states)
    stats = {args.dataset_name: action_statistics(all_actions, all_states, len(actions))}
    action_stats = stats[args.dataset_name]["action"]
    index = [(e, t) for e in range(len(actions)) for t in range(len(actions[e]))]
    print(f"Loaded {len(actions)} episodes, {len(index)} steps in {time.time() - t0:.0f} s. "
          f"Instructions: {sorted(set(instructions))}")
    if args.resume:  # keep the normalization the adapter was trained with
        with open(os.path.join(args.resume, "dataset_statistics.json")) as f:
            stats = json.load(f)
        action_stats = stats[args.dataset_name]["action"]

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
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

    # ---- model: 4-bit base + LoRA ----
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                      bnb_4bit_quant_type="nf4")
    vla = AutoModelForVision2Seq.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, quantization_config=quantization, low_cpu_mem_usage=True,
        trust_remote_code=True, attn_implementation="eager",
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

    trainable = [p for p in vla.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    step = 0
    if args.resume:
        state_path = os.path.join(args.resume, "trainer_state.json")
        if os.path.isfile(state_path):
            with open(state_path) as f:
                step = json.load(f)["step"]
        opt_path = os.path.join(args.resume, "optimizer.pt")
        if os.path.isfile(opt_path):
            optimizer.load_state_dict(torch.load(opt_path, map_location=device))
        print(f"Resuming from {args.resume} at step {step}")

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.csv")
    new_log = not os.path.isfile(log_path)
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "loss", "action_accuracy", "l1_normalized", "seconds_per_step", "peak_gpu_gb"])

    def save(name: str, with_optimizer: bool) -> None:
        folder = os.path.join(args.out, name)
        vla.save_pretrained(folder)
        with open(os.path.join(folder, "dataset_statistics.json"), "w") as f:
            json.dump(stats, f, indent=2)
        with open(os.path.join(folder, "trainer_state.json"), "w") as f:
            json.dump({"step": step, "settings": vars(args)}, f, indent=2)
        if with_optimizer:
            torch.save(optimizer.state_dict(), os.path.join(folder, "optimizer.pt"))
        print(f"Saved {folder}")

    def prune() -> None:
        olds = sorted(glob.glob(os.path.join(args.out, "step_*")))
        for folder in olds[:-args.keep]:
            shutil.rmtree(folder, ignore_errors=True)

    # ---- loop ----
    begin_idx = vocab_size - (N_BINS + 1)
    sums = {"loss": 0.0, "acc": 0.0, "l1": 0.0, "n": 0}
    order, cursor = rng.permutation(len(index)), 0
    torch.cuda.reset_peak_memory_stats()
    step_start, steps_since_log = time.time(), 0
    optimizer.zero_grad(set_to_none=True)
    print(f"Training to step {args.max_steps}: batch {args.batch_size} x {args.grad_accum} accumulation "
          f"= {args.batch_size * args.grad_accum} images per step, {len(index)} images per epoch.")
    try:
        while step < args.max_steps:
            for _ in range(args.grad_accum):
                if cursor + args.batch_size > len(order):
                    order, cursor = rng.permutation(len(index)), 0
                items = [index[i] for i in order[cursor:cursor + args.batch_size]]
                cursor += args.batch_size
                input_ids, attention, pixel_values, labels = make_batch(items)
                input_ids, attention, labels = input_ids.to(device), attention.to(device), labels.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = vla(input_ids=input_ids, attention_mask=attention,
                                 pixel_values=pixel_values.to(device, dtype=torch.bfloat16),
                                 labels=labels, use_cache=False)
                (output.loss / args.grad_accum).backward()

                with torch.no_grad():  # same accuracy and L1 as finetune.py, on action tokens only
                    patches = output.logits.shape[1] - input_ids.shape[1]
                    predicted = output.logits[:, patches:-1].argmax(dim=2)
                    target = labels[:, 1:]
                    mask = target > begin_idx
                    sums["acc"] += ((predicted == target) & mask).sum().item() / max(mask.sum().item(), 1)
                    pred_ids = predicted[mask].cpu().numpy()
                    true_ids = target[mask].cpu().numpy()
                    centers = (np.linspace(-1, 1, N_BINS)[:-1] + np.linspace(-1, 1, N_BINS)[1:]) / 2
                    to_norm = lambda ids: centers[np.clip(vocab_size - ids - 1, 0, centers.shape[0] - 1)]
                    sums["l1"] += float(np.abs(to_norm(pred_ids) - to_norm(true_ids)).mean()) if len(pred_ids) else 0.0
                    sums["loss"] += output.loss.item()
                    sums["n"] += 1
                del output

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            steps_since_log += 1

            if step % args.log_every == 0 or step == args.max_steps or step <= 3:
                seconds = (time.time() - step_start) / steps_since_log
                peak = torch.cuda.max_memory_allocated() / 1e9
                n = max(sums["n"], 1)
                row = [step, sums["loss"] / n, sums["acc"] / n, sums["l1"] / n, seconds, peak]
                log.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in row])
                log_file.flush()
                eta_h = seconds * (args.max_steps - step) / 3600
                print(f"step {step}/{args.max_steps}  loss {row[1]:.3f}  action acc {row[2]:.1%}  "
                      f"L1 {row[3]:.3f}  {seconds:.1f} s/step  peak GPU {peak:.1f} GB  about {eta_h:.1f} h left")
                sums = {"loss": 0.0, "acc": 0.0, "l1": 0.0, "n": 0}
                step_start, steps_since_log = time.time(), 0
            if step % args.save_every == 0 or step == args.max_steps:
                save(f"step_{step:06d}", with_optimizer=False)
                save("latest", with_optimizer=True)
                prune()
    except KeyboardInterrupt:
        print("Stopping: saving latest before exit.")
        save("latest", with_optimizer=True)
    finally:
        log_file.close()


if __name__ == "__main__":
    main()

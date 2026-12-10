# ECE 535 Project: Compressed OpenVLA for robot pick-and-place

This project fine-tunes the OpenVLA-7B vision-language-action model to control a Franka arm in Isaac Sim 6.2.
The base model is loaded compressed, in 4-bit (nf4) or 8-bit, so it fits on a laptop GPU.
The project compares the two precisions on GPU memory, time per action and task success.

The robot sees a table with colored blocks and a plate. It gets one of three instructions:

| Task | Instruction | Success |
|---|---|---|
| red | put the red block on the plate | gripper open, red block on the plate |
| blue | put the blue block on the plate | gripper open, blue block on the plate |
| green | put one green block on the plate | gripper open, exactly one green block on the plate |

## Pipeline

1. **Collect** demonstrations in Isaac Sim with a scripted expert (`isaac/vla_training/collect_demos*.py`).
2. **Fine-tune** a LoRA adapter on the 4-bit or 8-bit base model (`openvla/finetune_portable.py`).
3. **Serve** the model with an adapter on `127.0.0.1:8000` (`openvla/openvla_server_eval.py`).
4. **Evaluate** in Isaac Sim with fixed seeds, so every model sees the same block layouts (`isaac/vla_training/eval_tasks.py`).
5. **Summarize** the results into tables and charts (`tools/summarize_results.py`).

## Repository layout

```
isaac/
  scene/franka_blocks_train.usda          the Isaac Sim scene (robot, blocks, plate, camera)
  vla_training/
    vla_sim.py, vla_actions.py            simulation helpers and the 7-number action format
    vla_tasks.py, vla_collect_common.py   task definitions and shared collection helpers
    collect_demos.py                      scripted expert, red block only (first dataset)
    collect_demos_tasks.py                scripted expert for red, blue and green
    collect_demos_nvidia.py               alternative expert using NVIDIA's PickPlaceController
    replay_demos.py                       replays saved actions to check the labels
    check_demos.py, convert_demos_npz.py  dataset summary and .npy to .npz conversion
    eval_tasks.py, eval_common.py         main evaluation (red, blue, green; resumable)
    eval_policy.py                        earlier single-task evaluation
    rlds/isaac_pickplace/                 RLDS builder for OpenVLA's own training script (optional)
openvla/
  finetune_portable.py                    LoRA training, 4-bit or 8-bit (used for the comparison)
  finetune_local.py                       first training script (4-bit, red only)
  openvla_server_eval.py                  model server used by eval_tasks.py
  openvla_server_fixed.py                 model server used by eval_policy.py
  step1.py                                loads the base model and prints its GPU memory
  versions.txt                            pinned package versions for training
  legacy/                                 older server versions, kept for reference
quantization_benchmark/main.py            memory and latency benchmark across quantization modes
tools/
  run_eval.ps1                            runs eval_tasks.py until done, restarting after a crash
  check_manifest.ps1                      checks the evaluation files against MANIFEST.txt
  summarize_results.py                    success tables, 4-bit vs 8-bit statistics, charts
  plot_training_vs_success.py             training accuracy vs task success chart
results/                                  evaluation results (one CSV row per episode) and logs
docs/                                     proposal and the step-by-step run instructions
MANIFEST.txt                              SHA-256 of the evaluation code files
```

## What is not in this repository

These files are too large for GitHub. Keep them outside the repository or in the ignored folders.

| Item | Size | How to get it |
|---|---|---|
| Base model `openvla/openvla-7b` | about 15 GB | Downloaded from Hugging Face on first run |
| Demonstration datasets (`demos*/`, `episode_*.npz`) | about 600 episodes | Collect with step 2 below, or copy from the shared drive |
| Training runs and checkpoints (`runs/`) | about 1 GB per checkpoint | Train with step 4 below, or copy from the shared drive |

`.gitignore` excludes these. Do not force-add them.

## Setup

Requirements:
- Windows with an NVIDIA GPU. 4-bit training ran on a 12 GB RTX 4080 Laptop GPU. 8-bit training needs about 13 GB, and ran on a 16 GB RTX 5080 Laptop GPU.
- Isaac Sim 6.2 (for collection and evaluation).
- Anaconda (for training and the model server).
- About 25 GB of free disk space.

The project uses two Python installations. They do not share packages.

**1. OpenVLA environment (training and server), Anaconda Prompt:**
```
conda create -n openvla python=3.10 -y
conda activate openvla
pip install -r openvla\versions.txt --extra-index-url https://download.pytorch.org/whl/cu121
pip install json_numpy fastapi uvicorn
```
RTX 50-series GPUs need a newer PyTorch build than the one in `versions.txt`.
The 8-bit runs used torch 2.7.1+cu128, peft 0.13.2 and bitsandbytes 0.46.0 (recorded in `results/run_info_8bit_*.json`).

**2. Isaac Sim Python (collection and evaluation), PowerShell:**
```
& C:\path\to\isaacsim\python.bat -m pip install json_numpy requests
```

**3. Check the evaluation files (optional), PowerShell from the repository folder:**
```
powershell -ExecutionPolicy Bypass -File tools\check_manifest.ps1
```
It should print `All files match MANIFEST.txt.`

## Running the pipeline

In the commands below, `ISAACSIM` is the Isaac Sim install folder (the one holding `python.bat`) and `REPO` is this repository folder.
Use full paths with `python.bat`. It does not resolve relative paths reliably.

**1. Check the model fits (optional):**
```
conda activate openvla
python openvla\step1.py int4
python openvla\step1.py int8
```

**2. Collect demonstrations** (Isaac Sim, PowerShell). Run a check first. It saves pictures and no data.
```
& ISAACSIM\python.bat REPO\isaac\vla_training\collect_demos_tasks.py --tasks red blue green --check
& ISAACSIM\python.bat REPO\isaac\vla_training\collect_demos_tasks.py --tasks red blue green --episodes 200 --headless
```
Episodes are saved to `isaac\vla_training\demos_custom_tasks\`. See `docs/COLLECTION_TASKS.md` for details and the replay check.

**3. Check the dataset:**
```
python isaac\vla_training\check_demos.py isaac\vla_training\demos_custom_tasks
python openvla\finetune_portable.py --precision 4bit --data isaac\vla_training\demos_custom_tasks --fingerprint-only
```
The checkpoints evaluated in `results/` were trained on data with fingerprint `6c41a87db9599700`.

**4. Fine-tune** (Anaconda Prompt, close Isaac Sim first). Use the same command for both precisions. Only `--precision` and `--out` change.
```
python openvla\finetune_portable.py --precision 4bit --data DEMOS_FOLDER --out runs\rgb_4bit --max-steps 2000 --save-every 250 --snapshot-every 500 --accuracy-every 100 --expect-instructions 3 --expect-per-instruction 200
```
Run 3 steps first (`--max-steps 3 --save-every 3 --out runs\test`) to check memory. Add `--resume runs\rgb_4bit\latest` to continue after a stop.
See `docs/TEAMMATE_8BIT_RGB_RUN.md` for the 8-bit run.

**5. Serve one checkpoint** (Anaconda Prompt, window 1):
```
python openvla\openvla_server_eval.py --load_4bit --adapter runs\rgb_4bit\step_001500
```
Wait for `Uvicorn running on http://127.0.0.1:8000`.

**6. Evaluate** (PowerShell, window 2). 30 episodes per task, 90 in total.
```
powershell -ExecutionPolicy Bypass -File tools\run_eval.ps1 -IsaacSim ISAACSIM -Label 4bit_rbg_1500 -Precision 4bit -Step 1500 -Episodes 30
```
Results go to `results\episodes_<label>.csv` and `results\run_info_<label>.json`. A stopped run continues when the same command is run again.
The test refuses to start if the server's precision or step does not match. See `docs/EVAL_8BIT_INSTRUCTIONS.md` for the full procedure.

**7. Summarize:**
```
python tools\summarize_results.py
python tools\plot_training_vs_success.py --log-8bit results\training_logs\8bit_rbg\train_log.csv --log-4bit PATH\TO\custom_rbg\train_log.csv --log-4bit-500 PATH\TO\custom_rbg_to500\train_log.csv
```
This writes `summary.csv`, `comparison.csv` and charts to `results\`.
The plot needs both 4-bit training logs. They are not in this repository yet.

## Current results

Successes out of 90 episodes (30 per task), from `results/episodes_*.csv`:

| Checkpoint step | 4-bit | 8-bit |
|---|---|---|
| 500 | 34 (38%) | 33 (37%) |
| 1,000 | 51 (57%) | not run yet |
| 1,500 | 52 (58%) | 40 (44%) |

- At step 1,500 the 4-bit model succeeded on 21 episodes where the 8-bit model failed. The reverse happened on 9 episodes (McNemar p = 0.043; Fisher p = 0.10). Full statistics are in `results/comparison.csv`.
- A 4-bit model trained on red only scored 24 of 90 at step 1,500. The red, blue and green model scored 52 of 90 (`results/comparison_training.csv`).
- Server peak GPU memory: 5.2 GB at 4-bit, 9.1 GB at 8-bit. Mean time per model query: 0.9 s at 4-bit, 1.2 s at 8-bit.
- The 4-bit and 8-bit runs used different GPUs and library versions. Memory and time are therefore not a controlled comparison. Success rates use the same code (code hash `7e016496c9c4e609`), seeds and layouts.

## Documentation

| File | Contents |
|---|---|
| `docs/ECE535_Project_Proposal.pdf` | Project proposal |
| `docs/TRAINING_STEPS.md` | First pipeline: red-only collection, 4-bit training, testing |
| `docs/COLLECTION_TASKS.md` | Three-task collection, the two experts and the replay check |
| `docs/TEAMMATE_8BIT_RGB_RUN.md` | 8-bit training run instructions |
| `docs/EVAL_8BIT_INSTRUCTIONS.md` | 8-bit evaluation instructions |

The files in `docs/` were written for the original per-machine folders (for example `C:\Users\wyatt\isaacsim\vla_training`).
Their commands show the steps and options. Map their paths to this repository's layout above.

# 8-bit LoRA training run on red, blue and green (replaces TEAMMATE_8BIT_RUN.md)

Goal: train a LoRA adapter on the 8-bit base model for 2,000 steps.
Wyatt runs the same script on the same data at 4-bit. Only the precision differs.
Wyatt tests both adapters on his PC.

## What is in this folder

- `finetune_portable.py`: the training script. Updated Dec 8. Use this copy.
- `demos_rgb\`: 600 episodes. 200 red, 200 blue, 200 green.
- `versions.txt`: the Python package versions from Wyatt's environment.
- `demos_red\`, `v1_reference\`, `TEAMMATE_8BIT_RUN.md`: the old red-only run. Not needed. You can skip downloading them.

## What you need

- An NVIDIA GPU, RTX 30 series or newer, with about 13 GB free GPU memory (estimate). 16 GB should work. 12 GB probably will not.
- About 8 GB of free RAM. The script loads all 600 episodes into memory.
- About 25 GB of free disk space: 15 GB for the base model, about 6 GB for checkpoints.
- Anaconda.

## 1. Set up Python (once)

Skip this if you already made the `openvla` environment.

Anaconda Prompt, in this folder:
```
conda create -n openvla python=3.10 -y
conda activate openvla
pip install -r versions.txt --extra-index-url https://download.pytorch.org/whl/cu121
```
- If the torch line in `versions.txt` ends in `+cu118`, use `.../whl/cu118` instead.
- If an install fails, send Wyatt the error. Do not switch versions without asking.

## 2. Check the data

Wyatt sends you a 16-character fingerprint. Put it in place of FINGERPRINT.
```
python finetune_portable.py --precision 8bit --data demos_rgb --fingerprint-only --expect-instructions 3 --expect-per-instruction 200 --expect-fingerprint FINGERPRINT
```
- It should print 200 episodes for each of the 3 instructions, then `Data check passed`.
- If it says `Data check FAILED`, the download is incomplete or different. Stop and send Wyatt the output.

## 3. Test run: 3 steps

Close other programs that use the GPU. The first run downloads the base model (about 15 GB).
```
python finetune_portable.py --precision 8bit --data demos_rgb --max-steps 3 --save-every 3 --out runs\test8_rgb
```
Send Wyatt:
- the `peak GPU ... GB` number
- the `s/step` number

If it stops with `Out of GPU memory` or says the GPU cannot run this PyTorch build, send Wyatt the output.
A warning that inputs are cast from bfloat16 to float16 is normal for 8-bit.

## 4. Full run: 2,000 steps

Before starting:
- Keep the laptop plugged in.
- Settings > System > Power > Screen and sleep: set sleep to Never when plugged in.
- Control Panel > Power Options > Choose what closing the lid does: set Do nothing when plugged in.

Run:
```
python finetune_portable.py --precision 8bit --data demos_rgb --out runs\rgb_8bit --max-steps 2000 --save-every 250 --snapshot-every 500 --accuracy-every 100 --expect-instructions 3 --expect-per-instruction 200 --expect-fingerprint FINGERPRINT
```
- Do not change any setting. The comparison depends on both runs matching.
- It prints progress every 10 steps, with the hours left.
- Every 100 steps it prints a line starting with `==` and adds a row to `runs\rgb_8bit\accuracy_log.csv`.
- Every 500 steps it saves the weights to `runs\rgb_8bit\step_000500`, `step_001000`, `step_001500`, `step_002000`. These are never deleted.
- Every 250 steps it saves `runs\rgb_8bit\latest`, for restarting.

If it stops (crash, restart or Ctrl+C), run the same command with this added at the end:
```
--resume runs\rgb_8bit\latest
```
At most 250 steps are repeated.

## 5. Send back

Upload to the shared drive:
- `runs\rgb_8bit\step_000500\`
- `runs\rgb_8bit\step_001000\`
- `runs\rgb_8bit\step_001500\`
- `runs\rgb_8bit\step_002000\`
- `runs\rgb_8bit\accuracy_log.csv`
- `runs\rgb_8bit\train_log.csv`

About 4 GB in total. You can send each step folder as soon as it appears.

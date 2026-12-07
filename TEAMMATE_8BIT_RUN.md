# 8-bit LoRA training run (compared with v1, which was trained at 4-bit)

Goal: train a LoRA adapter on the 8-bit base model. Use the same data, settings and number of steps as v1.
Wyatt tests both adapters on his PC.

## What is in this folder

- `finetune_portable.py`: the training script.
- `demos_red\`: the 200 red episodes v1 trained on (`episode_*.npz`).
- `v1_reference\step_001500\`: v1's settings and action statistics. The script checks your run against these. It holds no model weights.
- `versions.txt`: the Python package versions from Wyatt's environment.

## What you need

- An NVIDIA GPU, RTX 30 series or newer.
- About 13 GB of free GPU memory. This is an estimate. A 16 GB GPU should work. A 12 GB GPU probably will not.
- About 25 GB of free disk space: 15 GB for the base model download, about 5 GB for checkpoints.
- Anaconda.

## 1. Set up Python (once)

Anaconda Prompt, in this folder:
```
conda create -n openvla python=3.10 -y
conda activate openvla
pip install -r versions.txt --extra-index-url https://download.pytorch.org/whl/cu121
```
- If the torch line in `versions.txt` ends in `+cu118`, use `.../whl/cu118` instead.
- If any install fails, send Wyatt the error. Do not switch to other versions without asking.

## 2. Test run: 3 steps

Close other programs that use the GPU. The first run downloads the base model (about 15 GB).
```
python finetune_portable.py --precision 8bit --data demos_red --reference v1_reference\step_001500 --max-steps 3 --save-every 3 --out runs\test8
```
Check the output:
- It should say `Reference check passed`. If it says `FAILED`, stop and send Wyatt the output.
- Send Wyatt the `peak GPU ... GB` and `s/step` numbers from the step lines.
- If it stops with `Out of GPU memory`, the GPU is too small for 8-bit training. Send Wyatt the output.
- If it stops saying the GPU cannot run this PyTorch build, send Wyatt the output.
- A warning that inputs are cast from bfloat16 to float16 may appear. It is normal for 8-bit.

## 3. Full run

Before starting:
- Keep the laptop plugged in.
- Settings > System > Power > Screen and sleep: set sleep to Never when plugged in.
- Control Panel > Power Options > Choose what closing the lid does: set Do nothing when plugged in.

Run:
```
python finetune_portable.py --precision 8bit --data demos_red --reference v1_reference\step_001500
```
- It prints progress every 10 steps, with the hours left.
- It saves every 250 steps.
- Do not change any setting. The comparison depends on matching v1.

If it stops (crash, restart or Ctrl+C), continue with:
```
python finetune_portable.py --precision 8bit --data demos_red --reference v1_reference\step_001500 --resume runs\isaac_pickplace_8bit\latest
```

## 4. Send back

Upload to the shared drive:
- `runs\isaac_pickplace_8bit\step_001500\` (the whole folder, about 1 GB)
- `runs\isaac_pickplace_8bit\train_log.csv`

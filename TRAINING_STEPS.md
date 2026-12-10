# Training OpenVLA on the Isaac Sim pick-and-place task (on this laptop)

Scene: `C:\Users\wyatt\isaacsim\scene\franka_blocks_train.usda`. Instruction: "put the red block on the plate".

## 1. Collect examples (done: 200 episodes in vla_training\demos)

PowerShell, from C:\Users\wyatt\isaacsim:
```
.\python.bat vla_training\collect_demos.py --check
.\python.bat vla_training\collect_demos.py --episodes 200 --headless
```

## 2. Fine-tune (Anaconda Prompt)

Close Isaac Sim and the OpenVLA server first; training needs the whole GPU.
```
conda activate openvla
pip install peft==0.11.1
cd %USERPROFILE%\OpenVLA
```
Memory and speed test (3 optimizer steps). Check the "peak GPU" and "s/step" numbers it prints:
```
python finetune_local.py --max-steps 3 --save-every 3 --out runs\test
```
If it runs out of memory, add `--batch-size 1 --grad-accum 16`.

Full run:
```
python finetune_local.py --max-steps 1500
```
- Progress prints every 10 steps and goes to `runs\isaac_pickplace\train_log.csv`.
- A checkpoint is saved every 250 steps. Ctrl+C saves `latest` and stops.
- To continue or train longer: `python finetune_local.py --max-steps 3000 --resume runs\isaac_pickplace\latest`

## 3. Test in Isaac Sim

Window A (Anaconda Prompt):
```
conda activate openvla
cd %USERPROFILE%\OpenVLA
python openvla_server_fixed.py --load_4bit --adapter runs\isaac_pickplace\latest
```
Window B (PowerShell, from C:\Users\wyatt\isaacsim):
```
.\python.bat vla_training\eval_policy.py --episodes 20 --label 4bit_step1500
```
Earlier checkpoints can be tested the same way, e.g. `--adapter runs\isaac_pickplace\step_000750`.

Baseline with the original model (Window A without `--adapter`):
```
.\python.bat vla_training\eval_policy.py --episodes 5 --unnorm-key bridge_orig --no-center-crop --label zero_shot
```

## 4. Compression comparison (deliverable)

The server prints peak GPU memory and mean seconds per action every 20 actions.
Run the same test with `--load_4bit` and with `--load_8bit` (the adapter was trained on 4-bit, so
8-bit with the adapter is an extra comparison, not the main result). bf16 needs about 15 GB of weights
and does not fit on the 12 GB laptop GPU.

## Alternative: train on a large Linux GPU instead

`rlds/` holds the RLDS converter and registration snippets for OpenVLA's own `vla-scripts/finetune.py`.
Upload `demos` and `rlds`, build with `ISAAC_DEMOS_DIR=... tfds build --overwrite` inside
`rlds/isaac_pickplace`, paste the snippets into the three OpenVLA files they name, and train with
`--dataset_name isaac_pickplace`.

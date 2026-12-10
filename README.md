# ECE 535: 8-bit success-rate tests (steps 1,500, 500 and 1,000)

This folder tests the 8-bit OpenVLA checkpoints in Isaac Sim 6.2 and records how often each one
completes three tasks. Wyatt has already run the same tests on the 4-bit checkpoints with this folder.
Your results will be compared with his episode by episode, so follow these steps exactly.

## Rules (for you and for any AI agent running this)

1. Do not edit, move or rename any file in this folder. `tools\check_manifest.ps1` must pass before every run.
2. Do not change the seed, the number of episodes, the labels or any other option. Use the commands below as written. Only the placeholders in section 1 change.
3. Run the steps in this order: **1,500, then 500, then 1,000.** Finish one step before starting the next.
4. One checkpoint at a time. One server window and one test window. Nothing else on the GPU (no training).
5. Do not delete anything in `results\`. A run that stopped is continued by running the same command again.
6. After each step finishes, send Wyatt the two result files for that step (section 6).
7. If a command prints an error not covered here, stop and send Wyatt the full error text. Do not work around it.

## 1. Fill in these values first

| Placeholder | Meaning | Likely value |
|---|---|---|
| `EVAL` | This folder | `C:\ECE535_eval` |
| `ISAACSIM` | Isaac Sim 6.2 install folder, the one holding `python.bat` | |
| `ENV` | The conda environment used for 8-bit training | `openvla` |
| `RUN` | The 8-bit training run folder | `D:\ECE535\runs\rgb_8bit` |

`RUN` must hold the folders `step_000500`, `step_001000` and `step_001500`. Each holds
`adapter_model.safetensors` and `trainer_state.json`. The training settings saved a permanent snapshot
every 500 steps, so they should all be there. If one is missing, stop and tell Wyatt.

Every path in a command must be a full path. Isaac Sim's `python.bat` does not find files by relative path.

## 2. One-time checks (5 min)

PowerShell:
```
powershell -ExecutionPolicy Bypass -File EVAL\tools\check_manifest.ps1
```
It must print `All files match MANIFEST.txt.`

PowerShell:
```
& ISAACSIM\python.bat -c "import json_numpy, requests; print('isaac ok')"
```
Anaconda Prompt:
```
conda activate ENV
python -c "import json_numpy, fastapi, uvicorn, peft, bitsandbytes; print('openvla ok')"
```
If an import fails, install that package into the same Python with pip, then repeat the check.

## 3. Check run (about 4 min, results not kept)

Start the server with the step-1,500 checkpoint as in section 4, then in PowerShell:
```
& ISAACSIM\python.bat EVAL\isaac\vla_training\eval_tasks.py --label check8 --precision 8bit --expect-step 1500 --episodes 1 --tasks green --out $env:TEMP\check8
```
It works if the last lines show `green: 0/1` or `green: 1/1` and `All episodes done.`
This writes only to the temp folder, not to `results\`. Leave the server running for step 1,500.

## 4. The three steps

Each step uses two windows. Window 1 serves one checkpoint. Window 2 runs the test.
To move to the next step: let window 2 finish, press Ctrl+C in window 1, then start window 1 with the next checkpoint.

**Window 1, Anaconda Prompt (server):**
```
conda activate ENV
cd /d EVAL
python openvla\openvla_server_eval.py --load_8bit --adapter RUN\step_001500
```
Wait for `Uvicorn running on http://127.0.0.1:8000`. Leave it open.

**Window 2, PowerShell (test):**
```
powershell -ExecutionPolicy Bypass -File EVAL\tools\run_eval.ps1 -IsaacSim ISAACSIM -Label 8bit_rbg_1500 -Precision 8bit -Step 1500 -Episodes 30
```
It is done when it prints `All episodes done for 8bit_rbg_1500.`

Then repeat with these values, in this order:

| Order | Server `--adapter` | Test `-Label` | Test `-Step` |
|---|---|---|---|
| 1 | `RUN\step_001500` | `8bit_rbg_1500` | `1500` |
| 2 | `RUN\step_000500` | `8bit_rbg_500` | `500` |
| 3 | `RUN\step_001000` | `8bit_rbg_1000` | `1000` |

Always `-Precision 8bit` and `-Episodes 30`.

What to expect:
- 90 episodes per step: 30 each of red, blue and green, interleaved.
- About 1.5 to 2.5 h per step. The 4-bit runs took about 1.7 h each. 8-bit speed on your GPU is not yet known.
- The test refuses to start if the server holds a different precision or step. Fix the server, not the test.
- If the test stops early (Isaac Sim crash, closed window), run the same window 2 command again. Finished episodes are kept.
- Keep the laptop plugged in with sleep set to Never.

## 5. What is being tested

| Task | Instruction (training wording) | Success |
|---|---|---|
| red | put the red block on the plate | gripper open, red block on the plate |
| blue | put the blue block on the plate | gripper open, blue block on the plate |
| green | put one green block on the plate | gripper open, exactly one green block on the plate |

Each episode has a fixed seed, so your episodes use the same block layouts as Wyatt's 4-bit episodes.
An episode fails after 80 actions without success.

## 6. Send results after each step

From `EVAL\results\`, send Wyatt both files for the step that finished:
- `episodes_8bit_rbg_<step>.csv`
- `run_info_8bit_rbg_<step>.json`

Send each step as soon as it finishes. Then a usable result exists even if a later step does not finish.

## Folder contents

```
openvla\openvla_server_eval.py        model server: loads one checkpoint, refuses the wrong precision, reports it at /info
isaac\vla_training\eval_tasks.py      the test
isaac\vla_training\eval_common.py     helpers for the test
isaac\vla_training\vla_*.py           simulation and task code used for training (unchanged copies)
isaac\scene\franka_blocks_train.usda  the training scene
tools\run_eval.ps1                    runs the test until it finishes, restarting after a crash
tools\check_manifest.ps1              confirms the files match MANIFEST.txt
tools\summarize_results.py            used by Wyatt to combine results; you do not need it
results\                              your results
MANIFEST.txt                          SHA-256 of every file
```

# Multi-task collection: custom expert and NVIDIA's controller (added Dec 8)

Nothing that existed before was changed. The old pipeline still runs exactly as in `TRAINING_STEPS.md`.

## New files (all in `vla_training\`)

| File | What it does |
|---|---|
| `vla_tasks.py` | The three tasks: red, blue, one green. Green: the expert picks the green block nearer the robot; success = exactly one green block on the plate. |
| `vla_collect_common.py` | Shared helpers: layouts, start pose, saving episodes plus a layout file for replay. |
| `collect_demos_tasks.py` | The custom expert from `collect_demos.py` (same phases, limits, tolerances), extended to the three tasks. |
| `collect_demos_nvidia.py` | Isaac Sim 6.2's `PickPlaceController` drives the arm. Labels are the hand moves between 5 Hz samples. |
| `replay_demos.py` | Runs saved actions through `Arm.execute()` (the test-time code) and reports success, tracking error and drift. |

Unchanged: `collect_demos.py`, `vla_sim.py`, `vla_actions.py`, `eval_policy.py`, `check_demos.py`, the scene, `demos\`, `runs\isaac_pickplace\`.

New output folders (created when you run the commands): `demos_nvidia\`, `demos_custom_tasks\`, `replay_check_nvidia\`, `replay_check_custom\`.
Each episode is the same `.npz` format as before, plus `layouts\episode_XXXXX.json`. `finetune_local.py` and `check_demos.py` read the new folders as they are.

To go back: ignore or delete the new files and folders. Nothing else depends on them.

## Commands (PowerShell, from `C:\Users\wyatt\isaacsim`, OpenVLA server closed)

### 1. Check runs (window open, one episode per task, pictures, no data)
```
.\python.bat vla_training\collect_demos_nvidia.py --tasks red blue green --check
.\python.bat vla_training\collect_demos_tasks.py --tasks green --check
```
Pictures: `vla_training\demos_nvidia\check_nvidia\<task>\` and `vla_training\demos_custom_tasks\check_custom\green\`.
Check that the gripper closes on the right block, the block ends on the plate, and the lifted block stays in view.

### 2. Replay check (20 red episodes from each expert, then replay them)
```
.\python.bat vla_training\collect_demos_nvidia.py --tasks red --episodes 20 --seed 7 --out vla_training\replay_check_nvidia --headless
.\python.bat vla_training\collect_demos_tasks.py --tasks red --episodes 20 --seed 7 --out vla_training\replay_check_custom --headless
.\python.bat vla_training\replay_demos.py --data vla_training\replay_check_nvidia --episodes 20 --headless --label nvidia
.\python.bat vla_training\replay_demos.py --data vla_training\replay_check_custom --episodes 20 --headless --label custom
```
Results are appended to `replay_results.json` in each folder.
- Custom replay success shows the simulator's noise floor.
- If NVIDIA replay success is much lower than custom, its labels do not reproduce the task under the test-time code.

### 3. Collect
NVIDIA expert, 100 per task, into `demos_nvidia\`:
```
.\python.bat vla_training\collect_demos_nvidia.py --tasks red blue green --episodes 100 --seed 0 --headless
```
Custom expert: copy the existing 300 red and blue episodes, then add 100 green (numbered from 00300):
```
New-Item -ItemType Directory -Force vla_training\demos_custom_tasks | Out-Null
Copy-Item vla_training\demos\episode_*.npz vla_training\demos_custom_tasks\
.\python.bat vla_training\collect_demos_tasks.py --tasks green --episodes 100 --seed 2 --headless
```
Check the data (Anaconda Prompt, `openvla` env):
```
python %USERPROFILE%\isaacsim\vla_training\check_demos.py %USERPROFILE%\isaacsim\vla_training\demos_nvidia
python %USERPROFILE%\isaacsim\vla_training\check_demos.py %USERPROFILE%\isaacsim\vla_training\demos_custom_tasks
```

### 4. Train (Anaconda Prompt, `cd %USERPROFILE%\OpenVLA`, Isaac Sim and server closed)
NVIDIA data: start from step 0. Do not use `--resume runs\isaac_pickplace\latest`: resuming keeps that run's action statistics, which were measured on the custom expert's 3 cm steps.
```
python finetune_local.py --data %USERPROFILE%\isaacsim\vla_training\demos_nvidia --out runs\nvidia_rbg --max-steps 1500
```
Custom data with green (from step 0, same settings as v1):
```
python finetune_local.py --data %USERPROFILE%\isaacsim\vla_training\demos_custom_tasks --out runs\custom_rbg --max-steps 1500
```

### 5. Test
```
python openvla_server_fixed.py --load_4bit --adapter runs\nvidia_rbg\latest
.\python.bat vla_training\eval_policy.py --episodes 20 --label nvidia_red
.\python.bat vla_training\eval_policy.py --episodes 20 --object /World/Blocks/Blue_1 --instruction "put the blue block on the plate" --label nvidia_blue
```
`eval_policy.py` cannot score green yet: it checks one named block. It needs the one-green success rule.

## Differences between the two experts

| | Custom (`collect_demos_tasks.py`) | NVIDIA (`collect_demos_nvidia.py`) |
|---|---|---|
| Who moves the arm | `Arm.execute()` with the expert's 7-number actions | `PickPlaceController` with RMPflow, every physics step |
| Label | The command that was executed | Hand move between 5 Hz samples (`compute_action`) |
| Gripper label | The expert's command | The controller's command at the next sample |
| Hand move per step | At most 3 cm, 0.15 rad | Not limited |
| Heights | Travel 0.20 m above the table | Approach 0.20 m, lift and retreat 0.30 m above the block (NVIDIA defaults) |
| Phase advance | Within 1 to 2 cm and 0.08 rad | Within 1.5 cm and 0.12 rad for 0.1 s; gripper phases wait at least 0.2 s and until the fingers finish |
| Same for both | Scene, camera, random layouts, start pose, 5 Hz, block-turned grasp angle, pick noise, place height, blocks not treated as obstacles, still-step removal, success check |

## Untested
- None of this has run in Isaac Sim. The loops and label math were tested against a simulated arm, and the 6.2 calls were copied from NVIDIA's 6.2 example and source.
- Green wording "put one green block on the plate" and its success rule are assumptions from the plan. Change the wording with `--green-instruction`.

## Results (Dec 8)

### Check runs (`--check`)
NVIDIA red, blue and green, and custom green: every phase completed, and the right block ended on the plate in all four.

### Replay check (20 red episodes per expert, seed 7, same layouts)

| | NVIDIA controller | Custom expert |
|---|---|---|
| Collection | 20 of 20 tries saved, 2.8 min | 20 of 20 tries saved, 4.1 min |
| Steps per episode | 36.0 | 54.2 |
| Hand move per step | median 3.8 cm, max 13.0 cm | 3.0 cm (the cap) |
| **Replay success** | **0 of 20** | **20 of 20** |
| Tracking error (target vs. reached, per action) | 1.57 cm mean | 0.75 cm mean |
| Path drift from the recorded path | 7.9 cm mean, 14.5 cm max | 0.00 cm |

- The custom replay retraced the recorded path exactly (drift 0.00 cm), so the simulator is repeatable and the replay test adds no error of its own.
- The NVIDIA labels are the hand's moves under NVIDIA's continuous motion. Run through the test-time code (`Arm.execute`), each move falls short by about 1.6 cm. The shortfalls add up to about 8 cm, and none of the 20 replays completed the task.
- This is direct evidence for the custom expert: its labels are the commands that moved the arm, so they reproduce the task under the test-time code.
- Limit: replay is open-loop. A trained model sees a new image at every step and can correct part of this drift, so 0% replay does not mean a model trained on NVIDIA data would score 0%.

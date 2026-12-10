r"""
convert_demos_npz.py
Convert episode_*.npy files (pickled, readable only with NumPy 2) to episode_*.npz files
(plain arrays, readable with NumPy 1 or 2). Each new file is reloaded and compared before the
original is moved to a backup folder next to the demos folder.

    python vla_training\convert_demos_npz.py vla_training\demos [first_index] [last_index]

Needs NumPy 2 to read the old files.
"""
import glob
import os
import shutil
import sys
import time

import numpy as np

folder = sys.argv[1]
lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
hi = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
backup = os.path.join(os.path.dirname(os.path.abspath(folder)), "demos_npy_original")
os.makedirs(backup, exist_ok=True)


def load_with_retry(path, tries=4):
    for attempt in range(tries):
        try:
            return np.load(path, allow_pickle=True)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(1.0)


done = 0
for path in sorted(glob.glob(os.path.join(folder, "episode_*.npy"))):
    index = int(os.path.basename(path)[8:13])
    if not lo <= index <= hi:
        continue
    steps = load_with_retry(path)
    arrays = {
        "images": np.stack([s["image"] for s in steps]).astype(np.uint8),
        "states": np.stack([s["state"] for s in steps]).astype(np.float32),
        "actions": np.stack([s["action"] for s in steps]).astype(np.float32),
        "instruction": np.array(str(steps[0]["language_instruction"])),
    }
    if len({s["language_instruction"] for s in steps}) != 1:
        sys.exit(f"{path}: more than one instruction in an episode")
    out = path[:-4] + ".npz"
    np.savez_compressed(out, **arrays)
    for attempt in range(5):  # a just-written file can read short on network or virtual drives
        try:
            with np.load(out, allow_pickle=False) as check:
                same = all(np.array_equal(check[key], value) for key, value in arrays.items())
            break
        except (EOFError, OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2.0)
    if not same:
        sys.exit(f"{out}: contents differ after reload")
    shutil.move(path, os.path.join(backup, os.path.basename(path)))
    done += 1
print(f"converted {done} episodes in {folder}; originals moved to {backup}")

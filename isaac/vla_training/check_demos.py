r"""
check_demos.py
Summarize the episodes in a demos folder before you upload them. Needs only numpy (Pillow optional).

    python vla_training\check_demos.py vla_training\demos

Prints episode lengths, action ranges and the share of gripper-closed steps, and saves
contact_sheet.png: the first image of up to 16 episodes, to check the camera view and layouts.
"""
import glob
import os
import sys

import numpy as np

folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "demos")
paths = sorted(glob.glob(os.path.join(folder, "episode_*.npz")))
if not paths:
    sys.exit(f"No episode_*.npz files in {folder}")

lengths, actions, instructions, firsts = [], [], set(), []
for path in paths:
    with np.load(path, allow_pickle=False) as episode:
        lengths.append(len(episode["actions"]))
        actions.append(episode["actions"])
        instructions.add(str(episode["instruction"]))
        if len(firsts) < 16:
            firsts.append(episode["images"][0])
actions = np.concatenate(actions)

print(f"{len(paths)} episodes, {actions.shape[0]} steps, {np.mean(lengths):.1f} steps per episode "
      f"(min {min(lengths)}, max {max(lengths)})")
print(f"Instructions: {sorted(instructions)}")
print(f"Image: {firsts[0].shape} {firsts[0].dtype}")
names = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]
for i, name in enumerate(names):
    column = actions[:, i]
    print(f"  {name:8s} min {column.min():+.4f}  1% {np.percentile(column, 1):+.4f}  "
          f"99% {np.percentile(column, 99):+.4f}  max {column.max():+.4f}")
print(f"Gripper closed in {np.mean(actions[:, 6] < 0.5):.0%} of steps")

try:
    from PIL import Image

    h, w = firsts[0].shape[:2]
    cols = 4
    rows = int(np.ceil(len(firsts) / cols))
    sheet = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for k, image in enumerate(firsts):
        r, c = divmod(k, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = image
    out = os.path.join(folder, "contact_sheet.png")
    Image.fromarray(sheet).save(out)
    print(f"Saved {out}")
except ImportError:
    print("Pillow not installed; skipped contact_sheet.png")

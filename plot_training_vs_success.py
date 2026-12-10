r"""
plot_training_vs_success.py
One figure: training token accuracy and task success rate at each checkpoint, for 4-bit and 8-bit.

Training accuracy  share of action tokens that exactly match the training label, on training images,
                   all colors mixed. Mean of the logged steps in the 100 steps up to the checkpoint.
Task success       share of the test episodes (all colors pooled) where the task succeeded, from
                   results\episodes_<precision>_rbg_<step>.csv. 95% Wilson interval.
A checkpoint with no results file yet is left out of the success line (shown as a gap).

Run with the openvla environment's python (needs matplotlib), from the ECE535_eval folder:
    python tools\plot_training_vs_success.py
Change the training-log paths with the options below if the files move.
"""
from __future__ import annotations

import argparse
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OPENVLA = os.path.abspath(os.path.join(HERE, "..", ".."))
STEPS = [500, 1000, 1500]
Z = 1.959964
COLORS = {"4bit": "#257de0", "8bit": "#f47230"}  # same as the other charts

parser = argparse.ArgumentParser(description="Training accuracy vs task success by checkpoint.")
parser.add_argument("--log-4bit", default=os.path.join(OPENVLA, "runs", "custom_rbg", "train_log.csv"))
parser.add_argument("--log-4bit-500", default=os.path.join(OPENVLA, "runs", "custom_rbg_to500", "train_log.csv"),
                    help="Log of the rerun that made the tested 4-bit step-500 checkpoint.")
parser.add_argument("--log-8bit", default=os.path.join(OPENVLA, "train_log.csv"),
                    help="The teammate's 8-bit train_log.csv.")
parser.add_argument("--results", default=os.path.join(HERE, "..", "results"))
parser.add_argument("--out", default=None, help="Default: results\\training_vs_success.png")
args = parser.parse_args()


def read_log(path: str) -> dict[int, float]:
    """step -> action accuracy. After a restart the log repeats steps; the later row wins."""
    acc = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            acc[int(row["step"])] = float(row["action_accuracy"])
    return acc


def window_mean(acc: dict[int, float], step: int) -> float | None:
    values = [v for s, v in acc.items() if step - 100 < s <= step]
    return sum(values) / len(values) if values else None


def wilson(k: int, n: int) -> tuple[float, float]:
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def success(precision: str, step: int):
    path = os.path.join(args.results, f"episodes_{precision}_rbg_{step}.csv")
    if not os.path.isfile(path):
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    k, n = sum(r["success"] == "True" for r in rows), len(rows)
    return k, n


training = {
    "4bit": {s: window_mean(read_log(args.log_4bit_500 if s == 500 else args.log_4bit), s) for s in STEPS},
    "8bit": {s: window_mean(read_log(args.log_8bit), s) for s in STEPS},
}
tested = {p: {s: success(p, s) for s in STEPS} for p in ("4bit", "8bit")}

print(f"{'precision':<10}{'step':>6}{'train acc':>11}{'success':>16}")
for p in ("4bit", "8bit"):
    for s in STEPS:
        t, r = training[p][s], tested[p][s]
        print(f"{p:<10}{s:>6}{(f'{t:.1%}' if t is not None else '-'):>11}"
              f"{(f'{r[0]}/{r[1]} = {r[0] / r[1]:.0%}' if r else 'not tested'):>16}")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
for p in ("4bit", "8bit"):
    nan = float("nan")
    acc = [training[p][s] * 100 if training[p][s] is not None else nan for s in STEPS]
    ax.plot(STEPS, acc, color=COLORS[p], linestyle="--", linewidth=2, marker="s", markersize=4,
            label=f"{p} training accuracy")
    rates, lows, highs = [], [], []
    for s in STEPS:
        r = tested[p][s]
        if r:
            low, high = wilson(*r)
            rates.append(r[0] / r[1] * 100)
            lows.append(r[0] / r[1] * 100 - low * 100)
            highs.append(high * 100 - r[0] / r[1] * 100)
        else:  # not tested yet: a gap in the line
            rates.append(nan)
            lows.append(0)
            highs.append(0)
    ax.errorbar(STEPS, rates, yerr=[lows, highs], color=COLORS[p], linestyle="-", linewidth=2, marker="o",
                markersize=5, elinewidth=1, capsize=3, label=f"{p} task success")

ax.set_xticks(STEPS)
ax.set_xticklabels([f"{s:,}" for s in STEPS])
ax.set_xlim(STEPS[0] - 120, STEPS[-1] + 120)
ax.set_ylim(0, 100)
ax.set_xlabel("Training step", color="#666666")
ax.set_ylabel("Percent", color="#666666")
ax.set_title("Training accuracy vs task success, 4-bit and 8-bit", fontsize=10, loc="left")
ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(colors="#666666", length=0)
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower right")

missing = [f"{p} step {s:,}" for p in ("4bit", "8bit") for s in STEPS if not tested[p][s]]
caption = ("Solid: task success, all colors pooled, 90 episodes per point, 95% Wilson interval.\n"
           "Dashed: training token accuracy, mean of the logged steps in the 100 steps before the checkpoint.")
if missing:
    caption += "\nTask success not yet tested: " + ", ".join(missing) + "."
fig.text(0.01, 0.01, caption, fontsize=6.3, color="#666666")
fig.tight_layout(rect=(0, 0.09, 1, 1))
out = args.out or os.path.join(args.results, "training_vs_success.png")
fig.savefig(out)
print(f"Chart: {os.path.abspath(out)}")

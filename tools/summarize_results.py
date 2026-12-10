r"""
summarize_results.py
Combine the episodes_*.csv files from every machine into success rates, a 4-bit vs 8-bit
comparison, and a bar chart for the slides.

Put both machines' episodes_<label>.csv files in the results folder, then run with any Python 3.8+
(standard library only; the chart also needs matplotlib, e.g. the openvla environment):
    python tools\summarize_results.py
    python tools\summarize_results.py --results C:\some\other\folder

Writes into the results folder:
    summary.csv       one row per model and task: trials, successes, rate, 95% interval, and more
    comparison.csv    4-bit minus 8-bit at each step, per task and pooled: difference, 95% interval, p-values
    comparison_training.csv  same precision and step, different training data (red-only vs three colors)
    training_data_by_task.png  success rate by task for that comparison
    success_by_task.png    bars, highest checkpoint step
    success_by_step.png    lines, success rate against checkpoint step (when there are two or more steps)

Statistics (standard library only, so the numbers are the same on every machine):
    95% interval for one rate     Wilson score interval
    95% interval for a difference Newcombe's method 10 (built from the two Wilson intervals)
    p-value                       Fisher's exact test, two-sided; also exact McNemar on the paired episodes
Only episodes whose layout_hash matches on both machines are compared, so both models are scored on
the same starting situations.
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
TASK_ORDER = ["red", "blue", "green"]
Z = 1.959964


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Difference p1 - p2 with its 95% interval (Newcombe 1998, method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def fisher_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher's exact test for successes k1/n1 against k2/n2."""
    total_k, total = k1 + k2, n1 + n2

    def prob(a: int) -> float:
        return math.comb(n1, a) * math.comb(n2, total_k - a) / math.comb(total, total_k)

    observed = prob(k1)
    low, high = max(0, total_k - n2), min(n1, total_k)
    return min(1.0, sum(prob(a) for a in range(low, high + 1) if prob(a) <= observed * (1 + 1e-9)))


def load(results_dir: str) -> dict[str, list[dict]]:
    by_label = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(results_dir, "episodes_*.csv"))):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                by_label[row["label"]].append(row)
    return by_label


def is_true(value: str) -> bool:
    return str(value).strip().lower() == "true"


def data_key(eps: list[dict]) -> str:
    """Training-data fingerprint of a label's adapter. Adapters from finetune_local.py (v1) have none."""
    return eps[0].get("data_fingerprint") or "none"


def data_name(label: str) -> str:
    """Short training-data name from the label convention <precision>_<data>_<step>, e.g. rbg or red."""
    parts = label.split("_")
    return parts[1] if len(parts) >= 3 else label


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar test on paired outcomes (same layouts): uses only the discordant episodes."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def mean(values):
    values = [float(v) for v in values if v not in ("", None)]
    return sum(values) / len(values) if values else float("nan")


def summarize(by_label: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for label, episodes in by_label.items():
        for task in TASK_ORDER:
            eps = [e for e in episodes if e["task"] == task]
            if not eps:
                continue
            n, k = len(eps), sum(is_true(e["success"]) for e in eps)
            low, high = wilson(k, n)
            rows.append({
                "label": label, "precision": eps[0]["precision"], "adapter_step": eps[0]["adapter_step"],
                "training_data": data_name(label), "task": task, "trials": n, "successes": k, "success_rate": round(k / n, 4),
                "ci95_low": round(low, 4), "ci95_high": round(high, 4),
                "lift_rate": round(sum(is_true(e["lifted"]) for e in eps) / n, 4),
                "wrong_block_rate": round(sum(is_true(e["wrong_block_on_plate"]) for e in eps) / n, 4),
                "mean_actions": round(mean(e["actions"] for e in eps), 1),
                "mean_query_s": round(mean(e["mean_query_s"] for e in eps), 3),
                "gpu": eps[0]["gpu"], "code_hash": ";".join(sorted({e["code_hash"] for e in eps})),
            })
    return rows


def compare(by_label: dict[str, list[dict]]) -> tuple[list[dict], list[str]]:
    """4-bit minus 8-bit at each checkpoint step and training data, per task and pooled, on matching layouts."""
    notes, rows = [], []
    groups = defaultdict(list)  # (precision, step, training data) -> labels
    for label, eps in by_label.items():
        groups[(eps[0]["precision"], int(eps[0]["adapter_step"]), data_key(eps))].append(label)
    for step, data in sorted({(step, data) for _, step, data in groups}):
        a_labels, b_labels = groups.get(("4bit", step, data), []), groups.get(("8bit", step, data), [])
        if not a_labels or not b_labels:
            continue  # only one precision for this step and data: nothing to compare yet
        if len(a_labels) != 1 or len(b_labels) != 1:
            notes.append(f"Step {step}: comparison needs one 4bit and one 8bit label; found "
                         f"4bit {a_labels}, 8bit {b_labels}. Skipped.")
            continue
        a, b = a_labels[0], b_labels[0]
        code = {l: {e["code_hash"] for e in by_label[l]} for l in (a, b)}
        if code[a] != code[b]:
            notes.append(f"WARNING step {step}: the two machines ran different code ({code[a]} vs {code[b]}).")
        index = {l: {(e["task"], int(e["episode"])): e for e in by_label[l]} for l in (a, b)}
        shared = sorted(set(index[a]) & set(index[b]))
        matched = [key for key in shared if index[a][key]["layout_hash"] == index[b][key]["layout_hash"]]
        if len(matched) < len(shared):
            notes.append(f"WARNING step {step}: {len(shared) - len(matched)} of {len(shared)} shared episodes had "
                         "different layouts on the two machines and were left out.")
        unpaired = len(index[a]) + len(index[b]) - 2 * len(shared)
        if unpaired:
            notes.append(f"Step {step}: {unpaired} episodes ran on only one machine and were left out.")
        for task in TASK_ORDER + ["all"]:
            keys = [key for key in matched if task == "all" or key[0] == task]
            if not keys:
                continue
            n = len(keys)
            k1 = sum(is_true(index[a][key]["success"]) for key in keys)
            k2 = sum(is_true(index[b][key]["success"]) for key in keys)
            d, low, high = newcombe(k1, n, k2, n)
            # Paired view: episodes where only one model succeeded on the same layout.
            only_a = sum(is_true(index[a][k]["success"]) and not is_true(index[b][k]["success"]) for k in keys)
            only_b = sum(is_true(index[b][k]["success"]) and not is_true(index[a][k]["success"]) for k in keys)
            rows.append({
                "step": step, "task": task, "trials_each": n, "label_4bit": a, "label_8bit": b,
                "successes_4bit": k1, "successes_8bit": k2,
                "rate_4bit": round(k1 / n, 4), "rate_8bit": round(k2 / n, 4),
                "difference_4bit_minus_8bit": round(d, 4), "diff_ci95_low": round(low, 4),
                "diff_ci95_high": round(high, 4), "fisher_p": round(fisher_two_sided(k1, n, k2, n), 4),
                "only_4bit_succeeded": only_a, "only_8bit_succeeded": only_b,
                "mcnemar_p": round(mcnemar_exact(only_a, only_b), 4),
            })
    return rows, notes


def compare_training(by_label: dict[str, list[dict]]) -> tuple[list[dict], list[str]]:
    """Models with the same precision and step but different training data (e.g. red-only v1 vs red,
    blue, green), per task and pooled, on episodes with matching layouts."""
    notes, rows = [], []
    groups = defaultdict(dict)  # (precision, step) -> {training data: label}
    for label, eps in by_label.items():
        groups[(eps[0]["precision"], int(eps[0]["adapter_step"]))][data_key(eps)] = label
    for (precision, step), by_data in sorted(groups.items()):
        labels = sorted(by_data.values(), key=lambda l: data_name(l) != "red")  # red-only model first
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                a, b = labels[i], labels[j]
                index = {l: {(e["task"], int(e["episode"])): e for e in by_label[l]} for l in (a, b)}
                shared = sorted(set(index[a]) & set(index[b]))
                matched = [k for k in shared if index[a][k]["layout_hash"] == index[b][k]["layout_hash"]]
                if len(matched) < len(shared):
                    notes.append(f"WARNING {a} vs {b}: {len(shared) - len(matched)} episodes had different layouts "
                                 "and were left out.")
                for task in TASK_ORDER + ["all"]:
                    keys = [k for k in matched if task == "all" or k[0] == task]
                    if not keys:
                        continue
                    n = len(keys)
                    ka = sum(is_true(index[a][k]["success"]) for k in keys)
                    kb = sum(is_true(index[b][k]["success"]) for k in keys)
                    d, low, high = newcombe(ka, n, kb, n)
                    only_a = sum(is_true(index[a][k]["success"]) and not is_true(index[b][k]["success"]) for k in keys)
                    only_b = sum(is_true(index[b][k]["success"]) and not is_true(index[a][k]["success"]) for k in keys)

                    def share(label, test):
                        return round(sum(test(index[label][k]) for k in keys) / n, 4)

                    rows.append({
                        "precision": precision, "step": step, "task": task, "trials_each": n,
                        "label_a": a, "label_b": b, "successes_a": ka, "successes_b": kb,
                        "rate_a": round(ka / n, 4), "rate_b": round(kb / n, 4),
                        "difference_a_minus_b": round(d, 4), "diff_ci95_low": round(low, 4),
                        "diff_ci95_high": round(high, 4), "fisher_p": round(fisher_two_sided(ka, n, kb, n), 4),
                        "only_a_succeeded": only_a, "only_b_succeeded": only_b,
                        "mcnemar_p": round(mcnemar_exact(only_a, only_b), 4),
                        "wrong_block_rate_a": share(a, lambda e: is_true(e["wrong_block_on_plate"])),
                        "wrong_block_rate_b": share(b, lambda e: is_true(e["wrong_block_on_plate"])),
                        "red_on_plate_rate_a": share(a, lambda e: "Red_1" in e["on_plate"].split(";")),
                        "red_on_plate_rate_b": share(b, lambda e: "Red_1" in e["on_plate"].split(";")),
                        "lift_rate_a": share(a, lambda e: is_true(e["lifted"])),
                        "lift_rate_b": share(b, lambda e: is_true(e["lifted"])),
                    })
    return rows, notes


def plot_training(rows: list[dict], path: str) -> bool:
    """Success rate by task for one compared pair (e.g. red-only vs three-color training)."""
    if not rows:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    first = rows[0]
    pair = [r for r in rows if (r["label_a"], r["label_b"]) == (first["label_a"], first["label_b"])]
    tasks = [r["task"] for r in pair]
    colors = ["#257de0", "#f47230"]  # fixed categorical order
    readable = {"red": "trained on red only", "rbg": "trained on red, blue, green"}
    names = {l: readable.get(data_name(l), f"trained on {data_name(l)}") for l in (first["label_a"], first["label_b"])}
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    width = 0.38
    for i, side in enumerate(("a", "b")):
        label = first[f"label_{side}"]
        for j, r in enumerate(pair):
            k, n = r[f"successes_{side}"], r["trials_each"]
            low, high = wilson(k, n)
            x = j - 0.2 + width * i
            ax.bar(x, k / n * 100, width * 0.9, color=colors[i], edgecolor="white", linewidth=1,
                   label=names[label] if j == 0 else None)
            ax.errorbar(x, k / n * 100, yerr=[[k / n * 100 - low * 100], [high * 100 - k / n * 100]],
                        fmt="none", ecolor="#191919", elinewidth=1, capsize=3)
            ax.text(x, high * 100 + 2, f"{k}/{n}", ha="center", va="bottom", fontsize=7, color="#666666")
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([("one green" if t == "green" else "all colors pooled" if t == "all" else t) for t in tasks])
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Success rate (%)", color="#666666")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors="#666666", length=0)
    ax.set_title(f"Red-only vs three-color training, {first['precision']}, step {first['step']:,}", fontsize=10,
                 loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    fig.text(0.01, 0.01, "Labels: successes / trials. Error bars: 95% Wilson interval. Same layouts for both models.",
             fontsize=6.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return True


def plot_steps(by_label: dict[str, list[dict]], path: str) -> bool:
    """Success rate against checkpoint step: one panel per task plus all tasks pooled, one line per precision."""
    series_steps = defaultdict(set)  # (precision, training data) -> steps
    for eps in by_label.values():
        series_steps[(eps[0]["precision"], data_key(eps))].add(int(eps[0]["adapter_step"]))
    series = sorted(key for key, st in series_steps.items() if len(st) >= 2)  # only series with a trend to show
    if not series:
        return False
    steps = set().union(*(series_steps[key] for key in series))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    colors = {"4bit": "#257de0", "8bit": "#f47230"}  # fixed categorical order
    panels = [t for t in TASK_ORDER if any(e["task"] == t for eps in by_label.values() for e in eps)] + ["all"]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 3.2), dpi=200, sharey=True)
    for ax, task in zip(axes, panels):
        for k, (precision, data) in enumerate(series):
            points = []
            for label, eps in by_label.items():
                if eps[0]["precision"] != precision or data_key(eps) != data:
                    continue
                chosen = [e for e in eps if task == "all" or e["task"] == task]
                if chosen:
                    n, wins = len(chosen), sum(is_true(e["success"]) for e in chosen)
                    low, high = wilson(wins, n)
                    points.append((int(eps[0]["adapter_step"]), wins / n * 100, low * 100, high * 100))
            if not points:
                continue
            # A step this series has not been tested at yet is left as a gap, not bridged by the line.
            have = {p[0] for p in points}
            nan = float("nan")
            points = sorted(points + [(st, nan, nan, nan) for st in steps if st not in have])
            x = [p[0] for p in points]  # both precisions at the exact step, no sideways offset
            y = [p[1] for p in points]
            ax.errorbar(x, y, yerr=[[p[1] - p[2] for p in points], [p[3] - p[1] for p in points]],
                        color=colors.get(precision, "#191919"), marker="o", markersize=4, linewidth=2, elinewidth=1, capsize=2,
                        label=precision if task == panels[0] else None)
        ax.set_title("all colors pooled" if task == "all" else ("one green" if task == "green" else task),
                     fontsize=9, color="#191919")
        ax.set_xticks(sorted(steps))
        ax.set_xticklabels([f"{s:,}" for s in sorted(steps)], fontsize=7)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", length=0, labelsize=7)
    axes[0].set_ylabel("Success rate (%)", color="#666666", fontsize=8)
    fig.supxlabel("Training step", fontsize=8, color="#666666", y=0.08)
    fig.suptitle("Task success by checkpoint and precision", fontsize=10, x=0.01, ha="left")
    fig.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    missing = [f"{precision} step {st:,}" for precision, data in series for st in sorted(steps)
               if st not in series_steps[(precision, data)]]
    caption = "Error bars: 95% Wilson interval. Isaac Sim, same layouts per episode on both machines."
    if missing:
        caption += " Not yet tested: " + ", ".join(missing) + "."
    fig.text(0.01, 0.01, caption, fontsize=6.5, color="#666666")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)
    return True


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0])
    for row in rows[1:]:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(summary: list[dict], path: str) -> bool:
    """Bar chart for the highest checkpoint step in the results."""
    if not summary:
        return False
    top = max(int(r["adapter_step"]) for r in summary)
    # Precision comparison only: keep the training data most labels share (leaves out e.g. the red-only v1).
    names = [r["training_data"] for r in summary]
    main_data = max(set(names), key=names.count)
    summary = [r for r in summary if int(r["adapter_step"]) == top and r["training_data"] == main_data]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    labels = sorted({r["label"] for r in summary}, key=lambda l: (l.split("_")[0] != "4bit", l))
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
    tasks = [t for t in TASK_ORDER if any(r["task"] == t for r in summary)]
    width = 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    for i, label in enumerate(labels):
        for j, task in enumerate(tasks):
            r = next((r for r in summary if r["label"] == label and r["task"] == task), None)
            if r is None:
                continue
            x = j - 0.4 + width * (i + 0.5)
            rate = r["success_rate"] * 100
            ax.bar(x, rate, width * 0.9, color=colors[i % len(colors)], label=label if j == 0 else None,
                   edgecolor="white", linewidth=1)
            ax.errorbar(x, rate, yerr=[[rate - r["ci95_low"] * 100], [r["ci95_high"] * 100 - rate]],
                        fmt="none", ecolor="#191919", elinewidth=1, capsize=3)
            ax.text(x, r["ci95_high"] * 100 + 2, f"{r['successes']}/{r['trials']}", ha="center", va="bottom",
                    fontsize=7, color="#666666")
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([f"{t} block" if t != "green" else "one green block" for t in tasks])
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Success rate (%)", color="#666666")
    ax.set_title(f"Task success at the step-{top:,} checkpoint, by precision", fontsize=10, loc="left")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666", length=0)
    ax.legend(frameon=False, fontsize=8, ncol=len(labels), loc="upper right")
    fig.text(0.01, 0.01, "Labels: successes / trials. Error bars: 95% Wilson interval. Isaac Sim, same layouts per "
             "episode.", fontsize=6.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    args = parser.parse_args()
    results = os.path.abspath(args.results)
    by_label = load(results)
    if not by_label:
        raise SystemExit(f"No episodes_*.csv files in {results}")

    summary = sorted(summarize(by_label), key=lambda r: (r["precision"], int(r["adapter_step"]), r["label"],
                                                         TASK_ORDER.index(r["task"])))
    write_csv(os.path.join(results, "summary.csv"), summary)
    print(f"{'label':<18}{'task':<7}{'successes':>10}{'rate':>7}   95% interval")
    for r in summary:
        print(f"{r['label']:<18}{r['task']:<7}{r['successes']:>5}/{r['trials']:<4}{r['success_rate']:>7.0%}"
              f"   {r['ci95_low']:.0%} to {r['ci95_high']:.0%}")

    comparison, notes = compare(by_label)
    for note in notes:
        print(note)
    if comparison:
        write_csv(os.path.join(results, "comparison.csv"), comparison)
        print("\n4-bit minus 8-bit (same layouts):")
        for r in comparison:
            print(f"  step {r['step']:<5} {r['task']:<6} n={r['trials_each']:<4} {r['rate_4bit']:.0%} vs {r['rate_8bit']:.0%}: "
                  f"difference {r['difference_4bit_minus_8bit']:+.0%} "
                  f"(95% interval {r['diff_ci95_low']:+.0%} to {r['diff_ci95_high']:+.0%}), "
                  f"Fisher p = {r['fisher_p']:.3f}")
        print("  Count a difference as real only when Fisher p is below 0.05. The interval shows how large it could be.")

    training, notes = compare_training(by_label)
    for note in notes:
        print(note)
    if training:
        write_csv(os.path.join(results, "comparison_training.csv"), training)
        print("\nTraining data, same precision and step (same layouts):")
        for r in training:
            print(f"  {r['label_a']} vs {r['label_b']}  {r['task']:<6} n={r['trials_each']:<4} "
                  f"{r['rate_a']:.0%} vs {r['rate_b']:.0%}: difference {r['difference_a_minus_b']:+.0%} "
                  f"(95% interval {r['diff_ci95_low']:+.0%} to {r['diff_ci95_high']:+.0%}), "
                  f"Fisher p = {r['fisher_p']:.3f}, McNemar p = {r['mcnemar_p']:.3f}; wrong block on plate "
                  f"{r['wrong_block_rate_a']:.0%} vs {r['wrong_block_rate_b']:.0%}")
        if plot_training(training, os.path.join(results, "training_data_by_task.png")):
            print(f"Chart: {os.path.join(results, 'training_data_by_task.png')}")

    if plot(summary, os.path.join(results, "success_by_task.png")):
        print(f"\nChart: {os.path.join(results, 'success_by_task.png')} (highest step)")
        if plot_steps(by_label, os.path.join(results, "success_by_step.png")):
            print(f"Chart: {os.path.join(results, 'success_by_step.png')}")
    else:
        print("\nmatplotlib not found: no chart. Run with the openvla environment's python for the chart.")
    print(f"Tables: {os.path.join(results, 'summary.csv')}" + (", comparison.csv" if comparison else "")
          + (", comparison_training.csv" if training else ""))


if __name__ == "__main__":
    main()

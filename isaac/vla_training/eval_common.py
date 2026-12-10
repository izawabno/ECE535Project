"""Helpers for eval_tasks.py. No Isaac Sim imports, so they run and test with plain Python.

What lives here:
  - per-episode random seeds, so every machine tests the same layouts in the same episode
  - the results file (one CSV row per episode) and resuming from it
  - the run settings file, which stops a resumed run from mixing different settings
  - the check of the OpenVLA server (precision, adapter step) before Isaac Sim starts
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import urllib.error
import urllib.request

# Fixed per task, so a task's layouts do not depend on which other tasks are run or their order.
TASK_INDEX = {"red": 0, "blue": 1, "green": 2}

CSV_FIELDS = [
    "label", "precision", "adapter_step", "data_fingerprint", "gpu",
    "task", "instruction", "episode", "seed", "layout_hash",
    "success", "lifted", "on_plate", "wrong_block_on_plate", "actions",
    "mean_query_s", "episode_s", "code_hash", "time_utc",
]

# Settings that must stay the same across every run that writes to one results file.
FIXED_SETTINGS = ("seed", "max_steps", "center_crop", "unnorm_key", "code_hash",
                  "precision", "adapter_step", "adapter_precision", "data_fingerprint")


def episode_seed(seed: int, task_name: str, episode: int) -> list[int]:
    """Seed for one episode. numpy's PCG64 gives the same numbers on every machine for the same seed."""
    return [int(seed), TASK_INDEX[task_name], int(episode)]


def layout_hash(placements: dict, joint_values) -> str:
    """Short fingerprint of an episode's start (block positions and start pose).

    Equal hashes on two machines mean both tested the same starting situation.
    """
    items = {path: [round(float(v), 6) for v in xyz] for path, xyz in sorted(placements.items())}
    joints = [round(float(v), 6) for v in joint_values]
    return hashlib.sha256(json.dumps([items, joints], sort_keys=True).encode()).hexdigest()[:12]


def files_hash(paths: list[str]) -> str:
    """One fingerprint over the contents of several files, in the given order."""
    digest = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            digest.update(os.path.basename(path).encode() + b"\0" + f.read() + b"\0")
    return digest.hexdigest()[:16]


def results_paths(out_dir: str, label: str) -> tuple[str, str, str]:
    """(episodes CSV, run settings JSON, completion marker) for a label."""
    return (os.path.join(out_dir, f"episodes_{label}.csv"),
            os.path.join(out_dir, f"run_info_{label}.json"),
            os.path.join(out_dir, f"{label}.complete"))


def read_rows(csv_path: str) -> list[dict]:
    if not os.path.isfile(csv_path):
        return []
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def done_episodes(rows: list[dict]) -> set[tuple[str, int]]:
    return {(r["task"], int(r["episode"])) for r in rows}


def append_row(csv_path: str, row: dict) -> None:
    """Add one episode and flush it to disk at once, so a crash loses at most the running episode."""
    new = not os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
        f.flush()
        os.fsync(f.fileno())


def work_order(task_names: list[str], episodes: int, done: set[tuple[str, int]]) -> list[tuple[int, str]]:
    """Episodes still to run, interleaved by task (red 0, blue 0, green 0, red 1, ...).

    A run stopped early then has about the same number of episodes for every task.
    """
    return [(e, name) for e in range(episodes) for name in task_names if (name, e) not in done]


def settings_conflicts(saved: dict, current: dict) -> list[str]:
    """Differences in fixed settings between the saved run and this one. The episode count may grow."""
    return [f"{k}: results file has {saved.get(k)!r}, this run has {current.get(k)!r}"
            for k in FIXED_SETTINGS if k in saved and saved.get(k) != current.get(k)]


def info_url(act_url: str) -> str:
    return act_url[: -len("/act")] + "/info" if act_url.endswith("/act") else act_url.rstrip("/") + "/info"


def get_server_info(act_url: str, timeout: float = 10.0) -> dict:
    """Ask the OpenVLA server (openvla_server_eval.py) which model it serves."""
    url = info_url(act_url)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        raise ConnectionError(
            f"{url} answered {error.code}. The server must be openvla/openvla_server_eval.py from this "
            "folder (the older openvla_server_fixed.py has no /info).") from error
    except (urllib.error.URLError, OSError) as error:
        raise ConnectionError(
            f"No OpenVLA server at {url} ({error}). Start openvla_server_eval.py in the other window "
            "and wait for 'Uvicorn running'.") from error


def server_problems(info: dict, precision: str, expect_step: int | None) -> list[str]:
    """Reasons the served model is not the one this run is meant to test."""
    problems = []
    if info.get("precision") != precision:
        problems.append(f"server loaded {info.get('precision')!r}, this run is --precision {precision}")
    if not info.get("adapter"):
        problems.append("server has no adapter loaded (start it with --adapter)")
    if info.get("adapter_precision") not in (None, precision):
        problems.append(f"adapter was trained in {info.get('adapter_precision')!r}, this run is {precision}")
    if expect_step is not None and info.get("adapter_step") != expect_step:
        problems.append(f"adapter is from step {info.get('adapter_step')!r}, expected {expect_step}")
    return problems

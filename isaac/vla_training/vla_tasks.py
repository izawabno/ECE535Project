"""Task definitions shared by collect_demos_tasks.py, collect_demos_nvidia.py and replay_demos.py.

No Isaac Sim imports, so it can be tested with plain Python.

Three tasks, all in scene\\franka_blocks_train.usda:
  red    pick /World/Blocks/Red_1                       "put the red block on the plate"
  blue   pick /World/Blocks/Blue_1                      "put the blue block on the plate"
  green  pick the green block nearer the robot base     "put one green block on the plate"
         Success: exactly one green block on the plate (either one).

The red and blue wording matches the 300 episodes already in vla_training\\demos.
The green wording and success rule are the plan's assumption (not signed off). Change the
wording with --green-instruction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TARGET = "/World/Plate"


@dataclass(frozen=True)
class Task:
    name: str
    candidates: tuple[str, ...]  # blocks that may be picked; the expert picks one of them
    instruction: str


TASKS = {
    "red": Task("red", ("/World/Blocks/Red_1",), "put the red block on the plate"),
    "blue": Task("blue", ("/World/Blocks/Blue_1",), "put the blue block on the plate"),
    "green": Task("green", ("/World/Blocks/Green_1", "/World/Blocks/Green_2"), "put one green block on the plate"),
}


def get_tasks(names, green_instruction: str | None = None) -> list[Task]:
    """Task objects for the given names, in the given order, without repeats."""
    tasks, seen = [], set()
    for name in names:
        key = name.strip().lower()
        if key not in TASKS:
            raise ValueError(f"Unknown task {name!r}. Choose from {sorted(TASKS)}.")
        if key in seen:
            continue
        seen.add(key)
        task = TASKS[key]
        if key == "green" and green_instruction:
            task = Task(task.name, task.candidates, green_instruction)
        tasks.append(task)
    return tasks


def next_task(tasks: list[Task], saved: dict[str, int], attempts: dict[str, int], wanted: int,
              max_attempts: int) -> Task | None:
    """The task with the fewest saved episodes that still needs more and has tries left.

    Choosing this way interleaves the tasks, so a run stopped early still has a balanced dataset.
    """
    open_tasks = [t for t in tasks if saved.get(t.name, 0) < wanted and attempts.get(t.name, 0) < max_attempts]
    if not open_tasks:
        return None
    return min(open_tasks, key=lambda t: (saved.get(t.name, 0), tasks.index(t)))


def candidate_order(task: Task, rng) -> list[str]:
    """Candidates in random order. The first one gets the pick block's yaw range in sample_layout()."""
    order = list(task.candidates)
    if len(order) > 1:
        order = [order[i] for i in rng.permutation(len(order))]
    return order


def choose_pick(task: Task, placements: dict, base_xy) -> str:
    """The block the expert picks: the only candidate, or the candidate nearest the robot base."""
    if len(task.candidates) == 1:
        return task.candidates[0]
    base_xy = np.asarray(base_xy, dtype=np.float64)
    return min(task.candidates, key=lambda p: float(np.hypot(*(np.asarray(placements[p][:2]) - base_xy))))


def task_success(task: Task, on_target: dict[str, bool]) -> bool:
    """Exactly one candidate on the target. For red and blue this means that block is on the plate."""
    return sum(bool(on_target.get(p, False)) for p in task.candidates) == 1


def layout_record(task: Task, pick: str, placements: dict, start_joints: dict, expert: str, seed: int,
                  episode_file: str) -> dict:
    """Everything replay_demos.py needs to rebuild an episode's start: JSON-safe."""
    return {
        "episode_file": episode_file,
        "expert": expert,
        "task": task.name,
        "instruction": task.instruction,
        "pick": pick,
        "target": TARGET,
        "seed": int(seed),
        "placements": {path: [float(v) for v in xyz] for path, xyz in placements.items()},
        "start_joints": {name: float(v) for name, v in start_joints.items()},
    }


def task_from_record(record: dict) -> Task:
    base = TASKS[record["task"]]
    return Task(base.name, base.candidates, record.get("instruction", base.instruction))

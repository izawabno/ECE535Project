"""Isaac Sim helpers shared by collect_demos_tasks.py, collect_demos_nvidia.py and replay_demos.py.

Import only after SimulationApp has started (it imports vla_sim). Adds what the multi-task
collectors need without changing vla_sim.py, so collect_demos.py and eval_policy.py are untouched.
"""
from __future__ import annotations

import json
import os

import numpy as np

import vla_actions as va
import vla_sim as vs
import vla_tasks as vt


# ---------------------------------------------------------------- start pose
def start_pose_values(rng, noise: float) -> np.ndarray:
    """Default Franka pose with random arm-joint offsets. Same random draws as vla_sim.Arm.go_home()."""
    values = np.array([vs.HOME_JOINTS[n] for n in vs.HOME_JOINTS], dtype=np.float32)
    if rng is not None and noise > 0:
        arm_joints = [i for i, n in enumerate(vs.HOME_JOINTS) if n not in vs.ROBOT_CONFIG.gripper.joint_names]
        values[arm_joints] += rng.uniform(-noise, noise, size=len(arm_joints)).astype(np.float32)
    return values


def set_start_pose(arm: vs.Arm, values, settle_updates: int = 20) -> None:
    """Same steps as vla_sim.Arm.go_home(), with the joint values given instead of drawn.

    Lets replay_demos.py restore an episode's exact start pose.
    """
    names = arm.articulation.dof_names
    indices = [names.index(n) for n in vs.HOME_JOINTS]
    values = np.asarray(values, dtype=np.float32).reshape(1, -1)
    arm.articulation.set_dof_positions(values, dof_indices=indices)
    arm.articulation.set_dof_velocities(np.zeros((1, len(indices)), dtype=np.float32), dof_indices=indices)
    arm.articulation.set_dof_position_targets(values, dof_indices=indices)
    for _ in range(settle_updates):
        arm.app.update()
    arm.gripper_open = True
    arm.reset_controller()


def joints_dict(values) -> dict[str, float]:
    return {name: float(v) for name, v in zip(vs.HOME_JOINTS, np.asarray(values).ravel())}


def joints_array(joints: dict[str, float]) -> np.ndarray:
    return np.array([joints[name] for name in vs.HOME_JOINTS], dtype=np.float32)


def start_episode(simulation_app, arm: vs.Arm, sensor, layout: vs.Layout, placements: dict, joint_values,
                  first: bool) -> None:
    """Stop, move the objects, Play, set the start pose, wait for a camera image.

    Same order as collect_demos.py: layout while stopped, then Play, then the arm.
    """
    if not first:
        vs.stop_sim(simulation_app)
    layout.apply(placements)
    vs.play_sim(simulation_app, arm)
    set_start_pose(arm, joint_values)
    vs.wait_for_image(simulation_app, sensor)
    arm.reset_controller()


# ---------------------------------------------------------------- layout and success
def sample_task_layout(rng, base_xy, task: vt.Task, movable: list[str], layout: vs.Layout, regions, yaw_range):
    """Random layout for a task. Every block is placed at random. Returns (placements, pick path).

    For green, the two green blocks are given in random order, then the one nearer the robot base
    is picked, so neither green block is favoured.
    """
    first = vt.candidate_order(task, rng)[0]
    distractors = [p for p in movable if p != first]
    placements = vs.sample_layout(rng, base_xy, first, vt.TARGET, distractors, layout, regions, yaw_range)
    pick = vt.choose_pick(task, placements, base_xy)
    return placements, pick


def geometry(layout: vs.Layout, pick: str) -> dict:
    object_half = layout.size[pick][2] / 2.0
    return {
        "object_half": object_half,
        "table_z": layout.start[pick][0][2] - object_half,
        "target_top": layout.start[vt.TARGET][0][2] + layout.size[vt.TARGET][2] / 2.0,
    }


def blocks_on_target(task: vt.Task, placements: dict, layout: vs.Layout) -> dict[str, bool]:
    """For each candidate block of the task: is it resting on the plate? Uses vla_sim.on_target()."""
    tx, ty, _ = placements[vt.TARGET]
    result = {}
    for path in task.candidates:
        g = geometry(layout, path)
        position, _ = vs.object_pose(path)
        result[path] = vs.on_target(position, (tx, ty), g["target_top"], g["object_half"])
    return result


# ---------------------------------------------------------------- saving
def next_episode_index(folder: str) -> int:
    """One past the highest existing episode number, so no existing file is ever overwritten."""
    numbers = []
    for name in os.listdir(folder):
        if name.startswith("episode_") and name.endswith((".npz", ".npy")):
            try:
                numbers.append(int(name[8:13]))
            except ValueError:
                pass
    return max(numbers) + 1 if numbers else 0


def save_episode(folder: str, index: int, steps: list[dict], instruction: str, record: dict) -> str:
    """Write episode_XXXXX.npz (same keys as collect_demos.py) and layouts\\episode_XXXXX.json.

    finetune_local.py and check_demos.py read only the .npz, so the extra layout file changes nothing
    for training.
    """
    while os.path.exists(os.path.join(folder, f"episode_{index:05d}.npz")):
        index += 1
    path = os.path.join(folder, f"episode_{index:05d}.npz")
    np.savez_compressed(
        path,
        images=np.stack([s["image"] for s in steps]).astype(np.uint8),
        states=np.stack([s["state"] for s in steps]).astype(np.float32),
        actions=np.stack([s["action"] for s in steps]).astype(np.float32),
        instruction=np.array(instruction),
    )
    layouts = os.path.join(folder, "layouts")
    os.makedirs(layouts, exist_ok=True)
    record = dict(record, episode_file=os.path.basename(path))
    with open(os.path.join(layouts, f"episode_{index:05d}.json"), "w") as f:
        json.dump(record, f, indent=1)
    return path


def save_picture(image, path: str) -> None:
    try:
        from PIL import Image

        Image.fromarray(image).save(path)
    except ImportError:
        np.save(path.replace(".png", ".npy"), image)


def grasp_orientation_for(pick: str) -> np.ndarray:
    """Top-down grasp turned to line up with the block's faces (same rule for both experts)."""
    _, orientation = vs.object_pose(pick)
    yaw = va.to_rotation(orientation).as_euler("xyz")[2]
    return va.top_down_grasp(va.block_grasp_yaw(yaw), vs.TOP_DOWN_GRASP)

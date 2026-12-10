"""Action convention shared by data collection (collect_demos.py) and testing (eval_policy.py).

No Isaac Sim imports, so it can be unit-tested with plain Python.

One action has 7 numbers: [dx, dy, dz, droll, dpitch, dyaw, gripper]
  dx, dy, dz            Move of the panda_hand frame, in metres, in the robot base frame.
  droll, dpitch, dyaw   Rotation of the hand as extrinsic x-y-z Euler angles (radians), in the
                        robot base frame, applied on the left: R_target = R_delta * R_current.
  gripper               1 = open, 0 = close. Values >= 0.5 mean open.

apply_action() is the same math as openvla_isaac_scene_client.py, so a model trained on these
actions moves the arm the same way in both clients. Quaternions are WXYZ (Isaac Sim order).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

GRIPPER_THRESHOLD = 0.5


def to_rotation(q_wxyz) -> Rotation:
    w, x, y, z = np.asarray(q_wxyz, dtype=np.float64)
    return Rotation.from_quat([x, y, z, w])


def to_wxyz(rotation: Rotation) -> np.ndarray:
    x, y, z, w = rotation.as_quat()
    return np.array([w, x, y, z])


def apply_action(position, orientation_wxyz, base_orientation_wxyz, action):
    """Target hand pose for one action. Returns (position, orientation_wxyz, gripper_open)."""
    action = np.asarray(action, dtype=np.float64)
    base = to_rotation(base_orientation_wxyz)
    target_position = np.asarray(position, dtype=np.float64) + base.apply(action[:3])
    delta = base * Rotation.from_euler("xyz", action[3:6]) * base.inv()
    target_rotation = delta * to_rotation(orientation_wxyz)
    return target_position, to_wxyz(target_rotation), bool(action[6] >= GRIPPER_THRESHOLD)


def compute_action(position, orientation_wxyz, target_position, target_orientation_wxyz,
                   base_orientation_wxyz, gripper_open: bool) -> np.ndarray:
    """Inverse of apply_action: the action that moves the hand from one pose to the target pose."""
    base = to_rotation(base_orientation_wxyz)
    move = base.inv().apply(np.asarray(target_position, dtype=np.float64) - np.asarray(position, dtype=np.float64))
    delta_world = to_rotation(target_orientation_wxyz) * to_rotation(orientation_wxyz).inv()
    delta_base = base.inv() * delta_world * base
    rotation = delta_base.as_euler("xyz")
    return np.concatenate([move, rotation, [1.0 if gripper_open else 0.0]]).astype(np.float32)


def step_toward(position, orientation_wxyz, goal_position, goal_orientation_wxyz,
                max_translation: float, max_rotation: float):
    """A pose on the way to the goal, at most max_translation (m) and max_rotation (rad) away."""
    position = np.asarray(position, dtype=np.float64)
    move = np.asarray(goal_position, dtype=np.float64) - position
    distance = np.linalg.norm(move)
    if distance > max_translation:
        move *= max_translation / distance
    current = to_rotation(orientation_wxyz)
    turn = (to_rotation(goal_orientation_wxyz) * current.inv()).as_rotvec()
    angle = np.linalg.norm(turn)
    if angle > max_rotation:
        turn *= max_rotation / angle
    return position + move, to_wxyz(Rotation.from_rotvec(turn) * current)


def pose_error(position, orientation_wxyz, goal_position, goal_orientation_wxyz):
    """(distance in m, angle in rad) between two poses."""
    distance = float(np.linalg.norm(np.asarray(goal_position) - np.asarray(position)))
    angle = float(np.linalg.norm((to_rotation(goal_orientation_wxyz) * to_rotation(orientation_wxyz).inv()).as_rotvec()))
    return distance, angle


def grasp_to_hand(grasp_position, grasp_orientation_wxyz, hand_to_grasp_position, hand_to_grasp_orientation_wxyz):
    """Hand pose that puts the grasp point (between the fingertips) at the given pose.

    Same math as PickPlaceController._target() in Isaac Sim 6.2. For the Franka the grasp
    point is 0.1034 m along the hand's z axis.
    """
    grasp = to_rotation(grasp_orientation_wxyz)
    offset = to_rotation(hand_to_grasp_orientation_wxyz)
    hand_rotation = grasp * offset.inv()
    hand_position = np.asarray(grasp_position, dtype=np.float64) - hand_rotation.apply(hand_to_grasp_position)
    return hand_position, to_wxyz(hand_rotation)


def hand_to_grasp(hand_position, hand_orientation_wxyz, hand_to_grasp_position):
    """Grasp-point position for a given hand pose."""
    return np.asarray(hand_position, dtype=np.float64) + to_rotation(hand_orientation_wxyz).apply(hand_to_grasp_position)


def top_down_grasp(yaw: float, base_grasp_wxyz=(0.0, 1.0, 0.0, 0.0)) -> np.ndarray:
    """Top-down grasp orientation turned by yaw (rad) about the world z axis."""
    return to_wxyz(Rotation.from_euler("z", yaw) * to_rotation(base_grasp_wxyz))


def block_grasp_yaw(block_yaw: float) -> float:
    """Gripper yaw that lines the fingers up with a cube's faces, using the smallest turn.

    A cube looks the same every 90 degrees, so any yaw is reduced to the range -45..45 degrees.
    """
    return (block_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4


def hand_state(position, orientation_wxyz, base_position, base_orientation_wxyz, finger_positions) -> np.ndarray:
    """8 numbers saved with each image: hand x, y, z and roll, pitch, yaw in the base frame, plus 2 finger positions.

    Plain OpenVLA ignores this. It is kept for checks and for variants that use robot state.
    """
    base = to_rotation(base_orientation_wxyz)
    local_position = base.inv().apply(np.asarray(position, dtype=np.float64) - np.asarray(base_position, dtype=np.float64))
    local_rotation = (base.inv() * to_rotation(orientation_wxyz)).as_euler("xyz")
    return np.concatenate([local_position, local_rotation, np.asarray(finger_positions, dtype=np.float64)[:2]]).astype(np.float32)


def is_noop(action, previous_gripper, translation_eps: float = 1e-3, rotation_eps: float = 1e-2) -> bool:
    """True when the arm barely moves and the gripper command is unchanged. Such steps are not saved."""
    action = np.asarray(action)
    return (
        previous_gripper is not None
        and np.linalg.norm(action[:3]) < translation_eps
        and np.linalg.norm(action[3:6]) < rotation_eps
        and float(action[6]) == float(previous_gripper)
    )

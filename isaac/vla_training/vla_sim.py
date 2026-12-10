"""Isaac Sim 6.2 helpers shared by collect_demos.py and eval_policy.py.

Import this only after SimulationApp has started. The scene, robot, camera and control calls
are the ones used in openvla_isaac_scene_client.py, which already runs on this install.

How one action is executed (the same during collection and testing):
  1. Turn the 7-number action into a hand target with vla_actions.apply_action().
  2. Set the finger targets (open or closed).
  3. Let RMPflow track the hand target for 12 physics steps (0.2 s at 60 Hz, so 5 actions per second).
  4. If the gripper command changed, keep stepping until the fingers stop (0.2 to 0.75 s).
     This lets a grasp finish before the next image is taken, without pause steps in the data.
"""
from __future__ import annotations

import os
import sys

import numpy as np

import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.robot_motion.examples", True)

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import isaacsim.robot_motion.experimental.motion_generation as mg  # noqa: E402
import warp as wp  # noqa: E402
from isaacsim.core.experimental.prims import RigidPrim, XformPrim  # noqa: E402
from isaacsim.core.experimental.utils import backend as backend_utils  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.robot_motion.cumotion import RmpFlowController, load_cumotion_supported_robot  # noqa: E402
from isaacsim.robot_motion.examples.manipulation import ManipulationScenario, get_robot_config  # noqa: E402
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vla_actions as va  # noqa: E402

ROBOT = "franka"
ROBOT_CONFIG = get_robot_config(ROBOT)
PHYSICS_DT = 1.0 / 60.0
POLICY_HZ = 5
STEPS_PER_ACTION = int(round(1.0 / (PHYSICS_DT * POLICY_HZ)))  # 12
IMG_RES = (256, 256)
GRIPPER_MIN_SETTLE_STEPS = 12  # 0.2 s, the gripper dwell used by Isaac Sim's PickPlaceController
GRIPPER_MAX_SETTLE_STEPS = 45  # 0.75 s
GRIPPER_SETTLED_SPEED = 0.1  # m/s. The Franka asset keeps about 0.08 m/s finger speed at contact.
HAND_TO_GRASP_POSITION = np.asarray(ROBOT_CONFIG.tool.controller_to_grasp_position, dtype=np.float64)
HAND_TO_GRASP_ORIENTATION = np.asarray(ROBOT_CONFIG.tool.controller_to_grasp_orientation, dtype=np.float64)
TOP_DOWN_GRASP = np.asarray(ROBOT_CONFIG.grasp_orientation, dtype=np.float64)
HOME_JOINTS = dict(ROBOT_CONFIG.default_joint_positions)


# ---------------------------------------------------------------- scene
def open_scene(simulation_app, path: str):
    """Open the scene file, wait for referenced assets, and set 60 Hz CPU physics."""
    print(f"Opening scene: {path}")
    ok, _ = stage_utils.open_stage(path)
    if not ok:
        raise RuntimeError(f"Isaac Sim could not open {path}.")
    for _ in range(3000):  # the robot asset may download from NVIDIA's server
        simulation_app.update()
        if not stage_utils.is_stage_loading():
            break
    for _ in range(10):
        simulation_app.update()
    stage = stage_utils.get_current_stage(backend="usd")
    scene_prims = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
    if SimulationManager.get_physics_scenes() or not scene_prims:
        SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
    else:
        for prim in scene_prims:
            PhysxSchema.PhysxSceneAPI.Apply(prim).CreateTimeStepsPerSecondAttr().Set(int(round(1.0 / PHYSICS_DT)))
        SimulationManager.set_device("cpu")
    return stage


def is_under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def find_robot_path(stage) -> str:
    measurement = ROBOT_CONFIG.tool.measurement_prim_path  # "panda_hand"
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            continue
        current = prim
        while current and current.IsValid() and str(current.GetPath()) != "/":
            path = str(current.GetPath())
            if stage.GetPrimAtPath(f"{path}/{measurement}").IsValid():
                return path
            current = current.GetParent()
    raise RuntimeError("No Franka found in the scene. Pass --robot-path.")


def find_camera(stage, robot_path: str) -> str:
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if prim.IsA(UsdGeom.Camera) and not path.startswith("/OmniverseKit") and not is_under(path, robot_path):
            return path
    raise RuntimeError("The scene has no camera. Add one, or pass --camera-path.")


def find_movable_objects(stage, robot_path: str) -> list[str]:
    """Dynamic rigid bodies other than the robot."""
    movable = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if is_under(path, robot_path) or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        body = UsdPhysics.RigidBodyAPI(prim)
        if body.GetRigidBodyEnabledAttr().Get() is not False and not body.GetKinematicEnabledAttr().Get():
            movable.append(path)
    return movable


def require_prim(stage, path: str, what: str) -> None:
    if not stage.GetPrimAtPath(path).IsValid():
        tops = [str(p.GetPath()) for p in stage.Traverse() if str(p.GetPath()).count("/") <= 3][:60]
        raise RuntimeError(f"No {what} at {path}. Prims in the scene:\n  " + "\n  ".join(tops))


def local_size(stage, path: str) -> np.ndarray:
    """Size (x, y, z) of a prim's own bounding box, before its rotation and position are applied."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeUntransformedBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.asarray(box.GetSize(), dtype=np.float64)


def make_camera(camera_path: str) -> CameraSensor:
    rtx_camera = RtxCamera(camera_path, tick_rate=30.0, reset_xform_op_properties=False)
    return CameraSensor(rtx_camera, resolution=IMG_RES, annotators=["rgb"])


def read_image(sensor: CameraSensor):
    rgb, _ = sensor.get_data("rgb")
    if rgb is None:
        return None
    image = rgb.numpy() if hasattr(rgb, "numpy") else np.asarray(rgb)
    if image.ndim != 3 or image.size == 0:
        return None
    return np.ascontiguousarray(image[..., :3]).astype(np.uint8)


def wait_for_image(simulation_app, sensor: CameraSensor, max_updates: int = 300):
    image = None
    for _ in range(max_updates):
        simulation_app.update()
        image = read_image(sensor)
        if image is not None and image.any():
            return image
    raise RuntimeError("Camera produced no image.")


# ---------------------------------------------------------------- layout
class Layout:
    """Moves objects while the simulation is stopped. Play then starts physics from the new layout.

    Moving objects only while stopped avoids teleporting rigid bodies and static colliders
    (the plate) during physics. Nothing is saved to the scene file.
    """

    def __init__(self, stage, paths: list[str]):
        self.paths = list(paths)
        self.size = {path: local_size(stage, path) for path in self.paths}
        with backend_utils.use_backend("usd", raise_on_fallback=True):
            # Rewrites each prim's transform as translate + orient so poses can be set directly.
            self.prims = {path: XformPrim(path, reset_xform_op_properties=True) for path in self.paths}
            self.start = {}
            for path, prim in self.prims.items():
                position, orientation = prim.get_world_poses()
                self.start[path] = (position.numpy()[0].astype(np.float64), orientation.numpy()[0].astype(np.float64))

    def footprint_radius(self, path: str, round_shape: bool = False) -> float:
        sx, sy = self.size[path][:2]
        return 0.5 * max(sx, sy) if round_shape else 0.5 * float(np.hypot(sx, sy))

    def apply(self, placements: dict[str, tuple[float, float, float]]) -> None:
        """placements: path -> (x, y, yaw). Height, roll and pitch stay as in the scene file."""
        with backend_utils.use_backend("usd", raise_on_fallback=True):
            for path, (x, y, yaw) in placements.items():
                position, orientation = self.start[path]
                tilt = va.to_rotation(orientation)
                _, _, start_yaw = tilt.as_euler("xyz")
                rotation = va.Rotation.from_euler("z", yaw - start_yaw) * tilt
                self.prims[path].set_world_poses(
                    positions=np.array([[x, y, position[2]]]),
                    orientations=va.to_wxyz(rotation).reshape(1, 4),
                )


def sample_layout(rng, base_xy, pick, target, distractors, layout: Layout, regions, yaw_range, gap=0.02,
                  tries=2000):
    """Random non-overlapping (x, y, yaw) for the target, the pick object and the distractors."""
    order = [(target, regions["target"], True)] + [(pick, regions["object"], False)]
    order += [(path, regions["object"], False) for path in distractors]
    for _ in range(tries):
        placed, ok = {}, True
        for path, (xr, yr), round_shape in order:
            radius = layout.footprint_radius(path, round_shape)
            for _ in range(100):
                x = base_xy[0] + rng.uniform(*xr)
                y = base_xy[1] + rng.uniform(*yr)
                clear = all(
                    np.hypot(x - px, y - py) >= radius + layout.footprint_radius(other, other == target) + gap
                    for other, (px, py, _) in placed.items()
                )
                if clear:
                    yaw = 0.0 if round_shape else rng.uniform(-yaw_range, yaw_range)
                    if path in distractors:
                        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
                    placed[path] = (x, y, yaw)
                    break
            else:
                ok = False
                break
        if ok:
            return placed
    raise RuntimeError("Could not place all objects without overlap. Widen the regions or use fewer distractors.")


# ---------------------------------------------------------------- robot
class Arm:
    """Franka control with the same calls as openvla_isaac_scene_client.py."""

    def __init__(self, simulation_app, stage, robot_path: str, allowed_contacts: list[str]):
        self.app = simulation_app
        self.scenario = ManipulationScenario(ROBOT, robot_prim_path=robot_path)
        self.scenario.bind_existing_robot()
        self.scenario.initialize_world_binding(exclude_prim_paths=tuple(allowed_contacts))
        self.tool_frame = ROBOT_CONFIG.tool.controller_frame  # "panda_hand"
        self.controller = RmpFlowController(
            cumotion_robot=load_cumotion_supported_robot(ROBOT),
            cumotion_world_interface=self.scenario.world_interface,
            robot_joint_space=self.scenario.joint_space,
            robot_site_space=self.scenario.site_space,
            tool_frame=self.tool_frame,
        )
        self.gripper = ROBOT_CONFIG.gripper
        self.finger_indices = [self.scenario.articulation.dof_names.index(n) for n in self.gripper.joint_names]
        self.controller_time = 0.0
        self.setpoint = None
        self.gripper_open = True
        self.interrupted = False

    @property
    def articulation(self):
        return self.scenario.articulation

    def rebind_if_needed(self) -> None:
        if not self.articulation.is_physics_tensor_entity_valid():
            self.scenario.bind_existing_robot()

    def go_home(self, rng=None, noise: float = 0.0, settle_updates: int = 20) -> None:
        """Put the arm in Isaac Sim's default Franka pose (optionally jittered) with the gripper open."""
        names = self.articulation.dof_names
        indices = [names.index(n) for n in HOME_JOINTS]
        values = np.array([HOME_JOINTS[n] for n in HOME_JOINTS], dtype=np.float32)
        if rng is not None and noise > 0:
            arm = [i for i, n in enumerate(HOME_JOINTS) if n not in self.gripper.joint_names]
            values[arm] += rng.uniform(-noise, noise, size=len(arm)).astype(np.float32)
        self.articulation.set_dof_positions(values.reshape(1, -1), dof_indices=indices)
        self.articulation.set_dof_velocities(np.zeros((1, len(indices)), dtype=np.float32), dof_indices=indices)
        self.articulation.set_dof_position_targets(values.reshape(1, -1), dof_indices=indices)
        for _ in range(settle_updates):
            self.app.update()
        self.gripper_open = True
        self.reset_controller()

    def reset_controller(self) -> None:
        position, orientation = self.scenario.read_tool_pose()
        self.setpoint = make_tool_setpoint(self.tool_frame, position[0], orientation[0])
        self.controller_time = 0.0
        if not self.controller.reset(self.scenario.read_robot_state(), self.setpoint, t=self.controller_time):
            raise RuntimeError("RmpFlowController reset failed.")

    def hand_pose(self):
        position, orientation = self.scenario.read_tool_pose()
        return position[0].astype(np.float64), orientation[0].astype(np.float64)

    def base_pose(self):
        positions, orientations = self.articulation.get_world_poses()
        return positions.numpy()[0].astype(np.float64), orientations.numpy()[0].astype(np.float64)

    def finger_positions(self) -> np.ndarray:
        return self.articulation.get_dof_positions(dof_indices=self.finger_indices).numpy()[0]

    def finger_speeds(self) -> np.ndarray:
        return self.articulation.get_dof_velocities(dof_indices=self.finger_indices).numpy()[0]

    def _physics_step(self) -> bool:
        if not self.app.is_running():
            self.interrupted = True
            return False
        self.app.update()
        if not (app_utils.is_playing() and SimulationManager.is_simulating()):
            self.interrupted = True
            return False
        self.controller_time += PHYSICS_DT
        self.scenario.sync_world()
        desired = self.controller.forward(self.scenario.read_robot_state(), self.setpoint, self.controller_time)
        if desired is None:
            raise RuntimeError("RmpFlowController returned no command.")
        self.scenario.apply_robot_state(desired)
        return True

    def execute(self, action) -> bool:
        """Run one 7-number action. Returns False if the window closed or the simulation stopped."""
        position, orientation = self.hand_pose()
        _, base_orientation = self.base_pose()
        target_position, target_orientation, want_open = va.apply_action(position, orientation, base_orientation, action)
        self.setpoint = make_tool_setpoint(self.tool_frame, target_position, target_orientation)
        fingers = self.gripper.open_positions if want_open else self.gripper.closed_positions
        self.articulation.set_dof_position_targets(list(fingers), dof_indices=self.finger_indices)
        for _ in range(STEPS_PER_ACTION):
            if not self._physics_step():
                return False
        if want_open != self.gripper_open:
            for k in range(GRIPPER_MAX_SETTLE_STEPS):
                if k >= GRIPPER_MIN_SETTLE_STEPS and np.max(np.abs(self.finger_speeds())) < GRIPPER_SETTLED_SPEED:
                    break
                if not self._physics_step():
                    return False
        self.gripper_open = want_open
        return True

    def hold(self, updates: int) -> bool:
        """Keep tracking the current target for a number of physics steps."""
        for _ in range(updates):
            if not self._physics_step():
                return False
        return True


def make_tool_setpoint(tool_frame: str, position, orientation_wxyz) -> mg.RobotState:
    return mg.RobotState(
        sites=mg.SpatialState.from_name(
            spatial_space=[tool_frame],
            positions=([tool_frame], wp.array(np.reshape(position, (1, 3)), dtype=wp.float32, device="cpu")),
            orientations=(
                [tool_frame],
                wp.array(np.reshape(orientation_wxyz, (1, 4)), dtype=wp.float32, device="cpu"),
            ),
        )
    )


def stop_sim(simulation_app) -> None:
    """Stop. Isaac Sim restores the state saved at the last Play, as the R key does in the client."""
    app_utils.stop()
    for _ in range(2):
        simulation_app.update()


def play_sim(simulation_app, arm: Arm) -> None:
    app_utils.play()
    for _ in range(2):
        simulation_app.update()
    arm.rebind_if_needed()
    _tracked.clear()


_tracked: dict[str, RigidPrim] = {}


def object_pose(path: str):
    """World position and WXYZ orientation of a rigid body while the simulation runs."""
    if path not in _tracked:
        _tracked[path] = RigidPrim(path)
    position, orientation = _tracked[path].get_world_poses()
    return position.numpy()[0].astype(np.float64), orientation.numpy()[0].astype(np.float64)


def on_target(object_position, target_position, target_top_z, object_half_height,
              xy_tolerance=0.05, z_tolerance=0.02) -> bool:
    """True when the object sits on the target: centred within xy_tolerance and resting on its top."""
    xy_error = np.linalg.norm(np.asarray(object_position[:2]) - np.asarray(target_position[:2]))
    z_error = abs(object_position[2] - object_half_height - target_top_z)
    return bool(xy_error <= xy_tolerance and z_error <= z_tolerance)

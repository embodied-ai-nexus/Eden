"""Shared base config and splat-scene helpers for Polaris tasks."""

from __future__ import annotations

import copy

import numpy as np
from pydantic import Field

import eden as en
from eden.managers.terms.actions.binary_actions import BinaryJointController
from eden.managers.terms.actions.task_space_actions import DifferentialIKController
from eden.options.camera import CameraOptions, CamerasOptions
from eden.options.entities import PlaneOptions, RobotOptions, SceneOptions
from eden.options.envs import EnvOptions
from eden.options.managers.actions import ActionManagerOptions
from eden.options.materials import RigidMaterialOptions
from eden.options.renderer import LuxRendererOptions
from eden.options.robots import ManipulatorOptions
from eden.options.robots.composite.droid import _droid_gripper
from eden.options.splat import PCDOptions, SplatOptions
from eden.utils.configs import EdenConfig, EdenRLConfig


def make_polaris_splat(
    *,
    path: str,
    scale: float = 1.0,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    shadow_strength: float = 0.4,
    shadow_radius: float = 3.0,
    shadow_samples: int = 4,
    composite: str = "background",
) -> SplatOptions:
    """Construct a Polaris-style ``SplatOptions`` with the eden_polaris PCD dataset.

    Per-task knobs (``path`` / ``scale`` / ``pos`` / ``quat``) are forwarded to the inner
    :class:`PCDOptions`, with ``hides=["plane"]`` and ``composite="background"`` so the splat
    stands in visually for the collision table plane while keeping tabletop meshes cleanly in front
    even when the scanned splat table drifts slightly above ``z = 0``.
    """
    return SplatOptions(
        background=PCDOptions(
            path=path,
            dataset="eden_polaris",
            assets_subdir="polaris",
            scale=scale,
            pos=pos,
            quat=quat,
            hides=["plane"],
            shadow_strength=shadow_strength,
            shadow_radius=shadow_radius,
            shadow_samples=shadow_samples,
            composite=composite,
        ),
    )


# Arm home pose calibrated to the Polaris splat scenes/cameras (distinct from the
# manipulation Droid's grasp-ready home in eden.options.robots.composite.droid).
_POLARIS_FRANKA_HOME = {
    "joint1": 0.0,
    "joint2": -1 / 5 * np.pi,
    "joint3": 0.0,
    "joint4": -4 / 5 * np.pi,
    "joint5": 0.0,
    "joint6": 3 / 5 * np.pi,
    "joint7": 0,
}


def _polaris_arm() -> RobotOptions:
    return en.robots.FrankaEmikaPandaNoHand(
        default_dofs_pos=dict(_POLARIS_FRANKA_HOME),
        material=RigidMaterialOptions(gravity_compensation=1.0),
    )


def _polaris_gripper() -> RobotOptions:
    gripper = _droid_gripper()
    # Contact patch radius [m] resisting an object's twist in the grasp (``enable_torsional_friction``): without
    # it a scissor pinched across its middle pivots about the line between the pads and slips out once lifted.
    gripper.default_geoms_friction_torsional = {".*pad": 0.02}
    return gripper


class PolarisDroid(ManipulatorOptions):
    """Franka arm + Robotiq 2F85 for the Polaris splat scenes.

    Differs from :class:`eden.options.robots.Droid` in the arm home pose (calibrated to the
    splat cameras) and the pads' torsional friction; the gripper is otherwise Droid's pad-only
    ``_droid_gripper`` (a full-collision gripper penetrates mesh objects and ejects them on contact).
    """

    arm: RobotOptions = Field(default_factory=_polaris_arm)
    gripper: RobotOptions = Field(default_factory=_polaris_gripper)
    ee_link: str = "attachment"


class DroidSceneOptions(SceneOptions):
    # Declarative scene (no builder __init__) so a saved config round-trips through validated load.
    plane: PlaneOptions = PlaneOptions(is_support_enabled=True)

    # One composite (arm + welded gripper): it expands into the ``robot``/``gripper`` entities
    # welded at ``attachment`` during env build, and round-trips through the config as a PolarisDroid.
    robot: PolarisDroid = Field(default_factory=PolarisDroid)


# EdenConfig (non-RL) routes `env_class_for_config` to EnvBase, which renders `splat_options`
# natively through Lux: these are single-env teleop/inference scenes with no RL managers.
class DroidBaseConfig(EdenConfig):
    env_options: EnvOptions = EnvOptions(
        # Grasp regime (see examples/recipes/collision/robotiq_2f85_grasp.py): substep dt
        # 0.001 keeps the 2F85's tuned 0.002 solref off Genesis's 2*substep_dt clamp.
        # No global constraint_timeconst -- it ejects mesh objects on contact; object-side
        # grip stiffness lives on each object's default_geoms_sol_params instead.
        sim_dt=0.004,
        sim_substeps=4,
        decimation=5,
        num_envs=1,
        episode_length_s=30,
        noslip_iterations=5,
        # The pads' twist resistance (see ``_polaris_gripper``), as on SIMPLER's WidowX.
        enable_torsional_friction=True,
    )

    scene_options: DroidSceneOptions = DroidSceneOptions()

    # Physically based shading lit directly by a Splat-to-IBL probe baked from the room capture
    # (EnvironmentMaps.from_splats) plus an auto-estimated key light (Lighting.from_env_map).
    renderer_options: LuxRendererOptions = LuxRendererOptions(
        look="demo",
        env_map="splats",
        splat_ibl_origin=(0.4, 0.0, 0.3),
        samples=2,
        denoise=True,
    )

    cameras_options: CamerasOptions = CamerasOptions(
        external_camera=CameraOptions(
            # NOTE camera resolution=(1280, 720)
            cam_intrinsic=np.array(
                [
                    [1280 * 1.0476 / 2.5452, 0.0, 1280 / 2],
                    [0.0, 720 * 1.0476 / 1.4721, 720 / 2],
                    [0.0, 0.0, 1.0],
                ]
            ),
            cam_pos=(-0.01, -0.33, 0.48),
            cam_lookat=(0.716, 0.122, -0.035),  # TODO: check this
            cam_up=(0.432, 0.2774, 0.8552),  # TODO: check this
        ),
        wrist_camera=CameraOptions(
            # NOTE camera resolution=(1280, 720)
            cam_intrinsic=np.array(
                [
                    [1280 * 2.8 / 5.376, 0.0, 1280 / 2],
                    [0.0, 720 * 2.8 / 3.024, 720 / 2],
                    [0.0, 0.0, 1.0],
                ]
            ),
            attach_entity_name="robot",
            attach_link_name="attachment",
            # attach_offset=(0.011, -0.031, -0.074),
            attach_offset=(0.07, -0.031, -0.074),
            attach_quat=(0.0, 0.7071067811865475, 0.7071067811865476, 0.0),
        ),
    )

    action_options: ActionManagerOptions = ActionManagerOptions(
        ee_controller=DifferentialIKController.configure(
            entity_name="robot",
            ee_link_name="attachment",
            dofs_name=[
                "joint1",
                "joint2",
                "joint3",
                "joint4",
                "joint5",
                "joint6",
                "joint7",
            ],
            position_scale=0.5,
            orientation_scale=0.5,
        ),
        gripper_controller=BinaryJointController.configure(
            entity_name="gripper",
            dofs_name=[
                "left_driver_joint",
                "right_driver_joint",
            ],
            open_action={"left_driver_joint": 0.0, "right_driver_joint": 0.0},
            close_action={"left_driver_joint": 0.8, "right_driver_joint": 0.8},
        ),
    )


def droid_field(cls: type, field: str):
    """Deep-copy a field default off a Droid task class (scene/cameras/actions are shared).

    ``copy.deepcopy`` — not pydantic ``model_copy(deep=True)`` — because ``ConfigurableOptions``
    defines ``__deepcopy__(self, memo)`` with no default, which ``model_copy`` calls with no memo.
    """
    return copy.deepcopy(cls.model_fields[field].default)


def polaris_splat(base_cls: type) -> SplatOptions:
    """Copy a single-env Polaris task's :class:`SplatOptions` for its batched RL counterpart.

    Reuses the single-env task's ``SplatOptions`` verbatim (PCDs, pose, scale, hides, composite,
    shadows, and splat settings already resolved), so a batched task never re-specifies them.
    """
    return copy.deepcopy(base_cls.model_fields["splat_options"].default)


class DroidBatchBaseConfig(EdenRLConfig):
    """Batched RL-surfaced counterpart of :class:`DroidBaseConfig`, rendered natively by Lux.

    ``EdenRLConfig`` (-> ``RLEnvBase``) carries the full RL surface; it reuses ``DroidBaseConfig``'s
    robot, cameras, and action space with Lux's default batched renderer and native Gaussian-splat
    support. Subclasses set ``scene_options`` and ``splat_options`` (and ``language_instructions``),
    typically copied from the matching single-env task via :func:`droid_field` /
    :func:`polaris_splat`.

    The reward/termination/etc. managers are intentionally empty for now: the batched setup is
    RL-*training* scaffolding, and the reward/termination terms are coming. Until then these tasks
    render batched but train against nothing — RL-typed on purpose.
    """

    env_options: EnvOptions = Field(
        default_factory=lambda: droid_field(DroidBaseConfig, "env_options").model_copy(update={"num_envs": 4})
    )
    renderer_options: LuxRendererOptions = Field(
        default_factory=lambda: droid_field(DroidBaseConfig, "renderer_options")
    )
    cameras_options: CamerasOptions = Field(default_factory=lambda: droid_field(DroidBaseConfig, "cameras_options"))
    action_options: ActionManagerOptions = Field(default_factory=lambda: droid_field(DroidBaseConfig, "action_options"))

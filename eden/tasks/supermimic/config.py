"""SuperMimic: whole-body motion tracking on the Unitree G1 or the LimX Oli, trained through a differentiable world model.

The environment is the BeyondMimic tracking task as SuperMimic configures it: the pelvis as the anchor, no pushes,
no self-collision penalty, a joint-limit weight of -2, foot friction, torso centre-of-mass and encoder-bias
randomization fixed per env, and episodes truncated at the end of each reference clip. The learner is
:class:`~eden.learning.wrappers.rsl_rl.supermimic.SuperMimicRunnerOptions`.

``supermimic`` trains the G1; ``supermimic_oli`` trains the Oli on a local BONES-SEED Oli split with the same recipe,
the robot set up as the Any2Any authors' Oli model (``OLI_31DOF_CFG``).
"""

from __future__ import annotations

from typing import Annotated, Literal

import eden as en
from eden import actions, events, observations, rewards, terminations
from eden.constants import ReferenceSource
from eden.datasets import LAFAN1RootJointsG1Dataset, SEEDRootJointsG1Dataset, SEEDRootJointsOliDataset
from eden.learning.wrappers.rsl_rl.supermimic import PolicyOptions, SuperMimicRunnerOptions
from eden.learning.wrappers.rsl_rl.supermimic.motion import SuperMimicMotion
from eden.learning.wrappers.rsl_rl.supermimic.terms import DofsPosBiased, ReferenceClipEnd, RootJointState
from eden.managers.terms.events.motion import ReferenceStateInitialization
from eden.managers.terms.rewards.tracking import (
    MotionGlobalBodyAngularVelocityErrorExp,
    MotionGlobalBodyLinearVelocityErrorExp,
    MotionRelativeBodyOrientationErrorExp,
    MotionRelativeBodyPositionErrorExp,
    motion_link_orientation_tracking_exp,
    motion_link_position_tracking_exp,
)
from eden.managers.terms.terminations.tracking import bad_anchor_ori, bad_anchor_pos_z_only
from eden.options import CudaGraphOptions, ObservationGroupOptions
from eden.options.entities import PlaneOptions
from eden.options.managers.motions import MotionManagerOptions
from eden.options.robots.limx_oli import Oli
from eden.options.robots.unitree_g1 import G1_ACTION_SCALE, G1Dofs29
from eden.tasks import TASK_REGISTRY
from eden.tasks.registry import TaskMod
from eden.terms import DoneTerm, ObsTerm, RewardTerm
from eden.utils.configs import (
    ActionManagerOptions,
    EdenMimicConfig,
    EnvOptions,
    EventManagerOptions,
    ObservationManagerOptions,
    RewardManagerOptions,
    SceneOptions,
    TerminationManagerOptions,
)

#: mjlab's ``KNEES_BENT_KEYFRAME``: the default pose, which is the action offset.
KNEES_BENT_DOFS_POS: dict[str, float] = {
    "*_hip_pitch_joint": -0.312,
    "*_hip_roll_joint": 0.0,
    "*_hip_yaw_joint": 0.0,
    "*_knee_joint": 0.669,
    "*_ankle_pitch_joint": -0.363,
    "*_ankle_roll_joint": 0.0,
    "waist_*_joint": 0.0,
    "*_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "*_shoulder_yaw_joint": 0.0,
    "*_elbow_joint": 0.6,
    "*_wrist_*_joint": 0.0,
}

TRACKED_LINKS: list[str] = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]
ANCHOR_LINK = "pelvis"

_G1 = G1Dofs29(default_dofs_pos=KNEES_BENT_DOFS_POS, default_root_pos=(0.0, 0.0, 0.76))

_DATASETS = {"lafan1": LAFAN1RootJointsG1Dataset, "bones_seed": SEEDRootJointsG1Dataset}


# ---- LimX Oli, as Any2Any (arXiv 2605.23733) trains SONIC on it ----
# ``OLI_31DOF_CFG`` of github.com/Ming827/any2any_sonic2Oli (envs/manager_env/robots/oli.py): its init_state, and per
# actuator group its stiffness, damping, armature and effort_limit_sim; its velocity_limit_sim (IsaacLab-only) has no
# Eden counterpart. The gains are LimX's shipped ones (Eden's ``Oli`` within rounding); the ankle/waist armature is
# about twice Eden's, and the effort limits are the simulator limits of that file, not the 42 N*m rating Eden's
# actuator specs carry for ankle, waist and arms.
_OLI_GROUPS: dict[str, tuple[str, ...]] = {
    "legs": ("*_hip_*_joint", "*_knee_joint"),
    "feet": ("*_ankle_*_joint",),
    "waist": ("waist_*_joint",),
    "arms": ("*_shoulder_*_joint", "*_elbow_joint"),
    "head_wrist": ("head_*_joint", "*_wrist_*_joint"),
}
#: (stiffness, damping, armature, effort_limit_sim) per group of ``OLI_31DOF_CFG.actuators``.
_OLI_ACTUATORS: dict[str, tuple[float, float, float, float]] = {
    "legs": (139.41, 17.75, 0.14125, 139.0),
    "feet": (93.65, 11.92, 0.1845504, 93.0),
    "waist": (93.65, 11.92, 0.1845504, 93.0),
    "arms": (87.51, 11.14, 0.0886706, 87.0),
    "head_wrist": (15.12, 1.93, 0.0153218, 15.0),
}
#: ``OLI_ACTION_SCALE`` of the same file, hard-coded there. These are 0.25 * effort / stiffness with the rated
#: efforts 140, 42, 42 and 19 N*m, not with the effort_limit_sim values above.
OLI_SONIC_ACTION_SCALE: dict[str, float] = {
    "*_hip_*_joint": 0.2511,
    "*_knee_joint": 0.2511,
    "*_ankle_*_joint": 0.1121,
    "waist_*_joint": 0.1121,
    "head_*_joint": 0.3141,
    "*_shoulder_*_joint": 0.1200,
    "*_elbow_joint": 0.1200,
    "*_wrist_*_joint": 0.3141,
}
#: ``OLI_31DOF_CFG.init_state.joint_pos``: the default pose, which is the action offset.
OLI_SONIC_DOFS_POS: dict[str, float] = {
    "*_hip_pitch_joint": -0.15,
    "*_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": -0.05,
    "right_hip_yaw_joint": 0.05,
    "*_knee_joint": 0.28,
    "*_ankle_pitch_joint": -0.16,
    "*_ankle_roll_joint": 0.0,
    "waist_*_joint": 0.0,
    "head_*_joint": 0.0,
    "*_shoulder_pitch_joint": -0.063,
    "left_shoulder_roll_joint": 0.206,
    "right_shoulder_roll_joint": -0.206,
    "left_shoulder_yaw_joint": -0.297,
    "right_shoulder_yaw_joint": 0.297,
    "*_elbow_joint": -0.086,
    "*_wrist_*_joint": 0.0,
}


def _per_group(column: int) -> dict[str, float]:
    return {pattern: _OLI_ACTUATORS[group][column] for group, patterns in _OLI_GROUPS.items() for pattern in patterns}


_OLI = Oli(
    default_root_pos=(0.0, 0.0, 0.92),
    default_dofs_pos=OLI_SONIC_DOFS_POS,
    default_dofs_kp=_per_group(0),
    default_dofs_kd=_per_group(1),
    default_dofs_armature=_per_group(2),
    default_dofs_force_limits=_per_group(3),
)

#: The G1's ``TRACKED_LINKS`` on the Oli: ``base_link`` for the pelvis, ``waist_pitch_link`` (parent of the shoulders
#: and head) for the torso, and ``*_wrist_roll_link``, the last link of Oli's yaw-pitch-roll wrist, for the G1's
#: ``*_wrist_yaw_link``.
OLI_TRACKED_LINKS: list[str] = [
    "base_link",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "waist_pitch_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_roll_link",
]
OLI_ANCHOR_LINK = "base_link"
#: Proprioception frames the Oli actor reads, as the SuperMimic paper deploys (Table A.1).
OLI_HISTORY_LENGTH = 10


class SuperMimicDataMod(TaskMod):
    """Select the motion library: LAFAN1 or BONES-SEED, each retargeted to the G1.

    ``eden train --task supermimic --dataset bones_seed --raw_data_path /data/bones_seed/g1/csv
    --processed_data_path /data/bones_seed_g1.pt --clip_list bones_seed_clips.txt``
    """

    #: Dataset class per ``--dataset`` value, the robot's key in the motion term, the robot and its tracked links.
    _datasets: dict = _DATASETS
    _motion_key: str = "g1"
    _robot = _G1
    _tracked_links: list[str] = TRACKED_LINKS

    def __init__(
        self,
        dataset: Annotated[
            Literal["lafan1", "bones_seed"],
            "Motion library. LAFAN1 downloads on first use; BONES-SEED is gated on HuggingFace.",
        ] = "lafan1",
        raw_data_path: Annotated[str | None, "Directory of the library's CSV clips; omit to download it."] = None,
        processed_data_path: Annotated[
            str | None, "Cache of the prepared library (.pt); written on first use, read afterwards."
        ] = None,
        clip_list: Annotated[
            str | None,
            "A .json/.yaml list of clip paths relative to raw_data_path (or a {motions: [...]} mapping); omit for all.",
        ] = None,
    ):
        self.dataset = dataset
        self.raw_data_path = raw_data_path
        self.processed_data_path = processed_data_path
        self.clip_list = clip_list

    def apply(self, config: SuperMimicConfig) -> SuperMimicConfig:
        for flag in ("raw_data_path", "processed_data_path", "clip_list"):
            value = getattr(self, flag)
            if value is not None and not value.strip():
                raise ValueError(f"--{flag} was given an empty path. Omit the flag or pass a real path.")
        dataset_options = self._datasets[self.dataset].configure(
            raw_data_path=self.raw_data_path,
            processed_data_path=self.processed_data_path,
            include_list_file=self.clip_list,
            target_framerate=1.0 / (config.env_options.sim_dt * config.env_options.decimation),
        )
        config.motion_options = MotionManagerOptions(
            num_frames=2,
            data_start_from="current_time",
            frame_interval_s_range=(0.02, 0.02),
            default=SuperMimicMotion.configure(
                dataset_options=dataset_options,
                entities_map={"robot": self._motion_key},
                target_dofs_name={self._motion_key: self._robot.dofs_name},
                target_links_name={self._motion_key: self._tracked_links},
            ),
        )
        return config


class SuperMimicOliDataMod(SuperMimicDataMod):
    """Select the Oli motion library: a local BONES-SEED split retargeted to the Oli (no download exists).

    ``eden train --task supermimic_oli --raw_data_path /data/bones_seed_oli/oli/csv
    --processed_data_path /data/bones_seed_oli.pt --clip_list bones_seed_clips.json``
    """

    _datasets: dict = {"bones_seed": SEEDRootJointsOliDataset}
    _motion_key: str = "oli"
    _robot = _OLI
    _tracked_links: list[str] = OLI_TRACKED_LINKS

    def __init__(
        self,
        dataset: Annotated[Literal["bones_seed"], "Motion library: BONES-SEED retargeted to the Oli."] = "bones_seed",
        raw_data_path: Annotated[
            str | None, "Directory of the Oli split's CSV clips (oli/csv/<date>/<clip>.csv)."
        ] = None,
        processed_data_path: Annotated[
            str | None, "Cache of the prepared library (.pt); written on first use, read afterwards."
        ] = None,
        clip_list: Annotated[
            str | None,
            "A .json/.yaml list of clip paths relative to raw_data_path (or a {motions: [...]} mapping); omit for all.",
        ] = None,
    ):
        super().__init__(dataset, raw_data_path, processed_data_path, clip_list)

    def apply(self, config: SuperMimicOliConfig) -> SuperMimicOliConfig:
        if self.raw_data_path is None and self.processed_data_path is None:
            raise ValueError(
                "supermimic_oli has no downloadable library: pass --raw_data_path <dir of the Oli split's "
                "oli/csv/<date>/<clip>.csv> (and --processed_data_path <cache.pt> to keep the prepared library), or "
                "--processed_data_path of a cache prepared before."
            )
        return super().apply(config)


def _tracked(name: str) -> dict:
    return {"entity_name": "robot", "links_name": [name]}


def _scene(robot) -> SceneOptions:
    return en.scenes.Empty(robot=robot, plane=PlaneOptions(default_geoms_friction={"*": 0.01}))


def _rewards(anchor: str, links: list[str]) -> RewardManagerOptions:
    return RewardManagerOptions(
        motion_global_root_pos=RewardTerm.configure(
            func=motion_link_position_tracking_exp, weight=0.5, params={**_tracked(anchor), "std": 0.3}
        ),
        motion_global_root_ori=RewardTerm.configure(
            func=motion_link_orientation_tracking_exp, weight=0.5, params={**_tracked(anchor), "std": 0.4}
        ),
        motion_body_pos=MotionRelativeBodyPositionErrorExp.configure(
            weight=1.0, entity_name="robot", anchor_link_name=anchor, links_name=links, std=0.3
        ),
        motion_body_ori=MotionRelativeBodyOrientationErrorExp.configure(
            weight=1.0, entity_name="robot", anchor_link_name=anchor, links_name=links, std=0.4
        ),
        motion_body_lin_vel=MotionGlobalBodyLinearVelocityErrorExp.configure(
            weight=1.0, entity_name="robot", links_name=links, std=1.0
        ),
        motion_body_ang_vel=MotionGlobalBodyAngularVelocityErrorExp.configure(
            weight=1.0, entity_name="robot", links_name=links, std=3.14
        ),
        action_rate_l2=RewardTerm.configure(func=rewards.action_rate_l2, weight=-0.1),
        joint_limit=RewardTerm.configure(func=rewards.dofs_pos_limits, weight=-2.0, params={"entity_name": "robot"}),
    )


def _terminations(anchor: str) -> TerminationManagerOptions:
    return TerminationManagerOptions(
        time_out=DoneTerm.configure(func=terminations.time_out, time_out=True),
        clip_end=ReferenceClipEnd.configure(entity_name="robot", time_out=True),
        anchor_pos=DoneTerm.configure(
            func=bad_anchor_pos_z_only,
            params={"entity_name": "robot", "anchor_link_name": anchor, "threshold": 0.25},
        ),
        anchor_ori=DoneTerm.configure(
            func=bad_anchor_ori,
            params={"entity_name": "robot", "anchor_link_name": anchor, "threshold": 0.8},
        ),
    )


def _events(feet: list[str], torso: str) -> EventManagerOptions:
    return EventManagerOptions(
        reset_from_motion=ReferenceStateInitialization.configure(
            mode=en.EventMode.RESET,
            entity_name="robot",
            pose_range={
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "z": (-0.01, 0.01),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-0.2, 0.2),
            },
            velocity_range={
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.2, 0.2),
                "roll": (-0.52, 0.52),
                "pitch": (-0.52, 0.52),
                "yaw": (-0.78, 0.78),
            },
            dofs_position_range=(-0.1, 0.1),
            priority=100,
        ),
        foot_friction=events.RandomizeFrictionRatio.configure(
            mode=en.EventMode.STARTUP,
            entity_name="robot",
            links_name=feet,
            friction_range=(0.3, 1.2),
        ),
        base_com=events.RandomizeComShift.configure(
            mode=en.EventMode.STARTUP,
            entity_name="robot",
            links_name=[torso],
            com_shift_x_range=(-0.025, 0.025),
            com_shift_y_range=(-0.05, 0.05),
            com_shift_z_range=(-0.05, 0.05),
        ),
        encoder_bias=events.RandomizeDofsPosOffset.configure(
            mode=en.EventMode.STARTUP,
            entity_name="robot",
            action_term_name="joint_pos",
            dofs_pos_range=(-0.01, 0.01),
        ),
    )


def _actions(robot, scale: dict[str, float]) -> ActionManagerOptions:
    return ActionManagerOptions(
        joint_pos=actions.ImplicitPDController.configure(
            entity_name="robot",
            dofs_name=robot.dofs_name,
            scale=scale,
            reference_source=ReferenceSource.DEFAULT,
        )
    )


@TASK_REGISTRY.register(name="supermimic", modifiers=(SuperMimicDataMod(),), tags=("motion_tracking",))
class SuperMimicConfig(EdenMimicConfig):
    """G1 whole-body motion tracking trained with SuperMimic.

    ``motion_options`` is set by :class:`SuperMimicDataMod`; build the task with ``TASK_REGISTRY.build("supermimic")``.
    """

    scene_options: SceneOptions = _scene(_G1)

    env_options: EnvOptions = EnvOptions(
        num_envs=4096,
        episode_length_s=10.0,
        sim_dt=0.005,
        sim_substeps=1,
        decimation=4,
        iterations=10,
        ls_iterations=20,
        max_collision_pairs=35,
        # MuJoCo's default contact time constant (solref 0.02 s), which the G1 MJCF keeps. Genesis' own 0.01 s
        # stiffens contact enough to launch kneeling and lying reference poses out of the floor at reset.
        constraint_timeconst=0.02,
        use_gjk_collision=False,
        batch_links_info=True,
        batch_dofs_info=False,
        enable_self_collision=True,
        enable_multi_contact=True,
        # The terminations and rewards replay from a CUDA graph; a CPU host computes them eagerly.
        cuda_graph_options=CudaGraphOptions(require_cuda=False),
    )

    observation_options: ObservationManagerOptions = ObservationManagerOptions(
        # The deployable proprioception. The runner adds its noise, so the group has none.
        policy=ObservationGroupOptions(
            concatenate_terms=True,
            enable_corruption=False,
            projected_gravity=observations.ProjectedGravity.configure(entity_name="robot"),
            base_ang_vel=ObsTerm.configure(
                func=observations.base_ang_vel, params={"entity_name": "robot", "frame": "body"}
            ),
            dofs_pos=DofsPosBiased.configure(entity_name="robot", action_term_name="joint_pos"),
            dofs_vel=observations.DofsVel.configure(entity_name="robot"),
            last_action=ObsTerm.configure(func=observations.last_action),
        ),
        full_state=ObservationGroupOptions(
            concatenate_terms=True,
            enable_corruption=False,
            root_joint_state=RootJointState.configure(entity_name="robot"),
        ),
    )

    reward_options: RewardManagerOptions = _rewards(ANCHOR_LINK, TRACKED_LINKS)

    termination_options: TerminationManagerOptions = _terminations(ANCHOR_LINK)

    event_options: EventManagerOptions = _events(["left_ankle_roll_link", "right_ankle_roll_link"], "torso_link")

    action_options: ActionManagerOptions = _actions(_G1, G1_ACTION_SCALE)

    runner_options: SuperMimicRunnerOptions = SuperMimicRunnerOptions(experiment_name="supermimic")


@TASK_REGISTRY.register(name="supermimic_oli", modifiers=(SuperMimicOliDataMod(),), tags=("motion_tracking",))
class SuperMimicOliConfig(SuperMimicConfig):
    """LimX Oli whole-body motion tracking trained with SuperMimic: the G1 recipe on the Oli.

    The robot is the Any2Any authors' Oli model (gains, armature, effort limits, action scale and default pose of
    ``OLI_31DOF_CFG``); the anchor is ``base_link`` and the tracked links are :data:`OLI_TRACKED_LINKS`.
    ``motion_options`` is set by :class:`SuperMimicOliDataMod`.

    The task is meant to deploy, so its actor reads the deployable proprioception (projected gravity, body angular
    velocity, ``q - q0``, ``qd``, last action) with sensor noise and :data:`OLI_HISTORY_LENGTH` frames of history, as
    the SuperMimic paper deploys (Table A.1). The G1 task's default ``observation="state"`` reads the root height and
    the root linear velocity, which ``LimxOliDeployment`` does not measure.
    """

    scene_options: SceneOptions = _scene(_OLI)

    reward_options: RewardManagerOptions = _rewards(OLI_ANCHOR_LINK, OLI_TRACKED_LINKS)

    termination_options: TerminationManagerOptions = _terminations(OLI_ANCHOR_LINK)

    event_options: EventManagerOptions = _events(["left_ankle_roll_link", "right_ankle_roll_link"], "waist_pitch_link")

    action_options: ActionManagerOptions = _actions(_OLI, OLI_SONIC_ACTION_SCALE)

    runner_options: SuperMimicRunnerOptions = SuperMimicRunnerOptions(
        experiment_name="supermimic_oli",
        policy=PolicyOptions(observation="proprio", history_length=OLI_HISTORY_LENGTH),
    )

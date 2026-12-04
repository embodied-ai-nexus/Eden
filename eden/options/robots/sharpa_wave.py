"""Sharpa Wave dexterous hand configurations (left/right), on two assets of the same kinematics.

- :class:`SharpaWave01_R` / :class:`SharpaWave01_L`: Sharpa's ``wave_01`` URDF, from
  ``sharpa-robotics/sharpa-urdf-usd-xml`` (Apache-2.0, commit 87de65d; HB1 fingertips, 1.243 kg). Sharpa states
  that the Wave SE hands Eden deploys to use this URDF unchanged.
- :class:`SharpaHA4_R` / :class:`SharpaHA4_L`: Sharpa's older HA4 model (``*_sharpa_ha4_v2_1.urdf``), which SimToolReal
  trains on and :class:`~eden.options.robots.composite.kuka_sharpa.KukaSharpa` keeps for parity. Its links, joints,
  axes and limits are ``wave_01``'s, with joint origins within 0.2 mm; its fingertips are shorter (thumb tip 29.1
  against 32.4 mm) and its links weigh 1.300 kg in all, with the ``*_VL`` links massless.

Both carry the real hand's joint dynamics and firmware limits, which are Sharpa's, from the same repo (``wave_01``):

- kp, kd and armature from the position-mode USD (``right_sharpa_wave.usda``), which ``sharpa-rl-lab`` trains
  with and which Sharpa tunes to the hand's position mode. USD drive gains are per degree; these are per radian.
- Friction loss and passive damping from the MJCF (``right_sharpa_wave.xml``). The USD's ``jointFriction`` is a
  unitless PhysX coefficient, not a torque.
- Soft position limits from ``W01_firmware_joint_limits/joint_soft_limits.py``: the range the firmware clips
  every target to, tighter than the URDF's mechanical range.
- Coupled abduction ranges (``coupled_dofs_pos_limits``) from ``firmware_lookup_tables.py``: each abduction
  joint's range also moves with its flexion partner's angle. ``PosLimitClip`` applies both by default. The tables
  are package data (``data/sharpa_wave_w01_coupled_limits.json``), one entry per degree of the partner's angle.
"""

import functools
import json
import math
from collections.abc import Mapping
from importlib.resources import files
from types import MappingProxyType
from typing import ClassVar

from genesis.typing import Vec2FType

from eden.options.catalog import ROBOT_REGISTRY
from eden.options.entities import CoupledPosLimit, MetadataOptions, RobotOptions

# Keys match both sides, and no two keys of one dict may match the same joint.
_KP = {  # N*m/rad
    "*_thumb_CMC_FE": 6.955,
    "*_thumb_CMC_AA": 13.20,
    "*_MCP_FE": 4.760,
    "*_MCP_AA": 6.622,
    "*_PIP": 0.9076,
    "*_thumb_IP": 0.9076,
    "*_DIP": 0.9041,
    "*_pinky_CMC": 1.380,
}
_KD = {  # N*m*s/rad
    "*_thumb_CMC_FE": 0.2410,
    "*_thumb_CMC_AA": 0.4516,
    "*_MCP_FE": 0.1830,
    "*_MCP_AA": 0.2080,
    "*_PIP": 0.03999,
    "*_thumb_IP": 0.03999,
    "*_DIP": 0.03151,
    "*_pinky_CMC": 0.03925,
}
_ARMATURE = {  # kg*m^2
    "*_thumb_CMC_*": 0.0032,
    "*_MCP_*": 0.00265,
    "*_PIP": 0.00061,
    "*_thumb_IP": 0.00061,
    "*_DIP": 0.00042,
    "*_pinky_CMC": 0.00012,
}
_FRICTIONLOSS = {  # N*m
    "*_thumb_CMC_*": 0.132,
    "*_MCP_*": 0.07456,
    "*_PIP": 0.01276,
    "*_thumb_IP": 0.01276,
    "*_DIP": 0.00378738,
    "*_pinky_CMC": 0.012,
}
_DAMPING = {  # N*m*s/rad, passive
    "*_thumb_CMC_*": 4.2e-5,
    "*_MCP_*": 2.38e-5,
    "*_PIP": 4.06e-6,
    "*_thumb_IP": 4.06e-6,
    "*_DIP": 1.21e-6,
    "*_pinky_CMC": 4.2e-5,
}
_FIRMWARE_SOFT_LIMITS = {  # rad
    ".*_(index|middle|ring|pinky)_MCP_FE": (-0.174533, 1.466077),
    "*_thumb_CMC_FE": (-0.087266, 1.832596),
    "*_thumb_CMC_AA": (-0.314159, 0.314159),
    "*_thumb_MCP_FE": (-0.436332, 1.308997),
    "*_MCP_AA": (-0.314159, 0.314159),
    "*_thumb_IP": (0.0, 1.658063),
    "*_PIP": (0.0, 1.658063),
    "*_DIP": (0.0, 1.308997),
    "*_pinky_CMC": (0.0, 0.261799),
}


@functools.cache
def _firmware_tables() -> dict:
    """Sharpa's W01 firmware abduction tables (package data), read once."""
    return json.loads(files("eden.options.robots.data").joinpath("sharpa_wave_w01_coupled_limits.json").read_text())


def _firmware_coupled_pos_limits(side: str) -> Mapping[str, CoupledPosLimit]:
    """The firmware's abduction ranges for one side's joint names, each a table over its flexion partner's angle.

    Sharpa publishes one set, for the W01 firmware; the left hand takes it as given (unverified on the hand).
    """
    data = _firmware_tables()
    start, step = math.radians(data["start_deg"]), math.radians(data["step_deg"])
    return MappingProxyType(
        {
            f"{side}_{joint}": CoupledPosLimit(
                partner=f"{side}_{table['partner']}",
                start=start,
                step=step,
                lower=tuple(table["lower"]),
                upper=tuple(table["upper"]),
            )
            for joint, table in data["tables"].items()
        }
    )


class _SharpaWave(RobotOptions):
    default_dofs_pos: dict[str, float] = {}
    default_dofs_kp: dict[str, float] = _KP
    default_dofs_kd: dict[str, float] = _KD
    default_dofs_armature: dict[str, float] = _ARMATURE
    default_dofs_frictionloss: dict[str, float] = _FRICTIONLOSS
    default_dofs_damping: dict[str, float] = _DAMPING
    # The firmware's clip, not the URDF's mechanical range (which stays the joints' hard stops).
    soft_dofs_pos_limits: dict[str, Vec2FType] = _FIRMWARE_SOFT_LIMITS


class _SharpaWaveRight(_SharpaWave):
    # Hand-axis convention via Eden's standard ``up`` / ``front`` fields:
    #   ``up``    = URDF axis the fingers extend along
    #   ``front`` = URDF axis the palm normal points along (= the URDF
    #               axis aligned with world +X after load)
    # Sharpa Wave's right-hand URDF places all finger MCP origins at
    # positive URDF +Z (fingers extend along URDF +Z = ``up``) and the
    # palm normal along URDF +X (= ``front``), matching Eden defaults.
    # The MANO-driven retargeter reads these declarations (and a matching
    # MANO-side declaration in ``dex_retargeter.calibrate``) and derives
    # the URDF↔MANO frame conversion via ``align_up_and_front``.

    dofs_name: list[str] = [
        "right_thumb_CMC_FE",
        "right_thumb_CMC_AA",
        "right_thumb_MCP_FE",
        "right_thumb_MCP_AA",
        "right_thumb_IP",
        "right_index_MCP_FE",
        "right_index_MCP_AA",
        "right_index_PIP",
        "right_index_DIP",
        "right_middle_MCP_FE",
        "right_middle_MCP_AA",
        "right_middle_PIP",
        "right_middle_DIP",
        "right_ring_MCP_FE",
        "right_ring_MCP_AA",
        "right_ring_PIP",
        "right_ring_DIP",
        "right_pinky_CMC",
        "right_pinky_MCP_FE",
        "right_pinky_MCP_AA",
        "right_pinky_PIP",
        "right_pinky_DIP",
    ]

    links_to_keep: list[str] = [
        "right_thumb_fingertip",
        "right_index_fingertip",
        "right_middle_fingertip",
        "right_ring_fingertip",
        "right_pinky_fingertip",
    ]

    coupled_dofs_pos_limits: ClassVar[Mapping[str, CoupledPosLimit]] = _firmware_coupled_pos_limits("right")

    metadata: ClassVar[MetadataOptions] = MetadataOptions(
        side="right",
        # NOTE: the order of ``target_hand_links`` is the same as the order of ``mano_hand_idx``
        target_hand_links=[
            "right_thumb_fingertip",
            "right_index_fingertip",
            "right_middle_fingertip",
            "right_ring_fingertip",
            "right_pinky_fingertip",
        ],
        mano_hand_idx=[16, 17, 18, 19, 20],
    )


class _SharpaWaveLeft(_SharpaWave):
    # Same Eden-default ``up`` / ``front`` as the right hand: fingers along
    # URDF +Z, palm normal along URDF +X. The URDF is mirrored about
    # the XZ plane vs the right hand (thumb on -Y), but the chirality
    # flip leaves both the finger axis and the palm-normal axis on the
    # same URDF signs — so no override needed here either.

    dofs_name: list[str] = [
        "left_thumb_CMC_FE",
        "left_thumb_CMC_AA",
        "left_thumb_MCP_FE",
        "left_thumb_MCP_AA",
        "left_thumb_IP",
        "left_index_MCP_FE",
        "left_index_MCP_AA",
        "left_index_PIP",
        "left_index_DIP",
        "left_middle_MCP_FE",
        "left_middle_MCP_AA",
        "left_middle_PIP",
        "left_middle_DIP",
        "left_ring_MCP_FE",
        "left_ring_MCP_AA",
        "left_ring_PIP",
        "left_ring_DIP",
        "left_pinky_CMC",
        "left_pinky_MCP_FE",
        "left_pinky_MCP_AA",
        "left_pinky_PIP",
        "left_pinky_DIP",
    ]

    links_to_keep: list[str] = [
        "left_thumb_fingertip",
        "left_index_fingertip",
        "left_middle_fingertip",
        "left_ring_fingertip",
        "left_pinky_fingertip",
    ]

    coupled_dofs_pos_limits: ClassVar[Mapping[str, CoupledPosLimit]] = _firmware_coupled_pos_limits("left")

    metadata: ClassVar[MetadataOptions] = MetadataOptions(
        side="left",
        # NOTE: the order of ``target_hand_links`` is the same as the order of ``mano_hand_idx``
        target_hand_links=[
            "left_thumb_fingertip",
            "left_index_fingertip",
            "left_middle_fingertip",
            "left_ring_fingertip",
            "left_pinky_fingertip",
        ],
        mano_hand_idx=[16, 17, 18, 19, 20],
    )


@ROBOT_REGISTRY.register()
class SharpaWave01_R(_SharpaWaveRight):
    """Sharpa Wave right hand on Sharpa's ``wave_01`` URDF, the model of the Wave 01 and Wave SE hands."""

    file: str = "hands/sharpa_hand/wave_01/right_sharpa_wave/right_sharpa_wave.urdf"


@ROBOT_REGISTRY.register()
class SharpaWave01_L(_SharpaWaveLeft):
    """Sharpa Wave left hand on Sharpa's ``wave_01`` URDF, the model of the Wave 01 and Wave SE hands."""

    file: str = "hands/sharpa_hand/wave_01/left_sharpa_wave/left_sharpa_wave.urdf"


@ROBOT_REGISTRY.register()
class SharpaHA4_R(_SharpaWaveRight):
    """Sharpa Wave right hand on Sharpa's older HA4 URDF, the asset SimToolReal trains on."""

    file: str = "hands/sharpa_hand/right_sharpa_ha4_v2_1.urdf"


@ROBOT_REGISTRY.register()
class SharpaHA4_L(_SharpaWaveLeft):
    """Sharpa Wave left hand on Sharpa's older HA4 URDF, the asset SimToolReal trains on and ``KukaSharpa``'s hand."""

    file: str = "hands/sharpa_hand/left_sharpa_ha4_v2_1.urdf"

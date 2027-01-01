"""Compatibility imports for :mod:`eden.extensions.retargeting.common.sources`."""

from eden.extensions.retargeting.common import HumanSurfaceMotion, InteractionObject, smplx_motion
from eden.extensions.retargeting.common.human import SMPLX_JOINT_NAMES, Y_UP_TO_Z_UP
from eden.extensions.retargeting.common.sources import (
    SMPLX_FOOT_JOINTS,
    SMPLX_HAND_JOINTS,
    SMPLX_LOCAL_MIRROR,
    SOMA_FOOT_JOINTS,
    load_grab_sequence,
    load_omomo_sequence,
    load_soma_bvh,
    mirror_demonstration,
    mirror_object,
    smplx_mirror_maps,
)

__all__ = [
    "SMPLX_FOOT_JOINTS",
    "SMPLX_HAND_JOINTS",
    "SMPLX_JOINT_NAMES",
    "SMPLX_LOCAL_MIRROR",
    "SOMA_FOOT_JOINTS",
    "Y_UP_TO_Z_UP",
    "HumanSurfaceMotion",
    "InteractionObject",
    "load_grab_sequence",
    "load_omomo_sequence",
    "load_soma_bvh",
    "mirror_demonstration",
    "mirror_object",
    "smplx_mirror_maps",
    "smplx_motion",
]

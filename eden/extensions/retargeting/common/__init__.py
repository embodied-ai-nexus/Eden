"""Motion data, geometry and calibration shared by retargeting backends."""

from eden.extensions.retargeting.common.human import HumanSurfaceMotion, smplx_motion
from eden.extensions.retargeting.common.presets import PRESETS, RigPreset, for_body_model
from eden.extensions.retargeting.common.tracks import InteractionObject, RetargetResult

__all__ = [
    "PRESETS",
    "HumanSurfaceMotion",
    "InteractionObject",
    "RetargetResult",
    "RigPreset",
    "for_body_model",
    "smplx_motion",
]

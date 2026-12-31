"""``eden.options.camera``: config-time validation of the clipping planes and camera containers."""

from __future__ import annotations

import pytest

from eden.options.camera import CameraOptions, CamerasOptions


@pytest.mark.parametrize("kwargs", [{"cam_near": 0.1}, {"cam_near": 0.1, "cam_far": 7.0}, {"cam_far": 7.0}])
def test_one_sided_or_ordered_planes_are_accepted(kwargs):
    """Either plane may be set alone; the other keeps the renderer's default until build checks the pair."""
    options = CameraOptions(**kwargs)
    assert (options.cam_near, options.cam_far) == (kwargs.get("cam_near"), kwargs.get("cam_far"))


@pytest.mark.parametrize("kwargs", [{"cam_near": -1.0}, {"cam_far": 0.0}, {"cam_near": 2.0, "cam_far": 1.0}])
def test_non_positive_or_inverted_planes_are_rejected(kwargs):
    with pytest.raises(ValueError):
        CameraOptions(**kwargs)


def test_cameras_options_rejects_non_mapping_entry_naming_key():
    from types import MappingProxyType

    opts = CamerasOptions(front=MappingProxyType({"cam_fov": 60.0}))
    assert opts.front.cam_fov == 60.0
    with pytest.raises(TypeError, match=r"CamerasOptions entry 'front'.*got 'bad' \(str\)"):
        CamerasOptions(front="bad")

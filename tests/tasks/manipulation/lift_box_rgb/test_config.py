"""Tests for ``eden.tasks.manipulation.lift_box_rgb.config``: the wrist-camera variants' renderer contract."""

from __future__ import annotations

import pytest

from eden.tasks import TASK_REGISTRY

RGB_TASKS = ("manipulation_lift_box_rgb", "manipulation_lift_ycb_rgb")


@pytest.mark.parametrize("task_name", RGB_TASKS)
def test_renderer_options_accepts_none(task_name):
    """A camera-free / headless build passes ``renderer_options=None``."""
    assert TASK_REGISTRY.get(task_name)(renderer_options=None).renderer_options is None


@pytest.mark.parametrize("task_name", RGB_TASKS)
def test_lux_lights_survive_reconstruction(task_name):
    """The Lux look lights the cube with the two workspace lights, after a reconstruction too."""
    cfg = TASK_REGISTRY.build(task_name)
    for label, candidate in (("built", cfg), ("reconstructed", cfg.with_overrides_from_dict({}))):
        renderer = candidate.renderer_options
        assert type(renderer).__name__ == "LuxRendererOptions", f"{label}: {type(renderer).__name__}"
        assert renderer.look == "lights", label
        assert len(renderer.lights) == 2, f"{label}: {len(renderer.lights)} lights"
        assert renderer.materials == "linear" and renderer.ambient == (0.05, 0.05, 0.05), label
        assert not renderer.transparency, label

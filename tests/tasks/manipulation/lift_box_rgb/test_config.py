"""Tests for ``eden.tasks.manipulation.lift_box_rgb.config``: the wrist-camera variants' renderer contract."""

from __future__ import annotations

import pytest

from eden.tasks import TASK_REGISTRY

RGB_TASKS = ("manipulation_lift_box_rgb", "manipulation_lift_ycb_rgb", "manipulation_lift_box_rgb_madrona")
LUX_TASKS = ("manipulation_lift_box_rgb", "manipulation_lift_ycb_rgb")


@pytest.mark.parametrize("task_name", RGB_TASKS)
def test_renderer_options_accepts_none(task_name):
    """A camera-free / headless build passes ``renderer_options=None``."""
    assert TASK_REGISTRY.get(task_name)(renderer_options=None).renderer_options is None


@pytest.mark.parametrize("task_name", LUX_TASKS)
def test_lux_lights_survive_reconstruction(task_name):
    """The Lux look lights the cube with the two workspace lights in gs-madrona's model, after a reconstruction too."""
    cfg = TASK_REGISTRY.build(task_name)
    for label, candidate in (("built", cfg), ("reconstructed", cfg.with_overrides_from_dict({}))):
        renderer = candidate.renderer_options
        assert type(renderer).__name__ == "LuxRendererOptions", f"{label}: {type(renderer).__name__}"
        assert renderer.look == "lights", label
        assert len(renderer.lights) == 2, f"{label}: {len(renderer.lights)} lights"
        assert renderer.materials == "linear" and renderer.ambient == (0.05, 0.05, 0.05), label
        assert not renderer.transparency, label


def test_madrona_baseline_keeps_its_lights_and_own_experiment():
    """The Madrona baseline renders ambient-only without lights, and must not write into the Lux task's log tree."""
    cfg = TASK_REGISTRY.build("manipulation_lift_box_rgb_madrona")
    for label, candidate in (("built", cfg), ("reconstructed", cfg.with_overrides_from_dict({}))):
        renderer = candidate.renderer_options
        assert type(renderer).__name__ == "BatchRendererOptions", f"{label}: {type(renderer).__name__}"
        assert len(renderer.lights) == 2, f"{label}: {len(renderer.lights)} lights"
    assert cfg.runner_options.experiment_name == "lift_box_rgb_madrona"
    lux_lights = TASK_REGISTRY.build("manipulation_lift_box_rgb").renderer_options.lights
    for madrona, lux in zip(cfg.renderer_options.lights, lux_lights, strict=True):
        assert tuple(lux.dir) == pytest.approx(madrona["dir"])
        assert lux.intensity == madrona["intensity"] and lux.shadow == madrona["castshadow"]

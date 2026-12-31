"""Tests for ``eden.tasks.manipulation.lift_box_rgb.config``: the wrist-camera variants' renderer contract."""

from __future__ import annotations

import pytest

from eden.tasks import TASK_REGISTRY

RGB_TASKS = ("manipulation_lift_box_rgb", "manipulation_lift_ycb_rgb")


@pytest.mark.parametrize("task_name", RGB_TASKS)
def test_wrist_camera_and_lighting_survive_reconstruction(task_name):
    """Keep the trained policy's near plane and workspace lighting when rebuilding either RGB task."""
    cfg = TASK_REGISTRY.build(task_name)
    for label, candidate in (("built", cfg), ("reconstructed", cfg.with_overrides_from_dict({}))):
        assert candidate.cameras_options.wrist.cam_near == 0.01, label
        renderer = candidate.renderer_options
        assert type(renderer).__name__ == "LuxRendererOptions", f"{label}: {type(renderer).__name__}"
        assert renderer.look == "lights", label
        assert renderer.materials == "linear" and renderer.ambient == (0.28, 0.30, 0.34), label
        assert renderer.diffuse == 1.0, label
        assert [(light.kind, light.dir, light.color, light.intensity, light.shadow) for light in renderer.lights] == [
            ("directional", (0.45, 0.55, -1.0), (1.0, 0.96, 0.9), 0.78, False),
            ("directional", (-0.6, -0.4, -0.65), (0.82, 0.91, 1.0), 0.24, False),
        ], label
        assert not renderer.transparency, label

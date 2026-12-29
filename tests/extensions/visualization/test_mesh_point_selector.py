"""Detroit-style tests for ``MeshPointSelectorPlugin`` on a real headless ``lux.Viewer``."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from eden.envs.base import EnvBase
from eden.extensions.visualization.viewer_plugins import MeshPointSelectorPlugin
from eden.options import BoxOptions, EnvOptions, PlaneOptions, SceneOptions
from eden.utils.configs import EdenConfig


def _build_scene_with_headless_viewer(num_envs: int = 1):
    cfg = EdenConfig(
        env_options=EnvOptions(num_envs=num_envs),
        scene_options=SceneOptions(
            plane=PlaneOptions(),
            box=BoxOptions(size=(0.6, 0.6, 0.6), default_root_pos=(0.0, 0.0, 0.3), is_fixed_base=True),
        ),
    )
    env = EnvBase.from_config(cfg, show_viewer=False)
    env.build()
    env.reset()
    assert env.lux_wrapper is not None
    viewer = env.lux_wrapper.open_viewer(env.scene.options.viewer, headless=True)
    return env, viewer


def test_mesh_point_selector_click_drag_deselect_and_csv_export(tmp_path: Path):
    """Left-click selects a rigid surface point, orbit drags are ignored, second click deselects, and close writes CSV."""
    env, viewer = _build_scene_with_headless_viewer(num_envs=1)
    out_csv = tmp_path / "picked.csv"
    try:
        viewer.set_camera_pose(pos=(0.0, -1.5, 0.3), lookat=(0.0, 0.0, 0.3))
        viewer.update(force=True)
        cx, cy = viewer.res[0] // 2, viewer.res[1] // 2

        plugin = viewer.add_plugin(
            MeshPointSelectorPlugin(
                sphere_radius=0.01,
                grid_snap=(-1.0, 0.05, 0.05),
                output_file=str(out_csv),
            )
        )

        # Hover preview and a drag beyond tolerance must not select a point.
        plugin.on_mouse_motion(cx, cy, 0, 0)
        plugin.on_mouse_press(cx, cy, button=1, modifiers=0)
        plugin.on_mouse_drag(cx + 20, cy, 20, 0, buttons=1, modifiers=0)
        plugin.on_mouse_release(cx + 20, cy, button=1, modifiers=0)
        assert not plugin.selected_points

        # Clean left click at the box center selects one point snapped on y/z to 0.05 m.
        plugin.on_mouse_press(cx, cy, button=1, modifiers=0)
        plugin.on_mouse_release(cx, cy, button=1, modifiers=0)
        assert len(plugin.selected_points) == 1
        selected = next(iter(plugin.selected_points.values()))
        assert selected.link.idx == env.entities["box"]._entity.links[0].idx
        np.testing.assert_allclose(
            selected.local_position[1] / 0.05, round(selected.local_position[1] / 0.05), atol=1e-6
        )
        np.testing.assert_allclose(
            selected.local_position[2] / 0.05, round(selected.local_position[2] / 0.05), atol=1e-6
        )

        # Step updates debug markers cleanly, then closing writes the CSV once.
        plugin.update_on_sim_step()
        viewer.close()
        plugin.on_close()  # idempotent second call must not overwrite/fail

        rows = list(csv.DictReader(out_csv.open()))
        assert len(rows) == 1
        assert int(rows[0]["link_idx"]) == selected.link.idx

        # Re-open a fresh plugin to confirm clicking the exact same point twice toggles it off.
        viewer = env.lux_wrapper.open_viewer(env.scene.options.viewer, headless=True)
        viewer.set_camera_pose(pos=(0.0, -1.5, 0.3), lookat=(0.0, 0.0, 0.3))
        viewer.update(force=True)
        plugin2 = viewer.add_plugin(MeshPointSelectorPlugin(output_file=str(tmp_path / "empty.csv")))
        plugin2.on_mouse_press(cx, cy, button=1, modifiers=0)
        plugin2.on_mouse_release(cx, cy, button=1, modifiers=0)
        assert len(plugin2.selected_points) == 1
        plugin2.on_mouse_press(cx, cy, button=1, modifiers=0)
        plugin2.on_mouse_release(cx, cy, button=1, modifiers=0)
        assert len(plugin2.selected_points) == 0
    finally:
        if viewer is not None and viewer.is_open:
            viewer.close()
        env.destroy()


def test_mesh_point_selector_rejects_multi_env_and_unwritable_dir(tmp_path: Path):
    """Fail fast on n_envs > 1 and on an unwritable output directory."""
    env, viewer = _build_scene_with_headless_viewer(num_envs=2)
    try:
        with pytest.raises(ValueError, match="single-environment scenes only"):
            viewer.add_plugin(MeshPointSelectorPlugin(output_file=str(tmp_path / "p.csv")))
    finally:
        viewer.close()
        env.destroy()

    env1, viewer1 = _build_scene_with_headless_viewer(num_envs=1)
    try:
        missing_dir = tmp_path / "no_such_dir" / "p.csv"
        with pytest.raises(ValueError, match="is not writable"):
            viewer1.add_plugin(MeshPointSelectorPlugin(output_file=str(missing_dir)))
    finally:
        viewer1.close()
        env1.destroy()

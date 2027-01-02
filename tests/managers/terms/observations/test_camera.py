"""Camera policies must see the same environment order as actions and resets."""

from __future__ import annotations

import genesis as gs
import pytest
import torch
from genesis.options.sensors import RasterizerCameraOptions

from eden.envs.base import RLEnvBase
from eden.managers.terms import observations
from eden.options import BoxOptions, CameraOptions, CamerasOptions, EnvOptions, SceneOptions
from eden.utils.torch import numpy_to_tensor

pytestmark = pytest.mark.requires_genesis

LOOK = {"cam_pos": (1.5, 0.0, 1.0), "cam_lookat": (0.0, 0.0, 0.3), "cam_resolution": (64, 48)}


@pytest.mark.parametrize("visible", [(-1, 0), (1, 1)])
def test_camera_observations_reject_aliases_for_missing_scene_ids(visible):
    env = RLEnvBase(
        env_options=EnvOptions(num_envs=2, vis_options=gs.options.VisOptions(rendered_envs_idx=visible)),
        scene_options=SceneOptions(robot=BoxOptions()),
        cameras_options=CamerasOptions(cam=CameraOptions(**LOOK)),
    )
    try:
        env.build()
        with pytest.raises(ValueError, match="every environment exactly once"):
            env.cameras["cam"].frame_rows_by_env()
    finally:
        env.destroy()


def test_camera_observations_follow_scene_ids_without_reordering_raw_frames():
    env = RLEnvBase(
        env_options=EnvOptions(num_envs=3, vis_options=gs.options.VisOptions(rendered_envs_idx=(2, 0, 1))),
        scene_options=SceneOptions(robot=BoxOptions(size=(0.4, 0.4, 0.4), default_root_pos=(0.0, 0.0, 0.4))),
        cameras_options=CamerasOptions(
            cam=CameraOptions(**LOOK),
            bound=CameraOptions(**LOOK, env_idx=0),
            sensor=CameraOptions(**LOOK, sensor_options=RasterizerCameraOptions()),
        ),
    )
    try:
        env.build()
        env.entities["robot"].set_pos(
            torch.tensor([[0.0, 0.0, 0.4], [0.0, 4.0, 0.4], [0.0, -0.45, 0.4]], device=env.device)
        )
        cam = env.cameras["cam"]
        # Only the last raw view (scene 1) is empty. The cycle and its inverse differ.
        assert cam.render_depth().min(axis=(1, 2)).argmax() == 2
        for term, render in (
            (observations.rgb_image, cam.render_rgb),
            (observations.depth_image, cam.render_depth),
            (observations.segmentation_image, cam.render_segm),
            (observations.normal_image, cam.render_normal),
        ):
            expected = numpy_to_tensor(render(), device=env.device)[[1, 2, 0]]
            torch.testing.assert_close(term(env, camera_name="cam"), expected)
        rgb = observations.rgb_image(env, camera_name="cam", normalize=True, channels_first=True)
        expected = numpy_to_tensor(cam.render_rgb(), device=env.device)[[1, 2, 0]]
        torch.testing.assert_close(rgb, expected.float().permute(0, 3, 1, 2) / 255.0)
        points, valid = cam.render_pointcloud(world_frame=True)
        points[~valid] = 0.0
        cloud = observations.pointcloud_image(env, camera_name="cam", world_frame=True)
        torch.testing.assert_close(cloud, numpy_to_tensor(points, device=env.device)[[1, 2, 0]])
        # A headless sensor already delivers the entire scene in scene order.
        sensor = env.cameras["sensor"]
        torch.testing.assert_close(observations.rgb_image(env, camera_name="sensor"), sensor.render_rgb())
        with pytest.raises(ValueError, match="every environment exactly once"):
            observations.depth_image(env, camera_name="bound")
    finally:
        env.destroy()

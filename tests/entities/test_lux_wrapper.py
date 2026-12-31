"""``eden.entities.lux_wrapper`` & ``eden.entities.camera``: Eden's cameras rendered by Lux, on a scene of a floor and a cube in two envs.

Lux renders on Genesis' CPU backend, so these build real envs. The depth, segmentation and point-cloud checks compare
against the scene's geometry: a camera 3 m above the floor looking straight down sees the cube's top face at its
centre pixel and the floor at its corners.
"""

from __future__ import annotations

import math

import av
import numpy as np
import pytest
import torch
from genesis.options.vis import ThinLens
from genesis.utils.geom import quat_to_R, trans_quat_to_T
from PIL import Image

from eden.entities.camera_overlays import BackgroundImageComposite
from eden.envs.base import EnvBase
from eden.options import BoxOptions, EnvOptions, LuxLightOptions, LuxRendererOptions, PlaneOptions, SceneOptions
from eden.options.camera import CameraOptions, CamerasOptions
from eden.utils.configs import EdenConfig
from tests.support.envs import build_env

N = 2
RES = (32, 24)  # (W, H)
CUBE = 0.2  # edge length
CAM_HEIGHT = 3.0
FAR = 20.0  # Genesis' default far plane, which an unset cam_far keeps
# A narrow view, so the pixel next to the image centre lands well inside the cube's 0.2 m top face from 3 m up.
DOWN = {"cam_pos": (0.0, 0.0, CAM_HEIGHT), "cam_lookat": (0.0, 0.0, 0.0), "cam_up": (0.0, 1.0, 0.0), "cam_fov": 30.0}
YAW90 = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
MOUNT_HEIGHT = 1.0  # the mounted camera's offset above the cube's centre
FOLLOW_POS = (1.0, 1.0, 2.0)
MAGENTA = (255, 0, 255)


def _decode(path):
    with av.open(str(path)) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(container.streams.video[0])]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """Two envs of a floor and a resting cube, and one camera per concern.

    ``down`` looks straight down from 3 m (image right is world +x, image up world +y), ``side`` looks horizontally
    along +x (its upper rows see the sky), ``mount`` rides the cube 1 m above its centre looking down, ``overlay``
    replaces the floor with a magenta image, ``follow`` follows the cube, and ``kinds`` is ``down`` at a resolution of
    its own, so that the renderer of its group sees only the images the kind test asks for.
    """
    backdrop = tmp_path_factory.mktemp("lux") / "magenta.png"
    Image.new("RGB", (8, 6), MAGENTA).save(backdrop)
    config = EdenConfig(
        env_options=EnvOptions(num_envs=N, sim_dt=0.005, decimation=4),
        scene_options=SceneOptions(
            floor=PlaneOptions(), cube=BoxOptions(size=(CUBE,) * 3, default_root_pos=(0.0, 0.0, CUBE / 2))
        ),
        cameras_options=CamerasOptions(
            down=CameraOptions(**DOWN, cam_resolution=RES),
            side=CameraOptions(cam_pos=(-3.0, 0.0, 1.0), cam_lookat=(0.0, 0.0, 1.0), cam_resolution=RES),
            mount=CameraOptions(
                cam_resolution=RES,
                attach_entity_name="cube",
                attach_link_name="box_baselink",
                attach_offset=(0.0, 0.0, MOUNT_HEIGHT),
                attach_quat=YAW90,
            ),
            overlay=CameraOptions(
                **DOWN,
                cam_resolution=RES,
                overlays=[BackgroundImageComposite.configure(image_path=str(backdrop), entities=["floor"])],
            ),
            follow=CameraOptions(
                cam_pos=FOLLOW_POS, cam_lookat=(0.0, 0.0, 0.1), cam_resolution=(24, 16), follow_entity_name="cube"
            ),
            kinds=CameraOptions(**DOWN, cam_resolution=(16, 12)),
        ),
        renderer_options=LuxRendererOptions(),
    )
    env = build_env(config)
    yield env
    env.destroy()


@pytest.fixture(autouse=True)
def _stop_dangling_recordings(request):
    """Close a recording a failing test left open, so the next one does not fail on "Already recording"."""
    yield
    if "env" in request.fixturenames:
        for camera in request.getfixturevalue("env").cameras.values():
            if camera._recording is not None:
                camera.stop_recording()


@pytest.fixture
def cube(env):
    """The cube, put back upright at its default pose (at rest) after the test."""
    cube = env.entities["cube"]
    yield cube
    cube.set_pos(torch.tensor([[0.0, 0.0, CUBE / 2]] * N, device=env.device))
    cube.set_quat(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, device=env.device))
    cube.set_dofs_vel(torch.zeros((N, 6), device=env.device))


def _cube_top(cube) -> torch.Tensor:
    """World height of each env's cube top face, ``(N,)`` (the cube upright)."""
    return cube.get_pos()[:, 2] + CUBE / 2


def _centre(image):
    """The pixel next to the image centre, of every env."""
    return image[:, RES[1] // 2, RES[0] // 2]


# ============================================ images ============================================


def test_images_have_one_row_per_env_on_the_env_device(env):
    cam = env.cameras["down"]
    W, H = RES
    expected = {
        "rgb": (cam.render_rgb(), (N, H, W, 3), torch.uint8),
        "depth": (cam.render_depth(), (N, H, W), torch.float32),
        "segm": (cam.render_segm(), (N, H, W), torch.int32),
        "normal": (cam.render_normal(), (N, H, W, 3), torch.uint8),
    }
    for kind, (image, shape, dtype) in expected.items():
        assert isinstance(image, torch.Tensor), kind
        assert (tuple(image.shape), image.dtype, image.device.type) == (shape, dtype, env.device.type), kind


def test_depth_is_the_planar_distance_to_what_the_pixel_sees(env, cube):
    """Straight down: the cube's top face at the centre, the floor (z = 0) at a corner; the sky is the far plane."""
    depth = env.cameras["down"].render_depth()
    torch.testing.assert_close(_centre(depth), CAM_HEIGHT - _cube_top(cube), atol=2e-3, rtol=0)
    torch.testing.assert_close(depth[:, 0, 0], torch.full((N,), CAM_HEIGHT), atol=2e-3, rtol=0)
    sky = env.cameras["side"].render_depth()[:, 0]  # the top row looks above the horizon
    torch.testing.assert_close(sky, torch.full_like(sky, FAR))


def test_segmentation_ids_name_the_entity_hit_and_0_a_miss(env, cube):
    seg = env.cameras["down"].render_segm()
    entity_of = env.segmentation_idx_dict
    assert {entity_of[int(i)] for i in _centre(seg)} == {cube.idx}
    assert {entity_of[int(i)] for i in seg[:, 0, 0]} == {env.entities["floor"].idx}
    assert bool((env.cameras["side"].render_segm()[:, 0] == 0).all())


def test_normals_of_the_floor_and_the_cube_top_point_up(env):
    """World-frame normals encoded as ``(n + 1) / 2 * 255``: +z is (127, 127, 255)."""
    normal = env.cameras["down"].render_normal().int()
    for pixel in (_centre(normal), normal[:, 0, 0]):
        assert bool(((pixel - torch.tensor([127, 127, 255])).abs() <= 1).all()), pixel.tolist()


def test_pointcloud_in_the_world_frame_lies_on_the_surfaces_seen(env, cube):
    cam = env.cameras["down"]
    points, valid = cam.render_pointcloud(world_frame=True)
    seg = cam.render_segm()
    floor_ids = torch.tensor(env.entity_segmentation_ids[env.entities["floor"].idx], dtype=seg.dtype)
    on_floor = torch.isin(seg, floor_ids)
    assert bool(valid[on_floor].all())
    torch.testing.assert_close(points[on_floor][:, 2], torch.zeros(int(on_floor.sum())), atol=2e-3, rtol=0)
    torch.testing.assert_close(_centre(points)[:, 2], _cube_top(cube), atol=2e-3, rtol=0)
    # Image right is world +x and image down world -y for this camera.
    assert bool((points[:, :, -1, 0] > 0.1).all()) and bool((points[:, :, 0, 0] < -0.1).all())
    assert bool((points[:, -1, :, 1] < -0.1).all()) and bool((points[:, 0, :, 1] > 0.1).all())
    assert not bool(env.cameras["side"].render_pointcloud(world_frame=True)[1][:, 0].any())


def test_pointcloud_in_the_camera_frame_is_opencv(env):
    """OpenCV axes: x right, y down, z forward, z being the depth itself."""
    cam = env.cameras["down"]
    points, _ = cam.render_pointcloud(world_frame=False)
    torch.testing.assert_close(points[..., 2], cam.render_depth())
    assert bool((points[:, :, -1, 0] > 0.1).all()) and bool((points[:, :, 0, 0] < -0.1).all())
    assert bool((points[:, -1, :, 1] > 0.1).all()) and bool((points[:, 0, :, 1] < -0.1).all())


def test_an_overlay_paints_each_env_s_image(env, cube):
    """The background composite reads the Lux segmentation and replaces the floor, in every env's image."""
    rgb = env.cameras["overlay"].render_rgb().int()
    magenta = torch.tensor(MAGENTA)
    assert bool((rgb[:, 0, 0] == magenta).all())
    assert not bool((_centre(rgb) == magenta).all(dim=-1).any())


def test_the_unshadowed_pass_has_the_frame_s_shape(env):
    unshadowed = env.cameras["down"].render_unshadowed_rgb()
    assert (tuple(unshadowed.shape), unshadowed.dtype) == ((N, RES[1], RES[0], 3), torch.uint8)


# ============================================ caching ============================================


def test_a_second_read_in_a_step_reuses_the_render_and_a_state_change_renders_again(env, cube):
    """Read through ``render_version``, the count of ``lux.Renderer.render()`` calls: no public output shows a reuse."""
    cam = env.cameras["down"]
    first = cam.render_rgb().clone()
    renderer = cam._group.renderer
    version = renderer.render_version
    torch.testing.assert_close(cam.render_rgb(), first)
    assert renderer.render_version == version

    env.scene.step()
    cam.render_rgb()
    assert renderer.render_version == version + 1

    cube.set_pos(torch.tensor([[0.5, 0.0, CUBE / 2]] * N, device=env.device))
    depth = cam.render_depth()
    assert renderer.render_version == version + 2
    torch.testing.assert_close(_centre(depth), torch.full((N,), CAM_HEIGHT), atol=2e-3, rtol=0)  # the cube moved away


def test_a_new_image_kind_rebuilds_the_renderer_with_both(env, cube):
    """``kinds`` is alone in its group; which images the group's renderer writes is visible only on the group."""
    cam = env.cameras["kinds"]
    group = cam._group
    rgb = cam.render_rgb().clone()
    first = group.renderer
    assert group.kinds == {"rgb"}

    depth = cam.render_depth()
    assert group.kinds == {"rgb", "depth"} and group.renderer is not first
    H, W = 12, 16
    torch.testing.assert_close(depth[:, H // 2, W // 2], CAM_HEIGHT - _cube_top(cube), atol=2e-3, rtol=0)
    second = group.renderer
    torch.testing.assert_close(cam.render_rgb(), rgb)
    assert group.renderer is second


# ============================================ poses ============================================


def test_an_attached_camera_is_its_link_pose_composed_with_the_mount(env, cube):
    tilts = torch.tensor([[0.9659258, 0.258819, 0.0, 0.0], [0.9238795, 0.0, 0.3826834, 0.0]], device=env.device)
    cube.set_pos(torch.tensor([[0.3, -0.2, 0.5], [-0.4, 0.1, 0.7]], device=env.device))
    cube.set_quat(tilts)
    cam = env.cameras["mount"]
    link = cube.get_link("box_baselink")
    expected = trans_quat_to_T(link.get_pos(), link.get_quat()) @ torch.as_tensor(cam.attach_T, dtype=torch.float32)
    torch.testing.assert_close(cam.get_transform(), expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(cam.get_pos(), expected[:, :3, 3], atol=1e-5, rtol=0)
    torch.testing.assert_close(quat_to_R(cam.get_quat()), expected[:, :3, :3], atol=1e-5, rtol=0)


def test_an_attached_camera_renders_from_its_mount(env, cube):
    """The mount is 1 m above the cube's centre looking down: the top face is 0.9 m away, wherever the cube stands."""
    cube.set_pos(torch.tensor([[0.6, -0.4, CUBE / 2], [-0.5, 0.7, CUBE / 2]], device=env.device))
    depth = env.cameras["mount"].render_depth()
    torch.testing.assert_close(_centre(depth), torch.full((N,), MOUNT_HEIGHT - CUBE / 2), atol=2e-3, rtol=0)


def test_batched_mounts_move_each_env_s_camera(env, cube):
    cam = env.cameras["mount"]
    original = cam.attach_T
    offsets = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], device=env.device)
    try:
        cam.set_attach_transform(trans_quat_to_T(offsets, torch.tensor([YAW90] * N, device=env.device)))
        pos = cam.get_pos()
        torch.testing.assert_close(pos[:, 2] - cube.get_pos()[:, 2], offsets[:, 2], atol=1e-5, rtol=0)
        depth = cam.render_depth()
        torch.testing.assert_close(_centre(depth), offsets[:, 2] - CUBE / 2, atol=2e-3, rtol=0)
    finally:
        cam.set_attach_transform(original)


def test_a_batched_mount_of_the_wrong_size_names_the_count(env):
    offsets = trans_quat_to_T(torch.zeros(3, 3), torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3))
    with pytest.raises(ValueError, match=r"batch size 3 but camera 'mount' renders 2 envs"):
        env.cameras["mount"].set_attach_transform(offsets)


@pytest.mark.parametrize("setter", ["set_pose", "set_pos", "set_quat"])
def test_an_attached_camera_refuses_to_be_posed(env, setter):
    cam = env.cameras["mount"]
    value = {"set_pose": {"pos": (1.0, 0.0, 1.0)}, "set_pos": {"pos": (1.0, 0.0, 1.0)}, "set_quat": {"quat": YAW90}}
    with pytest.raises(RuntimeError, match="attached camera"):
        getattr(cam, setter)(**value[setter])


def _restore_down(cam):
    cam.set_pose(pos=DOWN["cam_pos"], lookat=DOWN["cam_lookat"], up=DOWN["cam_up"])


def test_set_pose_moves_a_free_camera_and_what_it_renders(env, cube):
    cam = env.cameras["down"]
    try:
        cam.set_pose(pos=(1.0, 0.0, CAM_HEIGHT), lookat=(1.0, 0.0, 0.0))
        torch.testing.assert_close(cam.get_pos(), torch.tensor([[1.0, 0.0, CAM_HEIGHT]] * N))
        torch.testing.assert_close(cam.get_lookat(), torch.tensor([[1.0, 0.0, 0.0]] * N))
        torch.testing.assert_close(cam.get_up(), torch.tensor([[0.0, 1.0, 0.0]] * N))
        torch.testing.assert_close(_centre(cam.render_depth()), torch.full((N,), CAM_HEIGHT), atol=2e-3, rtol=0)
    finally:
        _restore_down(cam)
    torch.testing.assert_close(_centre(cam.render_depth()), CAM_HEIGHT - _cube_top(cube), atol=2e-3, rtol=0)


def test_set_pose_with_a_transform_is_read_back(env):
    cam = env.cameras["down"]
    T = trans_quat_to_T(torch.tensor([[0.5, 0.2, 2.0]] * N), torch.tensor([YAW90] * N))
    try:
        cam.set_pose(transform=T)
        torch.testing.assert_close(cam.get_transform(), T, atol=1e-6, rtol=0)
    finally:
        _restore_down(cam)


def test_set_quat_turns_only_the_selected_env_in_place(env):
    """The down camera's start orientation is the identity (it looks along -z with +y up)."""
    cam = env.cameras["down"]
    torch.testing.assert_close(cam.get_quat(), torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N), atol=1e-6, rtol=0)
    try:
        cam.set_quat(torch.tensor(YAW90), envs_idx=[1])
        quat = cam.get_quat()
        assert float(torch.abs(torch.dot(quat[1], torch.tensor(YAW90)))) > 1 - 1e-6
        torch.testing.assert_close(quat[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
        torch.testing.assert_close(cam.get_pos(), torch.tensor([DOWN["cam_pos"]] * N))
        torch.testing.assert_close(cam.get_up()[1], torch.tensor([-1.0, 0.0, 0.0]), atol=1e-6, rtol=0)
        torch.testing.assert_close(cam.get_lookat()[1], torch.tensor([0.0, 0.0, CAM_HEIGHT - 1.0]), atol=1e-6, rtol=0)
    finally:
        _restore_down(cam)


def test_a_following_camera_keeps_its_offset_and_orientation(env, cube):
    """It moves with the cube, so it sees the cube, and the infinite floor, exactly as before: the whole depth image is
    unchanged by a horizontal move.
    """
    cam = env.cameras["follow"]
    torch.testing.assert_close(cam.get_pos(), torch.tensor([FOLLOW_POS] * N), atol=1e-3, rtol=0)
    quat, depth = cam.get_quat().clone(), cam.render_depth().clone()
    cube.set_pos(torch.tensor([[0.5, -0.3, CUBE / 2], [-0.2, 0.4, CUBE / 2]], device=env.device))
    env.scene.step()
    moved = cam.render_depth()
    shift = cube.get_pos() - torch.tensor([0.0, 0.0, CUBE / 2])
    torch.testing.assert_close(cam.get_pos(), torch.tensor([FOLLOW_POS] * N) + shift, atol=1e-5, rtol=0)
    torch.testing.assert_close(cam.get_quat(), quat)
    torch.testing.assert_close(moved, depth, atol=2e-3, rtol=0)


def test_a_following_camera_follows_a_pose_set_without_a_step(env, cube):
    """A kinematic replay sets poses and renders without stepping the scene: the camera follows at the next read."""
    cam = env.cameras["follow"]
    start = cube.get_pos().clone()
    cube.set_pos(start + torch.tensor([0.3, 0.1, 0.0], device=env.device))
    cam.render_depth()
    torch.testing.assert_close(
        cam.get_pos(),
        torch.tensor([FOLLOW_POS] * N) + cube.get_pos() - torch.tensor([0.0, 0.0, CUBE / 2]),
        atol=1e-5,
        rtol=0,
    )
    version = cam._group.renderer.render_version
    cam.render_depth()
    assert cam._group.renderer.render_version == version, "a second read of an unmoved scene rendered again"
    cube.set_pos(start)


# ============================================ build ============================================


@pytest.mark.parametrize(
    ("camera", "match"),
    [
        (CameraOptions(**DOWN, cam_near=25.0), r"Camera 'thin' near/far clipping planes are inverted.*far=20"),
    ],
    ids=["near_beyond_default_far"],
)
def test_a_camera_lux_cannot_draw_fails_at_build(camera, match):
    env = EnvBase.from_config(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(box=BoxOptions(size=(0.2, 0.2, 0.2))),
            cameras_options=CamerasOptions(thin=camera),
            renderer_options=LuxRendererOptions(),
        ),
        show_viewer=False,
    )
    try:
        with pytest.raises(ValueError, match=match):
            env.build()
    finally:
        env.destroy()


def test_a_thin_lens_camera_blurs_what_lies_off_its_focus_and_keeps_the_floor_sharp():
    """A thin lens focused on the floor 3 m down (f/0.2, a 12.5 cm lens radius) draws the floor as the pinhole camera
    does and blurs the edges of a cube 1.5 m from the lens.
    """
    res = (64, 48)
    env = EnvBase.from_config(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(
                floor=PlaneOptions(), cube=BoxOptions(size=(0.4,) * 3, default_root_pos=(0.0, 0.0, 1.5), fixed=True)
            ),
            cameras_options=CamerasOptions(
                pinhole=CameraOptions(**DOWN, cam_resolution=res),
                thin=CameraOptions(**DOWN, cam_resolution=res, lens=ThinLens(aperture=0.2)),
            ),
            renderer_options=LuxRendererOptions(look="lights", lights=[LuxLightOptions(shadow=False)]),
        ),
        show_viewer=False,
    )
    try:
        env.build()
        pinhole = env.cameras["pinhole"].render_rgb()[0].float()
        thin = env.cameras["thin"].render_rgb()[0].float()
        diff = (thin - pinhole).abs().amax(-1)
        assert float(diff[:8, :8].mean()) < 2.0, "the floor in focus differs"
        assert float(diff[16:32, 20:44].max()) > 40.0, "the cube's edges are not blurred"
    finally:
        env.destroy()


# ======================================= background shadows =======================================

GREY = 128


def _shadow_env(tmp_path, renderer_options, floor=None):
    """One env: a cube floating over the floor, and ``down`` replacing the floor with grey at shadow strength 1."""
    Image.new("RGB", (8, 6), (GREY,) * 3).save(tmp_path / "grey.png")
    composite = BackgroundImageComposite.configure(
        image_path=str(tmp_path / "grey.png"), entities=["floor"], shadow_strength=1.0
    )
    return EnvBase.from_config(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(
                floor=floor or PlaneOptions(), cube=BoxOptions(size=(CUBE,) * 3, default_root_pos=(0.0, 0.0, 0.5))
            ),
            cameras_options=CamerasOptions(down=CameraOptions(**DOWN, cam_resolution=RES, overlays=[composite])),
            renderer_options=renderer_options,
        ),
        show_viewer=False,
    )


@pytest.mark.parametrize(
    ("renderer_options", "match"),
    [
        (LuxRendererOptions(look="unlit"), "its Lux look casts no shadows"),
        (LuxRendererOptions(shadows=False), r"casts no shadows\. Use .*shadows=True"),
        (
            LuxRendererOptions(look="lights", lights=[LuxLightOptions(shadow=False)]),
            r"casts no shadows. Use .*look='lights' with a light of shadow=True",
        ),
    ],
    ids=["unlit", "rasterizer_shadows_off", "lights_without_shadow"],
)
def test_a_lux_look_with_no_shadows_to_carry_fails_at_build(tmp_path, renderer_options, match):
    env = _shadow_env(tmp_path, renderer_options)
    try:
        with pytest.raises(ValueError, match=match):
            env.build()
    finally:
        env.destroy()


def test_the_lights_look_carries_the_cube_s_shadow_onto_the_background(tmp_path):
    """A light slanting towards +x puts the cube's shadow on the floor 0.5 m along +x; the far side stays lit."""
    light = LuxLightOptions(dir=(1.0, 0.0, -1.0))
    env = _shadow_env(tmp_path, LuxRendererOptions(look="lights", lights=[light]))
    try:
        env.build()
        rgb = env.cameras["down"].render_rgb()[0].int()
        f = 0.5 * RES[1] / math.tan(math.radians(DOWN["cam_fov"]) / 2)
        shadow_col, lit_col = (int(RES[0] / 2 + x * f / CAM_HEIGHT) for x in (0.5, -0.5))
        row = RES[1] // 2
        assert bool((rgb[row, lit_col] - GREY).abs().max() <= 3), rgb[row, lit_col].tolist()
        assert bool((rgb[row, shadow_col] < 0.8 * GREY).all()), rgb[row, shadow_col].tolist()
    finally:
        env.destroy()


def test_the_demo_look_carries_the_sun_s_shadow_onto_a_textured_background(tmp_path):
    """The demo look's sun (direction (0.55, 0.25, -1)) puts the cube's shadow on the checkered floor about
    (0.275, 0.125) m from the origin. The unshadowed pass measures it on the texture, and the far side stays the grey.
    The look's sky lights the shadow too, so the sim pass is about 10% darker there (110 against 123 levels).
    """
    env = _shadow_env(tmp_path, LuxRendererOptions(look="demo"))
    try:
        env.build()
        rgb = env.cameras["down"].render_rgb()[0].int()
        f = 0.5 * RES[1] / math.tan(math.radians(DOWN["cam_fov"]) / 2)
        shadow = (round(RES[1] / 2 - 0.125 * f / CAM_HEIGHT), round(RES[0] / 2 + 0.275 * f / CAM_HEIGHT))
        lit = (RES[1] // 2, round(RES[0] / 2 - 0.5 * f / CAM_HEIGHT))
        assert bool((rgb[lit] - GREY).abs().max() <= 3), rgb[lit].tolist()
        assert bool((rgb[shadow] <= GREY - 6).all()), rgb[shadow].tolist()
    finally:
        env.destroy()


def test_the_unshadowed_pass_leaves_the_shadowed_images_as_they_were(tmp_path):
    """The unshadowed pass renders into the renderer's own buffers; the next read renders the shadows again."""
    env = _shadow_env(tmp_path, LuxRendererOptions(look="lights", lights=[LuxLightOptions(dir=(1.0, 0.0, -1.0))]))
    try:
        env.build()
        cam = env.cameras["down"]
        first = cam.render_rgb().clone()
        sim = cam._render(rgb=True)[0].clone()
        unshadowed = cam.render_unshadowed_rgb()
        assert (sim.float() - unshadowed.float()).abs().max() > 20, "test premise: the floor has a shadow"
        assert torch.equal(cam._render(rgb=True)[0], sim)
        assert torch.equal(cam.render_rgb(), first)
    finally:
        env.destroy()


# ========================================== recording ==========================================


def _record_floor_sky_floor(cam, out):
    """Record the floor, the sky and the floor again; the images as rendered, cloned before the next render."""
    rendered = []
    cam.start_recording(str(out), fps=30)
    try:
        for lookat in ((0.0, 0.0, 0.0), (0.0, 0.0, 10.0), (0.0, 0.0, 0.0)):
            cam.set_pose(lookat=lookat)
            rendered.append(cam.render_rgb().clone())
    finally:
        cam.stop_recording()
        _restore_down(cam)
    assert (rendered[0].float() - rendered[1].float()).abs().mean() > 10.0, "test premise: the frames differ"
    return rendered


def test_recording_writes_one_video_per_env(env, tmp_path):
    out = tmp_path / "lux.mp4"
    _record_floor_sky_floor(env.cameras["down"], out)
    assert not out.exists()
    assert [len(_decode(tmp_path / f"lux_{i}.mp4")) for i in range(N)] == [3] * N


def test_each_recorded_frame_is_the_image_rendered(env, tmp_path):
    rendered = _record_floor_sky_floor(env.cameras["down"], tmp_path / "lux.mp4")
    for i in range(N):
        for k, (frame, image) in enumerate(zip(_decode(tmp_path / f"lux_{i}.mp4"), rendered)):
            error = np.abs(frame.astype(int) - image[i].numpy().astype(int)).mean()
            assert error < 5.0, f"env {i} frame {k}: mean error {error:.1f} against the image rendered"


# ============================== intrinsics, fisheye, pathtracer, markers ==============================


def test_arbitrary_pinhole_intrinsics_and_fisheye_unproject_pointcloud_onto_the_floor():
    """Lux forwards arbitrary pinhole ``cam_intrinsic`` (fx != fy, off-center cx, cy) and fisheye lenses, and
    ``render_pointcloud(world_frame=True)`` lands floor pixels on z = 0 for both models.
    """
    import genesis as gs

    down_pose = {k: v for k, v in DOWN.items() if k != "cam_fov"}
    intrinsic = np.array([[50.0, 0.0, 14.0], [0.0, 35.0, 11.0], [0.0, 0.0, 1.0]])
    fisheye_lens = gs.options.FisheyeLens.equidistant(RES, 180.0)
    env = EnvBase.from_config(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(
                floor=PlaneOptions(),
                cube=BoxOptions(size=(CUBE,) * 3, default_root_pos=(0.0, 0.0, CUBE / 2), fixed=True),
            ),
            cameras_options=CamerasOptions(
                pinhole_k=CameraOptions(**down_pose, cam_intrinsic=intrinsic),
                fisheye=CameraOptions(**down_pose, cam_resolution=RES, lens=fisheye_lens),
            ),
            renderer_options=LuxRendererOptions(),
        ),
        show_viewer=False,
    )
    try:
        env.build()
        floor_ids = torch.tensor(env.entity_segmentation_ids[env.entities["floor"].idx], dtype=torch.int32)
        for name in ("pinhole_k", "fisheye"):
            cam = env.cameras[name]
            points, valid = cam.render_pointcloud(world_frame=True)
            seg = cam.render_segm()
            on_floor = torch.isin(seg, floor_ids) & valid
            assert int(on_floor.sum()) > 50, name
            torch.testing.assert_close(points[on_floor][:, 2], torch.zeros(int(on_floor.sum())), atol=3e-3, rtol=0)
        # Verify the exact (fx, fy, cx, cy) reached lux.Camera rather than collapsing to a single symmetric fov.
        assert env.cameras["pinhole_k"].lux_camera.focal == pytest.approx((50.0, 35.0, 14.0, 11.0))
    finally:
        env.destroy()


def test_pathtracer_look_renders_and_supports_unshadowed_pass():
    """The multi-bounce ``pathtracer`` look renders RGB frames and supports toggling shadows for composites."""
    env = EnvBase.from_config(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(
                floor=PlaneOptions(),
                cube=BoxOptions(size=(CUBE,) * 3, default_root_pos=(0.0, 0.0, 0.5), fixed=True),
            ),
            cameras_options=CamerasOptions(down=CameraOptions(**DOWN, cam_resolution=RES)),
            renderer_options=LuxRendererOptions(look="pathtracer", samples=2),
        ),
        show_viewer=False,
    )
    try:
        env.build()
        cam = env.cameras["down"]
        rgb = cam.render_rgb()
        unshadowed = cam.render_unshadowed_rgb()
        assert (tuple(rgb.shape), rgb.dtype) == ((1, RES[1], RES[0], 3), torch.uint8)
        assert (tuple(unshadowed.shape), unshadowed.dtype) == ((1, RES[1], RES[0], 3), torch.uint8)
        assert float(rgb.float().mean()) > 10.0
    finally:
        env.destroy()


def test_debug_camera_reflects_debug_markers_drawn_and_cleared_on_a_static_scene():
    """Drawing, updating, or clearing debug markers without stepping physics refreshes a ``debug=True`` Lux camera
    once per change, and repeated reads on an unchanged marker hit the cached frame.
    """
    from genesis.utils import geom as gu

    env = EnvBase.from_config(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(floor=PlaneOptions()),
            cameras_options=CamerasOptions(dbg=CameraOptions(**DOWN, cam_resolution=RES, debug=True)),
            renderer_options=LuxRendererOptions(),
        ),
        show_viewer=False,
    )
    try:
        env.build()
        cam = env.cameras["dbg"]
        before = cam.render_rgb().clone()
        renderer = cam._group.renderer
        sphere = env.scene.draw_debug_sphere(pos=(0.0, 0.0, 0.5), radius=0.4, color=(1.0, 0.0, 0.0, 1.0))
        with_marker = cam.render_rgb().clone()
        assert float((with_marker.float() - before.float()).abs().max()) > 50.0
        # Repeated read with the same unchanged marker does not re-render.
        v_marker = renderer.render_version
        torch.testing.assert_close(cam.render_rgb(), with_marker)
        assert renderer.render_version == v_marker
        # In-place update moves the marker and triggers one refresh.
        moved_pose = gu.trans_quat_to_T(np.array([0.4, 0.0, 0.5]), np.array([1.0, 0.0, 0.0, 0.0]))
        env.scene.update_debug_objects([sphere], [moved_pose])
        moved = cam.render_rgb().clone()
        assert renderer.render_version == v_marker + 1
        assert float((moved.float() - with_marker.float()).abs().max()) > 50.0
        # Clearing removes the marker and restores the clean frame.
        env.scene.clear_debug_objects()
        after_clear = cam.render_rgb().clone()
        torch.testing.assert_close(after_clear, before)
    finally:
        env.destroy()


def test_vis_mode_collision_renders_with_lux():
    """Lux main draws ``vis_mode='collision'`` meshes (used by ``eden snap --collision``)."""
    env = EnvBase.from_config(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(
                floor=PlaneOptions(),
                cube=BoxOptions(size=(0.3, 0.3, 0.3), default_root_pos=(0.0, 0.0, 0.5), vis_mode="collision"),
            ),
            cameras_options=CamerasOptions(down=CameraOptions(**DOWN, cam_resolution=RES)),
            renderer_options=LuxRendererOptions(),
        ),
        show_viewer=False,
    )
    try:
        env.build()
        depth = env.cameras["down"].render_depth()
        torch.testing.assert_close(
            depth[0, RES[1] // 2, RES[0] // 2], torch.tensor(CAM_HEIGHT - 0.65), atol=3e-3, rtol=0
        )
    finally:
        env.destroy()


def test_show_world_frame_and_runtime_set_lights_refresh_lux_cameras():
    """``EnvOptions(show_world_frame=True)`` renders the world frame on a ``debug=True`` Lux camera and hides it on
    ``off_world_frame()``; runtime ``renderer.set_lights()`` invalidates the rig's cache via ``lights_version``.
    """
    import lux

    env = EnvBase.from_config(
        EdenConfig(
            env_options=EnvOptions(num_envs=1, show_world_frame=True),
            scene_options=SceneOptions(floor=PlaneOptions()),
            cameras_options=CamerasOptions(
                dbg=CameraOptions(
                    cam_resolution=(120, 90),
                    cam_pos=(0.9, -0.9, 0.7),
                    cam_lookat=(0.2, 0.2, 0.1),
                    cam_fov=45.0,
                    debug=True,
                ),
                lit=CameraOptions(**DOWN, cam_resolution=RES),
            ),
            renderer_options=LuxRendererOptions(
                look="lights",
                lights=[LuxLightOptions(dir=(0.0, 0.0, -1.0), intensity=0.5)],
            ),
        ),
        show_viewer=False,
    )
    try:
        env.build()
        dbg = env.cameras["dbg"]
        with_frame = dbg.render_rgb().clone()
        env.scene.visualizer.context.off_world_frame()
        without_frame = dbg.render_rgb().clone()
        assert float((with_frame.float() - without_frame.float()).abs().max()) > 40.0

        lit = env.cameras["lit"]
        dim = lit.render_rgb().clone()
        renderer = lit._group.renderer
        brighter = lux.Lighting(
            lights=(lux.Light(kind="directional", dir=(0.0, 0.0, -1.0), intensity=3.0),),
            ambient=(0.1, 0.1, 0.1),
        )
        renderer.set_lights(brighter)
        bright = lit.render_rgb().clone()
        assert float(bright.float().mean()) > float(dim.float().mean()) + 20.0
    finally:
        env.destroy()

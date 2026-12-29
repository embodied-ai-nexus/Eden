"""End-to-end tests for unified Gaussian-splat rendering in ``EnvBase`` / ``RLEnvBase`` via Lux."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from eden.envs.base import EnvBase, RLEnvBase
from eden.options import (
    BoxOptions,
    CameraOptions,
    CamerasOptions,
    EnvOptions,
    LuxRendererOptions,
    PlaneOptions,
    SceneOptions,
    SplatOptions,
)
from eden.options.splat import PCDOptions
from eden.utils.configs import EdenConfig, EdenRLConfig

RES = (64, 48)
LOOK = {"cam_pos": (0.0, -1.6, 0.5), "cam_lookat": (0.0, 0.0, 0.2), "cam_resolution": RES, "cam_fov": 50.0}


def _write_ply(path: Path, centers: np.ndarray, rgb: tuple[float, float, float], scale: float = 0.14) -> Path:
    """Write a minimal binary little-endian 3DGS ``.ply`` with bright opaque Gaussians at ``centers``."""
    n = len(centers)
    c0 = 0.28209479177387814
    f_dc = [(c - 0.5) / c0 for c in rgb]
    log_s = float(np.log(scale))
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("f_dc_0", "<f4"),
            ("f_dc_1", "<f4"),
            ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"),
            ("scale_1", "<f4"),
            ("scale_2", "<f4"),
            ("rot_0", "<f4"),
            ("rot_1", "<f4"),
            ("rot_2", "<f4"),
            ("rot_3", "<f4"),
        ]
    )
    arr = np.zeros(n, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = centers[:, 0], centers[:, 1], centers[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = f_dc
    arr["opacity"] = 6.0  # sigmoid(6) ~= 0.998
    arr["scale_0"] = arr["scale_1"] = arr["scale_2"] = log_s
    arr["rot_0"] = 1.0
    path.write_bytes(header + arr.tobytes())
    return path


def _write_spz(path: Path, centers: np.ndarray, rgb: tuple[float, float, float], scale: float = 0.14) -> Path:
    """Write a minimal v2 Niantic ``.spz`` (gzip-compressed binary Gaussian splat)."""
    n = len(centers)
    frac_bits = 12
    fixed = np.round(centers * (1 << frac_bits)).astype(np.int32)
    pos_bytes = bytearray()
    for p in fixed:
        for v in p:
            val = int(v) & 0xFFFFFF
            pos_bytes.extend((val & 0xFF, (val >> 8) & 0xFF, (val >> 16) & 0xFF))
    alphas = np.full(n, 250, dtype=np.uint8).tobytes()
    # v2 color encoding: round(c * 255) mapped through SH_C0 ->
    # byte = clip(round(((rgb - 0.5) / 0.28209479 * 0.15 + 0.5) * 255))
    c0 = 0.28209479177387814
    col_u8 = np.clip(np.round((((np.array(rgb) - 0.5) / c0) * 0.15 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    colors = np.tile(col_u8, (n, 1)).tobytes()
    # v2 scale encoding: byte = round((log(scale) + 10) * 16)
    sc_u8 = int(np.clip(np.round((np.log(scale) + 10.0) * 16.0), 0, 255))
    scales = np.full((n, 3), sc_u8, dtype=np.uint8).tobytes()
    # v2 rotation (qx, qy, qz) for identity quat (w=1, x=y=z=0) -> 128
    rots = np.full((n, 3), 128, dtype=np.uint8).tobytes()
    # Header: magic (0x5053474E), version=2, num_points, sh_degree=0, fractional_bits, flags=0, reserved=0
    hdr = struct.pack("<IIIBBBB", 0x5053474E, 2, n, 0, frac_bits, 0, 0)
    path.write_bytes(gzip.compress(hdr + bytes(pos_bytes) + alphas + colors + scales + rots))
    return path


def _grid_centers(z: float = 0.25, span: float = 0.45) -> np.ndarray:
    xs = np.linspace(-span, span, 4)
    zs = np.linspace(z - 0.2, z + 0.2, 4)
    xx, zz = np.meshgrid(xs, zs)
    return np.stack([xx.ravel(), np.zeros_like(xx.ravel()), zz.ravel()], axis=-1).astype(np.float32)


@pytest.mark.parametrize(("config_cls", "env_cls"), [(EdenConfig, EnvBase), (EdenRLConfig, RLEnvBase)])
@pytest.mark.parametrize("fmt", ["ply", "spz"])
def test_unified_lux_splat_renders_and_hides_plane(tmp_path, config_cls, env_cls, fmt):
    """Both ``EnvBase`` and ``RLEnvBase`` render ``.ply`` and ``.spz`` splats via Lux and hide proxy entities."""
    centers = _grid_centers(z=0.25, span=0.4)
    splat_file = (
        _write_ply(tmp_path / "bg.ply", centers, (0.95, 0.1, 0.85))
        if fmt == "ply"
        else _write_spz(tmp_path / "bg.spz", centers, (0.95, 0.1, 0.85))
    )
    cfg = config_cls(
        env_options=EnvOptions(num_envs=2),
        scene_options=SceneOptions(plane=PlaneOptions()),
        cameras_options=CamerasOptions(main=CameraOptions(**LOOK)),
        splat_options=SplatOptions(bg=PCDOptions(path=str(splat_file), hides=["plane"], shadow_strength=0.0)),
    )
    env = env_cls.from_config(cfg, show_viewer=False)
    try:
        env.build()
        env.reset()
        assert env.lux_wrapper is not None and len(env.lux_wrapper.splats) == 1
        assert "bg" in env.lux_wrapper.splat_assets
        rgb = env.cameras["main"].render_rgb()
        assert rgb.shape == (2, RES[1], RES[0], 3)
        # Magenta splat pixels (high R & B, low G) must appear in both envs.
        r, g, b = rgb[..., 0].float(), rgb[..., 1].float(), rgb[..., 2].float()
        magenta = (r > 140) & (b > 120) & (g < 90)
        assert int(magenta[0].sum()) > 50 and int(magenta[1].sum()) > 50
    finally:
        env.destroy()


def test_entity_attached_splat_follows_per_env_pose(tmp_path):
    """A splat with ``attach_entity`` follows that entity's per-env link pose natively in Lux."""
    ply = _write_ply(tmp_path / "prop.ply", np.array([[0.0, 0.0, 0.0]], dtype=np.float32), (0.1, 0.95, 0.2), scale=0.18)
    cfg = EdenConfig(
        env_options=EnvOptions(num_envs=2),
        scene_options=SceneOptions(
            plane=PlaneOptions(),
            cube=BoxOptions(size=(0.05, 0.05, 0.05), default_root_pos=(0.0, 0.0, 0.25)),
        ),
        cameras_options=CamerasOptions(main=CameraOptions(**LOOK)),
        splat_options=SplatOptions(
            prop=PCDOptions(path=str(ply), attach_entity="cube", hides=["cube"], shadow_strength=0.0)
        ),
    )
    env = EnvBase.from_config(cfg, show_viewer=False)
    try:
        env.build()
        env.reset()
        # Move env 0's cube to the left (-x) and env 1's cube to the right (+x).
        env.entities["cube"].set_pos(torch.tensor([[-0.45, 0.0, 0.25], [0.45, 0.0, 0.25]], device=env.device))
        rgb = env.cameras["main"].render_rgb()
        green = (rgb[..., 1].float() > 140) & (rgb[..., 0].float() < 90)
        assert int(green[0].sum()) > 10 and int(green[1].sum()) > 10
        xs = torch.arange(RES[0], device=rgb.device, dtype=torch.float32).view(1, 1, -1).expand_as(green)
        mean_x_0 = xs[0][green[0]].mean().item()
        mean_x_1 = xs[1][green[1]].mean().item()
        assert mean_x_0 < RES[0] * 0.45 and mean_x_1 > RES[0] * 0.55
    finally:
        env.destroy()


def test_missing_splat_attach_or_hide_entity_fails_fast_at_build(tmp_path):
    """Bad ``attach_entity`` or ``hides`` names raise ``KeyError`` during ``build()``."""
    ply = _write_ply(tmp_path / "bg.ply", np.zeros((1, 3), dtype=np.float32), (1.0, 0.0, 0.0))
    for pcd_kwargs, missing in (({"attach_entity": "ghost"}, "ghost"), ({"hides": ["ghost"]}, "ghost")):
        cfg = EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(plane=PlaneOptions()),
            splat_options=SplatOptions(bg=PCDOptions(path=str(ply), **pcd_kwargs)),
        )
        env = EnvBase.from_config(cfg, show_viewer=False)
        try:
            with pytest.raises(KeyError, match=missing):
                env.build()
        finally:
            env.destroy()


def test_splat_to_ibl_bakes_lighting_and_rejects_splatless_scene(tmp_path):
    """``LuxRendererOptions(look='demo', env_map='splats')`` bakes IBL + key light from the splats,
    and fails fast when no splats are configured.
    """
    ply = _write_ply(tmp_path / "room.ply", _grid_centers(z=0.25, span=0.4), (0.9, 0.7, 0.5))
    cfg = EdenConfig(
        env_options=EnvOptions(num_envs=1),
        scene_options=SceneOptions(
            plane=PlaneOptions(),
            cube=BoxOptions(size=(0.2, 0.2, 0.2), default_root_pos=(0.0, 0.0, 0.15)),
        ),
        cameras_options=CamerasOptions(main=CameraOptions(**LOOK)),
        renderer_options=LuxRendererOptions(look="demo", env_map="splats", splat_ibl_origin=(0.0, 0.0, 0.25)),
        splat_options=SplatOptions(bg=PCDOptions(path=str(ply), hides=["plane"], composite="background")),
    )
    env = EnvBase.from_config(cfg, show_viewer=False)
    try:
        env.build()
        env.reset()
        rgb = env.cameras["main"].render_rgb()
        assert rgb.shape == (1, RES[1], RES[0], 3)
        assert env.lux_wrapper is not None and len(env.lux_wrapper._splat_ibl_cache) == 1
        assert env.lux_wrapper.splats[0].composite == "background"
    finally:
        env.destroy()

    cfg_no_splats = EdenConfig(
        env_options=EnvOptions(num_envs=1),
        scene_options=SceneOptions(plane=PlaneOptions()),
        cameras_options=CamerasOptions(main=CameraOptions(**LOOK)),
        renderer_options=LuxRendererOptions(look="demo", env_map="splats"),
    )
    env2 = EnvBase.from_config(cfg_no_splats, show_viewer=False)
    try:
        with pytest.raises(ValueError, match="requires non-empty `splat_options`"):
            env2.build()
    finally:
        env2.destroy()

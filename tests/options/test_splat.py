"""``eden.options.splat``: Lux Gaussian-splat option validation, asset caching, and round-trips."""

from __future__ import annotations

import pytest

from eden.options import SplatOptions
from eden.options.splat import PCDOptions


def test_splat_options_accepts_ply_and_spz_and_collects_pcds(tmp_path):
    ply = tmp_path / "scene.ply"
    spz = tmp_path / "prop.spz"
    ply.write_bytes(b"ply\n")
    spz.write_bytes(b"spz")

    opts = SplatOptions(
        ray_traced=True,
        splat_cache=False,
        bg=PCDOptions(path=str(ply), hides=["plane"], shadow_strength=0.4, shadow_radius=5.0, shadow_smooth=2),
        prop=PCDOptions(path=str(spz), attach_entity="cube", attach_link="base", scale=0.5, tint=(0.9, 1.0, 0.9)),
    )
    assert set(opts.pcds) == {"bg", "prop"}
    assert opts.pcds["bg"].hides == ["plane"]
    assert opts.pcds["prop"].attach_entity == "cube"
    assert opts.ray_traced is True and opts.splat_cache is False


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scale": 0.0}, "scale"),
        ({"scale": -1.0}, "scale"),
        ({"multiplier": -0.1}, "multiplier"),
        ({"tint": (1.0, -0.1, 1.0)}, "tint"),
        ({"shadow_strength": -0.1}, "shadow_strength"),
        ({"shadow_strength": 1.2}, "shadow_strength"),
        ({"shadow_radius": 95.0}, "shadow_radius"),
        ({"shadow_samples": 0}, "shadow_samples"),
        ({"shadow_smooth": 9}, "shadow_smooth"),
        ({"attach_link": "base"}, "attach_entity"),
        ({"composite": "invalid"}, "composite"),
    ],
)
def test_pcd_options_rejects_invalid_lux_parameters(tmp_path, kwargs, match):
    ply = tmp_path / "scene.ply"
    ply.write_bytes(b"ply\n")
    with pytest.raises(ValueError, match=match):
        PCDOptions(path=str(ply), **kwargs)


def test_a_pcd_caches_under_its_assets_subdir_and_a_saved_config_keeps_local_dir_unset(user_assets_dir):
    """Pre-seeded: a cached .ply is returned without a Hub request."""
    cached = user_assets_dir / "polaris" / "scenes" / "bg.ply"
    cached.parent.mkdir(parents=True)
    cached.write_text("ply")

    pcd = PCDOptions(path="scenes/bg.ply", dataset="eden_polaris", assets_subdir="polaris")

    assert pcd.path == str(cached)
    assert pcd.model_dump()["local_dir"] is None


def test_an_explicit_pcd_local_dir_wins_over_its_assets_subdir(user_assets_dir, tmp_path):
    """Pre-seeded: a cached .ply is returned without a Hub request."""
    cached = tmp_path / "mine" / "scenes" / "bg.ply"
    cached.parent.mkdir(parents=True)
    cached.write_text("ply")

    pcd = PCDOptions(
        path="scenes/bg.ply", dataset="eden_polaris", assets_subdir="polaris", local_dir=str(tmp_path / "mine")
    )

    assert pcd.path == str(cached)
    assert pcd.model_dump()["local_dir"] == str(tmp_path / "mine")

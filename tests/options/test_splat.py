"""``eden.options.splat``: Lux Gaussian-splat scene asset option validation and asset caching."""

from __future__ import annotations

import pytest

from eden.options import PlaneOptions, SceneOptions, SplatOptions


def test_splat_options_lives_in_scene_options_for_ply_and_spz(tmp_path):
    ply = tmp_path / "scene.ply"
    spz = tmp_path / "prop.spz"
    ply.write_bytes(b"ply\n")
    spz.write_bytes(b"spz")

    scene = SceneOptions(
        plane=PlaneOptions(),
        bg=SplatOptions(path=str(ply), hides=["plane"], shadow_strength=0.4, shadow_radius=5.0, shadow_smooth=2),
        prop=SplatOptions(
            path=str(spz), attach_entity_name="cube", attach_link_name="base", scale=0.5, tint=(0.9, 1.0, 0.9)
        ),
    )
    assert set(scene.named_entities()) == {"plane"}
    assert set(scene.named_splats()) == {"bg", "prop"}
    assert scene.named_splats()["bg"].hides == ["plane"]
    assert scene.named_splats()["prop"].attach_entity_name == "cube"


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
        ({"attach_link_name": "base"}, "attach_entity_name"),
        ({"composite": "invalid"}, "composite"),
    ],
)
def test_splat_options_rejects_invalid_lux_parameters(tmp_path, kwargs, match):
    ply = tmp_path / "scene.ply"
    ply.write_bytes(b"ply\n")
    with pytest.raises(ValueError, match=match):
        SplatOptions(path=str(ply), **kwargs)


def test_a_splat_fetches_under_its_assets_subdir_and_saved_config_keeps_local_dir_unset(user_assets_dir):
    """Pre-seeded: a cached .ply is returned by ``fetch_asset`` without a Hub request, while ``path`` stays portable."""
    cached = user_assets_dir / "polaris" / "scenes" / "bg.ply"
    cached.parent.mkdir(parents=True)
    cached.write_text("ply")

    splat = SplatOptions(path="scenes/bg.ply", dataset="eden_polaris", assets_subdir="polaris")

    assert splat.path == "scenes/bg.ply"
    assert splat.fetch_asset() == str(cached)
    assert splat.model_dump()["local_dir"] is None


def test_an_explicit_splat_local_dir_wins_over_its_assets_subdir(user_assets_dir, tmp_path):
    """Pre-seeded: a cached .ply is returned without a Hub request."""
    cached = tmp_path / "mine" / "scenes" / "bg.ply"
    cached.parent.mkdir(parents=True)
    cached.write_text("ply")

    splat = SplatOptions(
        path="scenes/bg.ply", dataset="eden_polaris", assets_subdir="polaris", local_dir=str(tmp_path / "mine")
    )

    assert splat.fetch_asset() == str(cached)
    assert splat.model_dump()["local_dir"] == str(tmp_path / "mine")

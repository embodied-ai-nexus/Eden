"""``eden.options.renderer``: the ray tracer's lazily decoded environment map, and the Lux options' validation.

``RayTracerOptions.env_surface`` defaults to an ``ImageTexture`` over an 11584x5792 panorama that decodes eagerly,
so as a plain class-body default it ran on every ``import eden``.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import lux
import pydantic
import pytest

from eden.options import LuxLightOptions, LuxRendererOptions, RayTracerOptions
from eden.options.renderer import _env_texture
from eden.utils.configs import EdenConfig


def test_importing_eden_does_not_decode_the_env_map():
    """Run fresh: an earlier test in this process may already have built one."""
    code = textwrap.dedent(
        """
        import eden  # noqa: F401
        from eden.options.renderer import _env_texture

        assert _env_texture.cache_info().currsize == 0, "importing eden decoded the ray tracer's environment map"
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_instances_share_the_default_pixels_but_not_the_surface():
    """Pydantic used to deep-copy the 192 MB array per instance; only the surface needs to be per-instance."""
    a, b = RayTracerOptions(), RayTracerOptions()
    assert a.env_surface is not b.env_surface
    assert a.env_surface.emissive_texture is _env_texture()
    assert a.env_surface.emissive_texture.image_array is b.env_surface.emissive_texture.image_array
    assert a.env_surface.emissive_texture.image_path.endswith("textures/indoor_bright.png")


# ============================================ Lux ============================================


def test_a_light_converts_to_the_lux_light_it_describes():
    light = LuxLightOptions(kind="spot", pos=(1.0, 2.0, 3.0), dir=(0.0, 0.0, -1.0), cutoff=30.0, inner=20.0, range=5.0)
    assert light.to_lux() == lux.Light(
        kind="spot", pos=(1.0, 2.0, 3.0), dir=(0.0, 0.0, -1.0), cutoff=30.0, inner=20.0, range=5.0
    )


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"dir": (0.0, 0.0, 0.0)}, "dir must not be zero"),
        ({"kind": "spot", "cutoff": 120.0}, r"cutoff must lie in \(0, 90\]"),
        ({"kind": "directional", "range": 3.0}, "range applies to point and spot lights"),
        ({"intensity": -1.0}, "intensity, constant and quadratic must be >= 0"),
    ],
    ids=["zero_dir", "cutoff_out_of_range", "range_on_directional", "negative_intensity"],
)
def test_a_light_lux_would_refuse_fails_at_config_time(fields, match):
    with pytest.raises(pydantic.ValidationError, match=match):
        LuxLightOptions(**fields)


def test_the_defaults_and_the_demo_fields_on_the_demo_look_validate():
    """The validator that refuses fields a look ignores must accept the defaults, and the demo/pathtracer fields."""
    LuxRendererOptions()
    LuxRendererOptions(look="demo", samples=4, denoise=True, env_map="sky.hdr", env_intensity=2.0)
    LuxRendererOptions(look="demo", env_map="splats", splat_ibl_origin=(0.4, 0.0, 0.3))
    LuxRendererOptions(
        look="pathtracer",
        samples=4,
        denoise=True,
        env_map="sky.hdr",
        env_intensity=2.0,
        particles="particles",
        surface_backend="cpu",
    )


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        (
            {"look": "rasterizer", "samples": 4},
            r"LuxRendererOptions\(samples=4\) applies to look='demo' or look='pathtracer' only",
        ),
        (
            {"look": "unlit", "denoise": True, "env_map": "sky.hdr"},
            r"LuxRendererOptions\(denoise=True, env_map='sky.hdr'\) applies to look='demo' or look='pathtracer' only, got look='unlit'",
        ),
        ({"look": "lights", "lights": [LuxLightOptions()], "env_intensity": 2.0}, "env_intensity=2.0"),
        ({"look": "demo", "samples": 0}, "samples must be >= 1, got 0"),
        ({"look": "pathtracer", "samples": 0}, "samples must be >= 1, got 0"),
        ({"look": "unlit", "lights": [LuxLightOptions()]}, "got look='unlit' with 1 light"),
        ({"look": "rasterizer", "lights": [LuxLightOptions()] * 2}, "takes its lights from the scene's VisOptions"),
        ({"look": "lights"}, "needs at least one light in `lights`.*Use look='unlit'"),
        ({"look": "demo", "env_intensity": -0.5}, "env_intensity must be finite and >= 0"),
        ({"look": "pathtracer", "env_intensity": float("nan")}, "env_intensity must be finite and >= 0"),
        (
            {"look": "lights", "lights": [LuxLightOptions()], "diffuse": -1.0},
            "finite, non-negative ambient and diffuse",
        ),
        (
            {"look": "demo", "splat_ibl_origin": (0.4, 0.0, 0.3)},
            "requires env_map='splats'",
        ),
        (
            {"look": "demo", "env_map": "splats", "splat_ibl_origin": (float("nan"), 0.0, 0.0)},
            "finite",
        ),
    ],
    ids=[
        "samples_off_demo",
        "two_demo_fields_named",
        "env_intensity_off_demo",
        "zero_samples_demo",
        "zero_samples_pathtracer",
        "lights_on_unlit",
        "lights_on_rasterizer",
        "lights_look_without_lights",
        "negative_env_intensity",
        "nan_env_intensity",
        "negative_diffuse",
        "splat_ibl_origin_without_splats_env_map",
        "nan_splat_ibl_origin",
    ],
)
def test_a_field_the_look_ignores_is_refused_naming_it_and_the_fix(fields, match):
    with pytest.raises(pydantic.ValidationError, match=match):
        LuxRendererOptions(**fields)


@pytest.mark.parametrize("suffix", ["yaml", "json"])
def test_lux_options_survive_a_saved_config(tmp_path, suffix):
    """The renderer comes back as ``LuxRendererOptions`` (not the Genesis base the field is typed as), lights intact."""
    lights = [
        LuxLightOptions(kind="point", pos=(0.5, -0.5, 2.0), color=(1.0, 0.9, 0.8), intensity=3.0, quadratic=0.2),
        LuxLightOptions(kind="directional", dir=(0.3, 0.0, -1.0), shadow=False),
    ]
    renderer = LuxRendererOptions(
        look="lights",
        lights=lights,
        ambient=(0.05, 0.05, 0.05),
        materials="linear",
        particles="particles",
        surface_backend="cpu",
    )
    path = str(tmp_path / f"config.{suffix}")
    EdenConfig(renderer_options=renderer).save_as_file(path)

    loaded = EdenConfig.load_from_file(path).renderer_options
    assert type(loaded) is LuxRendererOptions
    assert [type(light) for light in loaded.lights] == [LuxLightOptions, LuxLightOptions]
    assert loaded == renderer

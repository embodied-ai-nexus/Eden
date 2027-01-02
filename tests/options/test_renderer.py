"""``eden.options.renderer``: the ray tracer's default environment map is decoded lazily and shared.

``RayTracerOptions.env_surface`` defaults to an ``ImageTexture`` over an 11584x5792 panorama that decodes eagerly,
so as a plain class-body default it ran on every ``import eden``.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

from eden.options import RayTracerOptions
from eden.options.renderer import _env_texture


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


def test_ray_tracer_lights_have_genesis_attributes_even_in_legacy_configs(tmp_path):
    from genesis.options.renderers import SphereLight

    from eden.utils.configs import EdenConfig

    default = RayTracerOptions(env_surface=None).lights[0]
    assert isinstance(default, SphereLight)
    assert default.color == (15.0, 15.0, 15.0)
    assert default.intensity == 10.0 and default.radius == 2.0

    light = {"pos": (1.0, 2.0, 3.0), "color": (0.5, 1.0, 0.5), "intensity": 4.0, "radius": 0.5}
    config = EdenConfig(renderer_options=RayTracerOptions(env_surface=None, lights=[light]))
    assert config.renderer_options.lights == [SphereLight(**light)]
    path = tmp_path / "ray.json"
    config.save_as_file(str(path))
    restored = EdenConfig.load_from_file(str(path))
    assert restored.renderer_options.lights == [SphereLight(**light)]

    # Older configs stored plain dictionaries without the nested SphereLight class tags.
    legacy = restored.with_overrides_from_dict({"renderer_options": {"lights": [light]}})
    assert legacy.renderer_options.lights == [SphereLight(**light)]


def test_native_ray_tracer_overrides_restore_typed_lights(tmp_path):
    from genesis.datatypes import List as GenesisList
    from genesis.options.renderers import RayTracer, SphereLight

    from eden.utils.configs import EdenConfig

    config = EdenConfig(renderer_options=RayTracer(env_surface=None))
    light = {"pos": [1.0, 2.0, 3.0], "color": [0.5, 1.0, 0.5], "intensity": 4.0, "radius": 0.5}
    changed = config.with_overrides_from_dict({"renderer_options": {"lights": [light]}})
    path = tmp_path / "native_ray.json"
    changed.save_as_file(str(path))
    for cfg in (changed, EdenConfig.load_from_file(str(path))):
        assert isinstance(cfg.renderer_options.lights, GenesisList)
        assert cfg.renderer_options.lights == [SphereLight(**light)]


def test_env_surface_none_skips_loading_default_texture(monkeypatch):
    """Passing ``env_surface=None`` constructs offline without touching Genesis's default environment map."""
    import genesis as gs
    import pytest

    from eden.options import renderer as renderer_mod

    _env_texture.cache_clear()
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise RuntimeError("Set GS_HF_ASSETS_ACCEPT_DOWNLOAD=1 to approve downloads automatically.")

    monkeypatch.setattr(gs.textures, "ImageTexture", fail_if_called)
    try:
        opts = RayTracerOptions(env_surface=None)
        assert opts.env_surface is None
        assert not called

        with pytest.raises(RuntimeError, match=r"RayTracerOptions\(env_surface=None\)"):
            renderer_mod._env_texture()
    finally:
        _env_texture.cache_clear()


def test_default_env_texture_sharing_works_offline_with_local_image(tmp_path, monkeypatch):
    """Verify default texture caching and per-instance surface wrapping without network access."""
    import genesis as gs
    import numpy as np
    from PIL import Image

    img_path = tmp_path / "env.png"
    Image.fromarray(np.full((4, 8, 3), 128, dtype=np.uint8)).save(img_path)
    real_image_texture = gs.textures.ImageTexture
    _env_texture.cache_clear()
    monkeypatch.setattr(
        gs.textures,
        "ImageTexture",
        lambda *, image_path, **kw: real_image_texture(image_path=str(img_path), **kw),
    )
    try:
        a, b = RayTracerOptions(), RayTracerOptions()
        assert a.env_surface is not b.env_surface
        assert a.env_surface.emissive_texture is b.env_surface.emissive_texture
        assert a.env_surface.emissive_texture.image_array is b.env_surface.emissive_texture.image_array
    finally:
        _env_texture.cache_clear()

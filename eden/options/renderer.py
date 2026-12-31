"""Renderer configuration options (Lux)."""

import math
from typing import Literal

from genesis.typing import Vec2IType, Vec3FType
from pydantic import Field, model_validator

from eden.options.options import ConfigurableOptions

InteractionDirection = Literal["natural", "traditional"]


class LuxViewerOptions(ConfigurableOptions):
    """Interactive ``lux.Viewer`` settings (``LuxRendererOptions.viewer``).

    Parameters
    ----------
    res : tuple[int, int] | None
        Window resolution ``(width, height)`` in pixels. ``None`` uses ``(1280, 720)``.
    pos, lookat, up : array-like[float, float, float]
        Initial orbit camera position, look-at target, and up axis in world coordinates.
    fov : float
        Vertical field of view in degrees, in ``(0, 180)``.
    refresh_rate : float | None
        Viewer redraw cap in Hz. ``None`` follows ``min(1 / sim_dt, 60.0)``.
    realtime_factor : float | None
        Optional simulation pacing factor relative to wall-clock time (``None`` disables pacing).
    enable_gui : bool
        Whether to attach Lux's built-in ``ControlPanelPlugin`` overlay on open.
    update_on_setters : bool
        Whether solver state setters trigger an immediate viewer refresh.
    drag_direction, scroll_direction : {"natural", "traditional"} | None
        Orbit/pan drag and scroll-zoom direction. ``None`` defers to ``LUX_DRAG_DIRECTION`` /
        ``LUX_SCROLL_DIRECTION`` (defaulting to ``"natural"``).
    drag_sensitivity : float | None
        Positive multiplier scaling drag motions. ``None`` defers to ``LUX_DRAG_SENSITIVITY`` (default ``1.0``).
    enable_default_keybinds : bool
        Whether built-in viewer shortcuts (``1``-``4``, ``[``/``]``, ``.``/``,``, ``S``, ``Space``, ``N``, ``R``,
        ``O``, ``Z``, ``Esc``) are active. Set ``False`` when a keyboard teleop device or custom plugin owns keys.
    """

    res: Vec2IType | None = None
    pos: Vec3FType = (2.0, 0.0, 2.5)
    lookat: Vec3FType = (0.0, 0.0, 0.5)
    up: Vec3FType = (0.0, 0.0, 1.0)
    fov: float = 40.0
    refresh_rate: float | None = None
    realtime_factor: float | None = None
    enable_gui: bool = False
    update_on_setters: bool = True
    drag_direction: InteractionDirection | None = None
    scroll_direction: InteractionDirection | None = None
    drag_sensitivity: float | None = None
    enable_default_keybinds: bool = True

    @model_validator(mode="after")
    def _validate_viewer_options(self):
        if self.res is not None and (self.res[0] <= 0 or self.res[1] <= 0):
            raise ValueError(f"LuxViewerOptions.res must be positive (width, height), got {tuple(self.res)!r}.")
        if not (math.isfinite(self.fov) and 0.0 < self.fov < 180.0):
            raise ValueError(f"LuxViewerOptions.fov must be in (0, 180), got {self.fov!r}.")
        if self.refresh_rate is not None and not (math.isfinite(self.refresh_rate) and self.refresh_rate > 0.0):
            raise ValueError(f"LuxViewerOptions.refresh_rate must be finite and > 0, got {self.refresh_rate!r}.")
        if self.realtime_factor is not None and not (
            math.isfinite(self.realtime_factor) and self.realtime_factor > 0.0
        ):
            raise ValueError(f"LuxViewerOptions.realtime_factor must be finite and > 0, got {self.realtime_factor!r}.")
        if self.drag_sensitivity is not None and not (
            math.isfinite(self.drag_sensitivity) and self.drag_sensitivity > 0.0
        ):
            raise ValueError(
                f"LuxViewerOptions.drag_sensitivity must be finite and > 0, got {self.drag_sensitivity!r}."
            )
        return self


class LuxLightOptions(ConfigurableOptions):
    """One light of a Lux look, the fields of ``lux.Light``.

    A point on a surface receives ``color * intensity * attenuation * cone``, the attenuation being
    ``1 / (constant + quadratic * d**2)`` at distance ``d`` from a point or spot light (1 for a directional one).

    Parameters
    ----------
    kind : {"directional", "point", "spot"}
        The light's kind.
    pos : array-like[float, float, float]
        Position of a point or spot light.
    dir : array-like[float, float, float]
        Direction a directional light travels in, or a spot's axis.
    color : array-like[float, float, float]
        RGB in [0, 1].
    intensity : float
        Scales the colour.
    constant, quadratic : float
        The attenuation's terms.
    cutoff : float
        A spot's cone half-angle in degrees, in (0, 90].
    inner : float | None
        Half-angle in degrees within which a spot is at full strength; ``None`` is ``cutoff`` (a hard edge).
    shadow : bool
        Whether the light casts shadows (one shadow ray per pixel and light).
    range : float | None
        Distance in metres at which a point or spot light fades out; ``None`` for no fade.
    """

    kind: Literal["directional", "point", "spot"] = "directional"
    pos: Vec3FType = (0.0, 0.0, 0.0)
    dir: Vec3FType = (0.0, 0.0, -1.0)
    color: Vec3FType = (1.0, 1.0, 1.0)
    intensity: float = 1.0
    constant: float = 1.0
    quadratic: float = 0.0
    cutoff: float = 45.0
    inner: float | None = None
    shadow: bool = True
    range: float | None = None

    @model_validator(mode="after")
    def _validate_with_lux(self):
        """Fail at config time on what ``lux.Light`` would refuse at build (a zero direction, a cutoff out of range)."""
        self.to_lux()
        return self

    def to_lux(self):
        """The ``lux.Light`` these options describe."""
        import lux

        return lux.Light(**{name: getattr(self, name) for name in type(self).model_fields})


LuxLook = Literal["unlit", "rasterizer", "lights", "demo", "pathtracer"]


def _as_tuple(value):
    """``value`` as a tuple when it is a list, so a field read back from yaml compares equal to its tuple default."""
    return tuple(value) if isinstance(value, list) else value


class LuxRendererOptions(ConfigurableOptions):
    """Render every camera and viewer of the scene with Lux, a batched ray tracer reading the solver's poses directly.

    One ``lux.Renderer`` draws every camera of one resolution (and look) in every environment in one kernel launch,
    so every camera returns one image per environment. Genesis keeps an internal rasterizer context, which Lux reads
    for deformable meshes and debug markers; with ``show_viewer=True`` the interactive window is ``lux.Viewer``.

    Parameters
    ----------
    look : {"unlit", "rasterizer", "lights", "demo", "pathtracer"}
        How colours are shaded:

        - ``"unlit"``: each surface's base colour (vertex colours or texture times the material colour), the
          fastest. What a policy trained on segmentation-like colours needs.
        - ``"rasterizer"``: Genesis' rasterizer shading for the scene (``lux.shaders.Rasterizer``): pyrender's
          metallic-roughness BRDF under ``VisOptions``' lights and ambient light, the sky metals mirror, and shadow
          rays when ``shadows=True``. The default.
        - ``"lights"``: the lights of ``lights`` with ``ambient``, ``diffuse`` and ``materials``.
        - ``"demo"``: demo-quality physically based shading of Genesis' material factors, an environment map
          (``env_map``, or a procedural sky), a sun with shadows plus ``lights``, ambient occlusion and a tone mapper;
          ``samples`` renders averaged per frame and an AI denoiser with ``denoise`` (OptiX on CUDA, OIDN on
          Metal/CPU).
        - ``"pathtracer"``: multi-bounce Monte Carlo path tracing (``lux.shaders.PathTracer.from_scene``) with
          automatic glass/metal/emissive surface conversion, environment map, a sun plus ``lights``, Uncharted2
          tone mapping, ``samples`` renders averaged per frame and optional ``denoise``.
    shadows : bool
        Cast shadow rays for shadow-casting lights in the chosen look (ignored by ``"unlit"``, which refuses
        ``shadows=False``). Defaults to ``True``.
    lights : list[LuxLightOptions]
        Lights of the ``"lights"`` look, and extra lights of the ``"demo"`` and ``"pathtracer"`` looks.
    ambient : array-like[float, float, float]
        Ambient light of the ``"lights"`` look.
    diffuse : float
        Factor of the base colour under a light, for the ``"lights"`` look.
    materials : {"genesis", "linear", "pbr"}
        How surface colours are read: ``"genesis"`` as sRGB, ``"linear"`` as linear, ``"pbr"`` as PBR material
        factors. ``"demo"`` and ``"pathtracer"`` always read them as ``"pbr"``.
    transparency : bool
        Blend surfaces whose alpha is below 1 over what lies behind them. ``False`` draws every surface opaque.
    particles : {"auto", "surface", "particles"}
        How particle-based entities (SPH, MPM, PBD liquids) are rendered: ``"auto"`` follows Genesis (reconstructed
        surface mesh when marked as a surface, sphere particles otherwise), ``"surface"`` forces surface
        reconstruction, and ``"particles"`` forces GPU sphere-particle rendering (fast for batched RL).
    surface_backend : {"gpu", "cpu"}
        Reconstructor used for continuum fluid surface meshes: ``"gpu"`` (default, Lux's GPU-native reconstructor)
        or ``"cpu"`` (Genesis' ``pysplashsurf`` / ``levelset`` reconstructor).
    rt_cores : bool | "auto"
        Trace with OptiX on the RT cores. ``"auto"``, the default, falls back to Lux's own traversal where OptiX
        cannot run: off CUDA, before ``python tools/optix_ptx.py`` has built its programs, or for an output OptiX
        does not trace (the renderer's ``rt_unavailable`` says which). ``True`` raises there, ``False`` never tries.
        Faster for large images and many triangles, slower for tiny ones.
    samples : int
        Renders averaged into one frame by the ``"demo"`` and ``"pathtracer"`` looks (antialiasing and convergence).
    denoise : bool
        Run the AI denoiser on the ``"demo"`` or ``"pathtracer"`` look's mean (NVIDIA OptiX on CUDA, or Intel OIDN
        on Metal / CPU).
    env_map : str | None
        Environment light for the ``"demo"`` or ``"pathtracer"`` look: path of an equirectangular ``.hdr`` /
        ``.exr``, ``"splats"`` to bake an IBL and estimate matched directional lighting from the scene's
        :class:`~eden.options.splat.SplatOptions` (``EnvironmentMaps.from_splats`` + ``Lighting.from_env_map``),
        or ``None`` for a procedural sky.
    env_intensity : float
        Scale of the ``"demo"`` or ``"pathtracer"`` look's environment light (and estimated splat key light when
        ``env_map="splats"``).
    splat_ibl_origin : array-like[float, float, float]
        World-space ``(x, y, z)`` probe centre used when ``env_map="splats"`` bakes the splat capture into an
        environment map (typically the robot workspace centre).
    splat_ray_traced : bool
        When ``True`` under ``look="demo"`` or ``look="pathtracer"``, also trace the scene's Gaussian splats on
        secondary rays (``splats="renderer"``) so meshes reflect/refract the splats and receive diffuse GI and
        shadows from them.
    splat_shadows : bool
        Whether ray-traced splats cast volumetric shadows along direct-light shadow rays (applies when
        ``splat_ray_traced=True``).
    splat_cache : bool
        Enable Lux's tiled splat layer cache (``lux.Tuning(splat_cache=...)``). Keep ``True`` for static
        backgrounds; set ``False`` when updating Gaussian buffers every frame via
        ``lux.Renderer.set_splat_gaussians``.
    viewer : LuxViewerOptions
        Interactive ``lux.Viewer`` settings used when ``show_viewer=True`` (camera pose, resolution, navigation
        direction/sensitivity, built-in keybinds, and GUI overlay).
    """

    look: LuxLook = "rasterizer"
    shadows: bool = True
    lights: list[LuxLightOptions] = Field(default_factory=list)
    ambient: Vec3FType = (0.1, 0.1, 0.1)
    diffuse: float = 1.0
    materials: Literal["genesis", "linear", "pbr"] = "genesis"
    transparency: bool = True
    particles: Literal["auto", "surface", "particles"] = "auto"
    surface_backend: Literal["gpu", "cpu"] = "gpu"
    rt_cores: Literal["auto"] | bool = "auto"
    samples: int = 1
    denoise: bool = False
    env_map: str | None = None
    env_intensity: float = 1.0
    splat_ibl_origin: Vec3FType = (0.0, 0.0, 0.5)
    splat_ray_traced: bool = False
    splat_shadows: bool = True
    splat_cache: bool = True
    viewer: LuxViewerOptions = Field(default_factory=LuxViewerOptions)

    @model_validator(mode="after")
    def _validate_look(self):
        """Refuse fields the chosen look ignores, so a setting never silently does nothing."""
        if self.samples < 1:
            raise ValueError(f"LuxRendererOptions.samples must be >= 1, got {self.samples}")
        env_looks = ("demo", "pathtracer")
        demo_only = {
            "samples": 1,
            "denoise": False,
            "env_map": None,
            "env_intensity": 1.0,
            "splat_ibl_origin": (0.0, 0.0, 0.5),
            "splat_ray_traced": False,
        }
        if self.look not in env_looks:
            ignored = [name for name, default in demo_only.items() if _as_tuple(getattr(self, name)) != default]
            if ignored:
                raise ValueError(
                    f"LuxRendererOptions({', '.join(f'{n}={getattr(self, n)!r}' for n in ignored)}) applies to "
                    f"look='demo' or look='pathtracer' only, got look={self.look!r}. Set look='demo'/'pathtracer' or "
                    "drop the field."
                )
        if not self.splat_ray_traced and not self.splat_shadows:
            raise ValueError(
                "LuxRendererOptions(splat_shadows=False) requires splat_ray_traced=True (volumetric splat shadows "
                "only run when splats are ray-traced)."
            )
        if not all(math.isfinite(c) for c in self.splat_ibl_origin):
            raise ValueError(
                f"LuxRendererOptions.splat_ibl_origin must be finite, got {tuple(self.splat_ibl_origin)!r}."
            )
        if self.env_map != "splats" and _as_tuple(self.splat_ibl_origin) != (0.0, 0.0, 0.5):
            raise ValueError(
                f"LuxRendererOptions(splat_ibl_origin={tuple(self.splat_ibl_origin)!r}) requires env_map='splats', "
                f"got env_map={self.env_map!r}."
            )
        lights_only = {"ambient": (0.1, 0.1, 0.1), "diffuse": 1.0, "materials": "genesis"}
        if self.look != "lights":
            ignored = [name for name, default in lights_only.items() if _as_tuple(getattr(self, name)) != default]
            if ignored:
                raise ValueError(
                    f"LuxRendererOptions({', '.join(f'{n}={getattr(self, n)!r}' for n in ignored)}) applies to "
                    f"look='lights' only, got look={self.look!r}. Set look='lights' or drop the field."
                )
        if not all(math.isfinite(c) and c >= 0.0 for c in self.ambient) or not (
            math.isfinite(self.diffuse) and self.diffuse >= 0.0
        ):
            raise ValueError(
                f"LuxRendererOptions takes a finite, non-negative ambient and diffuse, got "
                f"ambient={tuple(self.ambient)!r}, diffuse={self.diffuse!r}."
            )
        if not (math.isfinite(self.env_intensity) and self.env_intensity >= 0.0):
            raise ValueError(f"LuxRendererOptions.env_intensity must be finite and >= 0, got {self.env_intensity!r}.")
        from lux.limits import MAX_LIGHTS

        # The "demo" and "pathtracer" looks add their sun to the lights.
        adds_sun = self.look in env_looks
        limit = MAX_LIGHTS - 1 if adds_sun else MAX_LIGHTS
        if len(self.lights) > limit:
            raise ValueError(
                f"LuxRendererOptions(look={self.look!r}) takes at most {limit} lights, got {len(self.lights)}"
                + (f" (Lux renders {MAX_LIGHTS}, and this look adds its sun)." if adds_sun else ".")
            )
        if self.look == "unlit" and not self.shadows:
            raise ValueError(
                "LuxRendererOptions(look='unlit') draws base colours with no lighting or shadows; drop shadows=False."
            )
        if self.look in ("unlit", "rasterizer") and self.lights:
            raise ValueError(
                f"LuxRendererOptions.lights is read by look='lights', look='demo', and look='pathtracer', got "
                f"look={self.look!r} with {len(self.lights)} light(s). look='rasterizer' takes its lights from the "
                "scene's VisOptions."
            )
        if self.look == "lights" and not self.lights:
            raise ValueError(
                "LuxRendererOptions(look='lights') needs at least one light in `lights`; without one every surface "
                "shows the ambient light alone. Use look='unlit' for the base colours."
            )
        return self

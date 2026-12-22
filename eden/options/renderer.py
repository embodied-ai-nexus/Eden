"""Renderer configuration options (Lux, ray tracer, madrona batch renderer)."""

import functools
import math
from typing import Any, Literal

import genesis as gs
from genesis.options.renderers import BatchRenderer, RayTracer, RendererOptions
from genesis.options.surfaces import Surface
from genesis.typing import Vec3FType
from pydantic import Field, model_validator

from eden.options.options import ConfigurableOptions


@functools.cache
def _env_texture() -> gs.textures.ImageTexture:
    """The ray tracer's default environment map, decoded on first use and shared by every instance.

    ``indoor_bright.png`` is an 11584x5792 panorama, so constructing the ``ImageTexture`` decodes
    ~770 MB of peak RSS and holds 192 MB of pixels. A plain class-body default would pay that on
    ``import eden`` -- in every test, CLI call and training run, whether or not anything renders
    with the ray tracer -- and pydantic would deep-copy the pixels again per instance.
    """
    return gs.textures.ImageTexture(image_path="textures/indoor_bright.png")


def _default_env_surface() -> Surface:
    """A fresh default environment surface wrapping the shared (lazily decoded) texture."""
    return gs.surfaces.Emission(emissive_texture=_env_texture())


class RayTracerOptions(RayTracer):
    """Options for the ray-tracing renderer.

    Parameters
    ----------
    env_surface : Surface, optional
        Environment surface.
    env_radius : float, optional
        Environment radius.
    env_pos : array-like[float, float, float], optional
        Environment position.
    env_euler : array-like[float, float, float], optional
        The euler angles of the environment, in degrees.
    lights : list of dict, optional
        List of lights. Each light is a dictionary with keys: ['pos', 'color', 'intensity', 'radius'].
        - 'pos': array-like[float, float, float]
        - 'color': array-like[float, float, float]
        - 'intensity': float
        - 'radius': float
    """

    state_limit: int = 2**25
    tracing_depth: int = 32
    rr_depth: int = 0
    rr_threshold: float = 0.95

    env_surface: Surface = Field(default_factory=_default_env_surface)
    env_radius: float = 15.0
    env_pos: Vec3FType = (0.0, 0.0, 0.0)
    env_euler: Vec3FType = (0, 0, 180)
    lights: list[dict[str, Any]] = Field(
        default_factory=lambda: [
            {
                "pos": (0.0, 0.0, 10.0),
                "radius": 2.0,
                "color": (15.0, 15.0, 15.0),
                "intensity": 10.0,
            },
        ]
    )


class BatchRendererOptions(BatchRenderer):
    """Options for the gs-madrona batch renderer, with declarative scene lights.

    Madrona renders **ambient-only until lights are added** (cameras come out
    near-black), and it bakes the light count at ``scene.build()`` time — so
    lights must be registered via ``gs.Scene.add_light`` *before* the build.
    The raw genesis ``gs.renderers.BatchRenderer`` has no ``lights`` field, so
    this eden subclass carries them declaratively (mirroring
    :attr:`RayTracerOptions.lights`); :class:`eden.envs.base.EnvBase` applies
    them right after scene creation.

    Parameters
    ----------
    lights : list of dict, optional
        One kwargs dict per ``gs.Scene.add_light`` call, e.g.
        ``{"pos": (0.5, 0.5, 2.0), "dir": (0, 0, -1), "intensity": 3.0,
        "directional": True, "castshadow": False}``.
    """

    lights: list[dict[str, Any]] = Field(default_factory=list)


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
        The attenuation's terms. gs-madrona's spots have constant 1 and quadratic ``attenuation``.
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


class LuxRendererOptions(ConfigurableOptions, RendererOptions):
    """Render every camera of the scene with Lux, a batched ray tracer that reads the rigid solver's link poses.

    One ``lux.Renderer`` draws every camera of one resolution (and look) in every environment in one kernel launch,
    so a camera returns one image per environment, as Genesis' batch renderer does. Genesis builds only its
    rasterizer context, which Lux reads for deformable meshes and debug markers; with ``show_viewer`` the
    interactive window is ``lux.Viewer`` instead of Genesis' viewer.

    Parameters
    ----------
    look : {"unlit", "rasterizer", "lights", "demo", "pathtracer"}
        How colours are shaded:

        - ``"unlit"``: each surface's base colour (vertex colours or texture times the material colour), the
          fastest. What a policy trained on segmentation-like colours needs.
        - ``"rasterizer"``: Genesis' rasterizer shading for the scene (``lux.shaders.Rasterizer``): pyrender's
          metallic-roughness BRDF under ``VisOptions``' lights and ambient light, the sky metals mirror, and shadow
          rays when ``EnvOptions.rasterizer_shadows``. The default.
        - ``"lights"``: the lights of ``lights`` with ``ambient``, ``diffuse`` and ``materials``. With
          ``materials="linear"``, ``ambient=(0.05,) * 3`` and ``diffuse=1`` it is gs-madrona's lighting model.
        - ``"demo"``: demo-quality images in the role of the Nyx path tracer: physically based shading of
          Genesis' material factors, an environment map (``env_map``, or a procedural sky), a sun with shadows
          plus ``lights``, ambient occlusion and a tone mapper; ``samples`` renders averaged per frame and the
          OptiX denoiser with ``denoise`` (CUDA only).
        - ``"pathtracer"``: multi-bounce Monte Carlo path tracing (``lux.shaders.PathTracer.from_scene``) with
          automatic glass/metal/emissive surface conversion, environment map, a sun plus ``lights``, Uncharted2
          tone mapping, ``samples`` renders averaged per frame and optional ``denoise`` (CUDA only).
    lights : list[LuxLightOptions]
        Lights of the ``"lights"`` look, and extra lights of the ``"demo"`` and ``"pathtracer"`` looks.
    ambient : array-like[float, float, float]
        Ambient light of the ``"lights"`` look.
    diffuse : float
        Factor of the base colour under a light, for the ``"lights"`` look.
    materials : {"genesis", "linear", "nyx"}
        How surface colours are read: ``"genesis"`` as sRGB (Genesis' rasterizer), ``"linear"`` as linear
        (gs-madrona), ``"nyx"`` as gs_nyx_plugin exports them. ``"demo"`` and ``"pathtracer"`` always read them
        as ``"nyx"``.
    transparency : bool
        Blend surfaces whose alpha is below 1 over what lies behind them. ``False`` draws every surface opaque, as
        gs-madrona does.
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
        ``splat_options`` (``EnvironmentMaps.from_splats`` + ``Lighting.from_env_map``), or ``None`` for a
        procedural sky.
    env_intensity : float
        Scale of the ``"demo"`` or ``"pathtracer"`` look's environment light (and estimated splat key light when
        ``env_map="splats"``).
    splat_ibl_origin : array-like[float, float, float]
        World-space ``(x, y, z)`` probe centre used when ``env_map="splats"`` bakes the splat capture into an
        environment map (typically the robot workspace centre).
    """

    look: LuxLook = "rasterizer"
    lights: list[LuxLightOptions] = Field(default_factory=list)
    ambient: Vec3FType = (0.1, 0.1, 0.1)
    diffuse: float = 1.0
    materials: Literal["genesis", "linear", "nyx"] = "genesis"
    transparency: bool = True
    particles: Literal["auto", "surface", "particles"] = "auto"
    surface_backend: Literal["gpu", "cpu"] = "gpu"
    rt_cores: Literal["auto"] | bool = "auto"
    samples: int = 1
    denoise: bool = False
    env_map: str | None = None
    env_intensity: float = 1.0
    splat_ibl_origin: Vec3FType = (0.0, 0.0, 0.5)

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
        }
        if self.look not in env_looks:
            ignored = [name for name, default in demo_only.items() if _as_tuple(getattr(self, name)) != default]
            if ignored:
                raise ValueError(
                    f"LuxRendererOptions({', '.join(f'{n}={getattr(self, n)!r}' for n in ignored)}) applies to "
                    f"look='demo' or look='pathtracer' only, got look={self.look!r}. Set look='demo'/'pathtracer' or "
                    "drop the field."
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

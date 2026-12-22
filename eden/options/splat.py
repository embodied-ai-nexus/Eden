"""Gaussian-splat scene options for Lux (``SplatOptions`` and ``PCDOptions``)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from genesis.typing import UnitVec4FType, Vec3FType
from pydantic import Field, model_validator

from eden.options.options import ConfigurableOptions, DynamicConfigurableOptions
from eden.utils.assets import get_asset_path
from eden.utils.misc import resolve_local_dir


def _collect_pcds_into_extra(extra: dict | None) -> None:
    """Move all :class:`PCDOptions` entries in ``extra`` into ``extra["pcds"]`` in place.

    ``SplatOptions`` accepts named PCD entries as extras (e.g. ``SplatOptions(bg=PCDOptions(...))``)
    and exposes them as a single ``pcds`` dict on the instance.

    A saved config serializes those entries as the already-collected ``pcds`` dict, so on
    reconstruction they arrive under ``extra["pcds"]`` rather than as top-level extras. Seed
    from any existing ``pcds`` dict first so the round-trip preserves them instead of silently
    dropping every PCD on load.
    """
    if not extra:
        return
    existing = extra.get("pcds")
    pcds = dict(existing) if isinstance(existing, dict) else {}
    for key in list(extra):
        value = extra[key]
        if isinstance(value, PCDOptions):
            pcds[key] = value
            del extra[key]
    extra["pcds"] = pcds


class PCDOptions(ConfigurableOptions):
    """One Gaussian-splat asset slot rendered natively by Lux (``.ply`` or ``.spz``).

    Parameters
    ----------
    path : str
        Path to a ``.ply`` or ``.spz`` Gaussian-splat file (3DGS or 2DGS), fetched from
        ``registry``/``dataset`` when it is not a local file.
    local_dir : str | None
        Where the file is cached. Unset, it is ``assets_subdir`` under the asset root, resolved when the
        options are built (:meth:`resolve_local_dir`), so a saved config's ``local_dir`` stays unset.
    assets_subdir : str
        Subdirectory of the asset root that an unset ``local_dir`` means; empty is the root.
    scale : float
        Uniform scale factor (> 0).
    pos : array-like[float, float, float]
        Translation in the world frame (or the attached link's frame when ``attach_entity`` is set).
    quat : array-like[float, float, float, float]
        Rotation as a w-first unit quaternion ``(w, x, y, z)``.
    multiplier : float
        Per-splat linear radiance multiplier (>= 0). ``1.0`` leaves the splat unchanged.
    tint : array-like[float, float, float]
        Per-channel multiplicative RGB tint (>= 0), applied on top of ``multiplier``.
    attach_entity : str | None
        Name of the scene entity whose pose drives this splat per environment. ``None`` marks a
        static world-frame splat.
    attach_link : str | None
        Optional link name on ``attach_entity`` to bind to (defaults to the entity's base link).
    hides : list[str]
        Scene entity names hidden from rendering where this splat is drawn (for example ``["plane"]``
        when a splat table stands in for the collision floor). Hidden entities still collide.
    shadow_strength : float
        Share of the splat's colour darkened by mesh-on-splat shadows, in ``[0, 1]`` (``0.0`` disables
        shadows on this splat).
    shadow_radius : float
        Angular half-angle in degrees, in ``[0, 90]``, for soft mesh-on-splat shadow penumbrae
        (``0.0`` traces a single hard ray per light).
    shadow_samples : int
        Jittered shadow rays per shadow-casting light when ``shadow_radius > 0`` (>= 1).
    shadow_smooth : int
        Edge-preserving à-trous inverse-depth smoothing passes for mesh-on-splat shadows, in ``[0, 8]``
        (``0`` disables filtering).
    composite : {"depth", "background"}
        How primary camera rays composite this splat against simulated meshes: ``"depth"`` (default)
        interleaves Gaussians with meshes in 3D; ``"background"`` draws the splat strictly behind
        visible (non-hidden) meshes regardless of Z-depth while still receiving shadows where the
        splat is visible (ideal for uncalibrated real-to-sim background captures).
    """

    path: str
    registry: str = "Kashu7100"
    dataset: str = "eden_assets"
    local_dir: str | None = None
    assets_subdir: str = ""
    scale: float = 1.0
    pos: Vec3FType = (0.0, 0.0, 0.0)
    quat: UnitVec4FType = (1.0, 0.0, 0.0, 0.0)
    multiplier: float = 1.0
    tint: Vec3FType = (1.0, 1.0, 1.0)
    attach_entity: str | None = None
    attach_link: str | None = None
    hides: list[str] = Field(default_factory=list)
    shadow_strength: float = 0.5
    shadow_radius: float = 0.0
    shadow_samples: int = 1
    shadow_smooth: int = 3
    composite: Literal["depth", "background"] = "depth"

    @model_validator(mode="after")
    def _validate_lux_fields(self):
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(f"PCDOptions.scale must be finite and > 0, got {self.scale!r}.")
        if not math.isfinite(self.multiplier) or self.multiplier < 0.0:
            raise ValueError(f"PCDOptions.multiplier must be finite and >= 0, got {self.multiplier!r}.")
        if any(not math.isfinite(c) or c < 0.0 for c in self.tint):
            raise ValueError(f"PCDOptions.tint values must be finite and >= 0, got {self.tint!r}.")
        if not math.isfinite(self.shadow_strength) or not 0.0 <= self.shadow_strength <= 1.0:
            raise ValueError(f"PCDOptions.shadow_strength must be in [0, 1], got {self.shadow_strength!r}.")
        if not math.isfinite(self.shadow_radius) or not 0.0 <= self.shadow_radius <= 90.0:
            raise ValueError(f"PCDOptions.shadow_radius must be in [0, 90] degrees, got {self.shadow_radius!r}.")
        if self.shadow_samples < 1:
            raise ValueError(f"PCDOptions.shadow_samples must be >= 1, got {self.shadow_samples!r}.")
        if not 0 <= self.shadow_smooth <= 8:
            raise ValueError(f"PCDOptions.shadow_smooth must be in [0, 8], got {self.shadow_smooth!r}.")
        if self.attach_link is not None and self.attach_entity is None:
            raise ValueError(f"PCDOptions.attach_link={self.attach_link!r} requires `attach_entity` to be set.")
        return self

    def resolve_local_dir(self) -> str:
        """Where the file is cached: ``local_dir``, else ``assets_subdir`` under the asset root."""
        return resolve_local_dir(self.local_dir, self.assets_subdir)

    def model_post_init(self, context):
        super().model_post_init(context)
        self.path = get_asset_path(
            self.path,
            registry=self.registry,
            dataset=self.dataset,
            local_dir=self.resolve_local_dir(),
        )


class SplatOptions(DynamicConfigurableOptions):
    """Gaussian-splat scene options rendered natively by Lux inside :class:`~eden.envs.base.EnvBase`.

    Every camera of an environment with ``splat_options`` (and its ``lux.Viewer``)
    renders the declared :class:`PCDOptions` slots directly through ``lux.Renderer(splats=...)`` with
    depth occlusion, entity-attached per-env motion, hidden proxy entities (``PCDOptions.hides``),
    and mesh-on-splat shadows — on CUDA, Metal, and CPU alike, with no separate splat env subclass or
    overlay pass.

    Parameters
    ----------
    ray_traced : bool
        When ``True`` under ``LuxRendererOptions(look="demo")`` or ``look="pathtracer"``, also trace
        the splats on secondary rays (``splats="renderer"``) so meshes reflect/refract the splats and
        receive diffuse GI and shadows from them.
    splat_shadows : bool
        Whether ray-traced splats cast volumetric shadows along direct-light shadow rays (applies when
        ``ray_traced=True``).
    splat_cache : bool
        Enable Lux's tiled splat layer cache (``lux.Tuning(splat_cache=...)``). Keep ``True`` for
        static backgrounds; set ``False`` when updating Gaussian buffers every frame with
        ``lux.Renderer.set_splat_gaussians``.
    *
    <pcd_name> : PCDOptions
        Named Gaussian-splat slots (``.ply`` or ``.spz``). Collected into :attr:`pcds`.
    """

    ray_traced: bool = False
    splat_shadows: bool = True
    splat_cache: bool = True

    if TYPE_CHECKING:
        pcds: dict[str, PCDOptions] = Field(default_factory=dict)

    def model_post_init(self, context):
        super().model_post_init(context)
        _collect_pcds_into_extra(self.__pydantic_extra__)

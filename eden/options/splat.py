"""Gaussian-splat scene asset options for Lux (:class:`SplatOptions`)."""

from __future__ import annotations

import math
from typing import Literal

from genesis.typing import UnitVec4FType, Vec3FType
from pydantic import Field, model_validator

from eden.options.options import ConfigurableOptions
from eden.utils.assets import get_asset_path
from eden.utils.misc import resolve_local_dir


class SplatOptions(ConfigurableOptions):
    """One Gaussian-splat scene asset (``.ply`` or ``.spz``) placed in :class:`~eden.options.entities.SceneOptions`.

    Every camera of the environment (and its ``lux.Viewer``) renders all :class:`SplatOptions`
    declared in ``scene_options`` natively through ``lux.Renderer(splats=...)`` with depth
    occlusion, entity-attached per-env motion, hidden collision proxy entities (``hides``), and
    mesh-on-splat shadows — on CUDA, Metal, and CPU alike. Scene-wide splat rendering knobs
    (``splat_ray_traced``, ``splat_shadows``, ``splat_cache``, ``env_map="splats"``,
    ``splat_ibl_origin``) live on :class:`~eden.options.renderer.LuxRendererOptions`.

    Parameters
    ----------
    path : str
        Path to a ``.ply`` or ``.spz`` Gaussian-splat file (3DGS or 2DGS), fetched from
        ``registry``/``dataset`` via :meth:`fetch_asset` when it is not a local file.
    registry : str
        Hugging Face owner / namespace holding ``dataset``.
    dataset : str
        Hugging Face dataset repo name.
    local_dir : str | None
        Where the file is cached. Unset, it is ``assets_subdir`` under the asset root, resolved
        when built (:meth:`resolve_local_dir`), so a saved config's ``local_dir`` stays unset.
    assets_subdir : str
        Subdirectory of the asset root that an unset ``local_dir`` means; empty is the root.
    scale : float
        Uniform scale factor (> 0).
    pos : array-like[float, float, float]
        Translation in the world frame (or the attached link's frame when ``attach_entity_name`` is set).
    quat : array-like[float, float, float, float]
        Rotation as a w-first unit quaternion ``(w, x, y, z)``.
    multiplier : float
        Per-splat linear radiance multiplier (>= 0). ``1.0`` leaves the splat unchanged.
    tint : array-like[float, float, float]
        Per-channel multiplicative RGB tint (>= 0), applied on top of ``multiplier``.
    attach_entity_name : str | None
        Name of the scene entity whose pose drives this splat per environment. ``None`` marks a
        static world-frame splat.
    attach_link_name : str | None
        Optional link name on ``attach_entity_name`` to bind to (defaults to the entity's base link).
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
    attach_entity_name: str | None = None
    attach_link_name: str | None = None
    hides: list[str] = Field(default_factory=list)
    shadow_strength: float = 0.5
    shadow_radius: float = 0.0
    shadow_samples: int = 1
    shadow_smooth: int = 3
    composite: Literal["depth", "background"] = "depth"

    @model_validator(mode="after")
    def _validate_lux_fields(self):
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(f"SplatOptions.scale must be finite and > 0, got {self.scale!r}.")
        if not math.isfinite(self.multiplier) or self.multiplier < 0.0:
            raise ValueError(f"SplatOptions.multiplier must be finite and >= 0, got {self.multiplier!r}.")
        if any(not math.isfinite(c) or c < 0.0 for c in self.tint):
            raise ValueError(f"SplatOptions.tint values must be finite and >= 0, got {self.tint!r}.")
        if not math.isfinite(self.shadow_strength) or not 0.0 <= self.shadow_strength <= 1.0:
            raise ValueError(f"SplatOptions.shadow_strength must be in [0, 1], got {self.shadow_strength!r}.")
        if not math.isfinite(self.shadow_radius) or not 0.0 <= self.shadow_radius <= 90.0:
            raise ValueError(f"SplatOptions.shadow_radius must be in [0, 90] degrees, got {self.shadow_radius!r}.")
        if self.shadow_samples < 1:
            raise ValueError(f"SplatOptions.shadow_samples must be >= 1, got {self.shadow_samples!r}.")
        if not 0 <= self.shadow_smooth <= 8:
            raise ValueError(f"SplatOptions.shadow_smooth must be in [0, 8], got {self.shadow_smooth!r}.")
        if self.attach_link_name is not None and self.attach_entity_name is None:
            raise ValueError(
                f"SplatOptions.attach_link_name={self.attach_link_name!r} requires `attach_entity_name` to be set."
            )
        return self

    def resolve_local_dir(self) -> str:
        """Where the file is cached: ``local_dir``, else ``assets_subdir`` under the asset root."""
        return resolve_local_dir(self.local_dir, self.assets_subdir)

    def fetch_asset(self, path: str | None = None) -> str:
        """The local path of ``path`` (default: ``self.path``), fetched from the Hub dataset if missing."""
        return get_asset_path(
            self.path if path is None else path,
            registry=self.registry,
            dataset=self.dataset,
            local_dir=self.resolve_local_dir(),
        )

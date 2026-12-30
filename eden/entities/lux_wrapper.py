"""Scene-level Lux wrapper: batched ``lux.Renderer`` groups, Gaussian splats, IBL baking, and ``lux.Viewer``.

Every env owns one :class:`LuxWrapper` (``env.lux_wrapper``). It groups the scene's
:class:`~eden.entities.camera.Camera` instances by resolution, depth convention, debug-marker flag, and
:class:`~eden.options.renderer.LuxRendererOptions`, creating one ``lux.Renderer`` per group so one kernel launch
draws every camera of a group in every environment. It also loads :class:`~eden.options.splat.SplatOptions` into
``lux.splats.Splat`` slots, bakes splat environment maps when ``env_map="splats"``, and opens ``lux.Viewer`` when
``show_viewer=True``.

A group's renderer compiles only the image kinds asked of it: it is created on the group's first render with the
requested kinds, and rebuilt with the union when a later render asks for an image kind it lacks. A group renders
again only when stale (solver geometry changed, camera moved, lights/textures/deformables/markers changed, or a
camera follows an entity); otherwise a repeat read in the same step reuses the previous render.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch
from genesis.options import FisheyeLens

import eden as en
from eden.utils.misc import resolve_named_entity

if TYPE_CHECKING:
    import lux
    from lux.splats import Splat, SplatAsset
    from lux.viewer import Viewer

    from eden.entities.camera import Camera
    from eden.envs.base import EnvBase
    from eden.options.renderer import LuxRendererOptions
    from eden.options.splat import SplatOptions

IMAGE_KINDS = ("rgb", "depth", "segmentation", "normal")
# Exposure EV matching f/4, 1/24 s, ISO 100 (calibration constant 1.2) for the studio "demo" look.
_STUDIO_EXPOSURE_EV = -math.log2(1.2 * (4.0**2) * 24 * 100 / 32000)
# Map Eden's public LuxRendererOptions.materials names onto lux.Lighting.materials values.
_LUX_MATERIALS = {"genesis": "genesis", "linear": "linear", "pbr": "nyx"}


def lux_outputs(
    options: LuxRendererOptions,
    scene,
    kinds: frozenset[str],
    *,
    markers: bool = False,
    accumulate: bool | None = None,
    splat_options: SplatOptions | None = None,
    has_splats: bool = False,
    splat_ibl_maps=None,
) -> lux.Outputs:
    """The ``lux.Outputs`` of ``options``' look for the images ``kinds`` (a subset of :data:`IMAGE_KINDS`).

    The look shades the colours only; depth, segmentation and normals are the same in every look.
    """
    import lux
    from lux import shaders

    rgb = "rgb" in kinds
    kw = {
        "depth": lux.Depth(miss="far") if "depth" in kinds else False,
        "segmentation": True if "segmentation" in kinds else None,
        "normals": "world" if "normal" in kinds else None,
        "rgb": rgb,
        "transparency": options.transparency,
        "markers": markers and rgb,
    }
    if not rgb:
        return lux.Outputs(**kw)
    if options.look == "rasterizer":
        # Genesis' rasterizer (pyrender's mesh.frag): its metallic-roughness BRDF with the specular term and the sky
        # metals mirror, VisOptions' lights and ambient light, and shadow rays controlled by options.shadows.
        lighting = replace(lux.Lighting.rasterizer(scene), shadows=options.shadows)
        vis = getattr(getattr(scene, "options", None), "vis", None)
        kw["shader"] = shaders.Rasterizer(lighting, plane_reflection=bool(getattr(vis, "plane_reflection", False)))
    elif options.look == "lights":
        kw["lighting"] = lux.Lighting(
            lights=tuple(light.to_lux() for light in options.lights),
            ambient=tuple(options.ambient),
            diffuse=options.diffuse,
            materials=_LUX_MATERIALS[options.materials],
            shadows=options.shadows,
            opaque=not options.transparency,
        )
    elif options.look in ("demo", "pathtracer"):
        use_splat_ibl = options.env_map == "splats"
        if use_splat_ibl:
            if splat_ibl_maps is None:
                raise ValueError(
                    "LuxRendererOptions(env_map='splats') requires non-empty `splat_options` on the config so Lux "
                    "can bake an environment map from the Gaussian splats."
                )
            maps = splat_ibl_maps
            estimated = lux.Lighting.from_env_map(
                maps,
                method="sun",
                upper_hemisphere=True,
                ambient=False,
                shadows=options.shadows,
                intensity=4.5 * options.env_intensity,
                materials=_LUX_MATERIALS["pbr"],
            )
            lighting = lux.Lighting(
                lights=(*estimated.lights, *(light.to_lux() for light in options.lights)),
                ambient=(0.0, 0.0, 0.0),
                diffuse=1.0,
                materials=_LUX_MATERIALS["pbr"],
                shadows=options.shadows,
            )
        else:
            sun = lux.Light(
                kind="directional",
                dir=(0.55, 0.25, -1.0),
                color=(1.0, 0.96, 0.9),
                intensity=8.0,
                shadow=options.shadows,
            )
            lighting = lux.Lighting(
                lights=(sun, *(light.to_lux() for light in options.lights)),
                ambient=(0.0, 0.0, 0.0),
                diffuse=1.0,
                materials=_LUX_MATERIALS["pbr"],
                shadows=options.shadows,
            )
            env_map = options.env_map if options.env_map is not None else shaders.sky()
            maps = shaders.EnvironmentMaps([env_map], size=(1024, 512), background=True)
        ray_traced_splats = (
            "renderer" if (has_splats and splat_options is not None and splat_options.ray_traced) else None
        )
        splat_shadows = bool(splat_options.splat_shadows) if splat_options is not None else True
        if options.look == "demo":
            if use_splat_ibl:
                kw["shader"] = shaders.Pbr(
                    env_maps=maps,
                    env_intensity=2.4 * options.env_intensity,
                    lighting=lighting,
                    occlusion=shaders.Occlusion(max_distance=0.5),
                    splats=ray_traced_splats,
                    splat_shadows=splat_shadows,
                )
                kw["post"] = (shaders.Exposure(0.85), shaders.ToneMap("aces"))
            else:
                # Studio PBR look: Genesis' material factors, a sun with shadows under the environment map, ambient
                # occlusion within 0.5 m, exposure and a Reinhard tone mapper.
                kw["shader"] = shaders.Pbr(
                    env_maps=maps,
                    env_intensity=2.0 * options.env_intensity,
                    lighting=lighting,
                    occlusion=shaders.Occlusion(max_distance=0.5),
                    splats=ray_traced_splats,
                    splat_shadows=splat_shadows,
                )
                kw["post"] = (shaders.Exposure(_STUDIO_EXPOSURE_EV), shaders.ToneMap("reinhard"))
        else:
            # Multi-bounce Monte Carlo path tracing with automatic Glass/Metal/Emission conversion and Uncharted2
            # tone mapping.
            kw["shader"] = shaders.PathTracer.from_scene(
                scene,
                lighting=lighting,
                env_maps=maps,
                env_intensity=options.env_intensity,
                particles=options.particles,
                splats=ray_traced_splats,
                splat_shadows=splat_shadows,
            )
            kw["post"] = (shaders.ToneMap("uncharted2"),)
        kw["accumulate"] = (options.samples > 1 or options.denoise) if accumulate is None else accumulate
        kw["denoise"] = options.denoise
    return lux.Outputs(**kw)


@dataclass
class _CameraGroup:
    """Cameras that one ``lux.Renderer`` draws: one resolution, look, and depth convention."""

    res: tuple[int, int]
    markers: bool
    options: LuxRendererOptions
    convention: str = "planar"
    cameras: list[Camera] = field(default_factory=list)
    renderer: lux.Renderer | None = None
    kinds: frozenset[str] = frozenset()
    trackers: list = field(default_factory=list)
    rendered_version: int = -1
    rendered_splat_version: int = -1
    rendered_lights_version: int = -1
    # Counts the renders at a new scene state, so that the unshadowed RGB of a state is rendered once.
    state: int = 0
    unshadowed: torch.Tensor | None = None  # (N, n_cams, H, W, 3): the RGB of ``unshadowed_state`` without shadows
    unshadowed_state: int = -1
    buffers_unshadowed: bool = False  # the renderer's buffers hold the unshadowed render, not the images


class LuxWrapper:
    """Scene-level Lux wrapper owned by :class:`~eden.envs.base.EnvBase`.

    Manages batched ``lux.Renderer`` groups for every :class:`~eden.entities.camera.Camera` in the scene,
    Gaussian-splat assets and IBL baking, and the interactive ``lux.Viewer``.

    Parameters
    ----------
    env : EnvBase
        The env whose scene Lux renders.
    options : LuxRendererOptions
        The default look and tuning of the scene's renderers and viewer.
    """

    def __init__(self, env: EnvBase, options: LuxRendererOptions):
        self._env = env
        self.options = options
        self.cameras: list[Camera] = []
        self._groups: dict[tuple, _CameraGroup] = {}
        self.splats: list[Splat] = []
        self.splat_assets: dict[str, SplatAsset] = {}
        self._splat_ibl_cache: dict[tuple[float, float, float], object] = {}
        self._orig_visualizer_update = None
        self._built = False

    def register_camera(self, camera: Camera) -> tuple[_CameraGroup, int]:
        """Assign ``camera`` (before ``scene.build()``) to its batched group and return ``(group, index)``."""
        if self._built:
            raise RuntimeError(f"Camera {camera.display_name} was registered with Lux after the scene was built.")
        res = (int(camera.cam_resolution[0]), int(camera.cam_resolution[1]))
        options = camera._options.lux_options or self.options
        convention = "radial" if camera.model == "fisheye" or isinstance(camera.lens, FisheyeLens) else "planar"
        key = (res, bool(camera.debug), convention, options.model_dump_json())
        group = self._groups.setdefault(
            key, _CameraGroup(res=res, markers=bool(camera.debug), options=options, convention=convention)
        )
        index = len(group.cameras)
        group.cameras.append(camera)
        self.cameras.append(camera)
        return group, index

    def _build_splats(self) -> None:
        """Load Gaussian-splat assets declared on ``env.splat_options`` into ``lux.splats.Splat`` slots."""
        splat_options = self._env.splat_options
        self.splats = []
        self.splat_assets = {}
        self._splat_ibl_cache = {}
        if splat_options is None or not splat_options.pcds:
            return

        from lux.splats import Splat, SplatAsset

        for name, pcd in splat_options.pcds.items():
            asset = SplatAsset.from_file(pcd.path)
            self.splat_assets[name] = asset
            entity = None
            link = None
            if pcd.attach_entity is not None:
                ent = resolve_named_entity(
                    self._env.entities,
                    pcd.attach_entity,
                    hint=f"Splat PCD '{name}' attaches to it via `attach_entity`.",
                )
                entity = ent.entity
                if pcd.attach_link is not None:
                    # Validate the link name eagerly at build time rather than letting Lux raise later.
                    ent.get_link(pcd.attach_link)
                    link = pcd.attach_link
            hidden = []
            for hidden_name in pcd.hides:
                hidden_ent = resolve_named_entity(
                    self._env.entities,
                    hidden_name,
                    hint=f"Splat PCD '{name}' hides it via `hides`.",
                )
                hidden.append(hidden_ent.entity)
            self.splats.append(
                Splat(
                    asset,
                    entity=entity,
                    link=link,
                    pos=tuple(float(v) for v in pcd.pos),
                    quat=tuple(float(v) for v in pcd.quat),
                    scale=float(pcd.scale),
                    hides=tuple(hidden),
                    shadow_strength=float(pcd.shadow_strength),
                    tint=tuple(float(v) for v in pcd.tint),
                    multiplier=float(pcd.multiplier),
                    shadow_radius=float(pcd.shadow_radius),
                    shadow_samples=int(pcd.shadow_samples),
                    shadow_smooth=int(pcd.shadow_smooth),
                    composite=pcd.composite,
                )
            )

    def _splat_ibl(self, options: LuxRendererOptions):
        """Bake (and cache) an ``EnvironmentMaps`` bank from ``self.splats`` when ``env_map='splats'``."""
        if options.env_map != "splats":
            return None
        if not self.splats:
            raise ValueError(
                "LuxRendererOptions(env_map='splats') requires non-empty `splat_options` on the config so Lux can "
                "bake an environment map from the Gaussian splats."
            )
        origin = tuple(float(v) for v in options.splat_ibl_origin)
        maps = self._splat_ibl_cache.get(origin)
        if maps is None:
            from lux import shaders

            maps = shaders.EnvironmentMaps.from_splats(
                self.splats,
                origin=origin,
                size=(256, 128),
                levels=6,
                background=True,
                background_color="mean",
            )
            self._splat_ibl_cache[origin] = maps
        return maps

    def build(self) -> None:
        """Load Gaussian splats and build every registered camera's ``lux.Camera`` once the scene is built."""
        self._build_splats()
        if not self.splats and (
            self.options.env_map == "splats" or any(g.options.env_map == "splats" for g in self._groups.values())
        ):
            raise ValueError(
                "LuxRendererOptions(env_map='splats') requires non-empty `splat_options` on the config so Lux can "
                "bake an environment map from the Gaussian splats."
            )
        for camera in self.cameras:
            camera._build_lux_camera()
        self._built = True

    def open_viewer(self, viewer_options, *, headless: bool = False) -> Viewer:
        """Open ``lux.Viewer`` on the built scene.

        Shows one environment through an orbit camera at ``viewer_options``' pose, in the scene's look with debug
        markers and runtime debug-view switching enabled (key S switches to Lux's headlight look). Updates on
        ``scene.step()``, on solver setters (``update_on_setters``), and, for kinematic replay loops, on
        ``scene.visualizer.update()``. Holds stepping to ``viewer_options.realtime_factor`` times real time and
        supports plugins via ``viewer.add_plugin(...)``.
        """
        import lux

        scene = self._env.scene
        res = tuple(viewer_options.res) if viewer_options.res is not None else (1280, 720)
        viewer_accumulate = True if self.options.look in ("demo", "pathtracer") else None
        splat_options = self._env.splat_options
        has_splats = bool(self.splats)
        looks = {
            self.options.look: lux_outputs(
                self.options,
                scene,
                frozenset(IMAGE_KINDS),
                markers=True,
                accumulate=viewer_accumulate,
                splat_options=splat_options,
                has_splats=has_splats,
                splat_ibl_maps=self._splat_ibl(self.options),
            ),
            "headlight": None,
        }
        settings = lux.RenderSettings(
            particles=self.options.particles,
            surface_backend=self.options.surface_backend,
            debug=True,
        )
        tuning = lux.Tuning(
            rt_cores=self.options.rt_cores,
            splat_cache=splat_options.splat_cache if splat_options is not None else True,
        )
        raw_rate = getattr(viewer_options, "refresh_rate", None)
        refresh_rate = min(float(raw_rate), 60.0) if raw_rate is not None and float(raw_rate) > 0.0 else 60.0
        plugins = []
        if getattr(viewer_options, "enable_gui", False):
            from lux.viewer import ControlPanelPlugin

            plugins.append(ControlPanelPlugin())
        viewer = lux.Viewer(
            scene,
            res=res,
            outputs=looks,
            pos=tuple(viewer_options.camera_pos),
            lookat=tuple(viewer_options.camera_lookat),
            up=tuple(viewer_options.camera_up),
            fov=float(viewer_options.camera_fov),
            settings=settings,
            tuning=tuning,
            refresh_rate=refresh_rate,
            title="Eden (Lux)",
            plugins=plugins,
            realtime_factor=viewer_options.realtime_factor,
            splats=self.splats,
            update_on_setters=bool(getattr(viewer_options, "update_on_setters", True)),
            headless=headless,
        )
        if self._orig_visualizer_update is None:
            self._orig_visualizer_update = scene.visualizer.update
        visualizer_update = self._orig_visualizer_update

        def update(*args, **kwargs):
            result = visualizer_update(*args, **kwargs)
            if viewer.is_open:
                viewer.update(force=bool(kwargs.get("force", False)))
            return result

        # An instance attribute: this scene's visualizer also updates the Lux window, for every caller of update().
        scene.visualizer.update = update
        return viewer

    def casts_shadows(self, group: _CameraGroup) -> bool:
        """Whether ``group``'s look shows shadows."""
        options = group.options
        if not options.shadows:
            return False
        if options.look == "rasterizer":
            return bool(self._env.scene.options.vis.lights)
        if options.look == "lights":
            return any(light.shadow for light in options.lights)
        return options.look in ("demo", "pathtracer")

    def unshadowed_rgb(self, camera: Camera) -> torch.Tensor:
        """``camera``'s RGB at the scene's current state with the lights' shadows off, ``(N, H, W, 3)``.

        The group's renderer renders it, with ``lux.Renderer.shadows`` set to False for that render, once per scene
        state for every camera of the group. That render overwrites the renderer's buffers, so the next read of the
        group's images renders them again.
        """
        group = camera._group
        self.images(camera, frozenset({"rgb"}))
        renderer = group.renderer
        if not renderer.shadows:
            return renderer.rgb[:, camera._group_index].clone()
        if group.unshadowed_state != group.state:
            renderer.shadows = False
            try:
                if not renderer.outputs.accumulate and renderer.render_index > 0:
                    # Draw the random numbers of the shadowed render (the "demo" look's ambient occlusion), so that
                    # the two renders differ by the lights' shadows alone. A mean draws the same numbers at every call.
                    renderer.render_index -= 1
                self._render(group)
            finally:
                renderer.shadows = True
            # The temporary shadows toggle bumped lights_version twice; restore tracking so `buffers_unshadowed`
            # alone triggers the shadowed buffer restore without advancing `group.state`.
            group.rendered_lights_version = renderer.lights_version
            group.unshadowed = renderer.rgb.clone()
            group.unshadowed_state = group.state
            group.buffers_unshadowed = True
        return group.unshadowed[:, camera._group_index]

    @property
    def renderers(self) -> list[lux.Renderer]:
        """The renderers made so far, one per group that rendered."""
        return [group.renderer for group in self._groups.values() if group.renderer is not None]

    # -- rendering

    def _make_renderer(self, group: _CameraGroup, kinds: frozenset[str]) -> None:
        import lux
        from genesis.engine.state_change import StateChange

        scene = self._env.scene
        splat_options = self._env.splat_options
        outputs = lux_outputs(
            group.options,
            scene,
            kinds,
            markers=group.markers,
            splat_options=splat_options,
            has_splats=bool(self.splats),
            splat_ibl_maps=self._splat_ibl(group.options),
        )
        settings = lux.RenderSettings(
            convention=group.convention,
            particles=group.options.particles,
            surface_backend=group.options.surface_backend,
        )
        tuning = lux.Tuning(
            rt_cores=group.options.rt_cores,
            splat_cache=splat_options.splat_cache if splat_options is not None else True,
        )
        lux_cameras = [cam.lux_camera for cam in group.cameras]
        renderer = lux.Renderer(
            scene,
            cameras=lux_cameras,
            settings=settings,
            tuning=tuning,
            outputs=outputs,
            splats=self.splats,
        )
        old = group.renderer
        group.renderer = renderer
        group.kinds = kinds
        group.trackers = [posed.solver.changelog.track(StateChange.GEOMETRY) for posed in renderer.geometry.solvers]
        group.rendered_version = -1
        group.rendered_splat_version = -1
        group.rendered_lights_version = -1
        for cam in group.cameras:
            cam._push_pose()
        if old is not None:
            en.logger.debug(f"Lux: rebuilt the renderer of {len(group.cameras)} camera(s) for images {sorted(kinds)}.")

    def _stale(self, group: _CameraGroup) -> bool:
        renderer = group.renderer
        return (
            group.rendered_version != renderer.pose_version
            or group.rendered_splat_version != renderer.splat_version
            or group.rendered_lights_version != renderer.lights_version
            or any(tracker.is_modified() for tracker in group.trackers)
            or renderer.textures_modified()
            or renderer.deformables_modified()
            or renderer.markers_modified()
        )

    @staticmethod
    def _render(group: _CameraGroup) -> None:
        """One frame of ``group``: with accumulation (``"demo"`` / ``"pathtracer"``), mean of ``samples`` renders."""
        renderer = group.renderer
        if renderer.outputs.accumulate:
            renderer.render(samples=group.options.samples)
        else:
            renderer.render()

    def images(self, camera: Camera, kinds: frozenset[str]) -> dict[str, torch.Tensor]:
        """The images ``kinds`` of ``camera`` at the scene's current state, rendering when stale."""
        group = camera._group
        if group.renderer is None or not kinds <= group.kinds:
            self._make_renderer(group, kinds | group.kinds)
        for member in group.cameras:
            member._follow()
        renderer = group.renderer
        stale = self._stale(group)
        if stale or group.buffers_unshadowed:
            self._render(group)
            group.buffers_unshadowed = False
        if stale:
            for tracker in group.trackers:
                tracker.pull()
            group.rendered_version = renderer.pose_version
            group.rendered_splat_version = renderer.splat_version
            group.rendered_lights_version = renderer.lights_version
            group.state += 1
        # Copies: the renderer's buffers are overwritten by its next render, and a caller may keep an image across a
        # step (a rollout storage, an observation group that keeps raw frames).
        idx = camera._group_index
        images = {"rgb": "rgb", "depth": "depth", "segmentation": "segmentation", "normal": "normals"}
        return {kind: getattr(renderer, images[kind])[:, idx].clone() for kind in IMAGE_KINDS if kind in kinds}

"""The Lux backend of Eden's cameras: every camera of a scene rendered by ``lux.Renderer``.

Every env owns one :class:`LuxCameraRig` and each :class:`~eden.entities.camera.Camera` gets a
:class:`LuxCameraHandle` that manages its ``lux.Camera`` pose, attachment, entity following, and rendering.

The rig groups its cameras by resolution, look, depth convention, and debug-marker flag, and makes one
``lux.Renderer`` per group, so one kernel launch draws every camera of a group in every environment. A renderer
compiles only the images asked of it: it is made at the first render of its group with the images that render asked
for, and made again with the union when a later render asks for an image it lacks (a few times at most, at the first
step of a run). A group renders again only when its images went stale: the rigid solver's geometry changed (a step, a
setter such as ``set_qpos``, a reset), a camera of the group moved, or a camera follows an entity. Otherwise a second
read in the same step returns the images of the first.

Images have a leading environment dimension: RGB ``(N, H, W, 3)`` uint8, depth ``(N, H, W)`` float32 (planar for
pinhole/thin-lens, radial for fisheye; the far plane where the ray hits nothing), segmentation ``(N, H, W)`` int32
(the indices of ``scene.segmentation_idx_dict``, 0 for nothing), normals ``(N, H, W, 3)`` uint8, all torch tensors on
the env's device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from genesis.options import FisheyeLens, ThinLens
from genesis.utils.misc import tensor_to_array

import eden as en
from eden.utils.geom import R_to_quat, T_to_trans_quat, quat_to_R, transform_by_quat, transform_quat_by_quat
from eden.utils.misc import resolve_named_entity, sanitize_envs_idx

if TYPE_CHECKING:
    import lux
    from lux.splats import Splat, SplatAsset
    from lux.viewer import Viewer

    from eden.entities.camera import Camera
    from eden.envs.base import EnvBase
    from eden.options.renderer import LuxRendererOptions
    from eden.options.splat import SplatOptions

# Genesis' camera defaults (``Scene.add_camera``), which a camera with cam_near / cam_far left at None keeps.
GENESIS_NEAR = 0.1
GENESIS_FAR = 20.0

IMAGE_KINDS = ("rgb", "depth", "segmentation", "normal")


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
        # metals mirror, VisOptions' lights and ambient light, shadow rays in place of its shadow maps.
        kw["shader"] = shaders.Rasterizer.from_scene(scene)
    elif options.look == "lights":
        kw["lighting"] = lux.Lighting(
            lights=tuple(light.to_lux() for light in options.lights),
            ambient=tuple(options.ambient),
            diffuse=options.diffuse,
            materials=options.materials,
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
                shadows=True,
                intensity=4.5 * options.env_intensity,
                materials="nyx",
            )
            lighting = lux.Lighting(
                lights=(*estimated.lights, *(light.to_lux() for light in options.lights)),
                ambient=(0.0, 0.0, 0.0),
                diffuse=1.0,
                materials="nyx",
            )
        else:
            sun = lux.Light(
                kind="directional", dir=(0.55, 0.25, -1.0), color=(1.0, 0.96, 0.9), intensity=8.0, shadow=True
            )
            lighting = lux.Lighting(
                lights=(sun, *(light.to_lux() for light in options.lights)),
                ambient=(0.0, 0.0, 0.0),
                diffuse=1.0,
                materials="nyx",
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
                # The look of gs_nyx_plugin's Nyx renderer (lux's examples/viewer.py "nyx"): Genesis' material factors
                # read as the plugin exports them, a sun with shadows under the environment map, ambient occlusion
                # within 0.5 m, Nyx's exposure and a Reinhard tone mapper.
                kw["shader"] = shaders.Pbr(
                    env_maps=maps,
                    env_intensity=2.0 * options.env_intensity,
                    lighting=lighting,
                    occlusion=shaders.Occlusion(max_distance=0.5),
                    splats=ray_traced_splats,
                    splat_shadows=splat_shadows,
                )
                nyx_ev = -math.log2(1.2 * 2.0 ** math.log2(4.0**2 * 24 * 100 / 32000))
                kw["post"] = (shaders.Exposure(nyx_ev), shaders.ToneMap("reinhard"))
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


def look_at_quat(pos: torch.Tensor, lookat: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Wxyz quaternions ``(..., 4)`` of cameras at ``pos`` looking at ``lookat``, ``up`` upward in the image.

    The camera frame is Genesis' and Lux's: x right, y up, looking along -z.

    Raises
    ------
    ValueError
        A camera whose ``pos`` and ``lookat`` coincide, or whose ``up`` is parallel to its view.
    """
    forward = lookat - pos
    norm = forward.norm(dim=-1, keepdim=True)
    right = torch.cross(forward, up.expand_as(forward), dim=-1)
    right_norm = right.norm(dim=-1, keepdim=True)
    if bool((norm < 1e-9).any()) or bool((right_norm < 1e-9 * norm.clamp_min(1e-9)).any()):
        raise ValueError(
            "A camera pose has pos == lookat, or an up vector parallel to its view direction (lookat - pos); "
            f"got pos={pos.tolist()}, lookat={lookat.tolist()}, up={up.tolist()}."
        )
    forward = forward / norm
    right = right / right_norm
    true_up = torch.cross(right, forward, dim=-1)
    rot = torch.stack((right, true_up, -forward), dim=-1)
    return R_to_quat(rot)


@dataclass
class _Group:
    """Cameras that one ``lux.Renderer`` draws: one resolution, one set of rendered environments."""

    res: tuple[int, int]
    envs: tuple[int, ...] | None
    markers: bool
    options: LuxRendererOptions
    convention: str = "planar"
    handles: list[LuxCameraHandle] = field(default_factory=list)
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


class LuxCameraRig:
    """Every Lux camera of one env, and the ``lux.Renderer`` of each group of them (module docstring).

    Parameters
    ----------
    env : EnvBase
        The env whose scene the cameras look at.
    options : LuxRendererOptions
        The look and tuning of every renderer of the rig.
    """

    def __init__(self, env: EnvBase, options: LuxRendererOptions):
        self._env = env
        self.options = options
        self.handles: list[LuxCameraHandle] = []
        self._groups: dict[tuple, _Group] = {}
        self.splats: list[Splat] = []
        self.splat_assets: dict[str, SplatAsset] = {}
        self._splat_ibl_cache: dict[tuple[float, float, float], object] = {}
        self._built = False

    def add_camera(self, camera: Camera) -> LuxCameraHandle:
        """A handle for ``camera`` (before ``scene.build()``), in the group of its resolution."""
        if self._built:
            raise RuntimeError(f"Camera {camera.display_name} was added to the Lux rig after the scene was built.")
        res = (int(camera.cam_resolution[0]), int(camera.cam_resolution[1]))
        options = camera._options.lux_options or self.options
        convention = "radial" if camera.model == "fisheye" or isinstance(camera.lens, FisheyeLens) else "planar"
        key = (res, None, bool(camera.debug), convention, options.model_dump_json())
        group = self._groups.setdefault(
            key, _Group(res=res, envs=None, markers=bool(camera.debug), options=options, convention=convention)
        )
        handle = LuxCameraHandle(self, group, camera)
        group.handles.append(handle)
        self.handles.append(handle)
        return handle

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
        """Make every camera's ``lux.Camera`` and resolve any Gaussian splats once the scene is built."""
        self._build_splats()
        if not self.splats and (
            self.options.env_map == "splats" or any(g.options.env_map == "splats" for g in self._groups.values())
        ):
            raise ValueError(
                "LuxRendererOptions(env_map='splats') requires non-empty `splat_options` on the config so Lux can "
                "bake an environment map from the Gaussian splats."
            )
        for handle in self.handles:
            handle._build()
        self._built = True

    def open_viewer(self, viewer_options, *, headless: bool = False) -> Viewer:
        """Open ``lux.Viewer`` on the built scene, in place of Genesis' viewer.

        It shows one environment through an orbit camera at ``viewer_options``' pose, in the rig's look with the
        scene's debug markers and runtime debug-view switching enabled (key S switches to Lux's headlight look), and
        renders that environment alone. It updates on ``scene.step()``, on solver setters (``update_on_setters``),
        and, for a loop that sets poses without stepping (a kinematic replay), on ``scene.visualizer.update()``.
        Like Genesis' viewer, it holds stepping to ``viewer_options.realtime_factor`` times real time and supports
        plugins via ``viewer.add_plugin(...)``.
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
        visualizer_update = scene.visualizer.update

        def update(*args, **kwargs):
            result = visualizer_update(*args, **kwargs)
            if viewer.is_open:
                viewer.update(force=bool(kwargs.get("force", False)))
            return result

        # An instance attribute: this scene's visualizer also updates the Lux window, for every caller of update().
        scene.visualizer.update = update
        return viewer

    def casts_shadows(self, group: _Group) -> bool:
        """Whether ``group``'s look shows shadows."""
        options = group.options
        if options.look == "rasterizer":
            return bool(self._env.scene.visualizer.context.shadow) and bool(self._env.scene.options.vis.lights)
        if options.look == "lights":
            return any(light.shadow for light in options.lights)
        return options.look in ("demo", "pathtracer")

    def unshadowed_rgb(self, handle: LuxCameraHandle) -> torch.Tensor:
        """``handle``'s RGB at the scene's current state with the lights' shadows off, ``(N, H, W, 3)``.

        The group's renderer renders it, with ``lux.Renderer.shadows`` set to False for that render, once per scene
        state for every camera of the group. That render overwrites the renderer's buffers, so the next read of the
        group's images renders them again.
        """
        group = handle.group
        self.images(handle, frozenset({"rgb"}))
        renderer = group.renderer
        if not renderer.shadows:
            return renderer.rgb[:, handle.index].clone()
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
        return group.unshadowed[:, handle.index]

    @property
    def renderers(self) -> list[lux.Renderer]:
        """The renderers made so far, one per group that rendered."""
        return [group.renderer for group in self._groups.values() if group.renderer is not None]

    def device_bytes(self) -> int:
        """Device memory held by the rig's image buffers (an estimate from the output tensors)."""
        total = 0
        for renderer in self.renderers:
            for name in ("rgb", "depth", "segmentation", "normals", "flow", "points"):
                try:
                    tensor = getattr(renderer, name)
                except RuntimeError:
                    continue
                if isinstance(tensor, torch.Tensor):
                    total += tensor.numel() * tensor.element_size()
        return total

    # -- rendering

    def _make_renderer(self, group: _Group, kinds: frozenset[str]) -> None:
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
        cameras = [handle.lux_camera for handle in group.handles]
        renderer = lux.Renderer(
            scene,
            cameras=cameras,
            settings=settings,
            tuning=tuning,
            outputs=outputs,
            splats=self.splats,
            envs=group.envs,
        )
        old = group.renderer
        group.renderer = renderer
        group.kinds = kinds
        group.trackers = [posed.solver.changelog.track(StateChange.GEOMETRY) for posed in renderer.geometry.solvers]
        group.rendered_version = -1
        group.rendered_splat_version = -1
        group.rendered_lights_version = -1
        for handle in group.handles:
            handle._push_pose()
        if old is not None:
            en.logger.debug(f"Lux: rebuilt the renderer of {len(group.handles)} camera(s) for images {sorted(kinds)}.")

    def _stale(self, group: _Group) -> bool:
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
    def _render(group: _Group) -> None:
        """One frame of ``group``: with accumulation (``"demo"`` / ``"pathtracer"``), mean of ``samples`` renders."""
        renderer = group.renderer
        if renderer.outputs.accumulate:
            renderer.render(samples=group.options.samples)
        else:
            renderer.render()

    def images(self, handle: LuxCameraHandle, kinds: frozenset[str]) -> dict[str, torch.Tensor]:
        """The images ``kinds`` of ``handle``'s camera at the scene's current state, rendering when stale."""
        group = handle.group
        if group.renderer is None or not kinds <= group.kinds:
            self._make_renderer(group, kinds | group.kinds)
        for member in group.handles:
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
        # Copies, as Genesis' renderers return: the renderer's buffers are overwritten by its next render, and a caller
        # may keep an image across a step (a rollout storage, an observation group that keeps raw frames).
        cam = handle.index
        images = {"rgb": "rgb", "depth": "depth", "segmentation": "segmentation", "normal": "normals"}
        return {kind: getattr(renderer, images[kind])[:, cam].clone() for kind in IMAGE_KINDS if kind in kinds}


class LuxCameraHandle:
    """Backend handle owned by :class:`~eden.entities.camera.Camera`.

    Poses are torch tensors on the env's device with one row per rendered environment (every environment of the
    scene): ``(N, 3)`` positions, ``(N, 4)`` wxyz quaternions, ``(N, 4, 4)`` camera-to-world transforms in Genesis'
    camera frame (x right, y up, looking along -z).
    """

    def __init__(self, rig: LuxCameraRig, group: _Group, camera: Camera):
        self.rig = rig
        self.group = group
        self.camera = camera
        self.index = len(group.handles)
        self.res = group.res
        self.near = GENESIS_NEAR if camera.cam_near is None else float(camera.cam_near)
        self.far = GENESIS_FAR if camera.cam_far is None else float(camera.cam_far)
        if self.far <= self.near:
            raise ValueError(
                f"Camera {camera.display_name} near/far clipping planes are inverted once Genesis' defaults (near "
                f"{GENESIS_NEAR}, far {GENESIS_FAR}) fill the unset one: near={self.near}, far={self.far}."
            )
        self.fov = float(camera.cam_fov)
        self._link = None  # the RigidLink an attached camera follows
        self._offset_pos: torch.Tensor | None = None  # (N, 3) camera-to-link, for an attached camera
        self._offset_quat: torch.Tensor | None = None
        self._follow_entity = None
        self._follow_offset: torch.Tensor | None = None
        self._pos: torch.Tensor | None = None  # (N, 3) world pose of a free camera
        self._quat: torch.Tensor | None = None
        self._lookat: torch.Tensor | None = None
        self._up: torch.Tensor | None = None
        self.lux_camera: lux.Camera | None = None
        self._pc_cache: tuple[torch.device, torch.Tensor, torch.Tensor] | None = None

    # -- construction

    @property
    def _env(self) -> EnvBase:
        return self.rig._env

    @property
    def _n_rows(self) -> int:
        return self._env.num_envs if self.group.envs is None else len(self.group.envs)

    def _rows(self, envs_idx) -> torch.Tensor | slice:
        """The rows ``envs_idx`` selects, as indices: ``Renderer.set_camera_pose`` reads its ``envs_idx`` as indices,
        so a boolean mask is turned into the indices it keeps.
        """
        if envs_idx is None:
            return slice(None)
        rows = sanitize_envs_idx(envs_idx, self._n_rows, prefer_slice=False)
        if isinstance(rows, torch.Tensor) and rows.dtype == torch.bool:
            rows = rows.nonzero().squeeze(-1)
        return rows

    def attach(self, link, offset_T) -> None:
        """Follow ``link`` (a Genesis ``RigidLink``) at ``offset_T``, a ``(4, 4)`` or per-environment ``(N, 4, 4)``
        camera-to-link transform.
        """
        self._link = link
        self._set_offset(offset_T)
        self._push_pose()

    def follow_entity(self, entity, fix_orientation: bool = True) -> None:
        """Keep the camera at its current offset from ``entity``'s position, with its current orientation, as Genesis'
        ``Camera.follow_entity(fix_orientation=True)`` does.
        """
        if not fix_orientation:
            raise NotImplementedError("The Lux backend follows an entity with a fixed orientation only.")
        self._follow_entity = entity
        self._follow_offset = self._pos - self._entity_pos()

    def _entity_pos(self) -> torch.Tensor:
        pos = self._follow_entity.get_pos(relative=False)  # the frame Genesis' following cameras track
        pos = pos.reshape(-1, 3).to(device=self._env.device, dtype=torch.float32)
        if self.group.envs is not None:
            pos = pos[list(self.group.envs)]
        return pos.expand(self._n_rows, 3)

    def _set_offset(self, offset_T) -> None:
        device = self._env.device
        T = torch.as_tensor(np.asarray(offset_T) if not isinstance(offset_T, torch.Tensor) else offset_T)
        T = T.to(device=device, dtype=torch.float32)
        if T.ndim == 2:
            T = T.expand(self._n_rows, 4, 4)
        pos, quat = T_to_trans_quat(T)
        self._offset_pos, self._offset_quat = pos.contiguous(), quat.contiguous()

    def _build(self) -> None:
        """Make the ``lux.Camera`` (after ``scene.build()``) and the per-row pose tables."""
        import lux

        camera = self.camera
        W, H = self.res
        kw: dict[str, object] = {"res": (W, H), "near": self.near, "far": self.far, "model": camera.model}
        if camera.lens is not None:
            lens = camera.lens
            if isinstance(lens, ThinLens) and lens.focus_dist is None:
                focus = float(np.linalg.norm(np.subtract(camera.cam_lookat, camera.cam_pos)))
                lens = lux.ThinLens(aperture=float(lens.aperture), focal_len=float(lens.focal_len), focus_dist=focus)
            kw["lens"] = lens
        elif camera.model == "thinlens":
            # Genesis' thin lens: a 0.05 m focal length, in focus at the distance from cam_pos to cam_lookat (also for
            # an attached camera, whose lookat the link pose replaces). Each render draws one point of the lens per
            # pixel; the "demo" look's mean of `samples` renders blurs smoothly.
            focus = float(np.linalg.norm(np.subtract(camera.cam_lookat, camera.cam_pos)))
            kw["lens"] = lux.ThinLens(aperture=float(camera.cam_aperture), focus_dist=focus)
        if camera._options.cam_intrinsic is not None:
            kw["intrinsics"] = np.asarray(camera._options.cam_intrinsic, dtype=np.float64)
            kw["fov"] = None
        elif isinstance(camera.lens, FisheyeLens):
            kw["fov"] = None
        else:
            kw["fov"] = self.fov
        if self._link is not None:
            offset_T = np.eye(4)
            offset_T[:3, :3] = tensor_to_array(quat_to_R(self._offset_quat[0]), dtype=np.float64)
            offset_T[:3, 3] = tensor_to_array(self._offset_pos[0], dtype=np.float64)
            self.lux_camera = lux.Camera(**kw, entity=self._link.entity, link=self._link.name, offset_T=offset_T)
            return
        device = self._env.device
        rows = self._n_rows
        self._pos = torch.tensor(camera.cam_pos, dtype=torch.float32, device=device).expand(rows, 3).clone()
        self._lookat = torch.tensor(camera.cam_lookat, dtype=torch.float32, device=device).expand(rows, 3).clone()
        self._up = torch.tensor(camera.cam_up, dtype=torch.float32, device=device).expand(rows, 3).clone()
        self._quat = look_at_quat(self._pos, self._lookat, self._up)
        self.lux_camera = lux.Camera(
            **kw, pos=tuple(camera.cam_pos), lookat=tuple(camera.cam_lookat), up=tuple(camera.cam_up)
        )

    def _push_pose(self, envs_idx=None, renderer=None) -> None:
        """Write this camera's pose into its group's renderer (or ``renderer``), once there is one."""
        renderer = self.group.renderer if renderer is None else renderer
        if renderer is None:
            return
        rows = self._rows(envs_idx)
        if self._link is not None:
            renderer.set_camera_pose(
                self.index, self._offset_pos[rows], self._offset_quat[rows], envs_idx=None if envs_idx is None else rows
            )
        else:
            renderer.set_camera_pose(
                self.index, self._pos[rows], self._quat[rows], envs_idx=None if envs_idx is None else rows
            )

    def _follow(self) -> None:
        """Move a following camera to its entity when the entity has moved: by a simulation step, a reset, or a
        kinematic replay that sets the entity's pose without stepping. The pose is pushed only on a change, since a
        pushed pose makes the next read render again.
        """
        if self._follow_entity is None:
            return
        pos = self._entity_pos() + self._follow_offset
        if torch.equal(pos, self._pos):
            return
        self._pos = pos
        self._lookat = None  # recomputed from the orientation on demand
        self._push_pose()

    # -- images

    def render(self, rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False):
        """``(rgb, depth, segmentation, normal)``, ``None`` for an image not asked for (Genesis' ``Camera.render``)."""
        kinds = frozenset(
            kind for kind, wanted in zip(IMAGE_KINDS, (rgb, depth, segmentation or colorize_seg, normal)) if wanted
        )
        if not kinds:
            return None, None, None, None
        images = self.rig.images(self, kinds)
        seg = images.get("segmentation")
        if colorize_seg and seg is not None:
            seg = _colorize_segmentation(seg)
        return images.get("rgb"), images.get("depth"), seg, images.get("normal")

    @property
    def casts_shadows(self) -> bool:
        """Whether this camera's look shows shadows."""
        return self.rig.casts_shadows(self.group)

    def render_unshadowed_rgb(self) -> torch.Tensor:
        """The RGB without the lights' shadows, ``(N, H, W, 3)`` (:meth:`LuxCameraRig.unshadowed_rgb`)."""
        return self.rig.unshadowed_rgb(self)

    def render_pointcloud(self, world_frame=True):
        """``(points, valid)``: each pixel's point ``(N, H, W, 3)`` in world or OpenCV camera frame (x right, y down,
        z forward) as Genesis returns it, and the pixels whose depth lies strictly between the clipping
        planes ``(N, H, W)``. Supports pinhole (including arbitrary ``cam_intrinsic``), thin-lens, and fisheye cameras.
        """
        depth = self.rig.images(self, frozenset({"depth"}))["depth"]
        W, H = self.res
        device = depth.device
        valid = (self.near < depth) & (depth < self.far * (1.0 - 1e-3))
        if self.lux_camera.is_fisheye:
            # Fisheye cameras measure radial distance along each lens ray; cache unprojection rays per device.
            if self._pc_cache is None or self._pc_cache[0] != device:
                u_np, v_np = np.meshgrid(
                    np.arange(W, dtype=np.float64) + 0.5,
                    np.arange(H, dtype=np.float64) + 0.5,
                    indexing="xy",
                )
                rays_np, angles_np = self.lux_camera.fisheye_lens().pixels_to_rays(np.stack((u_np, v_np), axis=-1))
                rays = torch.as_tensor(rays_np, dtype=torch.float32, device=device)  # (H, W, 3), OpenCV frame
                in_fov = torch.as_tensor(np.isfinite(angles_np), dtype=torch.bool, device=device)
                self._pc_cache = (device, rays, in_fov)
            _, rays, in_fov = self._pc_cache
            points = depth.unsqueeze(-1) * rays.unsqueeze(0)
            valid = valid & in_fov.unsqueeze(0)
        else:
            if self._pc_cache is None or self._pc_cache[0] != device:
                fx, fy, cx, cy = self.lux_camera.focal
                v, u = torch.meshgrid(
                    torch.arange(H, device=device, dtype=torch.float32),
                    torch.arange(W, device=device, dtype=torch.float32),
                    indexing="ij",
                )
                self._pc_cache = (device, (u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy)
            _, nx, ny = self._pc_cache
            points = torch.stack((depth * nx, depth * ny, depth), dim=-1)
        if world_frame:
            pos, quat = self.get_pos(), self.get_quat()
            # OpenCV camera frame to Genesis' (OpenGL) one: y and z flip.
            gl = points * torch.tensor((1.0, -1.0, -1.0), device=device)
            rot = quat_to_R(quat)  # (N, 3, 3)
            points = torch.einsum("nij,nhwj->nhwi", rot, gl) + pos[:, None, None, :]
        return points, valid

    # -- poses

    def get_pos(self, envs_idx=None) -> torch.Tensor:
        rows = self._rows(envs_idx)
        if self._link is None:
            self._follow()
            return self._pos[rows].clone()
        link_pos, link_quat = self._link_pose()
        return (link_pos + transform_by_quat(self._offset_pos, link_quat))[rows]

    def get_quat(self, envs_idx=None) -> torch.Tensor:
        rows = self._rows(envs_idx)
        if self._link is None:
            return self._quat[rows].clone()
        _, link_quat = self._link_pose()
        return transform_quat_by_quat(self._offset_quat, link_quat)[rows]

    def get_transform(self, envs_idx=None) -> torch.Tensor:
        pos, quat = self.get_pos(envs_idx), self.get_quat(envs_idx)
        T = torch.zeros((*pos.shape[:-1], 4, 4), dtype=pos.dtype, device=pos.device)
        T[..., :3, :3] = quat_to_R(quat)
        T[..., :3, 3] = pos
        T[..., 3, 3] = 1.0
        return T

    def get_lookat(self, envs_idx=None) -> torch.Tensor:
        if self._link is None and self._lookat is not None:
            return self._lookat[self._rows(envs_idx)]
        T = self.get_transform(envs_idx)
        return T[..., :3, 3] - T[..., :3, 2]

    def get_up(self, envs_idx=None) -> torch.Tensor:
        """The camera's up axis, orthogonal to its view direction (Genesis' camera returns it so too)."""
        return self.get_transform(envs_idx)[..., :3, 1]

    def _link_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        # The solver's link frame, which Lux and Genesis' attached cameras mount on (not the authored frame).
        pos = self._link.get_pos(relative=False).reshape(-1, 3).to(dtype=torch.float32)
        quat = self._link.get_quat(relative=False).reshape(-1, 4).to(dtype=torch.float32)
        if self.group.envs is not None:
            rows = list(self.group.envs)
            pos, quat = pos[rows], quat[rows]
        return pos.expand(self._n_rows, 3), quat.expand(self._n_rows, 4)

    def set_pose(self, transform=None, pos=None, lookat=None, up=None, envs_idx=None) -> None:
        """Move a free camera, as Genesis' ``Camera.set_pose``: a camera-to-world ``transform``, or any of ``pos``,
        ``lookat`` and ``up`` (the others kept).
        """
        if self._link is not None:
            raise RuntimeError("An attached camera moves with its link; change its mount with set_attach_transform().")
        device = self._env.device
        rows = self._rows(envs_idx)

        def as_rows(value):
            return torch.as_tensor(np.asarray(value) if not isinstance(value, torch.Tensor) else value).to(
                device=device, dtype=torch.float32
            )

        if self._lookat is None:
            self._lookat = self.get_lookat()
        if transform is not None:
            T = as_rows(transform)
            new_pos, new_quat = T_to_trans_quat(T)
            self._pos[rows] = new_pos
            self._quat[rows] = new_quat
            self._lookat[rows] = (T[..., :3, 3] - T[..., :3, 2]).expand_as(self._lookat[rows])
            self._up[rows] = T[..., :3, 1].expand_as(self._up[rows])
        else:
            if pos is not None:
                self._pos[rows] = as_rows(pos)
            if lookat is not None:
                self._lookat[rows] = as_rows(lookat)
            if up is not None:
                self._up[rows] = as_rows(up)
            self._quat[rows] = look_at_quat(self._pos[rows], self._lookat[rows], self._up[rows])
        if self._follow_entity is not None:
            self._follow_offset[rows] = self._pos[rows] - self._entity_pos()[rows]
        self._push_pose(envs_idx)

    def set_quat(self, quat, envs_idx=None) -> None:
        """Turn a free camera to the wxyz ``quat``, keeping its position."""
        rows = self._rows(envs_idx)
        quat = torch.as_tensor(np.asarray(quat) if not isinstance(quat, torch.Tensor) else quat)
        quat = quat.to(device=self._env.device, dtype=torch.float32).expand(self._pos[rows].shape[0], 4)
        T = torch.zeros((quat.shape[0], 4, 4), dtype=torch.float32, device=quat.device)
        T[:, :3, :3] = quat_to_R(quat)
        T[:, :3, 3] = self._pos[rows]
        T[:, 3, 3] = 1.0
        self.set_pose(transform=T, envs_idx=envs_idx)

    def set_attach_offset(self, offset_T) -> None:
        """Replace an attached camera's camera-to-link transform, ``(4, 4)`` or one per rendered environment."""
        self._set_offset(offset_T)
        self._push_pose()

    @property
    def n_rendered(self) -> int:
        """How many environments the camera renders: one image row each."""
        return self._n_rows

    @property
    def rendered_envs(self) -> list[int]:
        """The scene environment each image row shows."""
        return list(range(self._env.num_envs)) if self.group.envs is None else list(self.group.envs)

    # -- Genesis debug-frustum compatibility (gs.utils.mesh.create_camera_frustum)

    @property
    def model(self) -> str:
        """Camera projection model (``"fisheye"`` or ``"pinhole"`` / ``"thinlens"``)."""
        return "fisheye" if self.lux_camera.is_fisheye else self.camera.model

    @property
    def intrinsics(self) -> np.ndarray:
        """3x3 camera intrinsic matrix."""
        if self.lux_camera.is_fisheye:
            return np.asarray(self.lux_camera.fisheye_lens().intrinsics, dtype=np.float64)
        fx, fy, cx, cy = self.lux_camera.focal
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def distortion(self) -> tuple[float, float, float, float]:
        """Kannala-Brandt distortion coefficients for fisheye cameras, zeros otherwise."""
        if self.lux_camera.is_fisheye:
            return tuple(float(c) for c in self.lux_camera.fisheye_lens().distortion)
        return (0.0, 0.0, 0.0, 0.0)

    @property
    def transform(self) -> np.ndarray:
        """Env-0 camera-to-world 4x4 transform matrix."""
        return tensor_to_array(self.get_transform()[0], dtype=np.float64)


def _colorize_segmentation(seg: torch.Tensor) -> torch.Tensor:
    """A colour per segmentation index, ``(..., 3)`` uint8, black for 0 (nothing hit)."""
    idx = seg.to(torch.int64)
    hashed = (idx * 2654435761) & 0xFFFFFF
    rgb = torch.stack(((hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255), dim=-1).to(torch.uint8)
    return torch.where((idx == 0)[..., None], torch.zeros_like(rgb), rgb)

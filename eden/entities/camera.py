"""Camera entity for Eden scenes (rendered by Lux via :class:`~eden.entities.lux_wrapper.LuxWrapper`)."""

from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import genesis as gs
import numpy as np
import torch
from genesis.options.vis import FisheyeLens, ThinLens
from genesis.typing import Vec2IType, Vec3FType
from genesis.utils.geom import T_to_pos_lookat_up, trans_quat_to_T
from genesis.utils.misc import tensor_to_array
from genesis.utils.video_encoder import VideoEncoder

import eden as en
from eden.entities.camera_overlays import (
    BackgroundComposite,
    CameraOverlay,
    OverlayBuffers,
    build_camera_overlay,
)
from eden.entities.lux_wrapper import IMAGE_KINDS, _CameraGroup
from eden.options.camera import CameraOptions, CameraOverlayOptions
from eden.utils.common import ConfigurableMixin, mirror_options_onto
from eden.utils.geom import R_to_quat, T_to_trans_quat, quat_to_R, transform_by_quat, transform_quat_by_quat
from eden.utils.misc import get_now, resolve_named_entity, sanitize_envs_idx
from eden.utils.torch import numpy_to_tensor

if TYPE_CHECKING:
    import lux

    from eden.envs.base import EnvBase

#: Default clipping planes (metres) when ``CameraOptions.cam_near`` / ``cam_far`` are left at ``None``.
DEFAULT_NEAR = 0.1
DEFAULT_FAR = 20.0


@dataclass
class _Recording:
    """The video recording a camera has open: where it writes, at what rate, with what encoders.

    ``encoders`` stays empty until the first frame, because how many videos a recording
    writes is only known once something has been rendered (see ``Camera._record_frame``).
    A camera holds one of these, or ``None`` when it is not recording.
    """

    path: str
    fps: float
    encoders: list[VideoEncoder] = field(default_factory=list)


def resolved_cam_fov(options: CameraOptions) -> float:
    """The vertical field of view, in degrees, of a camera built from ``options``.

    ``cam_intrinsic``, when set, wins over ``cam_fov``. This is the value :class:`Camera` uses, for a caller that needs
    it before the camera exists.
    """
    if options.cam_intrinsic is None:
        return float(options.cam_fov)
    intrinsic = options.cam_intrinsic
    return float(2 * np.arctan(intrinsic[1, 2] / intrinsic[1, 1]) * 180 / np.pi)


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


def _colorize_segmentation(seg: torch.Tensor) -> torch.Tensor:
    """A colour per segmentation index, ``(..., 3)`` uint8, black for 0 (nothing hit)."""
    idx = seg.to(torch.int64)
    hashed = (idx * 2654435761) & 0xFFFFFF
    rgb = torch.stack(((hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255), dim=-1).to(torch.uint8)
    return torch.where((idx == 0)[..., None], torch.zeros_like(rgb), rgb)


class Camera(ConfigurableMixin[CameraOptions]):
    """Eden camera entity rendered by Lux (:class:`~eden.entities.lux_wrapper.LuxWrapper`).

    Poses are torch tensors on the env's device with one row per rendered environment: ``(N, 3)`` positions,
    ``(N, 4)`` wxyz quaternions, ``(N, 4, 4)`` camera-to-world transforms in Genesis' camera frame (x right, y up,
    looking along -z). Images have a leading environment dimension: RGB ``(N, H, W, 3)`` uint8, depth ``(N, H, W)``
    float32 (planar for pinhole/thin-lens, radial for fisheye; the far plane where the ray hits nothing),
    segmentation ``(N, H, W)`` int32 (indices of ``scene.segmentation_idx_dict``, 0 for nothing), normals
    ``(N, H, W, 3)`` uint8.

    Parameters
    ----------
    model: Literal["pinhole", "thinlens", "fisheye"]
        Camera model.
    cam_pos: array-like[float, float, float]
        Camera position in world frame.
    cam_lookat: array-like[float, float, float]
        Camera lookat in world frame.
    cam_resolution: array-like[int, int]
        Camera resolution in (width, height).
    cam_up: array-like[float, float, float]
        Camera up vector.
    cam_aperture: float
        Camera aperture.
    cam_fov: float
        The vertical field of view of the camera in degrees.
    cam_near: float | None
        Near clipping plane in meters. ``None`` uses 0.1 m.
    cam_far: float | None
        Far clipping plane in meters. ``None`` uses 20.0 m.
    debug: bool
        Whether to draw scene debug markers (lines, arrows, spheres, frames) in this camera's frames.
    follow_entity_name: str
        Name of the entity to follow.
    attach_entity_name: str
        Name of the entity to attach the camera to.
    attach_link_name: str
        Name of the link to attach the camera to.
    overlays: list[CameraOverlayOptions]
        What :meth:`render_rgb` paints onto every frame, in order (:mod:`eden.entities.camera_overlays`).
    """

    model: Literal["pinhole", "thinlens", "fisheye"] = "pinhole"
    lens: ThinLens | FisheyeLens | None = None
    cam_pos: Vec3FType = (5.0, 0.0, 1.8)
    cam_lookat: Vec3FType = (0.0, 0.0, 0.5)
    cam_resolution: Vec2IType = (1280, 720)
    cam_up: Vec3FType = (0.0, 0.0, 1.0)
    cam_aperture: float = 2.0
    cam_fov: float = 55.0
    cam_near: float | None = None
    cam_far: float | None = None
    debug: bool = False
    follow_entity_name: str = ""
    attach_entity_name: str = ""
    attach_link_name: str = ""
    overlays: list[CameraOverlayOptions] = []

    if TYPE_CHECKING:
        # (4, 4) camera-to-link transform from attach_offset/attach_quat; a per-env
        # (num_envs, 4, 4) torch stack after set_attach_transform installed batched mounts.
        attach_T: np.ndarray | torch.Tensor

    def __init__(self, env: EnvBase, options: CameraOptions, key: str = ""):
        self._uid = gs.UID()
        self._options = options
        self._env = env
        #: The camera's key in ``EnvBase.cameras`` ("" when built outside an env). Not ``name``, which a configurable
        #: already has: its class's registry-style name, ``"camera"``.
        self.key = key

        # CameraOptions declares every Camera parameter, so today this only ever takes the
        # options branch -- the class-default fallback is unreachable here. It is still routed
        # through the shared helper so a parameter added to Camera but not to the
        # options (``overlays`` is a mutable class default) cannot reintroduce the
        # aliasing (see mirror_options_onto).
        mirror_options_onto(self, self._options)

        # Resolve cam_intrinsic -> override cam_fov / cam_resolution on self
        if self._options.cam_intrinsic is not None:
            intrinsic = self._options.cam_intrinsic
            assert intrinsic.shape == (3, 3), "`cam_intrinsic` should be a 3x3 matrix"
            en.logger.warning("`cam_intrinsic` is provided, ignoring `cam_fov` and `cam_resolution`")
            self.cam_fov = resolved_cam_fov(self._options)
            self.cam_resolution = (
                int(math.ceil(intrinsic[0, 2] * 2)),
                int(math.ceil(intrinsic[1, 2] * 2)),
            )
            en.logger.info(
                f"Using `cam_intrinsic` to set `cam_fov`: {self.cam_fov} and `cam_resolution`: {self.cam_resolution}"
            )

        # Resolve cam_extrinsic -> override cam_pos / cam_lookat / cam_up on self
        if self._options.cam_extrinsic is not None:
            extrinsic = self._options.cam_extrinsic
            assert extrinsic.shape == (4, 4), "`cam_extrinsic` should be a 4x4 matrix"
            en.logger.warning("`cam_extrinsic` is provided, ignoring `cam_pos`, `cam_lookat`, and `cam_up`")
            T = np.linalg.inv(extrinsic)
            pos, lookat, up = T_to_pos_lookat_up(T)
            self.cam_pos = tuple(pos)
            self.cam_lookat = tuple(lookat)
            self.cam_up = tuple(up)

        # Follow and attach exclude each other, and an attachment needs all four of its fields. Raised rather than
        # asserted, so the check survives `python -O`.
        attach_fields = {
            "attach_entity_name": self._options.attach_entity_name != "",
            "attach_link_name": self._options.attach_link_name != "",
            "attach_offset": self._options.attach_offset is not None,
            "attach_quat": self._options.attach_quat is not None,
        }
        if self._options.follow_entity_name != "" and any(attach_fields.values()):
            raise ValueError(
                f"Camera {self.display_name} sets follow_entity_name='{self._options.follow_entity_name}' and "
                f"{[name for name, is_set in attach_fields.items() if is_set]}; a camera either follows an entity or "
                "is attached to a link.\n"
                "Fix: keep follow_entity_name and unset every attach_* field, or unset follow_entity_name."
            )
        if attach_fields["attach_entity_name"] and not all(attach_fields.values()):
            raise ValueError(
                f"Camera {self.display_name} sets attach_entity_name='{self._options.attach_entity_name}' but not "
                f"{[name for name, is_set in attach_fields.items() if not is_set]}; an attached camera needs all of "
                "attach_entity_name, attach_link_name, attach_offset and attach_quat (wxyz).\n"
                "Fix: set the missing fields, e.g. attach_offset=(0.0, 0.0, 0.0), attach_quat=(1.0, 0.0, 0.0, 0.0)."
            )

        # Compute attach_T from offset/quat (stored on self, not options)
        if self._options.attach_entity_name != "" and self._options.attach_offset is not None:
            self.attach_T = trans_quat_to_T(
                np.array(self._options.attach_offset),
                np.array(self._options.attach_quat),
            )

        # Lux backend state (populated in pre_build / _build_lux_camera)
        self._group: _CameraGroup | None = None
        self._group_index: int = -1
        self.lux_camera: lux.Camera | None = None
        self.res: tuple[int, int] = (int(self.cam_resolution[0]), int(self.cam_resolution[1]))
        self.near: float = DEFAULT_NEAR if self.cam_near is None else float(self.cam_near)
        self.far: float = DEFAULT_FAR if self.cam_far is None else float(self.cam_far)
        self.fov: float = float(self.cam_fov)
        self._link = None  # RigidLink an attached camera follows
        self._offset_pos: torch.Tensor | None = None  # (N, 3) camera-to-link, for an attached camera
        self._offset_quat: torch.Tensor | None = None
        self._follow_entity = None
        self._follow_offset: torch.Tensor | None = None
        self._pos: torch.Tensor | None = None  # (N, 3) world pose of a free camera
        self._quat: torch.Tensor | None = None
        self._lookat: torch.Tensor | None = None
        self._up: torch.Tensor | None = None
        self._pc_cache: tuple[torch.device, torch.Tensor, torch.Tensor] | None = None

        # Video recording is Eden-owned: one frame per render call, streamed to file (see start_recording).
        self._recording: _Recording | None = None

        # Constructed now, so an unknown overlay or a misspelled parameter fails at env construction; built in a
        # post-build hook, once the managers they read exist.
        self._overlays: list[CameraOverlay] = [
            build_camera_overlay(self, overlay_options, i) for i, overlay_options in enumerate(self.overlays)
        ]
        composites = [type(overlay).__name__ for overlay in self._overlays if isinstance(overlay, BackgroundComposite)]
        if len(composites) > 1:
            raise ValueError(
                f"Camera {self.display_name}: CameraOptions.overlays declares {len(composites)} background composites "
                f"({composites}); a camera has one background. Keep one, and list in its entities every entity it "
                "should replace."
            )
        self._overlays_built = False
        self._frame_envs_idx_cache: dict[tuple[int, bool], torch.Tensor] = {}

    # -- lifecycle

    def pre_build(self):
        # Resolve the followed entity now so a bad name fails before scene.build() compiles anything. The follow
        # itself starts in post_build(), once the entity stands at its default root pose.
        if self.follow_entity_name != "":
            self._resolve_follow_entity()
        if self.far <= self.near:
            raise ValueError(
                f"Camera {self.display_name} near/far clipping planes are inverted once defaults (near "
                f"{DEFAULT_NEAR}, far {DEFAULT_FAR}) fill the unset one: near={self.near}, far={self.far}."
            )
        self._group, self._group_index = self._env.lux_wrapper.register_camera(self)
        self.res = self._group.res
        if self.attach_entity_name != "":
            attach_entity = resolve_named_entity(
                self._env.entities,
                self.attach_entity_name,
                hint="CameraOptions.attach_entity_name names it; set it to one of those.",
            )
            self._link = attach_entity.get_link(self.attach_link_name)
            self._set_offset(self.attach_T)
            self._push_pose()

    def _build_lux_camera(self) -> None:
        """Create the underlying ``lux.Camera`` and per-row pose tables (called by ``LuxWrapper.build``)."""
        import lux

        W, H = self.res
        kw: dict[str, object] = {"res": (W, H), "near": self.near, "far": self.far, "model": self.model}
        if self.lens is not None:
            lens = self.lens
            if isinstance(lens, ThinLens) and lens.focus_dist is None:
                focus = float(np.linalg.norm(np.subtract(self.cam_lookat, self.cam_pos)))
                lens = lux.ThinLens(aperture=float(lens.aperture), focal_len=float(lens.focal_len), focus_dist=focus)
            kw["lens"] = lens
        elif self.model == "thinlens":
            # Thin lens: a 0.05 m focal length, in focus at the distance from cam_pos to cam_lookat (also for
            # an attached camera, whose lookat the link pose replaces). Each render draws one point of the lens per
            # pixel; the "demo" look's mean of `samples` renders blurs smoothly.
            focus = float(np.linalg.norm(np.subtract(self.cam_lookat, self.cam_pos)))
            kw["lens"] = lux.ThinLens(aperture=float(self.cam_aperture), focus_dist=focus)
        if self._options.cam_intrinsic is not None:
            kw["intrinsics"] = np.asarray(self._options.cam_intrinsic, dtype=np.float64)
            kw["fov"] = None
        elif isinstance(self.lens, FisheyeLens):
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
        self._pos = torch.tensor(self.cam_pos, dtype=torch.float32, device=device).expand(rows, 3).clone()
        self._lookat = torch.tensor(self.cam_lookat, dtype=torch.float32, device=device).expand(rows, 3).clone()
        self._up = torch.tensor(self.cam_up, dtype=torch.float32, device=device).expand(rows, 3).clone()
        self._quat = look_at_quat(self._pos, self._lookat, self._up)
        self.lux_camera = lux.Camera(
            **kw, pos=tuple(self.cam_pos), lookat=tuple(self.cam_lookat), up=tuple(self.cam_up)
        )

    def post_build(self):
        if self._overlays:
            self._env.register_post_build_hook(self._build_overlays)
        # Measure the follow offset here rather than during scene.build(): EnvBase.post_build_setup() runs every
        # entity's post_build() first, which writes the default root pose, so cam_pos / cam_lookat is measured while
        # the entity stands at its default root pose.
        if self.follow_entity_name != "":
            self._follow_entity = self._resolve_follow_entity()._entity
            self._follow_offset = self._pos - self._entity_pos()

    def _build_overlays(self) -> None:
        for overlay in self._overlays:
            overlay.build()
        self._overlays_built = True

    def _resolve_follow_entity(self):
        return resolve_named_entity(
            self._env.entities,
            self.follow_entity_name,
            hint="CameraOptions.follow_entity_name names it; set it to one of those.",
        )

    # -- properties

    @property
    def display_name(self) -> str:
        """How error messages name the camera: its key in ``EnvBase.cameras``, quoted, or its uid without one."""
        return f"'{self.key}'" if self.key else f"(uid {self._uid})"

    @property
    def _n_rows(self) -> int:
        return self._env.num_envs if self._group.envs is None else len(self._group.envs)

    @property
    def n_rendered(self) -> int:
        """How many environments the camera renders: one image row each."""
        return self._n_rows

    @property
    def rendered_envs(self) -> list[int]:
        """The scene environment each image row shows."""
        return list(range(self._env.num_envs)) if self._group.envs is None else list(self._group.envs)

    @property
    def casts_shadows(self) -> bool:
        """Whether this camera's Lux look shows shadows."""
        return self._env.lux_wrapper.casts_shadows(self._group)

    @property
    def is_attached(self) -> bool:
        """Whether this camera is attached to an entity link."""
        return bool(self.attach_entity_name)

    @property
    def segmentation_idx_dict(self):
        return self._env.scene.segmentation_idx_dict

    # -- Genesis debug-frustum compatibility (gs.utils.mesh.create_camera_frustum)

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

    # -- poses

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

    def _entity_pos(self) -> torch.Tensor:
        pos = self._follow_entity.get_pos(relative=False)
        pos = pos.reshape(-1, 3).to(device=self._env.device, dtype=torch.float32)
        if self._group.envs is not None:
            pos = pos[list(self._group.envs)]
        return pos.expand(self._n_rows, 3)

    def _link_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        # The solver's link frame, which Lux's attached cameras mount on (not the authored frame).
        pos = self._link.get_pos(relative=False).reshape(-1, 3).to(dtype=torch.float32)
        quat = self._link.get_quat(relative=False).reshape(-1, 4).to(dtype=torch.float32)
        if self._group.envs is not None:
            rows = list(self._group.envs)
            pos, quat = pos[rows], quat[rows]
        return pos.expand(self._n_rows, 3), quat.expand(self._n_rows, 4)

    def _set_offset(self, offset_T) -> None:
        device = self._env.device
        T = torch.as_tensor(np.asarray(offset_T) if not isinstance(offset_T, torch.Tensor) else offset_T)
        T = T.to(device=device, dtype=torch.float32)
        if T.ndim == 2:
            T = T.expand(self._n_rows, 4, 4)
        pos, quat = T_to_trans_quat(T)
        self._offset_pos, self._offset_quat = pos.contiguous(), quat.contiguous()

    def _push_pose(self, envs_idx=None, renderer=None) -> None:
        """Write this camera's pose into its group's renderer (or ``renderer``), once there is one."""
        renderer = self._group.renderer if renderer is None else renderer
        if renderer is None:
            return
        rows = self._rows(envs_idx)
        if self._link is not None:
            renderer.set_camera_pose(
                self._group_index,
                self._offset_pos[rows],
                self._offset_quat[rows],
                envs_idx=None if envs_idx is None else rows,
            )
        else:
            renderer.set_camera_pose(
                self._group_index,
                self._pos[rows],
                self._quat[rows],
                envs_idx=None if envs_idx is None else rows,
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

    def set_attach_transform(self, offset_T) -> None:
        """Replace the camera-to-link attach transform declared via ``attach_offset``/``attach_quat``.

        Accepts a single ``(4, 4)`` transform or a batched ``(n_rendered, 4, 4)`` stack for
        per-env camera mounts (camera-extrinsics domain randomization).

        Parameters
        ----------
        offset_T : torch.Tensor | np.ndarray
            The new camera pose(s) relative to the attached link, shape ``(4, 4)`` or
            ``(n_rendered, 4, 4)``.
        """
        if self.attach_entity_name == "":
            raise RuntimeError(
                "set_attach_transform() requires an attached camera — declare "
                "attach_entity_name/attach_link_name (+ attach_offset/attach_quat) in CameraOptions."
            )
        shape = tuple(offset_T.shape)
        if shape[-2:] != (4, 4) or len(shape) not in (2, 3):
            raise ValueError(f"offset_T must be (4, 4) or (n_rendered, 4, 4), got {shape}.")
        if len(shape) == 3 and shape[0] != self.n_rendered:
            raise ValueError(
                f"offset_T has batch size {shape[0]} but camera {self.display_name} renders "
                f"{self.n_rendered} envs: provide one transform per rendered env, or a single (4, 4)."
            )
        self._set_offset(offset_T)
        self._push_pose()
        self.attach_T = offset_T

    def get_pos(self, envs_idx=None) -> torch.Tensor:
        """Return the current position of the camera."""
        rows = self._rows(envs_idx)
        if self._link is None:
            self._follow()
            return self._pos[rows].clone()
        link_pos, link_quat = self._link_pose()
        return (link_pos + transform_by_quat(self._offset_pos, link_quat))[rows]

    def get_quat(self, envs_idx=None) -> torch.Tensor:
        """Return the current quaternion of the camera (wxyz)."""
        rows = self._rows(envs_idx)
        if self._link is None:
            return self._quat[rows].clone()
        _, link_quat = self._link_pose()
        return transform_quat_by_quat(self._offset_quat, link_quat)[rows]

    def get_transform(self, envs_idx=None) -> torch.Tensor:
        """Return the current camera-to-world transform matrix of the camera."""
        pos, quat = self.get_pos(envs_idx), self.get_quat(envs_idx)
        T = torch.zeros((*pos.shape[:-1], 4, 4), dtype=pos.dtype, device=pos.device)
        T[..., :3, :3] = quat_to_R(quat)
        T[..., :3, 3] = pos
        T[..., 3, 3] = 1.0
        return T

    def get_lookat(self, envs_idx=None) -> torch.Tensor:
        """Return the current lookat point of the camera."""
        if self._link is None and self._lookat is not None:
            return self._lookat[self._rows(envs_idx)]
        T = self.get_transform(envs_idx)
        return T[..., :3, 3] - T[..., :3, 2]

    def get_up(self, envs_idx=None) -> torch.Tensor:
        """Return the current up vector of the camera, orthogonal to its view direction."""
        return self.get_transform(envs_idx)[..., :3, 1]

    def set_pose(self, transform=None, pos=None, lookat=None, up=None, envs_idx=None):
        """Set the camera pose.

        Parameters
        ----------
        transform : np.ndarray | torch.Tensor, shape (4, 4) or (N, 4, 4), optional
            The camera-to-world transform matrix of the camera.
        pos : array-like, shape (3,) or (N, 3), optional
            The position of the camera.
        lookat : array-like, shape (3,) or (N, 3), optional
            The lookat point of the camera.
        up : array-like, shape (3,) or (N, 3), optional
            The up vector of the camera.
        envs_idx : array of indices in integers, optional
            The environment indices for which to update the pose. If not provided, applies to all rendered environments.
        """
        if self.is_attached:
            raise RuntimeError(
                "Cannot set pose on an attached camera. Detach it first or modify the attachment offset."
            )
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

    def set_pos(self, pos, envs_idx=None):
        """Set the camera position, keeping current lookat and up.

        Parameters
        ----------
        pos : array-like, shape (3,) or (N, 3)
            The position of the camera.
        envs_idx : array-like, optional
            Environment indices. If None, applies to all environments.
        """
        if self.is_attached:
            raise RuntimeError(
                "Cannot set position on an attached camera. Detach it first or modify the attachment offset."
            )
        self.set_pose(pos=pos, envs_idx=envs_idx)

    def set_quat(self, quat, envs_idx=None):
        """Set the camera orientation from a quaternion (wxyz), keeping current position.

        Parameters
        ----------
        quat : array-like, shape (4,) or (N, 4)
            Quaternion in (w, x, y, z) format.
        envs_idx : array-like, optional
            Environment indices. If None, applies to all environments.
        """
        if self.is_attached:
            raise RuntimeError(
                "Cannot set orientation on an attached camera. Detach it first or modify the attachment offset."
            )
        rows = self._rows(envs_idx)
        quat = torch.as_tensor(np.asarray(quat) if not isinstance(quat, torch.Tensor) else quat)
        quat = quat.to(device=self._env.device, dtype=torch.float32).expand(self._pos[rows].shape[0], 4)
        T = torch.zeros((quat.shape[0], 4, 4), dtype=torch.float32, device=quat.device)
        T[:, :3, :3] = quat_to_R(quat)
        T[:, :3, 3] = self._pos[rows]
        T[:, 3, 3] = 1.0
        self.set_pose(transform=T, envs_idx=envs_idx)

    # -- recording

    def start_recording(self, video_path: str | None = None, fps: float = 60.0):
        """Open a video file and record one frame per ``render()`` / ``render_rgb()`` call.

        Frames are encoded and streamed to the file as they are rendered, so the
        recording length is not bounded by memory. The output path and framerate are
        fixed for the whole video, hence given here rather than at ``stop_recording()``.

        One frame per render call is Eden's recording contract: a kinematic replay that
        never steps the scene records exactly as a stepped rollout does.

        When the env has multiple environments, records one video per environment, named
        ``{stem}_{i}{ext}`` after the environment's position in the rendered batch.

        Parameters
        ----------
        video_path : str, optional
            Output video file path, ending in '.mp4'. Defaults to
            ``{log_dir}/video_{timestamp}.mp4``.
        fps : float, optional
            Framerate the video is encoded at. Must be positive. Playback speed is
            ``fps`` render calls per second, whatever the simulation timestep.
        """
        if self._recording is not None:
            raise RuntimeError(f"Already recording to '{self._recording.path}'. Call stop_recording() first.")
        # Checked here rather than left to the encoder: a non-positive framerate otherwise
        # surfaces as a PyAV error on the first frame, deep inside the render loop.
        if fps <= 0.0:
            raise ValueError(f"Framerate of a recording must be positive; got fps={fps}.")

        self._recording = _Recording(path=video_path or f"{en.log_dir}/video_{get_now()}.mp4", fps=fps)

    def stop_recording(self):
        """Finalize the video file(s) named by :meth:`start_recording`.

        Frames are encoded as they are recorded, so this only flushes the ones the
        encoders still hold and closes the files.

        A recording that captured no frame writes no file at all. That is said out loud
        rather than passed over: it means nothing rendered while the recording was open,
        which is a mistake in the calling loop far more often than an intent.
        """
        if self._recording is None:
            raise RuntimeError(
                "Recording not started. Call start_recording(video_path, fps) first — the output path and "
                "framerate belong to start_recording(), not stop_recording()."
            )

        recording, self._recording = self._recording, None

        if not recording.encoders:
            en.logger.warning(
                f"Recording to '{recording.path}' captured no frame, so no video was written. Frames are "
                "captured by render() / render_rgb() — a recording that never renders produces nothing."
            )
            return

        # Every file is finalized before any failure is raised, so one environment failing to
        # encode leaves neither the others open nor the camera unable to record. The first
        # failure is the one raised: a later one is as likely to be its consequence.
        error = None
        for encoder in recording.encoders:
            try:
                encoder.close()
            except gs.GenesisException as e:
                error = error or e
        if error is not None:
            raise error

    def destroy(self) -> None:
        """Finalize a recording still running, as part of tearing the camera down.

        This is what makes stopping a recording explicitly optional: a camera going away
        leaves a playable video behind rather than a file the encoder never flushed.
        """
        if self._recording is None:
            return
        try:
            self.stop_recording()
        except gs.GenesisException as e:
            # Teardown carries on regardless, so a video failing to encode takes neither
            # the other cameras nor the scene down with it. The error was already reported
            # by the encoder when it happened.
            en.logger.warning(f"{e}")

    # -- overlays & frame recording

    @property
    def _paints(self) -> bool:
        """Whether :meth:`render_rgb` paints overlays: the camera has some, and they are built (the env is)."""
        return self._overlays_built and bool(self._overlays)

    def _finish_frame(self, rgb, *, may_alias: bool = False, segmentation=None):
        """Paint the overlays onto a frame :meth:`render_rgb` produced, record it, and return it.

        ``may_alias`` is :meth:`_record_frame`'s; it holds for the painted frame too, since an overlay that paints
        nothing returns its input. ``segmentation`` is the sim pass's, rendered with ``rgb`` when an overlay reads it.
        """
        if self._paints:
            rgb = self._paint_overlays(rgb, segmentation)
        self._record_frame(rgb, may_alias=may_alias)
        return rgb

    def _paint_overlays(self, rgb, segmentation=None):
        """``rgb`` with every overlay painted on, in order, in its own array type, device, dtype and shape.

        The overlays work on a batch of images on the env's device, so a single image is painted as a batch of one;
        see :meth:`_frame_envs_idx` for which env each image shows. Pixels an overlay replaced
        (:meth:`~eden.entities.camera_overlays.CameraOverlay.replaced_pixels`, a background composite's) are left as
        they are by the overlays after it: they no longer show the sim surface those locate their marks on.

        Painting by the point cloud costs a second render of the view (its depth), once per frame however many
        overlays read it.
        """
        device = self._env.device
        batched = rgb.ndim == 4

        def as_batch(array, dtype=None):
            tensor = numpy_to_tensor(array, dtype=dtype, device=device)
            return tensor if batched else tensor[None]

        layout = (rgb.shape[0] if batched else 1, batched)
        if layout not in self._frame_envs_idx_cache:  # fixed once built, and a list of num_envs ints to upload
            self._frame_envs_idx_cache[layout] = torch.as_tensor(self._frame_envs_idx(*layout), device=device)
        envs_idx = self._frame_envs_idx_cache[layout]
        frames = as_batch(rgb)
        buffers = OverlayBuffers(segmentation=None if segmentation is None else as_batch(segmentation))
        if any(overlay._needs_pointcloud for overlay in self._overlays):
            pointcloud, valid = self.render_pointcloud(world_frame=True)
            buffers = dataclasses.replace(
                buffers, pointcloud=as_batch(pointcloud, dtype=torch.float32), pointcloud_valid=as_batch(valid)
            )

        painted = frames[..., :3]
        kept = None  # what an earlier overlay replaced, which the later ones leave as it is
        for overlay in self._overlays:
            before, painted = painted, overlay.paint(painted, buffers, envs_idx)
            if (painted.shape, painted.dtype) != (before.shape, before.dtype):
                raise TypeError(
                    f"Camera {self.display_name}: {type(overlay).__name__}.paint() returned {tuple(painted.shape)} "
                    f"{painted.dtype} for a {tuple(before.shape)} {before.dtype} frame. paint() returns the frame in "
                    "its own shape and dtype: blend in float if it must, then round and cast back to rgb.dtype."
                )
            if kept is not None:
                painted = torch.where(kept[..., None], before, painted)
            replaced = overlay.replaced_pixels(buffers)
            if replaced is not None:
                kept = replaced if kept is None else kept | replaced

        if frames.shape[-1] == 3:
            out = painted
        else:  # RGBA: keep the renderer's alpha
            out = frames.clone()
            out[..., :3] = painted
        out = out if batched else out[0]
        if isinstance(rgb, torch.Tensor):
            return out.to(rgb.device)
        return out.cpu().numpy()

    def _frame_envs_idx(self, n_images: int, batched: bool) -> list[int]:
        """The env each of the ``n_images`` images of a rendered frame shows."""
        envs = self.rendered_envs if batched else [self.rendered_envs[0]]
        if len(envs) != n_images:
            raise RuntimeError(
                f"Camera {self.display_name} rendered {n_images} image(s), but its overlays expected one per env of "
                f"the envs the Lux renderer draws ({len(envs)}), so which env each image shows is unknown and none is "
                "painted."
            )
        return envs

    def _record_frame(self, rgb, *, may_alias: bool = False) -> None:
        """Append one rendered RGB frame to the active recording, if any.

        Called by every public entry point that produces a final RGB frame — exactly once
        per call, so a composited frame (background overlay, splat background) is recorded
        instead of the raw render it was built from.

        Parameters
        ----------
        rgb : array-like
            The frame, either a single image or one per rendered env.
        may_alias : bool, optional
            Whether ``rgb`` may share memory with a buffer its producer reuses. Defaults to False.
        """
        recording = self._recording
        if recording is None:
            return

        frame = tensor_to_array(rgb)
        # A batched camera hands back one image per rendered env; an unbatched one a single
        # image. Both are recorded as a stack of one frame per video.
        frames = frame if frame.ndim == 4 else frame[None]

        if not recording.encoders:
            recording.encoders.extend(self._open_encoders(recording, len(frames)))
        elif len(frames) != len(recording.encoders):
            raise RuntimeError(
                f"Recording to '{recording.path}' started on {len(recording.encoders)} env(s) but this frame "
                f"holds {len(frames)}. The number of rendered envs cannot change mid-recording."
            )

        for env_frame, encoder in zip(frames, recording.encoders):
            encoder.write(env_frame.copy() if may_alias else env_frame)

    @staticmethod
    def _open_encoders(recording: _Recording, n_videos: int) -> list[VideoEncoder]:
        """Open one encoder per video of ``recording``, naming and announcing them.

        A batched camera writes one video per rendered env, suffixed with the env's position
        in the batch; an unbatched one writes the single file it was given.
        """
        paths = [recording.path]
        if n_videos > 1:
            stem, ext = os.path.splitext(recording.path)
            paths = [f"{stem}_{env_idx}{ext}" for env_idx in range(n_videos)]
            en.logger.info(f"Camera renders {n_videos} envs; recording one video each: '{paths[0]}' ... '{paths[-1]}'.")
        # Threaded, so a render call only pays for handing the frame over.
        return [VideoEncoder(path, recording.fps, is_threaded=True) for path in paths]

    # -- rendering

    def render(
        self,
        rgb: bool = True,
        depth: bool = False,
        segmentation: bool = False,
        colorize_seg: bool = False,
        normal: bool = False,
    ):
        rgb_out, depth_out, segmentation_out, normal_out = self._render(
            rgb=rgb,
            depth=depth,
            segmentation=segmentation,
            colorize_seg=colorize_seg,
            normal=normal,
        )
        if rgb:
            self._record_frame(rgb_out)
        return rgb_out, depth_out, segmentation_out, normal_out

    def _render(
        self,
        rgb: bool = True,
        depth: bool = False,
        segmentation: bool = False,
        colorize_seg: bool = False,
        normal: bool = False,
    ):
        """Render without recording — the raw pass every public renderer builds on.

        Compositing renderers (background overlay, splat background) go through this one
        and record the frame they composited, so a recording never holds the raw pass.
        """
        kinds = frozenset(
            kind for kind, wanted in zip(IMAGE_KINDS, (rgb, depth, segmentation or colorize_seg, normal)) if wanted
        )
        if not kinds:
            return None, None, None, None
        images = self._env.lux_wrapper.images(self, kinds)
        seg = images.get("segmentation")
        if colorize_seg and seg is not None:
            seg = _colorize_segmentation(seg)
        return images.get("rgb"), images.get("depth"), seg, images.get("normal")

    def render_unshadowed_rgb(self) -> torch.Tensor:
        """This view rendered again with the scene's shadows off, ``(N, H, W, 3)`` on the env's device, which lets
        :func:`~eden.utils.background_shadows.background_shadow_factor` compare every pixel with its own unshadowed
        brightness.
        """
        return self._env.lux_wrapper.unshadowed_rgb(self).to(self._env.device)

    def render_rgb(self):
        """The camera's RGB frame, with its background composite and overlays painted on, recorded if recording."""
        # The segmentation comes from the same render as the RGB, so an overlay that reads it costs no extra pass.
        segmentation = self._paints and any(overlay._needs_segmentation for overlay in self._overlays)
        rgb_out, _, segm, _ = self._render(rgb=True, segmentation=segmentation)
        return self._finish_frame(rgb_out, segmentation=segm)

    def render_depth(self):
        _, depth_out, _, _ = self.render(rgb=False, depth=True, segmentation=False, colorize_seg=False, normal=False)
        return depth_out

    def render_pointcloud(self, world_frame: bool = True):
        """Render a point cloud from the camera's current view.

        Supports pinhole (including arbitrary ``cam_intrinsic``), thin-lens, and fisheye cameras.

        Parameters
        ----------
        world_frame : bool, optional
            True returns the points in the world frame, False in the OpenCV camera frame (x right, y down, z forward).
            Defaults to True.

        Returns
        -------
        pc : torch.Tensor
            The point of each pixel, shape (N, H, W, 3).
        mask_arr : torch.Tensor
            Boolean mask of the pixels whose depth lies strictly between the clipping planes, shape (N, H, W).
        """
        depth = self._env.lux_wrapper.images(self, frozenset({"depth"}))["depth"]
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

    def render_segm(self):
        _, _, segmentation_out, _ = self.render(
            rgb=False, depth=False, segmentation=True, colorize_seg=False, normal=False
        )
        return segmentation_out

    def render_normal(self):
        _, _, _, normal_out = self.render(rgb=False, depth=False, segmentation=False, colorize_seg=False, normal=True)
        return normal_out

    def snapshot(self, image_path: str | None = None):
        image_path = image_path or f"{en.log_dir}/snapshot_{get_now()}.png"
        rgb = self.render_rgb()
        if rgb.ndim == 4:
            rgb = rgb[0]
        rgb = tensor_to_array(rgb)
        gs.tools.save_img_arr(rgb, image_path)

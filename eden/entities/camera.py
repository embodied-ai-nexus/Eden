"""Camera entity wrapper for Eden cameras (rendered by Lux)."""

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
from eden.entities.lux_camera import LuxCameraHandle
from eden.options.camera import CameraOptions, CameraOverlayOptions
from eden.utils.common import ConfigurableMixin, mirror_options_onto
from eden.utils.misc import get_now, resolve_named_entity
from eden.utils.torch import numpy_to_tensor

if TYPE_CHECKING:
    from eden.envs.base import EnvBase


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


class Camera(ConfigurableMixin[CameraOptions]):
    """Eden camera entity backed by Lux (:class:`~eden.entities.lux_camera.LuxCameraHandle`).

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

        self._cam: LuxCameraHandle | None = None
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

    def pre_build(self):
        # Resolve the followed entity now so a bad name fails before scene.build() compiles anything. The follow
        # itself starts in post_build(), once the entity stands at its default root pose.
        if self.follow_entity_name != "":
            self._resolve_follow_entity()
        self._cam = self._env.lux_rig.add_camera(self)
        if self.attach_entity_name != "":
            attach_entity = resolve_named_entity(
                self._env.entities,
                self.attach_entity_name,
                hint="CameraOptions.attach_entity_name names it; set it to one of those.",
            )
            self._cam.attach(attach_entity.get_link(self.attach_link_name), self.attach_T)

    @property
    def display_name(self) -> str:
        """How error messages name the camera: its key in ``EnvBase.cameras``, quoted, or its uid without one."""
        return f"'{self.key}'" if self.key else f"(uid {self._uid})"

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

    def post_build(self):
        if self._overlays:
            self._env.register_post_build_hook(self._build_overlays)
        # Measure the follow offset here rather than during scene.build(): EnvBase.post_build_setup() runs every
        # entity's post_build() first, which writes the default root pose, so cam_pos / cam_lookat is measured while
        # the entity stands at its default root pose.
        if self.follow_entity_name != "":
            self._cam.follow_entity(self._resolve_follow_entity()._entity, fix_orientation=True)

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
        if len(shape) == 3 and shape[0] != self._cam.n_rendered:
            raise ValueError(
                f"offset_T has batch size {shape[0]} but camera {self.display_name} renders "
                f"{self._cam.n_rendered} envs: provide one transform per rendered env, or a single (4, 4)."
            )
        self._cam.set_attach_offset(offset_T)
        self.attach_T = offset_T

    @property
    def segmentation_idx_dict(self):
        return self._env.scene.segmentation_idx_dict

    def get_pos(self, envs_idx=None):
        """Return the current position of the camera."""
        return self._cam.get_pos(envs_idx=envs_idx)

    def get_quat(self, envs_idx=None):
        """Return the current quaternion of the camera."""
        return self._cam.get_quat(envs_idx=envs_idx)

    def get_lookat(self, envs_idx=None):
        """Return the current lookat point of the camera."""
        return self._cam.get_lookat(envs_idx=envs_idx)

    def get_up(self, envs_idx=None):
        """Return the current up vector of the camera."""
        return self._cam.get_up(envs_idx=envs_idx)

    def get_transform(self, envs_idx=None):
        """Return the current transform matrix of the camera."""
        return self._cam.get_transform(envs_idx=envs_idx)

    def set_pose(self, transform=None, pos=None, lookat=None, up=None, envs_idx=None):
        """Set the camera pose.

        Parameters
        ----------
        transform : np.ndarray, shape (4, 4) or (N, 4, 4), optional
            The transform matrix of the camera.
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
        self._cam.set_pose(transform=transform, pos=pos, lookat=lookat, up=up, envs_idx=envs_idx)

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
        self._cam.set_pose(pos=pos, envs_idx=envs_idx)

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
        self._cam.set_quat(quat, envs_idx=envs_idx)

    @property
    def is_attached(self) -> bool:
        """Whether this camera is attached to an entity link."""
        return bool(self.attach_entity_name)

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
            pointcloud, valid = self._cam.render_pointcloud(world_frame=True)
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
        envs = self._cam.rendered_envs if batched else [self._cam.rendered_envs[0]]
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
        return self._cam.render(
            rgb=rgb,
            depth=depth,
            segmentation=segmentation,
            colorize_seg=colorize_seg,
            normal=normal,
        )

    def render_unshadowed_rgb(self) -> torch.Tensor:
        """This view rendered again with the scene's shadows off, ``(N, H, W, 3)`` on the env's device, which lets
        :func:`~eden.utils.background_shadows.background_shadow_factor` compare every pixel with its own unshadowed
        brightness.
        """
        return self._cam.render_unshadowed_rgb().to(self._env.device)

    def render_rgb(self):
        """The camera's RGB frame, with its background composite and overlays painted on, recorded if recording."""
        # The segmentation comes from the same render as the RGB, so an overlay that reads it costs no extra pass.
        segmentation = self._paints and any(overlay._needs_segmentation for overlay in self._overlays)
        rgb_out, _, segm, _ = self._render(rgb=True, segmentation=segmentation)
        return self._finish_frame(rgb_out, segmentation=segm)

    def render_depth(self):
        _, depth_out, _, _ = self.render(rgb=False, depth=True, segmentation=False, colorize_seg=False, normal=False)
        return depth_out

    def render_pointcloud(self, world_frame=True):
        """Render a point cloud from the camera's current view.

        Parameters
        ----------
        world_frame : bool, optional
            True returns the points in the world frame, False in the camera frame. Defaults to True.

        Returns
        -------
        pc : torch.Tensor
            The point of each pixel, shape (N, H, W, 3).
        mask_arr : torch.Tensor
            Boolean mask of the pixels with a valid depth, shape (N, H, W).
        """
        pc, valid_mask = self._cam.render_pointcloud(world_frame=world_frame)
        return pc, valid_mask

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

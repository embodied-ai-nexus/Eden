"""Sensor entity wrapper over Genesis sensors and Lux GPU range sensors."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import genesis as gs
import numpy as np
import torch
from genesis.utils.geom import R_to_quat, euler_to_quat, quat_to_R, transform_by_quat
from genesis.utils.misc import qd_to_torch

from eden.options.sensors import LidarOptions, RadarOptions, SensorOptions, UltrasonicOptions
from eden.utils.common import ConfigurableMixin, mirror_options_onto
from eden.utils.geom import quat_mul
from eden.utils.misc import resolve_named_entity, sanitize_envs_idx

if TYPE_CHECKING:
    from eden.envs.base import EnvBase

_LUX_SENSOR_TYPES = (LidarOptions, RadarOptions, UltrasonicOptions)

# Rotation mapping Lux sensor local axes (+x right, +y up, -z forward) into the
# robotics / Genesis link frame (+x forward, +y left, +z up).
_LUX_FRAME_FROM_ROBOTICS_R = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
_LUX_FRAME_FROM_ROBOTICS_QUAT = tuple(float(v) for v in R_to_quat(_LUX_FRAME_FROM_ROBOTICS_R))
_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)


def _is_lux_range_options(sensor_opts: object) -> bool:
    return isinstance(sensor_opts, _LUX_SENSOR_TYPES)


def _mount_matrix(
    pos_offset: tuple[float, float, float],
    euler_offset: tuple[float, float, float],
    *,
    align_lux_frame: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(offset_T, robotics_quat_wxyz)`` for a Lux range sensor mount."""
    quat_wxyz = np.asarray(euler_to_quat(np.asarray(euler_offset, dtype=np.float64)), dtype=np.float64).reshape(4)
    rot_robotics = np.asarray(quat_to_R(quat_wxyz), dtype=np.float64)
    rot_lux = rot_robotics @ _LUX_FRAME_FROM_ROBOTICS_R if align_lux_frame else rot_robotics
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot_lux
    mat[:3, 3] = np.asarray(pos_offset, dtype=np.float64)
    return mat, quat_wxyz


def _static_pose_from_matrix(
    mat: np.ndarray,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Convert a 4x4 Lux camera-to-world matrix into exact ``(pos, lookat, up)`` tuples."""
    pos = mat[:3, 3]
    forward = -mat[:3, 2]
    up = mat[:3, 1]
    return (
        (float(pos[0]), float(pos[1]), float(pos[2])),
        (float(pos[0] + forward[0]), float(pos[1] + forward[1]), float(pos[2] + forward[2])),
        (float(up[0]), float(up[1]), float(up[2])),
    )


def _slice_dataclass(reading, envs_idx=None, *, clone: bool = False):
    """Optionally slice along env axis and/or clone tensor fields of a Lux sensor reading."""
    if envs_idx is None and not clone:
        return reading
    updates = {}
    for f in dataclasses.fields(reading):
        val = getattr(reading, f.name)
        if isinstance(val, torch.Tensor):
            if envs_idx is not None:
                val = val[envs_idx]
            if clone:
                val = val.clone()
            updates[f.name] = val
    return dataclasses.replace(reading, **updates)


def _literal(name: str) -> str:
    """``name`` as a ``gs.indices`` name pattern matching itself alone: ``*``, ``?`` and ``[`` bracketed."""
    return "".join(f"[{c}]" if c in "*?[" else c for c in name)


def _without_written_attachment(options: gs.sensors.SensorOptions) -> gs.sensors.SensorOptions:
    """``options`` without the ``entity_idx`` / ``link_idx_local`` that Eden used to write into it.

    Eden attached a sensor by writing those two fields until genesis-world took the attachment as an argument of
    ``add_sensor`` (which refuses the fields alongside it), so a config saved before then holds them. The
    ``attach_*_name`` options say the same, so the copy drops them.
    """
    written = options.model_fields_set & {"entity_idx", "link_idx_local"}
    if not written:
        return options
    options = options.model_copy()
    for name in written:
        setattr(options, name, type(options).model_fields[name].default)
        options.model_fields_set.discard(name)
    return options


class Sensor(ConfigurableMixin[SensorOptions]):
    """Wrapper around a Genesis sensor or Lux GPU range sensor, configured from :class:`SensorOptions`.

    Parameters
    ----------
    sensor: gs.sensors.SensorOptions | LidarOptions | RadarOptions | UltrasonicOptions
        The Genesis sensor options or Lux range sensor options.
    attach_entity_name : str
        Name of the entity to attach the sensor to. Empty for static sensors.
    attach_link_name : str
        Name of the link to attach the sensor to.
    track_link_names : list[str]
        Resolved into the nested sensor's ``track_link_idx`` (``gs.indices.Link`` selectors) if applicable to the
        sensor.
        Each entry is either:
        - ``entity_name`` - every link on that scene entity (Genesis link order) is tracked.
        - ``entity_name/link_name`` - a single link on that entity. ``link_name`` is the Genesis link
          name (with morph-prefix fallback if a short suffix is used, e.g. ``baselink`` → ``sphere_baselink``).
    filter_link_names : list[str]
        Resolved into the nested sensor's ``filter_link_idx`` (``gs.indices.Link`` selectors) for contact sensors
        (``Contact`` / ``ContactForce``): contacts whose counterpart link is one of these are ignored, as
        if that link were not touching. Same token grammar as ``track_link_names``.
    """

    attach_entity_name: str = ""
    attach_link_name: str = ""
    track_link_names: list[str] = []
    filter_link_names: list[str] = []

    def __init__(self, env: EnvBase, options: SensorOptions):
        self._uid = gs.UID()
        self._options = options
        self._env = env
        self._sensor: Any = None  # Set in pre_build() (Genesis) or post_build() (Lux)
        self._is_lux: bool = _is_lux_range_options(options.sensor)
        self._lux_entity = None
        self._lux_link = None
        self._lux_align_frame: bool = True
        self._lux_offset_pos: torch.Tensor | None = None
        self._lux_offset_quat: torch.Tensor | None = None

        # SensorOptions declares every Sensor parameter, so today this only ever takes the
        # options branch -- the class-default fallback is unreachable here. It is still routed
        # through the shared helper so a parameter added to Sensor but not to SensorOptions
        # cannot reintroduce the aliasing (see mirror_options_onto).
        mirror_options_onto(self, self._options)

    def pre_build(self):
        # Copy the sensor options before resolving attachment / link selectors so building never mutates
        # the caller's SensorOptions (which may also be locked, e.g. after save_as_json).
        sensor_opts = self._options.sensor.model_copy() if self._options.sensor is not None else None

        # The anchor is what the sensor attaches to: the entity, or one of its links. None for a static sensor.
        anchor = None
        if self.attach_entity_name:
            entity = resolve_named_entity(
                self._env.entities,
                self.attach_entity_name,
                hint="SensorOptions.attach_entity_name names it; set it to one of those.",
            )
            link = entity.get_link(self.attach_link_name) if self.attach_link_name else entity._entity.base_link
            anchor = link if self.attach_link_name else entity._entity
            if self._is_lux:
                self._lux_entity = entity._entity
                self._lux_link = link
            elif sensor_opts is not None:
                sensor_opts = _without_written_attachment(sensor_opts)
        elif self.attach_link_name:
            raise ValueError("Should provide attach_entity_name if attach_link_name is provided.")

        self._apply_track_link_indices_from_names(sensor_opts)
        self._apply_filter_link_indices_from_names(sensor_opts)

        if self._is_lux:
            # Lux range sensors build their lux.Renderer after scene.build() in post_build().
            return

        self._sensor = self._env.scene.add_sensor(anchor, sensor_opts)

    def post_build(self):
        """Construct Lux range sensors once the Genesis scene is built."""
        if not self._is_lux:
            return
        import lux

        opts = self._options.sensor
        scene = self._env.scene
        device = self._env.device
        num_envs = self._env.num_envs
        tuning = lux.Tuning(rt_cores=opts.rt_cores)

        if isinstance(opts, LidarOptions):
            align = opts.pattern == "spherical"
            self._lux_align_frame = align
            mat, q_rob = _mount_matrix(opts.pos_offset, opts.euler_offset, align_lux_frame=align)
            self._lux_offset_pos = (
                torch.tensor(opts.pos_offset, dtype=gs.tc_float, device=device).unsqueeze(0).expand(num_envs, 3).clone()
            )
            self._lux_offset_quat = (
                torch.tensor(q_rob, dtype=gs.tc_float, device=device).unsqueeze(0).expand(num_envs, 4).clone()
            )
            if opts.pattern == "grid":
                pattern = lux.RayPattern.grid(
                    size=opts.grid_size, resolution=opts.grid_resolution, direction=opts.grid_direction
                )
            else:
                pattern = lux.RayPattern.spherical(
                    fov=opts.fov,
                    n_points=opts.n_points,
                    azimuth_angles=opts.azimuth_angles,
                    elevation_angles=opts.elevation_angles,
                )
            mount_kw = self._lux_mount_kwargs(mat)
            self._sensor = lux.LidarSensor(
                scene,
                pattern,
                min_range=opts.min_range,
                max_range=opts.max_range,
                range_sigma=opts.range_sigma,
                dropout_prob=opts.dropout_prob,
                rolling_shutter=opts.rolling_shutter,
                ref_range=opts.ref_range,
                frame="world" if opts.return_world_frame else "sensor",
                return_points=opts.return_points,
                return_intensity=opts.return_intensity,
                segmentation=opts.segmentation,
                cull_backfaces=opts.cull_backfaces,
                tuning=tuning,
                seed=opts.seed,
                **mount_kw,
            )
            return

        if isinstance(opts, RadarOptions):
            self._lux_align_frame = True
            mat, q_rob = _mount_matrix(opts.pos_offset, opts.euler_offset, align_lux_frame=True)
            self._lux_offset_pos = (
                torch.tensor(opts.pos_offset, dtype=gs.tc_float, device=device).unsqueeze(0).expand(num_envs, 3).clone()
            )
            self._lux_offset_quat = (
                torch.tensor(q_rob, dtype=gs.tc_float, device=device).unsqueeze(0).expand(num_envs, 4).clone()
            )
            mount_kw = self._lux_mount_kwargs(mat)
            self._sensor = lux.RadarSensor(
                scene,
                fov=opts.fov,
                n_rays=opts.n_rays,
                min_range=opts.min_range,
                max_range=opts.max_range,
                range_sigma=opts.range_sigma,
                velocity_sigma=opts.velocity_sigma,
                azimuth_sigma_deg=opts.azimuth_sigma_deg,
                elevation_sigma_deg=opts.elevation_sigma_deg,
                min_snr_db=opts.min_snr_db,
                reference_snr_db=opts.reference_snr_db,
                reference_range=opts.reference_range,
                rcs_diffuse_m2=opts.rcs_diffuse_m2,
                rcs_specular_m2=opts.rcs_specular_m2,
                rcs_specular_power=opts.rcs_specular_power,
                dt=opts.dt,
                cull_backfaces=opts.cull_backfaces,
                tuning=tuning,
                seed=opts.seed,
                **mount_kw,
            )
            return

        if isinstance(opts, UltrasonicOptions):
            self._lux_align_frame = True
            multi = opts.pos_offsets is not None or opts.euler_offsets is not None
            if not multi:
                mat, q_rob = _mount_matrix(opts.pos_offset, opts.euler_offset, align_lux_frame=True)
                self._lux_offset_pos = (
                    torch.tensor(opts.pos_offset, dtype=gs.tc_float, device=device)
                    .unsqueeze(0)
                    .expand(num_envs, 3)
                    .clone()
                )
                self._lux_offset_quat = (
                    torch.tensor(q_rob, dtype=gs.tc_float, device=device).unsqueeze(0).expand(num_envs, 4).clone()
                )
                mount_kw = self._lux_mount_kwargs(mat)
            else:
                n = len(opts.pos_offsets) if opts.pos_offsets is not None else len(opts.euler_offsets)
                p_list = opts.pos_offsets if opts.pos_offsets is not None else [opts.pos_offset] * n
                e_list = opts.euler_offsets if opts.euler_offsets is not None else [opts.euler_offset] * n
                mats, quats = zip(*(_mount_matrix(p, e, align_lux_frame=True) for p, e in zip(p_list, e_list)))
                self._lux_offset_pos = (
                    torch.tensor(p_list, dtype=gs.tc_float, device=device).unsqueeze(0).expand(num_envs, n, 3).clone()
                )
                self._lux_offset_quat = (
                    torch.tensor(np.stack(quats), dtype=gs.tc_float, device=device)
                    .unsqueeze(0)
                    .expand(num_envs, n, 4)
                    .clone()
                )
                if self.is_attached:
                    mount_kw = {
                        "pos": [(0.0, 0.0, 0.0)] * n,
                        "lookat": [(1.0, 0.0, 0.0)] * n,
                        "entity": self._lux_entity,
                        "link": self._lux_link.name,
                        "offset_T": list(mats),
                    }
                else:
                    poses, lookats, ups = zip(*(_static_pose_from_matrix(m) for m in mats))
                    mount_kw = {"pos": list(poses), "lookat": list(lookats), "up": list(ups)}
            self._sensor = lux.UltrasonicSensor(
                scene,
                beam_angle=opts.beam_angle,
                n_rays=opts.n_rays,
                min_range=opts.min_range,
                max_range=opts.max_range,
                max_incidence_angle=opts.max_incidence_angle,
                range_sigma=opts.range_sigma,
                miss_value=opts.miss_value,
                cull_backfaces=opts.cull_backfaces,
                tuning=tuning,
                seed=opts.seed,
                **mount_kw,
            )
            return

        raise TypeError(f"Unsupported Lux sensor options type: {type(opts).__name__}")

    def _lux_mount_kwargs(self, mat: np.ndarray) -> dict:
        if self.is_attached:
            return {"entity": self._lux_entity, "link": self._lux_link.name, "offset_T": mat}
        pos, lookat, up = _static_pose_from_matrix(mat)
        return {"pos": pos, "lookat": lookat, "up": up}

    def reset(self, envs_idx=None) -> None:
        """Reset stateful sensor history (e.g. Lux Radar Doppler / rolling shutter poses)."""
        if not (self._is_lux and self._sensor is not None and hasattr(self._sensor, "reset")):
            return
        if envs_idx is None or (isinstance(envs_idx, slice) and envs_idx == slice(None)):
            self._sensor.reset()
            return
        rows = self._lux_rows(envs_idx)
        try:
            self._sensor.reset(envs_idx=rows)
        except TypeError:
            # Older eden-lux wheels without per-env RadarSensor.reset(envs_idx=...) only support full reset.
            return

    def _apply_track_link_indices_from_names(self, sensor_opts: gs.sensors.SensorOptions | None) -> None:
        """Set ``sensor.track_link_idx`` from link names when the Genesis sensor model defines that field."""
        names = list(self.track_link_names)
        if not names:
            return

        if sensor_opts is None or "track_link_idx" not in getattr(type(sensor_opts), "model_fields", {}):
            raise ValueError(
                f"track_link_names set but sensor {type(sensor_opts).__name__ if sensor_opts is not None else None} has no "
                "track_link_idx field."
            )

        if not self.attach_entity_name:
            raise ValueError("track_link_names requires attach_entity_name to resolve link names.")

        attach_entity = self._env.entities[self.attach_entity_name]
        if not hasattr(attach_entity, "get_link"):
            raise TypeError(
                f"Entity '{self.attach_entity_name}' does not support link name lookup; cannot resolve track_link names."
            )

        sensor_opts.track_link_idx = self._resolve_link_names_to_idx(names, source="track_link_names")

    def _apply_filter_link_indices_from_names(self, sensor_opts: gs.sensors.SensorOptions | None) -> None:
        """Set ``sensor.filter_link_idx`` from link names when the sensor model defines that field.

        Contact sensors (``Contact`` / ``ContactForce``) ignore contacts whose counterpart link is one
        of the resolved indices. Unlike ``track_link_names`` the tokens name *counterpart* links, so any
        scene entity is allowed — no ``attach_entity_name`` is required.
        """
        names = list(self.filter_link_names)
        if not names:
            return
        if sensor_opts is None or "filter_link_idx" not in getattr(type(sensor_opts), "model_fields", {}):
            raise ValueError(
                f"filter_link_names set but sensor {type(sensor_opts).__name__ if sensor_opts is not None else None} has no "
                "filter_link_idx field (only contact sensors such as Contact / ContactForce support link filtering)."
            )
        sensor_opts.filter_link_idx = self._resolve_link_names_to_idx(names, source="filter_link_names")

    def _resolve_link_names_to_idx(self, names: list[str], source: str) -> tuple[gs.indices.Link, ...]:
        """Resolve link-name tokens to ``gs.indices.Link`` selectors, one per token.

        ``source`` names the option the tokens came from (``track_link_names`` / ``filter_link_names``)
        so an error points back to the field the caller set.
        """
        return tuple(self._expand_link_token(token, source) for token in names)

    def _expand_link_token(self, token: str, source: str) -> gs.indices.Link:
        """Map one link-name token to a ``gs.indices.Link`` selector.

        A token is either a scene ``entity_name`` (every link on that entity) or
        ``entity_name/link_name`` (one link). Shared by ``track_link_names`` and ``filter_link_names``;
        ``source`` is the option name used in error messages. The names are checked here, so a typo raises
        at env construction; the selector names the resolved Genesis link, matched literally.
        """
        entities = self._env.entities
        if "/" in token:
            entity_name, _, link_part = token.partition("/")
            ent = resolve_named_entity(entities, entity_name, hint=f"{source} entry {token!r} names it before the '/'.")
            link = self._get_rigid_link(ent, link_part)
            return gs.indices.Entity.named(_literal(ent._entity.name)).select(
                gs.indices.Link.named(_literal(link.name))
            )

        if token in entities:
            ent = entities[token]
            links = getattr(ent._entity, "links", None) or []
            if not links:
                raise ValueError(f"{source} entry {token!r}: entity has no links.")
            return gs.indices.Entity.named(_literal(ent._entity.name)).select(gs.indices.Link.all())

        raise ValueError(
            f"{source} entry {token!r}: expected a scene entity name or entity_name/link_name. "
            f"Entities: {list(entities.keys())}"
        )

    def _get_rigid_link(self, entity, link_name: str):
        """Resolve ``link_name`` on ``entity``, with morph-prefix fallback for primitive root links."""
        if not hasattr(entity, "get_link"):
            raise TypeError(f"Entity {entity.name!r} does not support get_link.")
        try:
            return entity.get_link(link_name)
        except gs.GenesisException:
            links = getattr(entity._entity, "links", None) or []
            if not links:
                raise
            suffix = f"_{link_name}"
            matches = [link for link in links if link.name.endswith(suffix)]
            if len(matches) == 1:
                return matches[0]
            raise

    @property
    def is_attached(self) -> bool:
        """Whether this sensor is attached to an entity link."""
        return bool(self.attach_entity_name)

    @property
    def is_lux(self) -> bool:
        """Whether this sensor is backed by a Lux GPU range sensor."""
        return self._is_lux

    def _lux_rows(self, envs_idx) -> torch.Tensor | slice:
        """Normalize ``envs_idx`` to a slice or 1D integer index tensor for Lux range sensors."""
        if envs_idx is None:
            return slice(None)
        rows = sanitize_envs_idx(envs_idx, self._env.num_envs, prefer_slice=False)
        if isinstance(rows, torch.Tensor) and rows.dtype == torch.bool:
            rows = rows.nonzero().squeeze(-1)
        return rows

    def _lux_frame_quat(self, like: torch.Tensor) -> torch.Tensor:
        q = _LUX_FRAME_FROM_ROBOTICS_QUAT if self._lux_align_frame else _IDENTITY_QUAT
        return torch.tensor(q, dtype=like.dtype, device=like.device).expand_as(like)

    def _push_lux_offset(self, envs_idx=None, *, sensor_idx: int = 0) -> None:
        rows = self._lux_rows(envs_idx)
        if self._lux_offset_pos.ndim == 3:
            pos = self._lux_offset_pos[rows, sensor_idx]
            quat = self._lux_offset_quat[rows, sensor_idx]
            cam_idx = sensor_idx
        else:
            pos = self._lux_offset_pos[rows]
            quat = self._lux_offset_quat[rows]
            cam_idx = 0
        q_cam = quat_mul(quat, self._lux_frame_quat(quat))
        self._sensor.renderer.set_camera_pose(cam_idx, pos, q_cam, envs_idx=None if envs_idx is None else rows)

    def get_pos(self, envs_idx=None) -> torch.Tensor:
        """Get the world position of the sensor.

        For attached sensors, this computes `link_pos + transform_by_quat(offset_pos, link_quat)`.
        For static sensors, returns the initial position from sensor options.

        Returns
        -------
        pos : torch.Tensor
            World position of shape ``(num_envs, 3)`` (or ``(num_envs, n_transducers, 3)`` for a
            multi-transducer :class:`UltrasonicOptions` array).
        """
        if self._is_lux:
            rows = self._lux_rows(envs_idx)
            off_pos = self._lux_offset_pos[rows]
            if not self.is_attached:
                return off_pos.clone()
            link_pos = self._lux_link.get_pos(relative=False).reshape(-1, 3)[rows]
            link_quat = self._lux_link.get_quat(relative=False).reshape(-1, 4)[rows]
            if off_pos.ndim == 3:
                return link_pos.unsqueeze(1) + transform_by_quat(
                    off_pos,
                    link_quat.unsqueeze(1).expand_as(self._lux_offset_quat[rows]),
                )
            return link_pos + transform_by_quat(off_pos, link_quat)

        if not self.is_attached:
            pos = torch.tensor(self._options.sensor.pos_offset, dtype=gs.tc_float, device=self._env.device)
            pos = pos.unsqueeze(0).expand(self._env.num_envs, -1)
            return pos if envs_idx is None else pos[envs_idx]

        link = self._sensor.link
        # relative=False: world-frame link pose (pre-1.1.1 default) so the sensor pose is
        # composed in world frame. Genesis >=1.1.1 defaults link getters to the user frame.
        link_pos = link.get_pos(envs_idx, relative=False)  # (num_envs, 3)
        link_quat = link.get_quat(envs_idx, relative=False)  # (num_envs, 4) wxyz

        offset_pos = qd_to_torch(self._sensor._array.attachment_info.offsets_pos, transpose=True)[
            :, self._sensor.idx_local
        ]  # (B, 3)
        if envs_idx is not None:
            offset_pos = offset_pos[envs_idx]

        return link_pos + transform_by_quat(offset_pos, link_quat)

    def get_quat(self, envs_idx=None) -> torch.Tensor:
        """Get the world orientation of the sensor as a quaternion (wxyz).

        For attached sensors, this computes `quat_mul(link_quat, offset_quat)`.
        For static sensors, returns the initial orientation from sensor options.

        Returns
        -------
        quat : torch.Tensor
            World orientation quaternion (wxyz) of shape ``(num_envs, 4)`` (or
            ``(num_envs, n_transducers, 4)`` for a multi-transducer :class:`UltrasonicOptions` array).
        """
        if self._is_lux:
            rows = self._lux_rows(envs_idx)
            off_quat = self._lux_offset_quat[rows]
            if not self.is_attached:
                return off_quat.clone()
            link_quat = self._lux_link.get_quat(relative=False).reshape(-1, 4)[rows]
            if off_quat.ndim == 3:
                return quat_mul(link_quat.unsqueeze(1).expand_as(off_quat), off_quat)
            return quat_mul(link_quat, off_quat)

        if not self.is_attached:
            quat_np = euler_to_quat([self._options.sensor.euler_offset])  # (1, 4)
            quat = torch.tensor(quat_np, dtype=gs.tc_float, device=self._env.device).reshape(4)
            quat = quat.unsqueeze(0).expand(self._env.num_envs, -1)
            return quat if envs_idx is None else quat[envs_idx]

        link = self._sensor.link
        # relative=False: world-frame link orientation (pre-1.1.1 default).
        link_quat = link.get_quat(envs_idx, relative=False)  # (num_envs, 4) wxyz

        offset_quat = qd_to_torch(self._sensor._array.attachment_info.offsets_quat, transpose=True)[
            :, self._sensor.idx_local
        ]  # (B, 4)
        if envs_idx is not None:
            offset_quat = offset_quat[envs_idx]

        return quat_mul(link_quat, offset_quat)

    def set_pos_offset(self, pos_offset, envs_idx=None, *, sensor_idx: int = 0):
        """Set the positional offset of the sensor relative to the attached link.

        Parameters
        ----------
        pos_offset : array-like
            Position offset (x, y, z) in link-local frame.
        envs_idx : array-like, optional
            Environment indices. If None, applies to all environments.
        sensor_idx : int, optional
            Transducer index for multi-transducer Lux ultrasonic arrays (default 0).
        """
        if not self.is_attached:
            raise RuntimeError("Cannot set position offset on a static (unattached) sensor.")
        if self._is_lux:
            rows = self._lux_rows(envs_idx)
            pos_t = torch.as_tensor(pos_offset, dtype=gs.tc_float, device=self._env.device)
            if self._lux_offset_pos.ndim == 3:
                self._lux_offset_pos[rows, sensor_idx] = pos_t
            else:
                self._lux_offset_pos[rows] = pos_t
            self._push_lux_offset(envs_idx=envs_idx, sensor_idx=sensor_idx)
            return
        self._sensor.set_pos_offset(pos_offset, envs_idx=envs_idx)

    def set_quat_offset(self, quat_offset, envs_idx=None, *, sensor_idx: int = 0):
        """Set the rotational offset of the sensor relative to the attached link.

        Parameters
        ----------
        quat_offset : array-like
            Quaternion offset (wxyz) in link-local frame.
        envs_idx : array-like, optional
            Environment indices. If None, applies to all environments.
        sensor_idx : int, optional
            Transducer index for multi-transducer Lux ultrasonic arrays (default 0).
        """
        if not self.is_attached:
            raise RuntimeError("Cannot set quaternion offset on a static (unattached) sensor.")
        if self._is_lux:
            rows = self._lux_rows(envs_idx)
            quat_t = torch.as_tensor(quat_offset, dtype=gs.tc_float, device=self._env.device)
            quat_t = quat_t / quat_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            if self._lux_offset_quat.ndim == 3:
                self._lux_offset_quat[rows, sensor_idx] = quat_t
            else:
                self._lux_offset_quat[rows] = quat_t
            self._push_lux_offset(envs_idx=envs_idx, sensor_idx=sensor_idx)
            return
        self._sensor.set_quat_offset(quat_offset, envs_idx=envs_idx)

    def read(self, envs_idx=None):
        """Read current sensor data (with noise, delay, and other effects if configured).

        For Lux range sensors, traces lazily on demand and returns a ``lux.LidarScan``,
        ``lux.RadarScan``, or ``lux.UltrasonicReading`` backed by persistent GPU views (clone
        tensors to retain them across subsequent reads).

        Parameters
        ----------
        envs_idx : array-like, optional
            Environment indices to read from. If None, reads from all environments.
        """
        if self._is_lux:
            raw = self._sensor.scan() if hasattr(self._sensor, "scan") else self._sensor.read()
            rows = None if envs_idx is None else self._lux_rows(envs_idx)
            return _slice_dataclass(raw, envs_idx=rows)
        return self._sensor.read(envs_idx=envs_idx)

    def read_ground_truth(self, envs_idx=None):
        """Read ground truth sensor data (without noise, delay, or other effects).

        For Lux range sensors, evaluates with noise and dropout disabled and returns cloned
        tensors so the ground-truth reading does not alias a subsequent :meth:`read` call.

        Parameters
        ----------
        envs_idx : array-like, optional
            Environment indices to read from. If None, reads from all environments.
        """
        if self._is_lux:
            noise_attrs = ("range_sigma", "dropout_prob", "velocity_sigma", "azimuth_sigma", "elevation_sigma")
            saved = {a: getattr(self._sensor, a) for a in noise_attrs if hasattr(self._sensor, a)}
            is_radar = hasattr(self._sensor, "_pose_buffers") and hasattr(self._sensor, "_has_prev")
            saved_has_prev = self._sensor._has_prev if is_radar else None
            did_scan = False
            try:
                for attr in saved:
                    setattr(self._sensor, attr, 0.0)
                raw = self._sensor.scan() if hasattr(self._sensor, "scan") else self._sensor.read()
                did_scan = True
                rows = None if envs_idx is None else self._lux_rows(envs_idx)
                return _slice_dataclass(raw, envs_idx=rows, clone=True)
            finally:
                for attr, val in saved.items():
                    setattr(self._sensor, attr, val)
                if is_radar and did_scan:
                    self._sensor._pose_buffers.reverse()
                    self._sensor._has_prev = saved_has_prev
        return self._sensor.read_ground_truth(envs_idx=envs_idx)

    @property
    def sensor(self):
        """Access the underlying Genesis or Lux sensor object."""
        return self._sensor

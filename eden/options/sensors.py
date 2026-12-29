"""Sensor and multi-sensor configuration options."""

from __future__ import annotations

import math
from typing import Any, Literal

import genesis as gs
from pydantic import Field, model_validator

from eden.options.options import ConfigurableOptions, DynamicConfigurableOptions

FovAxis = float | tuple[float, float]


def _check_range_pair(cls_name: str, min_range: float, max_range: float) -> None:
    if not (math.isfinite(min_range) and math.isfinite(max_range)) or min_range < 0.0 or max_range <= min_range:
        raise ValueError(f"{cls_name} requires finite 0 <= min_range < max_range, got ({min_range}, {max_range}).")


class LidarOptions(ConfigurableOptions):
    """Lux GPU-accelerated 3D/2D LiDAR sensor configuration (``lux.LidarSensor``).

    Traces visual meshes (plus deformables and Gaussian splats) in a single batched GPU pass with
    optional NVIDIA OptiX RT-core acceleration, and evaluates lazily only when read. Use classmethod
    presets (:meth:`ouster_os1_64`, :meth:`ouster_os0_128`, :meth:`velodyne_vlp16`,
    :meth:`hesai_xt32`, :meth:`livox_mid360`, :meth:`planar_2d`, :meth:`grid`) or configure a custom
    spherical/grid ray pattern directly.

    Examples
    --------
    >>> from eden.options.sensors import LidarOptions, SensorOptions, SensorsOptions
    >>> sensors_options = SensorsOptions(
    ...     lidar=SensorOptions(
    ...         sensor=LidarOptions.livox_mid360(pos_offset=(0.3, 0.0, 0.1), return_points=False),
    ...         attach_entity_name="robot",
    ...     )
    ... )
    """

    pattern: Literal["spherical", "grid"] = "spherical"
    fov: tuple[FovAxis, FovAxis] = (360.0, 60.0)
    n_points: tuple[int, int] = (128, 64)
    azimuth_angles: list[float] | None = None
    elevation_angles: list[float] | None = None
    grid_size: tuple[float, float] = (2.0, 2.0)
    grid_resolution: float = 0.1
    grid_direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    pos_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    euler_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    min_range: float = 0.1
    max_range: float = 100.0
    range_sigma: float = 0.0
    dropout_prob: float = 0.0
    rolling_shutter: float = 0.0
    ref_range: float = 10.0
    return_world_frame: bool = False
    return_points: bool = True
    return_intensity: bool = False
    segmentation: bool | Literal["entity", "link", "geom"] = False
    cull_backfaces: bool = False
    rt_cores: bool | Literal["auto"] = "auto"
    seed: int = 0

    @model_validator(mode="after")
    def _validate(self):
        _check_range_pair("LidarOptions", self.min_range, self.max_range)
        if not math.isfinite(self.range_sigma) or self.range_sigma < 0.0:
            raise ValueError(f"LidarOptions.range_sigma must be finite and >= 0, got {self.range_sigma!r}.")
        if not math.isfinite(self.dropout_prob) or not (0.0 <= self.dropout_prob <= 1.0):
            raise ValueError(f"LidarOptions.dropout_prob must lie in [0, 1], got {self.dropout_prob!r}.")
        if not math.isfinite(self.ref_range) or self.ref_range <= 0.0:
            raise ValueError(f"LidarOptions.ref_range must be finite and > 0, got {self.ref_range!r}.")
        if not math.isfinite(self.rolling_shutter) or self.rolling_shutter < 0.0:
            raise ValueError(f"LidarOptions.rolling_shutter must be finite and >= 0, got {self.rolling_shutter!r}.")
        if self.n_points[0] < 1 or self.n_points[1] < 1:
            raise ValueError(f"LidarOptions.n_points must be >= (1, 1), got {self.n_points!r}.")
        if not math.isfinite(self.grid_resolution) or self.grid_resolution <= 0.0:
            raise ValueError(f"LidarOptions.grid_resolution must be finite and > 0, got {self.grid_resolution!r}.")
        if any(not math.isfinite(s) or s < 0.0 for s in self.grid_size):
            raise ValueError(f"LidarOptions.grid_size entries must be finite and >= 0, got {self.grid_size!r}.")
        if not all(math.isfinite(c) for c in self.grid_direction) or sum(c * c for c in self.grid_direction) < 1e-18:
            raise ValueError(
                f"LidarOptions.grid_direction must be a finite non-zero 3-vector, got {self.grid_direction!r}."
            )
        return self

    @classmethod
    def ouster_os1_64(cls, *, n_azimuth: int = 1024, **kwargs: Any) -> LidarOptions:
        """Ouster OS1-64 preset (360 deg x 45 deg, 64 channels, 0.3–120 m)."""
        defaults: dict[str, Any] = {
            "fov": (360.0, 45.0),
            "n_points": (n_azimuth, 64),
            "min_range": 0.3,
            "max_range": 120.0,
            "range_sigma": 0.015,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def ouster_os0_128(cls, *, n_azimuth: int = 1024, **kwargs: Any) -> LidarOptions:
        """Ouster OS0-128 ultra-wide preset (360 deg x 90 deg, 128 channels, 0.3–50 m)."""
        defaults: dict[str, Any] = {
            "fov": (360.0, 90.0),
            "n_points": (n_azimuth, 128),
            "min_range": 0.3,
            "max_range": 50.0,
            "range_sigma": 0.02,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def velodyne_vlp16(cls, *, n_azimuth: int = 1800, **kwargs: Any) -> LidarOptions:
        """Velodyne VLP-16 Puck preset (360 deg x 30 deg, 16 channels, 0.4–100 m)."""
        defaults: dict[str, Any] = {
            "fov": (360.0, 30.0),
            "n_points": (n_azimuth, 16),
            "min_range": 0.4,
            "max_range": 100.0,
            "range_sigma": 0.03,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def hesai_xt32(cls, *, n_azimuth: int = 1024, **kwargs: Any) -> LidarOptions:
        """Hesai PandarXT-32 preset (360 deg x [-16, 15] deg, 32 channels, 0.05–120 m)."""
        defaults: dict[str, Any] = {
            "fov": (360.0, (-16.0, 15.0)),
            "n_points": (n_azimuth, 32),
            "min_range": 0.05,
            "max_range": 120.0,
            "range_sigma": 0.01,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def livox_mid360(cls, *, n_azimuth: int = 360, n_elevation: int = 40, **kwargs: Any) -> LidarOptions:
        """Livox Mid-360 dome LiDAR preset (360 deg x [-7, 52] deg, 0.1–70 m)."""
        defaults: dict[str, Any] = {
            "fov": (360.0, (-7.0, 52.0)),
            "n_points": (n_azimuth, n_elevation),
            "min_range": 0.1,
            "max_range": 70.0,
            "range_sigma": 0.02,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def planar_2d(cls, *, fov: float = 270.0, n_rays: int = 720, **kwargs: Any) -> LidarOptions:
        """2D planar laser scanner preset (Hokuyo / RPLiDAR style, single elevation ring)."""
        defaults: dict[str, Any] = {
            "fov": (fov, 0.0),
            "n_points": (n_rays, 1),
            "min_range": 0.05,
            "max_range": 30.0,
            "range_sigma": 0.01,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def grid(
        cls,
        *,
        size: tuple[float, float] = (2.0, 2.0),
        resolution: float = 0.1,
        direction: tuple[float, float, float] = (0.0, 0.0, -1.0),
        **kwargs: Any,
    ) -> LidarOptions:
        """2D grid of parallel height-scan rays on the sensor's local xy plane."""
        defaults: dict[str, Any] = {
            "pattern": "grid",
            "grid_size": size,
            "grid_resolution": resolution,
            "grid_direction": direction,
        }
        defaults.update(kwargs)
        return cls(**defaults)


class RadarOptions(ConfigurableOptions):
    """Lux GPU-accelerated 77 GHz FMCW radar configuration (``lux.RadarSensor``).

    Produces batched radial range, azimuth/elevation, true rigid-body + ego-motion radial Doppler
    velocity, incidence-dependent RCS (dBsm), 4th-power radar-equation SNR gating, and 3D points.
    """

    fov: tuple[FovAxis, FovAxis] = (120.0, 20.0)
    n_rays: tuple[int, int] = (64, 16)
    pos_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    euler_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    min_range: float = 0.2
    max_range: float = 150.0
    range_sigma: float = 0.05
    velocity_sigma: float = 0.05
    azimuth_sigma_deg: float = 0.5
    elevation_sigma_deg: float = 1.0
    min_snr_db: float = 5.0
    reference_snr_db: float = 35.0
    reference_range: float = 10.0
    rcs_diffuse_m2: float = 0.05
    rcs_specular_m2: float = 5.0
    rcs_specular_power: float = 12.0
    dt: float | None = None
    cull_backfaces: bool = False
    rt_cores: bool | Literal["auto"] = "auto"
    seed: int = 0

    @model_validator(mode="after")
    def _validate(self):
        _check_range_pair("RadarOptions", self.min_range, self.max_range)
        if self.n_rays[0] < 1 or self.n_rays[1] < 1:
            raise ValueError(f"RadarOptions.n_rays must be >= (1, 1), got {self.n_rays!r}.")
        for name in (
            "range_sigma",
            "velocity_sigma",
            "azimuth_sigma_deg",
            "elevation_sigma_deg",
            "rcs_diffuse_m2",
            "rcs_specular_m2",
            "rcs_specular_power",
        ):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"RadarOptions.{name} must be finite and >= 0, got {val!r}.")
        if not math.isfinite(self.reference_range) or self.reference_range <= 0.0:
            raise ValueError(f"RadarOptions.reference_range must be finite and > 0, got {self.reference_range!r}.")
        if not math.isfinite(self.reference_snr_db):
            raise ValueError(f"RadarOptions.reference_snr_db must be finite, got {self.reference_snr_db!r}.")
        if math.isnan(self.min_snr_db):
            raise ValueError("RadarOptions.min_snr_db cannot be NaN.")
        if self.dt is not None and (not math.isfinite(self.dt) or self.dt <= 0.0):
            raise ValueError(f"RadarOptions.dt must be finite and > 0 when set, got {self.dt!r}.")
        return self


class UltrasonicOptions(ConfigurableOptions):
    """Lux GPU-accelerated acoustic ToF ultrasonic cone / bumper array configuration (``lux.UltrasonicSensor``).

    Configure a single transducer via ``pos_offset`` / ``euler_offset`` or a multi-transducer bumper
    array via ``pos_offsets`` / ``euler_offsets`` (all traced in one batched GPU launch).
    """

    beam_angle: float = 30.0
    n_rays: int = 37
    pos_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    euler_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pos_offsets: list[tuple[float, float, float]] | None = None
    euler_offsets: list[tuple[float, float, float]] | None = None
    min_range: float = 0.02
    max_range: float = 4.0
    max_incidence_angle: float = 55.0
    range_sigma: float = 0.003
    miss_value: float | None = None
    cull_backfaces: bool = False
    rt_cores: bool | Literal["auto"] = "auto"
    seed: int = 0

    @model_validator(mode="after")
    def _validate(self):
        _check_range_pair("UltrasonicOptions", self.min_range, self.max_range)
        if not math.isfinite(self.beam_angle) or not (0.0 < self.beam_angle < 180.0):
            raise ValueError(f"UltrasonicOptions.beam_angle must lie in (0, 180) degrees, got {self.beam_angle!r}.")
        if self.n_rays < 1:
            raise ValueError(f"UltrasonicOptions.n_rays must be >= 1, got {self.n_rays!r}.")
        if not math.isfinite(self.max_incidence_angle) or not (0.0 < self.max_incidence_angle <= 90.0):
            raise ValueError(
                f"UltrasonicOptions.max_incidence_angle must lie in (0, 90] degrees, got {self.max_incidence_angle!r}."
            )
        if not math.isfinite(self.range_sigma) or self.range_sigma < 0.0:
            raise ValueError(f"UltrasonicOptions.range_sigma must be finite and >= 0, got {self.range_sigma!r}.")
        if self.pos_offsets is not None and len(self.pos_offsets) == 0:
            raise ValueError("UltrasonicOptions.pos_offsets must be non-empty when set.")
        if self.euler_offsets is not None and len(self.euler_offsets) == 0:
            raise ValueError("UltrasonicOptions.euler_offsets must be non-empty when set.")
        if (
            self.pos_offsets is not None
            and self.euler_offsets is not None
            and len(self.pos_offsets) != len(self.euler_offsets)
        ):
            raise ValueError(
                f"UltrasonicOptions.pos_offsets ({len(self.pos_offsets)}) and euler_offsets "
                f"({len(self.euler_offsets)}) must have the same length."
            )
        return self

    @classmethod
    def hcsr04(cls, **kwargs: Any) -> UltrasonicOptions:
        """HC-SR04 mobile-robot ultrasonic preset (30 deg cone, 2 cm – 4 m)."""
        defaults: dict[str, Any] = {
            "beam_angle": 30.0,
            "n_rays": 37,
            "min_range": 0.02,
            "max_range": 4.0,
            "max_incidence_angle": 55.0,
            "range_sigma": 0.003,
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def bosch_uss(cls, **kwargs: Any) -> UltrasonicOptions:
        """Automotive Bosch USS parking sonar preset (60 deg cone, 0.15 – 5.5 m)."""
        defaults: dict[str, Any] = {
            "beam_angle": 60.0,
            "n_rays": 61,
            "min_range": 0.15,
            "max_range": 5.5,
            "max_incidence_angle": 60.0,
            "range_sigma": 0.01,
        }
        defaults.update(kwargs)
        return cls(**defaults)


LuxRangeSensorOptions = LidarOptions | RadarOptions | UltrasonicOptions


class SensorOptions(ConfigurableOptions):
    """Configuration for a single sensor.

    Parameters
    ----------
    sensor : gs.sensors.SensorOptions | LidarOptions | RadarOptions | UltrasonicOptions | None
        The sensor options: either a Genesis sensor (``gs.sensors.*`` / Eden engine audio sensor) or
        a Lux GPU range sensor (:class:`LidarOptions`, :class:`RadarOptions`, :class:`UltrasonicOptions`).
    attach_entity_name : str
        Name of the entity to attach the sensor to. Empty for static sensors.
    attach_link_name : str
        Name of the link to attach the sensor to.
    track_link_names : list[str]
        Resolved at env build into the nested sensor's ``track_link_idx`` (``gs.indices.Link``
        selectors) when that sensor model defines ``track_link_idx``. Each entry is a scene ``entity_name`` (all
        links on that entity) or ``entity_name/link_name`` (one link). See ``Sensor`` for details.
    filter_link_names : list[str]
        For contact sensors (``gs.sensors.Contact`` / ``gs.sensors.ContactForce``), resolved at env
        build into the nested sensor's ``filter_link_idx`` (``gs.indices.Link`` selectors): contacts whose
        counterpart link is one of these are ignored, as if that link were not touching. Same token
        grammar as ``track_link_names`` (``entity_name`` for all its links, ``entity_name/link_name``
        for one). See ``Sensor`` for details.

    Examples
    --------
    IMU sensor attached to a robot link
    >>> sensor_options = SensorOptions(
    ...     sensor=gs.sensors.IMU(
    ...         acc_noise=(0.01, 0.01, 0.01),
    ...     ),
    ...     attach_entity_name="robot",
    ...     attach_link_name="base_link",
    ... )
    """

    sensor: LidarOptions | RadarOptions | UltrasonicOptions | gs.sensors.SensorOptions | None = None
    attach_entity_name: str = ""
    attach_link_name: str = ""
    track_link_names: list[str] = Field(default_factory=list)
    filter_link_names: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_filter_link_names(self):
        """Fail fast if filter_link_names targets a sensor without a filter_link_idx field."""
        if not self.filter_link_names or self.sensor is None:
            return self
        sensor_cls = type(self.sensor)
        if "filter_link_idx" not in getattr(sensor_cls, "model_fields", {}):
            raise ValueError(
                f"{sensor_cls.__name__} has no filter_link_idx field; remove filter_link_names "
                "(only contact sensors such as Contact / ContactForce support link filtering)."
            )
        return self

    @model_validator(mode="after")
    def _sync_track_link_idx_placeholder(self):
        """Create build-time placeholders so Genesis validators accept named-link sensors."""
        names = list(self.track_link_names)
        if not names or self.sensor is None:
            return self
        sensor_cls = type(self.sensor)
        if "track_link_idx" not in getattr(sensor_cls, "model_fields", {}):
            raise ValueError(f"{sensor_cls.__name__} has no track_link_idx field; remove track_link_names.")
        n = len(names)
        cur_raw = getattr(self.sensor, "track_link_idx")
        cur = tuple(cur_raw)
        # ``track_link_idx`` is resolved from ``track_link_names`` during env build. Preserve any
        # non-placeholder values if this model is revalidated after build or after an in-process reload.
        if not any(idx != 0 for idx in cur) and (len(cur) != n or not isinstance(cur_raw, tuple)):
            self.sensor = self.sensor.model_copy(update={"track_link_idx": tuple(0 for _ in range(n))})
        return self


class SensorsOptions(DynamicConfigurableOptions):
    """
    Container for multiple named sensors in an environment.

    Parameters
    ----------
    <sensor_name> : SensorOptions
        Named sensor configurations. Each sensor is accessible via its name
        in the environment's sensors dictionary.

    Examples
    --------
    >>> sensors_options = SensorsOptions(
    ...     contact_sensor=SensorOptions(
    ...         sensor=gs.sensors.Contact(),
    ...         attach_entity_name="robot",
    ...         attach_link_name="end_effector",
    ...     ),
    ...     imu_sensor=SensorOptions(
    ...         sensor=gs.sensors.IMU(acc_noise=(0.01, 0.01, 0.01)),
    ...         attach_entity_name="robot",
    ...     ),
    ... )
    """

    def model_post_init(self, context):
        super().model_post_init(context)

        for key in self.keys():
            val = getattr(self, key)
            assert isinstance(val, SensorOptions), (
                f"Invalid property `{key}` in SensorsOptions. All attributes should be an instance of SensorOptions."
            )

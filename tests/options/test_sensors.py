"""``eden.options.sensors``: validation, presets, named-link checks, and config serialization."""

from __future__ import annotations

import genesis as gs
import pytest
from pydantic import ValidationError

from eden.options.sensors import (
    LidarOptions,
    RadarOptions,
    SensorOptions,
    SensorsOptions,
    UltrasonicOptions,
)
from eden.utils.configs import EdenConfig


@pytest.mark.parametrize("field", ["filter_link_names", "track_link_names"])
@pytest.mark.parametrize("sensor_opt", [gs.sensors.IMU(), LidarOptions(), RadarOptions(), UltrasonicOptions()])
def test_link_names_for_a_sensor_without_the_matching_field_are_rejected(field, sensor_opt):
    """Sensors without ``filter_link_idx`` / ``track_link_idx`` reject the corresponding named-link field."""
    with pytest.raises(ValueError, match=field.replace("_names", "_idx")):
        SensorOptions(sensor=sensor_opt, attach_entity_name="robot", **{field: ["robot"]})


def test_lidar_presets_and_validation():
    assert LidarOptions.ouster_os1_64().n_points == (1024, 64)
    assert LidarOptions.ouster_os0_128().n_points == (1024, 128)
    assert LidarOptions.velodyne_vlp16().n_points == (1800, 16)
    assert LidarOptions.hesai_xt32().fov == (360.0, (-16.0, 15.0))
    assert LidarOptions.livox_mid360().n_points == (360, 40)
    assert LidarOptions.planar_2d(n_rays=360).n_points == (360, 1)
    assert LidarOptions.grid(size=(4.0, 4.0), resolution=0.2).pattern == "grid"

    with pytest.raises(ValueError, match="min_range < max_range"):
        LidarOptions(min_range=10.0, max_range=5.0)
    with pytest.raises(ValueError, match="dropout_prob"):
        LidarOptions(dropout_prob=1.5)
    with pytest.raises(ValueError, match="grid_direction"):
        LidarOptions.grid(direction=(0.0, 0.0, 0.0))
    with pytest.raises(ValidationError):
        LidarOptions(unknown_field=1)


def test_radar_and_ultrasonic_validation():
    assert UltrasonicOptions.hcsr04().beam_angle == 30.0
    assert UltrasonicOptions.bosch_uss().beam_angle == 60.0

    with pytest.raises(ValueError, match="min_range < max_range"):
        RadarOptions(min_range=5.0, max_range=5.0)
    with pytest.raises(ValueError, match="velocity_sigma"):
        RadarOptions(velocity_sigma=-0.1)
    with pytest.raises(ValueError, match="beam_angle"):
        UltrasonicOptions(beam_angle=180.0)
    with pytest.raises(ValueError, match="max_incidence_angle"):
        UltrasonicOptions(max_incidence_angle=0.0)
    with pytest.raises(ValueError, match="same length"):
        UltrasonicOptions(pos_offsets=[(0.1, 0.0, 0.0), (0.2, 0.0, 0.0)], euler_offsets=[(0.0, 0.0, 0.0)])


def test_lux_range_sensors_round_trip_through_config_json(tmp_path):
    cfg = EdenConfig(
        sensors_options=SensorsOptions(
            lidar=SensorOptions(
                sensor=LidarOptions.livox_mid360(pos_offset=(0.3, 0.0, 0.1), return_points=False),
                attach_entity_name="robot",
            ),
            radar=SensorOptions(sensor=RadarOptions(n_rays=(16, 4), pos_offset=(0.2, 0.0, 0.1))),
            sonar=SensorOptions(
                sensor=UltrasonicOptions.hcsr04(
                    pos_offsets=[(0.2, 0.1, 0.0), (0.2, -0.1, 0.0)],
                    euler_offsets=[(0.0, 0.0, 30.0), (0.0, 0.0, -30.0)],
                ),
                attach_entity_name="robot",
            ),
        )
    )
    path = tmp_path / "sensors_cfg.json"
    cfg.save_as_json(str(path), lock_config=False)
    loaded = EdenConfig.load_from_file(str(path))
    assert isinstance(loaded.sensors_options.lidar.sensor, LidarOptions)
    assert loaded.sensors_options.lidar.sensor.n_points == (360, 40)
    assert loaded.sensors_options.lidar.sensor.return_points is False
    assert isinstance(loaded.sensors_options.radar.sensor, RadarOptions)
    assert loaded.sensors_options.radar.sensor.n_rays == (16, 4)
    assert isinstance(loaded.sensors_options.sonar.sensor, UltrasonicOptions)
    assert len(loaded.sensors_options.sonar.sensor.pos_offsets) == 2

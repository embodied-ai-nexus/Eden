"""``eden.entities.sensor``: sensor pose, offsets, named-link resolution and reads, on one built scene."""

from __future__ import annotations

import math

import genesis as gs
import pytest
import torch
from genesis.utils.geom import transform_by_quat

from eden.entities.sensor import Sensor
from eden.options import BoxOptions, EnvOptions, PlaneOptions, SceneOptions, SphereOptions
from eden.options.sensors import LidarOptions, RadarOptions, SensorOptions, SensorsOptions, UltrasonicOptions
from eden.utils.configs import EdenConfig
from eden.utils.geom import quat_mul
from tests.support.envs import build_env

YAW90 = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
IDENTITY = (1.0, 0.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def env():
    """Two envs: a falling box carrying most sensors, two spheres a probe tracks, and an obstacle a contact ignores.

    ``late`` is added to the config after construction, as a caller extending a task's sensors would.
    """
    config = EdenConfig(
        env_options=EnvOptions(num_envs=2, sim_dt=0.005),
        scene_options=SceneOptions(
            robot=BoxOptions(size=(0.2, 0.2, 0.2), default_root_pos=(0.0, 0.0, 1.0)),
            sphere1=SphereOptions(radius=0.1, default_root_pos=(1.0, 0.0, 0.5)),
            sphere2=SphereOptions(radius=0.2, default_root_pos=(-1.0, 0.0, 0.5)),
            obstacle=BoxOptions(size=(0.2, 0.2, 0.2), fixed=True, default_root_pos=(0.0, 2.0, 0.1)),
        ),
        sensors_options=SensorsOptions(
            imu=SensorOptions(sensor=gs.sensors.IMU(pos_offset=(0.1, 0.2, 0.3)), attach_entity_name="robot"),
            imu_yawed=SensorOptions(sensor=gs.sensors.IMU(euler_offset=(0.0, 0.0, 90.0)), attach_entity_name="robot"),
            # The fields earlier Eden wrote into the options, naming another entity: the attach_* names win
            legacy=SensorOptions(sensor=gs.sensors.IMU(entity_idx=3, link_idx_local=0), attach_entity_name="robot"),
            noisy_imu=SensorOptions(
                sensor=gs.sensors.IMU(acc_noise=(0.1, 0.1, 0.1), gyro_noise=(0.1, 0.1, 0.1)),
                attach_entity_name="robot",
            ),
            # An IMU: genesis-world 1.5 refuses an unattached Contact sensor, which measures nothing without its link
            static=SensorOptions(sensor=gs.sensors.IMU(pos_offset=(1.0, 2.0, 3.0))),
            prox=SensorOptions(
                sensor=gs.sensors.SurfaceDistanceProbe(probe_local_pos=[(0.0, 0.0, 0.0)], probe_radius=1.0),
                attach_entity_name="robot",
                attach_link_name="box_baselink",
                track_link_names=["sphere1", "sphere2"],  # a bare entity name tracks every link of it
            ),
            force=SensorOptions(
                sensor=gs.sensors.ContactForce(), attach_entity_name="robot", filter_link_names=["obstacle"]
            ),
            depth=SensorOptions(
                sensor=gs.sensors.DepthCamera(pattern=gs.sensors.DepthCameraPattern(), return_points=False),
                attach_entity_name="robot",
            ),
        ),
    )
    config.sensors_options.late = SensorOptions(sensor=gs.sensors.IMU(draw_debug=True))
    env = build_env(config)
    env.step()
    yield env
    env.destroy()


def _link_pose(env, sensor_name):
    link = env.sensors[sensor_name]._sensor.link  # the Genesis link the sensor rides; Eden exposes no handle
    return link.get_pos(), link.get_quat()


def test_is_attached_reports_the_mount(env):
    assert env.sensors["imu"].is_attached is True
    assert env.sensors["static"].is_attached is False


def test_written_entity_idx_gives_way_to_the_attach_names(env):
    """Genesis refuses ``entity_idx`` / ``link_idx_local`` beside an anchor, so Eden drops them for its own."""
    sensor = env.sensors["legacy"]._sensor
    assert sensor.entity is env.entities["robot"]._entity
    assert sensor.link.idx == env.entities["robot"]._entity.base_link.idx


def test_attached_sensor_sits_at_its_link_plus_the_rotated_offset(env):
    sensor = env.sensors["imu"]
    link_pos, link_quat = _link_pose(env, "imu")
    offset = torch.tensor([0.1, 0.2, 0.3], device=env.device).expand_as(link_pos)
    torch.testing.assert_close(sensor.get_pos(), link_pos + transform_by_quat(offset, link_quat), atol=1e-4, rtol=0)
    idx = torch.tensor([1], device=env.device)
    torch.testing.assert_close(sensor.get_pos(envs_idx=idx), sensor.get_pos()[idx])


@pytest.mark.parametrize(("name", "offset"), [("imu", IDENTITY), ("imu_yawed", YAW90)])
def test_attached_sensor_orientation_is_link_then_offset(env, name, offset):
    """``link ∘ offset``: the reversed composition, or a dropped offset, would fail the yawed case."""
    _, link_quat = _link_pose(env, name)
    expected = quat_mul(link_quat, torch.tensor(offset, device=env.device).expand_as(link_quat))
    torch.testing.assert_close(env.sensors[name].get_quat(), expected, atol=1e-4, rtol=0)


def test_static_sensor_sits_at_its_offset_in_every_env(env):
    sensor = env.sensors["static"]
    pos, quat = sensor.get_pos(), sensor.get_quat()
    assert pos.dtype == gs.tc_float and quat.dtype == gs.tc_float
    torch.testing.assert_close(pos.cpu(), torch.tensor([[1.0, 2.0, 3.0]] * 2, dtype=gs.tc_float))
    torch.testing.assert_close(quat.cpu(), torch.tensor([IDENTITY] * 2, dtype=gs.tc_float))
    idx = torch.tensor([1], device=env.device)
    torch.testing.assert_close(sensor.get_pos(envs_idx=idx), pos[idx])
    torch.testing.assert_close(sensor.get_quat(envs_idx=idx), quat[idx])


def test_set_offsets_move_an_attached_sensor(env):
    """A written offset reaches ``get_pos``/``get_quat`` after the next step; restored afterwards."""
    sensor = env.sensors["imu"]
    pos_offset = torch.tensor([0.5, 0.5, 0.5], device=env.device)
    yaw90 = torch.tensor(YAW90, device=env.device)
    try:
        sensor.set_pos_offset(pos_offset)
        sensor.set_quat_offset(yaw90)
        env.step()
        link_pos, link_quat = _link_pose(env, "imu")
        expected_pos = link_pos + transform_by_quat(pos_offset.expand_as(link_pos), link_quat)
        torch.testing.assert_close(sensor.get_pos(), expected_pos, atol=1e-4, rtol=0)
        torch.testing.assert_close(
            sensor.get_quat(), quat_mul(link_quat, yaw90.expand_as(link_quat)), atol=1e-4, rtol=0
        )
    finally:
        sensor.set_pos_offset(torch.tensor([0.1, 0.2, 0.3], device=env.device))
        sensor.set_quat_offset(torch.tensor(IDENTITY, device=env.device))


@pytest.mark.parametrize(
    "setter",
    [lambda s: s.set_pos_offset(torch.zeros(3)), lambda s: s.set_quat_offset(torch.tensor(IDENTITY))],
    ids=["set_pos_offset", "set_quat_offset"],
)
def test_a_static_sensor_refuses_offsets(env, setter):
    with pytest.raises(RuntimeError, match="static"):
        setter(env.sensors["static"])


def test_named_links_resolve_to_the_genesis_link_indices(env):
    """``track_link_names`` / ``filter_link_names`` land on the Genesis sensor without mutating caller options."""

    def resolved(selectors):
        with gs.indices.scope(env.scene):
            return [link.idx for selector in selectors for link in selector.resolve()]

    spheres = [env.entities[name].get_link("sphere_baselink").idx for name in ("sphere1", "sphere2")]
    assert resolved(env.sensors["prox"]._sensor._options.track_link_idx) == spheres
    assert env.sensors["prox"]._options.sensor.track_link_idx == (0, 0)  # caller options untouched
    obstacle = env.entities["obstacle"].get_link("box_baselink").idx
    assert resolved(env.sensors["force"]._sensor._options.filter_link_idx) == [obstacle]
    assert env.sensors["force"]._options.sensor.filter_link_idx == ()  # caller options untouched


def test_locked_config_with_attached_and_filtered_sensors_builds():
    """Locking a config before build (as ``save_as_json`` does) must not break ``Sensor.pre_build``."""
    config = EdenConfig(
        env_options=EnvOptions(num_envs=1, sim_dt=0.005),
        scene_options=SceneOptions(
            robot=BoxOptions(size=(0.2, 0.2, 0.2), default_root_pos=(0.0, 0.0, 1.0)),
            obstacle=BoxOptions(size=(0.2, 0.2, 0.2), fixed=True, default_root_pos=(0.0, 2.0, 0.1)),
        ),
        sensors_options=SensorsOptions(
            legacy=SensorOptions(sensor=gs.sensors.IMU(entity_idx=3, link_idx_local=0), attach_entity_name="robot"),
            force=SensorOptions(
                sensor=gs.sensors.ContactForce(), attach_entity_name="robot", filter_link_names=["obstacle"]
            ),
        ),
    )
    config.lock()
    built = build_env(config)
    try:
        assert built.sensors["legacy"]._sensor.entity is built.entities["robot"]._entity
        assert built.sensors["force"]._sensor._options.filter_link_idx is not None
    finally:
        built.destroy()


def test_a_sensor_added_after_config_construction_is_built(env):
    assert env.sensors["late"]._options.sensor.draw_debug is True
    assert env.sensors["static"]._options.sensor.draw_debug is False


def test_read_ground_truth_is_the_noiseless_channel(env):
    sensor = env.sensors["noisy_imu"]
    noisy, truth = sensor.read(), sensor.read_ground_truth()
    assert not torch.allclose(noisy.lin_acc, truth.lin_acc)


def test_distance_only_depth_camera_reads_no_points(env):
    data = env.sensors["depth"].read()
    assert data.points is None
    assert data.distances is not None


def test_a_sensor_copies_its_mutable_options():
    options = SensorOptions(sensor=gs.sensors.Contact(), filter_link_names=["robot/foot"])
    sensor = Sensor(None, options)
    assert sensor.filter_link_names == ["robot/foot"] and sensor.filter_link_names is not options.filter_link_names


def test_sensor_class_defaults_match_the_options_defaults_that_shadow_them():
    """The options value always wins, so a drifted class default would never be observed."""
    drifted = []
    for name in sorted(Sensor.get_parameter_names()):
        field = SensorOptions.model_fields.get(name)
        if field is None or field.is_required():
            continue
        if getattr(Sensor, name, "<missing>") != field.get_default(call_default_factory=True):
            drifted.append(name)
    assert not drifted, f"Sensor defaults drifted from SensorOptions: {drifted}"


@pytest.fixture(scope="module")
def lux_env():
    """Two envs with a fixed robot at (0, 0, 1), front wall at x=1.9, left wall at y=2.9, and floor at z=0."""
    config = EdenConfig(
        env_options=EnvOptions(num_envs=2, sim_dt=0.01),
        scene_options=SceneOptions(
            floor=PlaneOptions(),
            robot=BoxOptions(size=(0.2, 0.2, 0.2), fixed=True, default_root_pos=(0.0, 0.0, 1.0)),
            front_wall=BoxOptions(size=(0.2, 4.0, 2.0), fixed=True, default_root_pos=(2.0, 0.0, 1.0)),
            left_wall=BoxOptions(size=(4.0, 0.2, 2.0), fixed=True, default_root_pos=(0.0, 3.0, 1.0)),
        ),
        sensors_options=SensorsOptions(
            lidar_fwd=SensorOptions(
                sensor=LidarOptions(
                    fov=(0.0, 0.0),
                    n_points=(1, 1),
                    pos_offset=(0.2, 0.0, 0.0),
                    return_points=False,
                    return_intensity=False,
                ),
                attach_entity_name="robot",
            ),
            lidar_left=SensorOptions(
                sensor=LidarOptions(
                    fov=(0.0, 0.0),
                    n_points=(1, 1),
                    pos_offset=(0.0, 0.2, 0.0),
                    euler_offset=(0.0, 0.0, 90.0),
                    return_points=True,
                    return_intensity=True,
                ),
                attach_entity_name="robot",
            ),
            lidar_grid=SensorOptions(
                sensor=LidarOptions.grid(
                    size=(0.4, 0.4),
                    resolution=0.2,
                    pos_offset=(0.0, 0.0, -0.2),
                    return_points=False,
                ),
                attach_entity_name="robot",
            ),
            lidar_noisy=SensorOptions(
                sensor=LidarOptions(
                    fov=(20.0, 10.0),
                    n_points=(8, 4),
                    pos_offset=(0.2, 0.0, 0.0),
                    range_sigma=0.2,
                    return_points=False,
                ),
                attach_entity_name="robot",
            ),
            lidar_static=SensorOptions(
                sensor=LidarOptions(
                    fov=(0.0, 0.0),
                    n_points=(1, 1),
                    pos_offset=(0.2, 0.0, 1.0),
                    return_points=False,
                ),
            ),
            radar=SensorOptions(
                sensor=RadarOptions(
                    fov=(30.0, 10.0),
                    n_rays=(8, 4),
                    pos_offset=(0.2, 0.0, 0.0),
                    range_sigma=0.0,
                    velocity_sigma=0.0,
                    azimuth_sigma_deg=0.0,
                    elevation_sigma_deg=0.0,
                ),
                attach_entity_name="robot",
            ),
            sonar_single=SensorOptions(
                sensor=UltrasonicOptions.hcsr04(pos_offset=(0.2, 0.0, 0.0), range_sigma=0.0),
                attach_entity_name="robot",
            ),
            sonar_array=SensorOptions(
                sensor=UltrasonicOptions.hcsr04(
                    pos_offsets=[(0.2, 0.0, 0.0), (0.0, 0.2, 0.0)],
                    euler_offsets=[(0.0, 0.0, 0.0), (0.0, 0.0, 90.0)],
                    range_sigma=0.0,
                ),
                attach_entity_name="robot",
            ),
        ),
    )
    built = build_env(config)
    built.step()
    yield built
    built.destroy()


def test_lux_lidar_hits_match_robotics_mount_frame_and_grid(lux_env):
    """Forward ray hits front wall (1.7 m), +90 deg yaw hits left wall (2.7 m), grid hits floor (0.8 m)."""
    fwd = lux_env.sensors["lidar_fwd"].read()
    assert lux_env.sensors["lidar_fwd"].is_lux is True
    assert fwd.points is None and fwd.intensity is None
    assert fwd.ranges.shape == (2, 1, 1)
    torch.testing.assert_close(fwd.ranges.cpu(), torch.full((2, 1, 1), 1.7), atol=1e-2, rtol=0)

    left = lux_env.sensors["lidar_left"].read()
    assert left.points is not None and left.points.shape == (2, 1, 1, 3)
    assert left.intensity is not None and left.intensity.shape == (2, 1, 1)
    torch.testing.assert_close(left.ranges.cpu(), torch.full((2, 1, 1), 2.7), atol=1e-2, rtol=0)

    grid = lux_env.sensors["lidar_grid"].read()
    assert grid.ranges.shape == (2, 3, 3)
    torch.testing.assert_close(grid.ranges.cpu(), torch.full((2, 3, 3), 0.8), atol=1e-2, rtol=0)

    # Static LiDAR at (0.2, 0.0, 1.0) faces +x and hits the same front wall at 1.7 m.
    static_scan = lux_env.sensors["lidar_static"].read(envs_idx=torch.tensor([1], device=lux_env.device))
    assert static_scan.ranges.shape == (1, 1, 1)
    torch.testing.assert_close(static_scan.ranges.cpu(), torch.full((1, 1, 1), 1.7), atol=1e-2, rtol=0)


def test_lux_lidar_ground_truth_and_offsets(lux_env):
    noisy_sensor = lux_env.sensors["lidar_noisy"]
    truth = noisy_sensor.read_ground_truth()
    noisy = noisy_sensor.read()
    assert not torch.allclose(noisy.ranges, truth.ranges)

    # Static sensor refuses dynamic offsets; attached sensor moves and updates measured hit distance.
    with pytest.raises(RuntimeError, match="static"):
        lux_env.sensors["lidar_static"].set_pos_offset(torch.zeros(3))
    with pytest.raises(RuntimeError, match="static"):
        lux_env.sensors["lidar_static"].set_quat_offset(torch.tensor(IDENTITY))

    fwd = lux_env.sensors["lidar_fwd"]
    torch.testing.assert_close(fwd.get_pos().cpu(), torch.tensor([[0.2, 0.0, 1.0]] * 2), atol=1e-4, rtol=0)
    torch.testing.assert_close(
        lux_env.sensors["lidar_left"].get_quat().cpu(), torch.tensor([YAW90] * 2, dtype=gs.tc_float), atol=1e-4, rtol=0
    )
    try:
        fwd.set_pos_offset(torch.tensor([0.7, 0.0, 0.0], device=lux_env.device))
        torch.testing.assert_close(fwd.get_pos().cpu(), torch.tensor([[0.7, 0.0, 1.0]] * 2), atol=1e-4, rtol=0)
        torch.testing.assert_close(fwd.read().ranges.cpu(), torch.full((2, 1, 1), 1.2), atol=1e-2, rtol=0)
    finally:
        fwd.set_pos_offset(torch.tensor([0.2, 0.0, 0.0], device=lux_env.device))


def test_lux_radar_and_ultrasonic_readings(lux_env):
    radar = lux_env.sensors["radar"]
    scan1 = radar.read()
    assert scan1.ranges.shape == (2, 4, 8)
    assert scan1.valid.all()
    assert (scan1.ranges > 1.5).all() and (scan1.ranges < 2.2).all()
    lux_env.step()
    scan2 = radar.read()
    torch.testing.assert_close(scan2.doppler_vel.cpu(), torch.zeros_like(scan2.doppler_vel.cpu()), atol=1e-3, rtol=0)
    radar.reset()

    single = lux_env.sensors["sonar_single"].read()
    assert single.distance.shape == (2,)
    assert single.valid.all()
    torch.testing.assert_close(single.distance.cpu(), torch.full((2,), 1.7), atol=2e-2, rtol=0)

    array_sensor = lux_env.sensors["sonar_array"]
    assert array_sensor.get_pos().shape == (2, 2, 3)
    assert array_sensor.get_quat().shape == (2, 2, 4)
    arr = array_sensor.read()
    assert arr.distance.shape == (2, 2)
    assert arr.valid.all()
    torch.testing.assert_close(arr.distance[:, 0].cpu(), torch.full((2,), 1.7), atol=2e-2, rtol=0)
    torch.testing.assert_close(arr.distance[:, 1].cpu(), torch.full((2,), 2.7), atol=2e-2, rtol=0)

    # Scalar int and boolean mask envs_idx preserve batch rank for both single and multi-transducer Lux sensors.
    assert array_sensor.get_pos(envs_idx=0).shape == (1, 2, 3)
    assert array_sensor.get_quat(envs_idx=0).shape == (1, 2, 4)
    mask = torch.tensor([False, True], device=lux_env.device)
    assert array_sensor.read(envs_idx=mask).distance.shape == (1, 2)
    fwd = lux_env.sensors["lidar_fwd"]
    try:
        fwd.set_pos_offset(torch.tensor([0.7, 0.0, 0.0], device=lux_env.device), envs_idx=mask)
        ranges = fwd.read().ranges.cpu()
        torch.testing.assert_close(ranges[0], torch.full((1, 1), 1.7), atol=1e-2, rtol=0)
        torch.testing.assert_close(ranges[1], torch.full((1, 1), 1.2), atol=1e-2, rtol=0)
    finally:
        fwd.set_pos_offset(torch.tensor([0.2, 0.0, 0.0], device=lux_env.device), envs_idx=mask)


def test_lux_sensor_per_env_reset_clears_only_reset_envs():
    """Partial resets (explicit ``env.reset`` and ``RLEnvBase`` auto-reset) clear Lux Doppler/shutter only for reset envs."""
    from eden.options.managers.observations import (
        ObservationGroupOptions,
        ObservationManagerOptions,
        ObservationTermOptions,
    )
    from eden.options.managers.terminations import TerminationManagerOptions, TerminationTermOptions
    from eden.utils.configs import EdenRLConfig

    config = EdenRLConfig(
        env_options=EnvOptions(num_envs=2, sim_dt=0.02, decimation=1, episode_length_s=0.2),
        scene_options=SceneOptions(
            floor=PlaneOptions(),
            robot=BoxOptions(size=(0.2, 0.2, 0.2), fixed=True, default_root_pos=(0.0, 0.0, 3.0)),
            target=BoxOptions(size=(0.8, 0.8, 0.8), fixed=False, default_root_pos=(0.0, 0.0, 2.0)),
        ),
        sensors_options=SensorsOptions(
            radar=SensorOptions(
                sensor=RadarOptions(
                    fov=(10.0, 10.0),
                    n_rays=(4, 4),
                    pos_offset=(0.0, 0.0, -0.15),
                    euler_offset=(0.0, 90.0, 0.0),
                    range_sigma=0.0,
                    velocity_sigma=0.0,
                    azimuth_sigma_deg=0.0,
                    elevation_sigma_deg=0.0,
                ),
                attach_entity_name="robot",
            ),
            lidar=SensorOptions(
                sensor=LidarOptions(
                    fov=(10.0, 10.0),
                    n_points=(4, 4),
                    pos_offset=(0.0, 0.0, -0.15),
                    euler_offset=(0.0, 90.0, 0.0),
                    rolling_shutter=True,
                    return_points=False,
                    return_intensity=False,
                ),
                attach_entity_name="robot",
            ),
        ),
        observation_options=ObservationManagerOptions(
            policy=ObservationGroupOptions(
                target_pos=ObservationTermOptions(name="base_pos", params={"entity_name": "target"})
            )
        ),
        termination_options=TerminationManagerOptions(
            time_out=TerminationTermOptions(name="time_out", time_out=True),
        ),
    )
    built = build_env(config, reset=True)
    try:
        radar = built.sensors["radar"]
        lidar = built.sensors["lidar"]

        # Two steps establish a nonzero falling Doppler velocity in both envs and populate shutter history.
        built.step()
        baseline = radar.read()
        assert baseline.valid.all()
        torch.testing.assert_close(
            baseline.doppler_vel.cpu(), torch.zeros_like(baseline.doppler_vel.cpu()), atol=1e-4, rtol=0
        )
        lidar.read()

        built.step()
        moving = radar.read()
        assert moving.valid.all()
        assert moving.doppler_vel[0].abs().mean().item() > 0.05
        assert moving.doppler_vel[1].abs().mean().item() > 0.05
        lidar.read()

        # Explicit partial reset on env 0: clears env 0 Doppler while keeping env 1 continuous.
        built.reset(envs_idx=[0])
        built.step()
        after_reset_0 = radar.read()
        assert after_reset_0.valid.all()
        torch.testing.assert_close(
            after_reset_0.doppler_vel[0].cpu(), torch.zeros_like(after_reset_0.doppler_vel[0].cpu()), atol=1e-4, rtol=0
        )
        assert after_reset_0.doppler_vel[1].abs().mean().item() > 0.05
        assert torch.isfinite(lidar.read().ranges).all()

        # Empty boolean mask reset is a no-op for both Radar and Lidar.
        empty_mask = torch.tensor([False, False], device=built.device)
        radar.reset(envs_idx=empty_mask)
        lidar.reset(envs_idx=empty_mask)

        # Bool-mask partial reset on env 1: clears env 1 while env 0 now reports nonzero Doppler.
        mask_1 = torch.tensor([False, True], device=built.device)
        built.reset(envs_idx=mask_1)
        built.step()
        after_reset_1 = radar.read()
        assert after_reset_1.valid.all()
        assert after_reset_1.doppler_vel[0].abs().mean().item() > 0.05
        torch.testing.assert_close(
            after_reset_1.doppler_vel[1].cpu(), torch.zeros_like(after_reset_1.doppler_vel[1].cpu()), atol=1e-4, rtol=0
        )

        # RLEnvBase.step() auto-reset: force env 0 to time out while env 1 keeps running.
        built.episode_length_buf[0] = built.max_episode_length - 1
        built.step()
        after_auto_reset = radar.read()
        assert after_auto_reset.valid.all()
        torch.testing.assert_close(
            after_auto_reset.doppler_vel[0].cpu(),
            torch.zeros_like(after_auto_reset.doppler_vel[0].cpu()),
            atol=1e-4,
            rtol=0,
        )
        assert after_auto_reset.doppler_vel[1].abs().mean().item() > 0.05
    finally:
        built.destroy()

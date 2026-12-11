"""``SharpaWaveDeployment`` on a built Sharpa Wave env, over a fake ``sharpa`` SDK module.

Three properties of the hand shape this backend: the SDK speaks 22 angles in one order whatever the side, so the
backend scatters the deployment DOF order into it; discovery can find both hands, so the side of the robot picks
the hand and a hand of the other side is refused; and the firmware runs its own position loop on two
coefficients, so every option that acts through per-command gains is refused.
"""

from __future__ import annotations

import enum
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eden.extensions.deployment import resolve_deployment_for
from eden.extensions.deployment import sharpa_wave as sw
from eden.extensions.deployment.utils.state import RobotCommand
from eden.options.robots.sharpa_wave import SharpaWave01_L, SharpaWave01_R
from tests.support.deploy import assert_dofs_looked_up_by_name, deployments, robot_env

N = sw.NUM_JOINTS
# Reversed: SharpaWave01_R is declared in SDK order, so only a permuted deployment order makes the scatter observable.
DOFS_NAME = list(reversed(SharpaWave01_R().dofs_name))
SDK_INDEX = np.array([sw.SHARPA_JOINT_IDX[name] for name in DOFS_NAME])


# --- the fake SDK (the hardware boundary) -----------------------------------------------------


class ControlMode(enum.IntEnum):
    ZERO_FORCE = 10
    POSITION = 13
    MIT = 15


class ControlSource(enum.IntEnum):
    APP = 0
    SDK = 4
    IDLE = 7


class HandSide(enum.IntEnum):
    LEFT = 0
    RIGHT = 1


class DeviceType(enum.IntEnum):
    HAND = 0
    GLOVE = 1


class FaultCode(enum.IntEnum):
    NORMAL = 0
    ERROR_JOINT_LIMIT_EXCEEDED = 0x0501
    ERROR_TEMP_HOT = 0x0602
    ERROR_TEMP_VERY_HOT = 0x0603
    ERROR_MOTOR_OVERHEAT = 0x0343


def _err(code=0, message=""):
    return SimpleNamespace(code=code, message=message)


def _device(sn, side, ip="192.168.10.10", device_type=DeviceType.HAND):
    return SimpleNamespace(sn=sn, hand_side=side, ip=ip, device_type=device_type, firmware_version="1.0.0")


class FakeHand:
    """One hand behind ``SharpaWaveManager.connect``: what it was programmed with and sent, and what it reports.

    ``angles`` (SDK order) is what ``get_states`` reports, received ``age_s`` ago; ``coeff_clamp`` clamps both
    coefficients on write, as SE hardware does; ``faults`` is ``get_fault_code()``'s map.
    """

    def __init__(self, sn):
        self.sn = sn
        self.calls: list[tuple] = []
        self.sent: list[np.ndarray] = []
        self.angles = np.zeros(N)
        self.velocities = np.zeros(N)
        self.torques = np.zeros(N)
        self.recv_time_s: float | None = None  # None: now, at every read
        self.age_s = 0.0
        self.coeffs = {"speed_coeff": 0.0, "current_coeff": 0.0}
        self.coeff_clamp: float | None = None
        self.mode = ControlMode.ZERO_FORCE
        self.faults: dict = {}
        self.start_ok = True
        self.stop_error: Exception | None = None

    def set_control_mode(self, mode):
        self.calls.append(("set_control_mode", mode))
        self.mode = mode
        return _err()

    def get_control_mode(self):
        return _err(), self.mode

    def _set_coeff(self, name, value):
        self.calls.append((f"set_{name}", value))
        self.coeffs[name] = value if self.coeff_clamp is None else min(value, self.coeff_clamp)
        return _err()

    def set_speed_coeff(self, value):
        return self._set_coeff("speed_coeff", value)

    def set_current_coeff(self, value):
        return self._set_coeff("current_coeff", value)

    def get_speed_coeff(self):
        return _err(), self.coeffs["speed_coeff"]

    def get_current_coeff(self):
        return _err(), self.coeffs["current_coeff"]

    def set_control_source(self, source):
        self.calls.append(("set_control_source", source))
        return _err()

    def start(self):
        self.calls.append(("start",))
        return self.start_ok

    def stop(self):
        self.calls.append(("stop",))
        if self.stop_error is not None:
            raise self.stop_error
        return True

    def get_states(self):
        recv = time.time() - self.age_s if self.recv_time_s is None else self.recv_time_s
        return SimpleNamespace(
            angles=list(self.angles),
            velocities=list(self.velocities),
            torques=list(self.torques),
            host_recv_time_us=int(recv * 1e6),
        )

    def set_joint_position(self, angles):
        self.sent.append(np.asarray(angles, dtype=np.float64))
        return _err()

    def get_fault_code(self):
        return self.faults


class FakeSharpa:
    """The ``sharpa`` module: a manager discovering ``devices``, handing out one :class:`FakeHand` per serial."""

    def __init__(self, devices):
        self.devices = list(devices)
        self.hands = {d.sn: FakeHand(d.sn) for d in self.devices}
        self.connected: list[tuple[str, object]] = []
        self.disconnected: list[str] = []
        fake = self

        class Manager:
            def get_all_devices(self):
                return list(fake.devices)

            def connect(self, sn, config):
                fake.connected.append((sn, config))
                return fake.hands[sn]

            def disconnect(self, sn):
                fake.disconnected.append(sn)

            def disconnect_all(self):
                raise AssertionError("disconnect_all would drop every hand this process drives")

        manager = Manager()
        self.module = SimpleNamespace(
            SharpaWaveManager=SimpleNamespace(get_instance=lambda: manager),
            SharpaWaveConfig=lambda: SimpleNamespace(disable_tactile=False, tactile_config_file=""),
            ControlMode=ControlMode,
            ControlSource=ControlSource,
            HandSide=HandSide,
            DeviceType=DeviceType,
        )

    def hand(self, sn="R1") -> FakeHand:
        return self.hands[sn]


# --- fixtures ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def env():
    return robot_env(SharpaWave01_R(dofs_name=DOFS_NAME, is_fixed_base=True))


@pytest.fixture
def sdk(monkeypatch):
    """Both hands on the network, the left one discovered first (the order ``sharpa-rl-lab`` connected by)."""
    fake = FakeSharpa([_device("L1", HandSide.LEFT, "192.168.10.10"), _device("R1", HandSide.RIGHT, "192.168.10.20")])
    monkeypatch.setattr(sw, "load_sdk", lambda: fake.module)
    return fake


@pytest.fixture
def backend(env, sdk):
    """Return ``backend(connect=True, **options)``: a real ``SharpaWaveDeployment`` on ``env``, undone after the test."""
    with deployments(env) as make:
        yield lambda connect=True, **options: make(
            sw.SharpaWaveDeployment, connect=connect, **{"connect_timeout_s": 0.3, **options}
        )


def _command(dofs_pos) -> RobotCommand:
    zeros = np.zeros(N)
    return RobotCommand(dofs_pos=np.asarray(dofs_pos, dtype=np.float64), dofs_vel=zeros, dofs_torque=zeros)


def _sdk_order(deployment_values) -> np.ndarray:
    out = np.empty(N)
    out[SDK_INDEX] = deployment_values
    return out


# --- the joint table (no env) -------------------------------------------------------------------


@pytest.mark.parametrize("robot_cls", [SharpaWave01_R, SharpaWave01_L])
def test_every_sharpa_robot_is_declared_in_sdk_order(robot_cls):
    assert [sw.SHARPA_JOINT_IDX[name] for name in robot_cls().dofs_name] == list(range(N))


@pytest.mark.parametrize("robot_cls", [SharpaWave01_R, SharpaWave01_L])
def test_sharpa_robots_resolve_to_this_backend(robot_cls):
    assert resolve_deployment_for(robot_cls()) is sw.SharpaWaveDeployment


def test_a_missing_sdk_names_the_deb_and_the_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("SHARPA_SDK_ROOT", str(tmp_path))
    with pytest.raises(RuntimeError, match="Sharpa Wave SDK not found") as exc:
        sw.load_sdk()
    assert str(tmp_path) in str(exc.value) and "sharpa-wave-sdk deb" in str(exc.value)


# --- connecting -----------------------------------------------------------------------------------


def test_connect_programs_position_mode_and_the_coefficients_then_starts(backend, sdk, eden_caplog):
    backend(speed_coeff=0.4, current_coeff=0.2)
    assert sdk.hand().calls == [
        ("set_control_mode", ControlMode.POSITION),
        ("set_speed_coeff", 0.4),
        ("set_current_coeff", 0.2),
        ("set_control_source", ControlSource.SDK),
        ("start",),
    ]
    ((_, config),) = sdk.connected
    assert config.disable_tactile is True
    assert "speed_coeff=0.4, current_coeff=0.2" in eden_caplog.text


def test_connect_picks_the_hand_of_the_robots_side_whatever_is_discovered_first(backend, sdk):
    """``sharpa-rl-lab`` connected ``devices[0]``: with both hands up, the wrong one half the time."""
    backend()
    assert [sn for sn, _ in sdk.connected] == ["R1"]
    assert sdk.hand("L1").calls == []


def test_a_pinned_serial_of_the_other_side_is_refused_before_connecting(backend, sdk):
    with pytest.raises(RuntimeError, match="L1 reports itself a left hand, but robot SharpaWave01_R is a right hand"):
        backend(serial_number="L1")
    assert sdk.connected == []


def test_two_hands_of_one_side_need_a_serial_number(backend, sdk):
    sdk.devices.append(_device("R2", HandSide.RIGHT, "192.168.10.30"))
    sdk.hands["R2"] = FakeHand("R2")
    with pytest.raises(RuntimeError, match=r"Found 2 right Sharpa Wave hands.*configure\(serial_number='<sn>'\)"):
        backend()


def test_no_device_at_all_names_the_subnet_and_the_app_holding_the_hand(backend, sdk):
    sdk.devices = []
    with pytest.raises(RuntimeError, match="Found no right Sharpa Wave within 0.05 s, and no Sharpa device") as exc:
        backend(connect_timeout_s=0.05)
    assert "192.168.10.240/24" in str(exc.value) and "SharpaWave app" in str(exc.value)


def test_only_the_other_hand_points_at_the_missing_hand_not_the_network(backend, sdk):
    """Discovery found the left hand, so the host's address is fine; the subnet advice would mislead."""
    sdk.devices = [d for d in sdk.devices if d.sn != "R1"]
    with pytest.raises(RuntimeError, match="though discovery works: it found sn=L1 left ip=192.168.10.10") as exc:
        backend(connect_timeout_s=0.05)
    assert "ip addr add" not in str(exc.value)


def test_a_clamped_coefficient_is_refused_and_the_hand_released(backend, sdk):
    """SE hardware clamps current_coeff to 0.6: the hand would run at another stiffness than configured."""
    sdk.hand().coeff_clamp = 0.6
    with pytest.raises(RuntimeError, match=r"current_coeff reads back 0\.6 after programming 0\.8"):
        backend(current_coeff=0.8, speed_coeff=0.5)
    assert sdk.hand().calls[-1] == ("stop",) and sdk.disconnected == ["R1"]


def test_a_hand_with_no_fresh_state_is_refused_and_released(backend, sdk):
    sdk.hand().age_s = 10.0
    with pytest.raises(RuntimeError, match="no fresh joint state within 0.05 s of start"):
        backend(connect_timeout_s=0.05)
    assert sdk.disconnected == ["R1"]


# --- the wire --------------------------------------------------------------------------------------


def test_read_state_gathers_the_sdk_order_and_differences_over_receive_times(backend, sdk):
    dep = backend()
    hand = sdk.hand()
    p0 = np.linspace(-0.1, 0.5, N)
    hand.angles, hand.recv_time_s = _sdk_order(p0), 100.0
    first = dep.read_state()
    hand.angles, hand.recv_time_s = _sdk_order(p0 + np.arange(N) * 0.01), 100.02
    hand.velocities = _sdk_order(np.full(N, 7.0))
    second = dep.read_state()

    np.testing.assert_array_equal(first.dofs_vel, np.zeros(N))  # no previous sample
    np.testing.assert_allclose(second.dofs_pos, p0 + np.arange(N) * 0.01)  # deployment order, not SDK order
    np.testing.assert_allclose(second.dofs_vel, np.arange(N) * 0.01 / 0.02)
    np.testing.assert_allclose(second.extra["sdk_dofs_vel"], 7.0)  # recorded beside it for comparison

    # The same packet read again keeps the velocity instead of reading as a stop.
    np.testing.assert_allclose(dep.read_state().dofs_vel, second.dofs_vel)


def test_dofs_vel_source_sdk_reports_the_states_own_velocity(backend, sdk):
    dep = backend(dofs_vel_source="sdk")
    sdk.hand().velocities = _sdk_order(np.arange(N, dtype=float))
    np.testing.assert_allclose(dep.read_state().dofs_vel, np.arange(N))


def test_send_payload_scatters_clips_and_records_what_was_sent(backend, sdk):
    dep = backend()
    lower, upper = dep._lower, dep._upper
    target = np.where(np.arange(N) % 2 == 0, upper + 1.0, (lower + upper) / 2)
    payload = _command(target)
    dep.send_payload(payload)
    (sent,) = sdk.hand().sent
    np.testing.assert_allclose(sent, _sdk_order(np.clip(target, lower, upper)))
    np.testing.assert_allclose(payload.dofs_pos, np.clip(target, lower, upper))


def test_targets_are_clipped_to_the_firmware_range_not_the_urdf_range(backend, sdk):
    """MCP flexion: URDF to 90 deg, firmware to 84; abduction: URDF to 20 deg, firmware to 18."""
    dep = backend()
    deg = np.pi / 180.0
    target = np.zeros(N)
    fe, aa = DOFS_NAME.index("right_index_MCP_FE"), DOFS_NAME.index("right_index_MCP_AA")
    target[fe], target[aa] = 88.0 * deg, -19.0 * deg
    dep.send_payload(_command(target))
    np.testing.assert_allclose(sdk.hand().sent[0][sw.SHARPA_JOINT_IDX["right_index_MCP_FE"]], 84.0 * deg, atol=1e-5)
    np.testing.assert_allclose(sdk.hand().sent[0][sw.SHARPA_JOINT_IDX["right_index_MCP_AA"]], -18.0 * deg, atol=1e-5)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_a_non_finite_target_stops_the_run_and_sends_nothing(backend, sdk, bad_value):
    dep = backend(target_lpf=0.5)
    dep.send_payload(_command(np.zeros(N)))
    assert len(sdk.hand().sent) == 1
    target = np.zeros(N)
    target[3] = bad_value
    with pytest.raises(sw.DeployStop, match=DOFS_NAME[3]):
        dep.send_payload(_command(target))
    assert len(sdk.hand().sent) == 1
    assert np.isfinite(dep._lpf_prev).all()


def test_init_ramps_from_the_measured_pose_in_sdk_order(backend, sdk):
    """The base state machine end to end: boot in STOP holding the measured pose, then INIT toward the default."""
    dep = backend(init_steps=2)
    start = np.linspace(0.0, 0.3, N)
    sdk.hand().angles = _sdk_order(start)
    dep.reset()
    dep.step(None)  # STOP: holds the pose measured at boot
    dep.request_init()
    for _ in range(3):
        dep.step(None)
    sent = [sent[SDK_INDEX] for sent in sdk.hand().sent]  # back to deployment order
    np.testing.assert_allclose(sent[0], start)
    np.testing.assert_allclose(sent[-1], dep.default_dof_pos)


# --- safety ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "move",
    [
        lambda dep: dep.step(None),
        lambda dep: (dep.request_init(), dep.step(None)),
        lambda dep: dep.step(torch.zeros(N)),
    ],
    ids=["hold", "init", "policy"],
)
def test_stale_feedback_stops_every_motion_even_with_stop_on_fault_off(backend, sdk, move):
    dep = backend(stop_on_fault=False)
    sdk.hand().age_s = 1.0
    with pytest.raises(sw.DeployStop, match=r"joint feedback lost, the newest state is 1\.\d\d s old"):
        move(dep)
    assert sdk.hand().sent == []


def test_an_error_fault_stops_the_run_before_anything_is_sent(backend, sdk):
    dep = backend()
    sdk.hand().faults = {FaultCode.ERROR_MOTOR_OVERHEAT: [4]}
    with pytest.raises(sw.DeployStop, match=r"hand fault 0x0343 ERROR_MOTOR_OVERHEAT on SDK joint\(s\) \[4\]"):
        dep.step(None)
    assert sdk.hand().sent == []


def test_a_warning_is_logged_once_and_ridden_through(backend, sdk, eden_caplog):
    dep = backend(fault_poll_s=0.0)
    sdk.hand().faults = {FaultCode.NORMAL: [], FaultCode.ERROR_TEMP_HOT: []}
    dep.check_hand()
    dep.check_hand()
    assert eden_caplog.text.count("hand warning 0x0602 ERROR_TEMP_HOT") == 1


def test_the_hottest_temperature_warning_stops_the_run(backend, sdk):
    """The SDK calls 0x0603 (above 90 °C) a warning; a hand should not keep moving through it."""
    dep = backend()
    sdk.hand().faults = {FaultCode.ERROR_TEMP_VERY_HOT: []}
    with pytest.raises(sw.DeployStop, match="0x0603"):
        dep.check_hand()


def test_stop_on_fault_off_logs_an_error_and_runs_on(backend, sdk, eden_caplog):
    dep = backend(stop_on_fault=False)
    sdk.hand().faults = {FaultCode.ERROR_MOTOR_OVERHEAT: []}
    dep.check_hand()
    assert "stop_on_fault=False: running on" in eden_caplog.text


def test_faults_are_read_at_most_every_fault_poll_s(backend, sdk):
    dep = backend(fault_poll_s=60.0)
    dep.check_hand()  # the first tick reads
    sdk.hand().faults = {FaultCode.ERROR_MOTOR_OVERHEAT: []}
    dep.check_hand()  # inside the poll period: not read yet, so the error does not raise


# --- closing -------------------------------------------------------------------------------------------


def test_close_stops_and_disconnects_this_hand_only(backend, sdk):
    dep = backend()
    dep.close()
    assert sdk.hand().calls[-1] == ("stop",)
    assert sdk.disconnected == ["R1"]  # FakeSharpa refuses disconnect_all
    with pytest.raises(RuntimeError, match="not connected"):
        dep.read_state()


def test_a_failed_stop_still_disconnects_and_says_so(backend, sdk, eden_caplog):
    dep = backend()
    sdk.hand().stop_error = RuntimeError("tcp timeout")
    dep.close()
    assert "stop() failed: tcp timeout" in eden_caplog.text
    assert sdk.disconnected == ["R1"]


# --- options that cannot act are refused ---------------------------------------------------------------


def test_the_default_options_construct(backend):
    backend(connect=False)


def test_deploy_kp_kd_scale_is_refused_naming_the_current_coeff_fix(backend):
    with pytest.raises(ValueError, match=r"deploy_kp_kd_scale=0\.5 cannot reach the hand") as exc:
        backend(connect=False, deploy_kp_kd_scale=0.5)
    assert "configure(current_coeff=0.15)" in str(exc.value)


def test_init_gain_scales_are_refused(backend):
    with pytest.raises(ValueError, match="slow the INIT ramp with init_steps"):
        backend(connect=False, init_dofs_kp_scale=0.5)


def test_disable_joints_is_refused_because_the_joint_would_keep_servoing(backend):
    with pytest.raises(ValueError, match="cannot leave a single joint limp") as exc:
        backend(connect=False, disable_joints=(DOFS_NAME[0],))
    assert DOFS_NAME[0] in str(exc.value)


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("current_coeff", 0.0, r"current_coeff must be in \(0, 1\]"),
        ("current_coeff", True, r"current_coeff must be in \(0, 1\]"),
        ("speed_coeff", 1.5, r"speed_coeff must be in \(0, 1\]"),
        ("stale_after_s", 0.0, "stale_after_s must be a positive finite number"),
        ("stale_after_s", float("inf"), "stale_after_s must be a positive finite number"),
        ("fault_poll_s", -1.0, "fault_poll_s must be finite and >= 0"),
        ("fault_poll_s", float("inf"), "fault_poll_s must be finite and >= 0"),
        ("dofs_vel_source", "imu", "dofs_vel_source='imu' is not one of"),
    ],
)
def test_option_values_the_hand_cannot_take_are_refused(backend, option, value, message):
    with pytest.raises(ValueError, match=message):
        backend(connect=False, **{option: value})


def test_dofs_are_looked_up_by_name_beside_the_sdk_map(backend):
    assert_dofs_looked_up_by_name(backend(), SharpaWave01_R())

"""Sharpa Wave real-robot deployment backend.

The Sharpa Wave is a 22-DOF hand on Ethernet, driven through Sharpa's ``sharpa`` Python module from the
``sharpa-wave-sdk`` deb (``/opt/sharpa-wave-sdk``). The deb ships one native extension per Python version
(3.10 to 3.13) and no wheel, so the module is loaded from the SDK's directory at :meth:`connect`
(:func:`load_sdk`), never at import: the backend constructs, and runs against a simulator, without it.

The SDK speaks 22 joint angles in radians, thumb first and finger-major, the same order for either hand. That is
the declaration order of the Sharpa presets (:class:`~eden.options.robots.sharpa_wave.SharpaWave01_R` / ``_L``,
``SharpaHA4_R`` / ``_L``) with the side prefix
dropped, and the joint limits of Eden's URDFs are the ones Sharpa's own sim-to-real code
(``sharpa-rl-lab``) commands the hand within, so no sign or offset conversion is applied. The side is a
property of the joint names (:data:`SHARPA_JOINT_IDX`), and the hand the deployment connects to must report
the same side.

The hand runs its own position loop. Its stiffness is set once at :meth:`connect` through two firmware
coefficients in (0, 1], ``speed_coeff`` and ``current_coeff``, which have no known mapping to N·m/rad, so a
command's ``kp`` / ``kd`` never reach it (``sends_command_gains`` is off) and every option that acts through
them is refused at construction.

Measured on two SE hands (firmware 3.0.10, SDK 5.1.0), which set the defaults:

- ``start()`` and ``stop()`` open and close the SDK session (time sync, the state and command threads); neither
  enables nor disables the motors. A hand left by the SharpaWave app is already enabled in position mode, and
  after :meth:`close` it stays enabled, holding the last target.
- Joint state streams at about 450 Hz whether or not ``start()`` was called, at most 10 ms old on read, hence
  ``stale_after_s=0.1``.
- ``get_fault_code()`` takes about 0.3 ms, hence ``fault_poll_s=0`` (every tick).
- ``State.velocities`` are measured and follow the finite difference (correlation about 0.8), but peak at
  about twice it on a smooth move, hence ``dofs_vel_source="difference"``.
- On both hands a positive target reads back as a positive angle on the index MCP joints.

Not verified: that each joint's positive direction is the URDF's physically, and whether the joint lists in
``get_fault_code()`` count from 0 or 1.
"""

from __future__ import annotations

import math
import os
import sys
import time
from collections.abc import Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

import eden as en
from eden.extensions.deployment.base import (
    DEPLOYMENT_REGISTRY,
    DeployStop,
    DeploymentBase,
    bind_deployment,
    resolve_dof_index_map,
)
from eden.extensions.deployment.utils.state import RobotCommand, RobotState
from eden.options.robots.sharpa_wave import _SharpaWave

if TYPE_CHECKING:
    from eden.envs.base import EnvBase
    from eden.options.extensions.deployment import DeploymentOptions

NUM_JOINTS = 22

#: The SDK's joint order (``sharpa_wave_example.py``'s ``JOINT_NAMES``), as Eden names the joints without
#: their ``right_`` / ``left_`` prefix.
SHARPA_JOINTS: tuple[str, ...] = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)

SHARPA_JOINT_IDX: dict[str, int] = {
    f"{side}_{joint}": i for side in ("right", "left") for i, joint in enumerate(SHARPA_JOINTS)
}
"""Joint name (either side) -> index in the SDK's 22-angle array."""

_JOINT_SIDE: dict[str, str] = {f"{side}_{joint}": side for side in ("right", "left") for joint in SHARPA_JOINTS}

_NAMING_HINT = (
    "Sharpa Wave joints are named {right,left}_thumb_CMC_FE ... {right,left}_pinky_DIP "
    "(SharpaWave01_R / _L, SharpaHA4_R / _L)."
)

DEFAULT_SDK_ROOT = "/opt/sharpa-wave-sdk"

#: Fault codes ``SharpaWaveSDK.h`` documents as warnings, which are logged once and ridden through. Every other
#: non-zero code stops the run (``stop_on_fault``), and so do three the header also calls warnings, because the
#: hand should not keep moving through them: 0x0205 (hardware short-circuit protection), 0x0603 (above 90 °C)
#: and 0x0901 (Ethernet carrier down).
_WARNING_FAULTS: frozenset[int] = frozenset(
    {
        *(0x0101, 0x0102, 0x0103, 0x0104),  # system load, userdata space and inodes, firmware version low
        *(0x0201, 0x0202, 0x0203, 0x0204),  # hub MCU version and link, low voltage (and flapping)
        *(0x0301, 0x0302, 0x0308),  # motor gear ratio, angle deviation over 10 degrees, update pending
        *(0x0401, 0x0402),  # strain: damage suspected, force out of range
        *(0x0501, 0x0502, 0x0503, 0x0504, 0x0505),  # joint, velocity and torque limits, control jitter and timeout
        *(0x0601, 0x0602),  # 70-80 °C, 80-90 °C
        0x0707,  # touch sensor connection unstable
        *(0x0902, 0x0903, 0x0904, 0x0905, 0x0906, 0x0907),  # Ethernet speed, duplex, autoneg, error bursts, latch
        *(0x0831, 0x0832),  # firmware version mismatch, firmware version config not found
    }
)


def load_sdk() -> ModuleType:
    """Import Sharpa's ``sharpa`` module from ``$SHARPA_SDK_ROOT`` (the SDK's own variable) or ``/opt/sharpa-wave-sdk``.

    The SDK's samples do the same (``sample/python/sdk_bootstrap.py``): put ``<root>/python`` on ``sys.path``,
    where one ``sharpa.cpython-3XX-*.so`` per supported Python sits next to an ``__init__.py`` that picks the
    right one.
    """
    root = os.environ.get("SHARPA_SDK_ROOT", "").strip() or DEFAULT_SDK_ROOT
    py_dir = os.path.join(root, "python")
    package = os.path.join(py_dir, "sharpa")
    if not os.path.isfile(os.path.join(package, "__init__.py")):
        source = "SHARPA_SDK_ROOT" if os.environ.get("SHARPA_SDK_ROOT", "").strip() else "the default SDK root"
        raise RuntimeError(
            f"Sharpa Wave SDK not found: {package}/__init__.py does not exist ({source} is {root!r}). Install Sharpa's "
            "sharpa-wave-sdk deb (it installs to /opt/sharpa-wave-sdk), or point SHARPA_SDK_ROOT at the SDK's root, "
            "the directory holding python/ and lib/."
        )
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    try:
        import sharpa
    except ImportError as e:
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        builds = sorted(name for name in os.listdir(package) if name.endswith(".so"))
        raise RuntimeError(
            f"Could not import the Sharpa Wave SDK from {py_dir} under Python {version}: {e}. Its native builds there "
            f"are {builds}; run Eden under a Python one of them was built for, or install an SDK built for {version}."
        ) from e
    return sharpa


def _int(value: Any) -> int:
    """An SDK enum or error code as an ``int`` (pybind11 enums convert; comparing one to an ``int`` is False)."""
    return int(value)


@DEPLOYMENT_REGISTRY.register()
class SharpaWaveDeployment(DeploymentBase):
    """A Sharpa Wave hand, right or left, on a fixed mount, in the firmware's position mode.

    The side comes from the robot's joint names (:data:`SHARPA_JOINT_IDX`); the deployment DOF order may be any
    permutation of the 22 joints, and is scattered into the SDK's order on the way out and gathered back on the
    way in. The hand has no IMU: :meth:`read_state` reports the mount orientation (the robot's
    ``default_root_quat``) as the base's.

    **Connecting.** The SDK discovers hands from their UDP heartbeats. :meth:`connect` waits up to
    ``connect_timeout_s`` for the hand named by ``serial_number``, or, with none named, for the one hand of the
    robot's side, and refuses a hand that reports the other side. It connects with tactile sensing off, selects
    position mode, programs ``speed_coeff`` and ``current_coeff`` and reads them back, takes the control source
    for the SDK, calls ``start()``, and waits for a fresh joint state.

    **Gains are the firmware's.** The hand tracks each target with its own loop, softened by ``current_coeff``
    (the share of motor current it may use) and ``speed_coeff``. Neither has a known mapping to N·m/rad, so a
    command's gains are not sent, and ``deploy_kp_kd_scale``, ``init_dofs_kp_scale`` / ``init_dofs_kd_scale`` and
    ``disable_joints`` are refused at construction rather than accepted and ignored. A policy trained in Eden at
    the robot's ``default_dofs_kp`` / ``default_dofs_kd`` meets different dynamics on the hand until those are
    identified against it.

    **Safety, before every tick** (hold, INIT and policy alike, :meth:`check_hand`): a joint state older than
    ``stale_after_s`` stops the run (raising :class:`DeployStop`), whatever ``stop_on_fault`` says; a fault the
    SDK classes as an error stops it unless ``stop_on_fault=False``, and a warning is logged once. Every target
    must be finite, and ``clip_targets_to_joint_limits`` clamps it to the robot's soft position limits, which on
    the Sharpa presets are the firmware's own range.

    **Closing** calls ``stop()`` and disconnects this hand only, so a second hand driven by the same process
    (a composite rig) keeps its link. The hand stays enabled and holds the last target it was sent, at the
    ``current_coeff`` programmed here, until another client takes it.

    Parameters
    ----------
    serial_number : str
        The hand to drive. Empty: the one discovered hand of the robot's side.
    speed_coeff : float
        Firmware joint-speed coefficient in (0, 1], programmed at connect. The default is the one
        ``sharpa-rl-lab`` deploys its in-hand rotation policy at.
    current_coeff : float
        Firmware current coefficient in (0, 1], programmed at connect: the knob that softens the hand. Default as
        ``speed_coeff``. SE hardware clamps it to at most 0.6 (and ``speed_coeff`` to 0.5), which the read-back
        catches.
    stale_after_s : float
        A joint state received longer ago than this stops the run. The hand streams at about 450 Hz, so the
        default is some 45 missed packets.
    stop_on_fault : bool
        Stop the run on a fault the SDK classes as an error. Stale feedback stops it regardless.
    fault_poll_s : float
        Seconds between fault-code reads; ``0`` (the default) reads before every tick, about 0.3 ms each.
    dofs_vel_source : {"difference", "sdk"}
        ``"difference"``: joint velocity is the finite difference of consecutive joint states over their host
        receive times. ``"sdk"``: the state's own ``velocities``. Either way the SDK's velocity is recorded in
        ``state.extra["sdk_dofs_vel"]`` (``--debug_record`` writes it as ``x_sdk_dofs_vel``). The SDK's is
        measured but noisier: on a smooth index-finger move it peaked at about twice the finite difference.
    clip_targets_to_joint_limits : bool
        Clamp every target to the robot's soft position limits (``soft_dofs_pos_limits``; a joint without one
        keeps the URDF range). On the Sharpa presets those are the firmware's limits, so the target sent, and
        logged by ``--debug_record``, is the one the hand tracks, short of the abduction ranges that move with
        flexion: ``PosLimitClip`` in the policy's action term applies those.
    auto_yaw_align : bool
        Off: the hand has no IMU, so its reported base orientation is the fixed mount's.
    """

    # The firmware's position loop runs on coefficients programmed at connect: a command's kp/kd never reach it.
    sends_command_gains: ClassVar[bool] = False

    serial_number: str = ""
    speed_coeff: float = 0.5
    current_coeff: float = 0.3
    stale_after_s: float = 0.1
    stop_on_fault: bool = True
    fault_poll_s: float = 0.0
    dofs_vel_source: Literal["difference", "sdk"] = "difference"
    clip_targets_to_joint_limits: bool = True
    auto_yaw_align: bool = False

    def __init__(self, env: EnvBase, options: DeploymentOptions) -> None:
        self._sdk: ModuleType | None = None
        self._manager: Any | None = None
        self._hand: Any | None = None
        self._sn = ""
        self._next_fault_poll = 0.0
        self._reported_faults: set[int] = set()
        super().__init__(env, options)
        self.reset_velocity_filter()

    # --- construction ----------------------------------------------------------------------------

    def _resolve_options(self) -> None:
        """Resolve the side, the SDK index map and the target limits, and refuse options that cannot act."""
        super()._resolve_options()
        owner = type(self).__name__
        robot = type(self.robot_options).__name__
        self._check_option_values()
        if self.num_dofs != NUM_JOINTS:
            raise ValueError(
                f"{owner} drives a {NUM_JOINTS}-joint Sharpa Wave; robot {robot} deploys {self.num_dofs} DOFs "
                f"{self.dofs_name}. Deploy the hand as its own entity (entity_name=...)."
            )
        index = resolve_dof_index_map(
            self.dofs_name, SHARPA_JOINT_IDX, owner=f"{owner} (robot {robot})", what="Sharpa SDK joint index",
            hint=_NAMING_HINT,
        )  # fmt: skip
        if sorted(index) != list(range(NUM_JOINTS)):
            missing = [SHARPA_JOINTS[i] for i in sorted(set(range(NUM_JOINTS)) - set(index))]
            raise ValueError(
                f"{owner}: robot {robot}'s joints must cover each of the {NUM_JOINTS} Sharpa SDK joints once; "
                f"{missing} have no joint (and others more than one). {_NAMING_HINT}"
            )
        self._dof_index = np.asarray(index)
        sides = {_JOINT_SIDE[name] for name in self.dofs_name}
        if len(sides) != 1:
            raise ValueError(f"{owner}: robot {robot} mixes right- and left-hand joints: {self.dofs_name}")
        self.side = sides.pop()
        self._reject_unforwarded_gain_options()
        self._lower = self._upper = None
        if self.clip_targets_to_joint_limits:
            # The firmware's range, which it clips every target to, rather than the URDF's mechanical one.
            limits = self._env.entities[self.entity_name].get_soft_dofs_pos_limits()[0].cpu().numpy()
            self._lower, self._upper = limits[:, 0].astype(np.float64), limits[:, 1].astype(np.float64)
        self._mount_quat = np.asarray(self.robot_options.default_root_quat, dtype=np.float64)

    def _check_option_values(self) -> None:
        """Refuse an option value the SDK or the loop cannot act on (the ``Literal`` hints are not enforced)."""
        owner = type(self).__name__
        if self.dofs_vel_source not in ("difference", "sdk"):
            raise ValueError(f"{owner}: dofs_vel_source={self.dofs_vel_source!r} is not one of ('difference', 'sdk').")
        for name in ("speed_coeff", "current_coeff"):
            value = getattr(self, name)
            if isinstance(value, bool) or not (isinstance(value, (int, float)) and 0.0 < value <= 1.0):
                raise ValueError(
                    f"{owner}: {name} must be in (0, 1], a share of the firmware's maximum; got {value!r}."
                )
        for name in ("stale_after_s", "connect_timeout_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                raise ValueError(f"{owner}: {name} must be a positive finite number of seconds; got {value!r}.")
        if isinstance(self.fault_poll_s, bool) or not (
            isinstance(self.fault_poll_s, (int, float)) and math.isfinite(self.fault_poll_s) and self.fault_poll_s >= 0
        ):
            raise ValueError(
                f"{owner}: fault_poll_s must be finite and >= 0 seconds (0 reads every tick); got {self.fault_poll_s!r}."
            )

    def _reject_unforwarded_gain_options(self) -> None:
        """Refuse the options that act through per-command gains, which never reach a Sharpa Wave."""
        owner = type(self).__name__
        firmware = f"speed_coeff={self.speed_coeff:g}, current_coeff={self.current_coeff:g}"
        if self.deploy_kp_kd_scale != 1.0:
            softer = max(round(self.current_coeff * self.deploy_kp_kd_scale, 3), 0.001)
            raise ValueError(
                f"{owner}: deploy_kp_kd_scale={self.deploy_kp_kd_scale:g} cannot reach the hand. The Sharpa Wave runs "
                f"its own position loop on firmware coefficients programmed once at connect ({firmware}), and "
                f"send_payload forwards joint positions only. To soften the hand, lower its current coefficient "
                f"instead: {owner}.configure(current_coeff={softer:g}). Leave deploy_kp_kd_scale at 1.0; setting it "
                "would only change gains in a command the hand never reads."
            )
        if self.init_dofs_kp_scale != 1.0 or self.init_dofs_kd_scale != 1.0:
            raise ValueError(
                f"{owner}: init_dofs_kp_scale={self.init_dofs_kp_scale:g} / init_dofs_kd_scale="
                f"{self.init_dofs_kd_scale:g} act through per-command gains, which the Sharpa Wave never reads "
                f"({firmware} are programmed once at connect). Leave both at 1.0; slow the INIT ramp with "
                "init_steps instead."
            )
        if self.disabled_dofs:
            raise ValueError(
                f"{owner}: disable_joints matched {list(self.disabled_dofs)}, but the Sharpa Wave cannot leave a "
                "single joint limp: disable_joints sends kp=kd=0 per command, and the hand ignores command gains, so "
                f"it would keep driving those joints to the policy's targets ({firmware}). Remove disable_joints."
            )

    # --- the SDK order ---------------------------------------------------------------------------

    def to_sdk(self, dofs_values: np.ndarray) -> np.ndarray:
        """Scatter a deployment-order vector into the SDK's 22-angle order."""
        out = np.empty(NUM_JOINTS)
        out[self._dof_index] = np.asarray(dofs_values, dtype=np.float64)
        return out

    def from_sdk(self, sdk_values: Sequence[float]) -> np.ndarray:
        """Gather an SDK-order vector into the deployment DOF order."""
        return np.asarray(sdk_values, dtype=np.float64)[self._dof_index]

    @property
    def hand(self) -> Any:
        if self._hand is None:
            raise RuntimeError(f"{type(self).__name__} is not connected: call connect() first.")
        return self._hand

    # --- DeploymentBase interface ----------------------------------------------------------------

    def connect(self) -> None:
        if self._hand is not None:
            self._release()
        self._sdk = sdk = load_sdk()
        self._manager = sdk.SharpaWaveManager.get_instance()
        info = self._discover()
        self._sn = str(info.sn)
        config = sdk.SharpaWaveConfig()
        config.disable_tactile = True
        try:
            self._hand = self._manager.connect(self._sn, config)
        except Exception as e:
            raise RuntimeError(f"Sharpa Wave {self._sn} at {info.ip}: connect failed: {e}") from e
        # Connected from here on: any failure must stop and release the hand before propagating.
        try:
            self._program()
            # Opens the SDK session (time sync, state and command threads); it neither enables nor moves a joint.
            if not self._hand.start():
                raise RuntimeError(
                    f"Sharpa Wave {self._sn}: start() failed. Check the SDK log, and that no other SDK client (the "
                    "SharpaWave app, another script) holds the hand."
                )
            self._await_feedback()
        except BaseException:
            self._release()
            raise
        self._next_fault_poll = 0.0
        self._reported_faults.clear()
        self.reset_velocity_filter()
        en.logger.info(
            f"[sharpa] {self.side} Sharpa Wave sn={self._sn} at {info.ip}, firmware {info.firmware_version}: position "
            f"mode, speed_coeff={self.speed_coeff:g}, current_coeff={self.current_coeff:g}. RobotCommand gains are not "
            f"forwarded; set the speed_coeff / current_coeff deployment options to change these."
        )

    def close(self) -> None:
        try:
            self._teardown_common()
        finally:
            # Release the hand even if flushing the record or restoring a command raised.
            self._release()

    def _prepare_reset(self) -> None:
        # No velocity is differenced across a reset.
        self.reset_velocity_filter()

    def read_state(self) -> RobotState:
        state = self.hand.get_states()
        q = self.from_sdk(self._joint_vector(state.angles, "angles"))
        stamp = float(state.host_recv_time_us) * 1e-6
        sdk_vel = self._optional_vector(state.velocities)
        if self.dofs_vel_source == "sdk":
            self._vel = sdk_vel.copy()
        elif self._prev_q is not None and stamp > self._prev_t:
            self._vel = (q - self._prev_q) / (stamp - self._prev_t)
        # A repeated packet (stamp unchanged) keeps the last velocity rather than reading as a stop.
        if self._prev_t is None or stamp > self._prev_t:
            self._prev_q, self._prev_t = q.copy(), stamp
        return RobotState(
            stamp=stamp,
            base_quat=self._mount_quat,
            base_ang_vel=np.zeros(3),
            base_lin_acc=np.zeros(3),
            dofs_pos=q,
            dofs_vel=self._vel.copy(),
            dofs_torque=self._optional_vector(state.torques),
            extra={"sdk_dofs_vel": sdk_vel},
        )

    def reset_velocity_filter(self) -> None:
        """Start the finite-difference velocity afresh from the next read."""
        self._prev_q: np.ndarray | None = None
        self._prev_t: float | None = None
        self._vel = np.zeros(self.num_dofs)

    def send_payload(self, payload: RobotCommand) -> None:
        # Check finiteness on the raw target before low-passing or clipping: np.clip would silently turn
        # +-inf into a joint limit, and _apply_target_lpf would poison its filter state on a bad target.
        raw = np.asarray(payload.dofs_pos, dtype=np.float64)
        if not np.isfinite(raw).all():
            bad = [name for name, value in zip(self.dofs_name, raw) if not np.isfinite(value)]
            raise DeployStop(f"Sharpa Wave {self._sn}: refusing a non-finite target for {bad}; nothing was sent.")
        # The payload carries what is sent, so a debug record logs the filtered, clipped target.
        target = self._clip(self._apply_target_lpf(raw))
        payload.dofs_pos = target
        self._call("set_joint_position", [float(x) for x in self.to_sdk(target)])

    # --- the control tick ------------------------------------------------------------------------

    def check_hand(self) -> None:
        """Raise :class:`DeployStop` on stale joint feedback, or on a hand fault the SDK classes as an error."""
        age = time.time() - float(self.hand.get_states().host_recv_time_us) * 1e-6
        if age > self.stale_after_s:
            raise DeployStop(
                f"Sharpa Wave {self._sn}: joint feedback lost, the newest state is {age:.2f} s old "
                f"(stale_after_s={self.stale_after_s:g}). Check the cable and the host's 192.168.10.x address."
            )
        if (fault := self._poll_faults()) is not None:
            if self.stop_on_fault:
                raise DeployStop(f"Sharpa Wave {self._sn}: hand fault {fault}")
            en.logger.warning(f"[sharpa] hand fault {fault} (stop_on_fault=False: running on)")

    def _before_step(self) -> None:
        self.check_hand()

    # --- helpers ---------------------------------------------------------------------------------

    def _discover(self) -> Any:
        """The ``DeviceInfo`` of the hand to drive, waiting up to ``connect_timeout_s`` for it to be discovered."""
        sdk = self._sdk
        deadline = time.monotonic() + self.connect_timeout_s
        while True:
            hands = [d for d in self._manager.get_all_devices() if _int(d.device_type) != _int(sdk.DeviceType.GLOVE)]
            if self.serial_number:
                pinned = [d for d in hands if str(d.sn) == self.serial_number]
                if pinned:
                    if (side := self._side_of(pinned[0])) != self.side:
                        raise RuntimeError(
                            f"Sharpa Wave {self.serial_number} reports itself a {side} hand, but robot "
                            f"{type(self.robot_options).__name__} is a {self.side} hand. Pin the {self.side} hand's "
                            f"serial number ({self._listing(hands)}), or deploy a {side}-hand robot."
                        )
                    return pinned[0]
            else:
                mine = [d for d in hands if self._side_of(d) == self.side]
                if len(mine) > 1:
                    raise RuntimeError(
                        f"Found {len(mine)} {self.side} Sharpa Wave hands ({self._listing(mine)}). Pin the one to drive: "
                        f"{type(self).__name__}.configure(serial_number='<sn>')."
                    )
                if mine:
                    return mine[0]
            if time.monotonic() > deadline:
                raise RuntimeError(self._not_found_message(hands))
            time.sleep(0.1)

    def _not_found_message(self, hands: Sequence[Any]) -> str:
        """Why discovery gave up: no device at all points at the host's network, another device at the hand."""
        wanted = f"Sharpa Wave {self.serial_number}" if self.serial_number else f"{self.side} Sharpa Wave"
        head = f"Found no {wanted} within {self.connect_timeout_s:g} s"
        wait = f"If it is only slow to appear, raise the wait: {type(self).__name__}.configure(connect_timeout_s=...)."
        if hands:
            return (
                f"{head}, though discovery works: it found {self._listing(hands)}. Check that the hand is powered and "
                f"cabled to this host's network, and its serial number if one is pinned. {wait}"
            )
        return (
            f"{head}, and no Sharpa device at all. The hands announce themselves by UDP from their own subnet (the "
            "SDK's default hand addresses are 192.168.10.10 and 192.168.10.20), so the host needs an address on it: "
            "`sudo ip addr add 192.168.10.240/24 dev <interface>` (192.168.10.240 is the tactile host the SDK's "
            "config.yaml names). Only one SDK client can hold a hand, so close the SharpaWave app first. " + wait
        )

    def _side_of(self, info: Any) -> str:
        side = _int(info.hand_side)
        if side == _int(self._sdk.HandSide.LEFT):
            return "left"
        if side == _int(self._sdk.HandSide.RIGHT):
            return "right"
        return f"unknown (hand_side={side})"

    def _listing(self, devices: Sequence[Any]) -> str:
        return ", ".join(f"sn={d.sn} {self._side_of(d)} ip={d.ip}" for d in devices)

    def _program(self) -> None:
        """Select position mode, program the coefficients and read them back, and take the control source."""
        sdk = self._sdk
        self._call("set_control_mode", sdk.ControlMode.POSITION)
        self._call("set_speed_coeff", float(self.speed_coeff))
        self._call("set_current_coeff", float(self.current_coeff))
        self._call("set_control_source", sdk.ControlSource.SDK)
        err, mode = self._hand.get_control_mode()
        self._check(err, "get_control_mode")
        if _int(mode) != _int(sdk.ControlMode.POSITION):
            raise RuntimeError(
                f"Sharpa Wave {self._sn}: the hand reads back control mode {mode} after set_control_mode(POSITION). "
                "Refusing to stream position targets to a hand in another mode."
            )
        for name in ("speed_coeff", "current_coeff"):
            err, got = getattr(self._hand, f"get_{name}")()
            self._check(err, f"get_{name}")
            if abs(float(got) - float(getattr(self, name))) > 1e-3:
                raise RuntimeError(
                    f"Sharpa Wave {self._sn}: {name} reads back {float(got):g} after programming "
                    f"{getattr(self, name):g}. SE hardware clamps current_coeff to at most 0.6 and speed_coeff to at "
                    f"most 0.5; configure a value the hand accepts: {type(self).__name__}.configure({name}=...)."
                )

    def _await_feedback(self) -> None:
        """Wait up to ``connect_timeout_s`` for a joint state received within ``stale_after_s``."""
        deadline = time.monotonic() + self.connect_timeout_s
        while True:
            state = self._hand.get_states()
            age = time.time() - float(state.host_recv_time_us) * 1e-6
            if len(state.angles) == NUM_JOINTS and age <= self.stale_after_s:
                return
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"Sharpa Wave {self._sn}: no fresh joint state within {self.connect_timeout_s:g} s of start() (the "
                    f"newest has {len(state.angles)} angles and is {age:.1f} s old). Raise the wait with "
                    f"{type(self).__name__}.configure(connect_timeout_s=...) if the hand is only slow."
                )
            time.sleep(0.02)

    def _poll_faults(self) -> str | None:
        """The first fault the SDK classes as an error, at most every ``fault_poll_s``; warnings are logged once.

        Unverified: whether the joint lists in ``get_fault_code()`` count from 0 or 1, so they are reported as the
        SDK gives them.
        """
        now = time.monotonic()
        if now < self._next_fault_poll:
            return None
        self._next_fault_poll = now + self.fault_poll_s
        for code, joints in self.hand.get_fault_code().items():
            value = _int(code)
            if value == 0:
                continue
            label = f"0x{value:04X} {getattr(code, 'name', '')}".rstrip()
            if joints:
                label += f" on SDK joint(s) {list(joints)}"
            if value in _WARNING_FAULTS:
                if value not in self._reported_faults:
                    self._reported_faults.add(value)
                    en.logger.warning(f"[sharpa] hand warning {label}")
                continue
            return label
        return None

    def _call(self, method: str, *args: Any) -> None:
        self._check(getattr(self.hand, method)(*args), method)

    def _check(self, err: Any, what: str) -> None:
        if _int(err.code) != 0:
            raise RuntimeError(f"Sharpa Wave {self._sn}: {what} failed: {err.message} (code {_int(err.code)})")

    def _joint_vector(self, values: Sequence[float], what: str) -> np.ndarray:
        vector = np.asarray(values, dtype=np.float64)
        if vector.shape != (NUM_JOINTS,) or not np.isfinite(vector).all():
            raise DeployStop(
                f"Sharpa Wave {self._sn}: the joint state's {what} are not {NUM_JOINTS} finite values: {vector.tolist()}"
            )
        return vector

    def _optional_vector(self, values: Sequence[float]) -> np.ndarray:
        """A state field the backend only reports (velocity, torque), in deployment order; zeros if it is absent."""
        vector = np.asarray(values, dtype=np.float64)
        return self.from_sdk(vector) if vector.shape == (NUM_JOINTS,) else np.zeros(self.num_dofs)

    def _clip(self, target: np.ndarray) -> np.ndarray:
        return target if self._lower is None else np.clip(target, self._lower, self._upper)

    def _release(self) -> None:
        """``stop()`` the hand and disconnect it; called on the way down, so failures warn rather than raise.

        ``stop()`` only closes the SDK session: the hand stays enabled, holding the last target.
        """
        if self._hand is not None:
            try:
                if not self._hand.stop():
                    en.logger.warning(f"[sharpa] Sharpa Wave {self._sn}: stop() reported failure")
            except Exception as e:
                en.logger.warning(f"[sharpa] Sharpa Wave {self._sn}: stop() failed: {e}")
            # This hand only: ``disconnect_all`` would also drop a second hand this process drives.
            try:
                self._manager.disconnect(self._sn)
            except Exception as e:
                en.logger.warning(f"[sharpa] Sharpa Wave {self._sn}: disconnect failed: {e}")
        self._hand = None


# Both hands on either asset (SharpaWave01_*, SharpaHA4_*), alone or as the hand of a composite rig (KukaSharpa's
# ``hand``).
bind_deployment(_SharpaWave, "sharpa_wave_deployment")

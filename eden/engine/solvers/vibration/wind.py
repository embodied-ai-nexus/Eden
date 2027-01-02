"""Physical woodwind and brass acoustic waveguide solver with 3D aero-flow coupling.

Models six orchestral wind and brass instruments across three physical excitation
mechanisms coupled to a 2x-oversampled (96 kHz) digital waveguide bore and
bell/formant radiation bank:

- **Air-jet edge-tone (`flute`)**: Coltman/Verge air-jet delay line across the
  labium edge with open-open cylindrical bore. Increasing aero jet velocity
  shortens jet transit time and physically overblows to the 2nd octave; ambient
  cross-flow and vorticity from Eden's 3D ``MACGrid`` aero solver modulate
  authentic breath turbulence and edge-tone chiff.
- **Cane reeds (`clarinet`, `oboe`)**: McIntyre–Schumacher–Woodhouse nonlinear
  Bernoulli reed valve driven by mouth dynamic pressure ``0.5 * rho * u_jet^2``.
  The clarinet's closed-open cylindrical bore naturally produces odd harmonics
  (1, 3, 5, …) and overblows at the twelfth; the oboe's spherical-wave conical
  bore produces all integer harmonics with characteristic double-reed formants.
- **Brass lip-valve (`trumpet`, `french_horn`, `trombone`)**: 2nd-order
  mechanical outward-striking lip oscillator coupled to a flared horn waveguide,
  bell high-pass radiation filter, and nonlinear acoustic wave steepening
  ("cuivré" brassiness at fortissimo). Supports piston valves, continuous
  telescopic trombone slide glissando, lip partial slurs, and horn hand-stopping.

All per-sample waveguide loops run inside a compiled Quadrants ``@qd.kernel``
(with an exact NumPy reference fallback), running well above real-time at 48 kHz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from eden.engine.solvers.vibration._kernels import _get_wind_kernels, ensure_quadrants
from eden.engine.solvers.vibration.solver import SAMPLE_RATE

__all__ = [
    "WIND_INSTRUMENTS",
    "AeroFlowState",
    "WindInstrumentSolver",
    "WindSpec",
    "get_wind_spec",
]

_FS_INTERNAL = SAMPLE_RATE * 2  # 96 kHz internal waveguide rate
_RING_SIZE = 4096
_RING_MASK = _RING_SIZE - 1
_JET_SIZE = 1024
_JET_MASK = _JET_SIZE - 1

_EXCITER_IDS: dict[str, int] = {
    "jet": 0,
    "single_reed": 1,
    "double_reed": 2,
    "lip": 3,
}


@dataclass(frozen=True)
class AeroFlowState:
    """Instantaneous 3D fluid state sampled at the mouthpiece from Eden's ``MACGrid``."""

    jet_speed: float = 0.0
    """Axial blowing jet velocity entering the embouchure/mouthpiece (m/s)."""
    cross_speed: float = 0.0
    """Tangential crosswind velocity across the embouchure (m/s)."""
    vorticity: float = 0.0
    """Local fluid vorticity magnitude ``|curl(u)|`` around the embouchure (1/s)."""
    air_density: float = 1.2
    """Air density ``rho`` (kg/m^3), scaling Bernoulli pressure ``0.5 * rho * u^2``."""
    speed_of_sound: float = 343.0
    """Local speed of sound ``c`` (m/s), shifting bore pitch with temperature/warm-up."""

    def __post_init__(self) -> None:
        for nm in ("jet_speed", "cross_speed", "vorticity", "air_density", "speed_of_sound"):
            v = getattr(self, nm)
            if not math.isfinite(v):
                raise ValueError(f"AeroFlowState.{nm} must be finite, got {v!r}.")
        if self.air_density <= 0.0:
            raise ValueError(f"AeroFlowState.air_density must be positive, got {self.air_density!r}.")
        if not 250.0 <= self.speed_of_sound <= 450.0:
            raise ValueError(f"AeroFlowState.speed_of_sound must lie in [250, 450] m/s, got {self.speed_of_sound!r}.")


@dataclass(frozen=True)
class WindSpec:
    """Physical and acoustic specification for a woodwind or brass instrument."""

    name: str
    family: str  # "woodwind" | "brass"
    exciter: str  # "jet" | "single_reed" | "double_reed" | "lip"
    default_pitch_hz: float
    min_pitch_hz: float
    max_pitch_hz: float
    open_bore_hz: float
    """Fundamental bore pitch with all valves/slide open (used for brass harmonic series)."""
    default_partial: int
    nominal_jet_speed: float
    """Reference blowing jet speed (m/s) corresponding to mezzo-forte (``pm ~ 0.72``)."""
    jet_length_m: float
    """Embouchure-to-labium distance (m) for air-jet instruments."""
    r_bell: float
    bell_cutoff_hz: float
    cone_cutoff_hz: float
    r_emb: float
    reed_offset: float
    reed_slope: float
    lip_q: float
    lip_drive: float
    lip_y0: float
    lip_gain: float
    beta_brass: float
    rad_leak: float
    breath_gain: float
    jet_gain: float
    output_gain: float
    pan: float
    """Stereo pan in [0, 1] (0.5 = center)."""
    formants: tuple[tuple[float, float, float], ...]
    """Acoustic bell/body formant resonators: ``(freq_hz, q_factor, gain)``."""
    wet_mix: float = 0.14


WIND_INSTRUMENTS: dict[str, WindSpec] = {
    "flute": WindSpec(
        name="flute",
        family="woodwind",
        exciter="jet",
        default_pitch_hz=523.25,  # C5
        min_pitch_hz=261.63,  # C4
        max_pitch_hz=2093.0,  # C7
        open_bore_hz=261.63,
        default_partial=1,
        nominal_jet_speed=16.0,
        jet_length_m=0.0072,
        r_bell=0.968,
        bell_cutoff_hz=2700.0,
        cone_cutoff_hz=18.0,
        r_emb=0.940,
        reed_offset=0.55,
        reed_slope=-0.65,
        lip_q=4.0,
        lip_drive=1.0,
        lip_y0=0.1,
        lip_gain=1.0,
        beta_brass=0.0,
        rad_leak=0.24,
        breath_gain=0.125,
        jet_gain=0.54,
        output_gain=1.18,
        pan=0.45,
        formants=(
            (520.0, 2.2, 0.35),
            (1180.0, 2.8, 0.28),
            (2450.0, 3.2, 0.22),
            (3900.0, 3.5, 0.12),
        ),
        wet_mix=0.16,
    ),
    "clarinet": WindSpec(
        name="clarinet",
        family="woodwind",
        exciter="single_reed",
        default_pitch_hz=293.66,  # D4 (concert)
        min_pitch_hz=146.83,  # D3
        max_pitch_hz=1396.9,  # F6
        open_bore_hz=146.83,
        default_partial=1,
        nominal_jet_speed=14.0,
        jet_length_m=0.0,
        r_bell=0.968,
        bell_cutoff_hz=1750.0,
        cone_cutoff_hz=18.0,
        r_emb=0.90,
        reed_offset=0.60,
        reed_slope=-0.45,
        lip_q=4.0,
        lip_drive=1.0,
        lip_y0=0.1,
        lip_gain=1.0,
        beta_brass=0.0,
        rad_leak=0.22,
        breath_gain=0.045,
        jet_gain=0.0,
        output_gain=1.45,
        pan=0.55,
        formants=(
            (460.0, 2.0, 0.45),
            (1150.0, 2.6, 0.34),
            (2250.0, 3.0, 0.20),
            (3400.0, 3.2, 0.08),
        ),
        wet_mix=0.15,
    ),
    "oboe": WindSpec(
        name="oboe",
        family="woodwind",
        exciter="double_reed",
        default_pitch_hz=440.0,  # A4
        min_pitch_hz=233.08,  # Bb3
        max_pitch_hz=1567.98,  # G6
        open_bore_hz=233.08,
        default_partial=1,
        nominal_jet_speed=18.0,
        jet_length_m=0.0,
        r_bell=0.972,
        bell_cutoff_hz=2700.0,
        cone_cutoff_hz=26.0,
        r_emb=0.90,
        reed_offset=0.42,
        reed_slope=-0.52,
        lip_q=4.0,
        lip_drive=1.0,
        lip_y0=0.1,
        lip_gain=1.0,
        beta_brass=0.0,
        rad_leak=0.18,
        breath_gain=0.055,
        jet_gain=0.0,
        output_gain=1.45,
        pan=0.52,
        formants=(
            (520.0, 2.4, 0.26),
            (1180.0, 4.4, 0.68),  # Iconic oboe nasal formant I
            (2720.0, 4.8, 0.54),  # Iconic oboe singing formant II
            (4200.0, 3.8, 0.16),
        ),
        wet_mix=0.15,
    ),
    "trumpet": WindSpec(
        name="trumpet",
        family="brass",
        exciter="lip",
        default_pitch_hz=466.16,  # Bb4 (4th partial of Bb2 bore)
        min_pitch_hz=164.81,  # E3
        max_pitch_hz=1046.5,  # C6
        open_bore_hz=116.54,  # Bb2 pedal fundamental
        default_partial=4,
        nominal_jet_speed=20.0,
        jet_length_m=0.0,
        r_bell=0.958,
        bell_cutoff_hz=1450.0,
        cone_cutoff_hz=16.0,
        r_emb=0.88,
        reed_offset=0.5,
        reed_slope=-0.6,
        lip_q=5.8,
        lip_drive=0.62,
        lip_y0=0.062,
        lip_gain=1.62,
        beta_brass=0.95,
        rad_leak=0.18,
        breath_gain=0.035,
        jet_gain=0.0,
        output_gain=1.18,
        pan=0.62,
        formants=(
            (580.0, 2.2, 0.30),
            (1320.0, 3.0, 0.56),  # Brass brilliance bell resonance
            (2550.0, 3.2, 0.46),
            (4100.0, 3.5, 0.24),
        ),
        wet_mix=0.16,
    ),
    "french_horn": WindSpec(
        name="french_horn",
        family="brass",
        exciter="lip",
        default_pitch_hz=261.63,  # C4 (6th partial of F1 / 3rd of F2)
        min_pitch_hz=87.31,  # F2
        max_pitch_hz=698.46,  # F5
        open_bore_hz=87.31,  # F2
        default_partial=3,
        nominal_jet_speed=18.0,
        jet_length_m=0.0,
        r_bell=0.964,
        bell_cutoff_hz=720.0,
        cone_cutoff_hz=14.0,
        r_emb=0.89,
        reed_offset=0.5,
        reed_slope=-0.6,
        lip_q=6.0,
        lip_drive=0.56,
        lip_y0=0.09,
        lip_gain=1.48,
        beta_brass=0.55,
        rad_leak=0.25,
        breath_gain=0.03,
        jet_gain=0.0,
        output_gain=1.28,
        pan=0.38,
        formants=(
            (320.0, 2.3, 0.62),  # Noble golden horn body warmth
            (620.0, 2.6, 0.48),
            (1180.0, 3.2, 0.24),
            (2150.0, 3.5, 0.09),
        ),
        wet_mix=0.20,
    ),
    "trombone": WindSpec(
        name="trombone",
        family="brass",
        exciter="lip",
        default_pitch_hz=233.08,  # Bb3 (4th partial of Bb1)
        min_pitch_hz=82.41,  # E2
        max_pitch_hz=493.88,  # B4
        open_bore_hz=58.27,  # Bb1 pedal
        default_partial=4,
        nominal_jet_speed=19.0,
        jet_length_m=0.0,
        r_bell=0.962,
        bell_cutoff_hz=1040.0,
        cone_cutoff_hz=14.0,
        r_emb=0.88,
        reed_offset=0.5,
        reed_slope=-0.6,
        lip_q=5.8,
        lip_drive=0.60,
        lip_y0=0.09,
        lip_gain=1.55,
        beta_brass=1.05,
        rad_leak=0.22,
        breath_gain=0.035,
        jet_gain=0.0,
        output_gain=1.32,
        pan=0.66,
        formants=(
            (260.0, 2.1, 0.50),
            (620.0, 2.5, 0.56),
            (1320.0, 3.0, 0.44),
            (2400.0, 3.2, 0.22),
        ),
        wet_mix=0.18,
    ),
}


def get_wind_spec(name: str | WindSpec) -> WindSpec:
    """Resolve a woodwind or brass preset by name or return a ``WindSpec`` directly."""
    if isinstance(name, WindSpec):
        return name
    if not isinstance(name, str) or name not in WIND_INSTRUMENTS:
        avail = ", ".join(sorted(WIND_INSTRUMENTS))
        raise ValueError(f"Unknown wind/brass preset {name!r}. Available presets: {avail}.")
    return WIND_INSTRUMENTS[name]


def _lp_alpha(cutoff_hz: float, fs: float) -> float:
    return float(1.0 - math.exp(-2.0 * math.pi * cutoff_hz / fs))


class WindInstrumentSolver:
    """Real-time 48 kHz woodwind and brass physical waveguide solver with aero coupling.

    Accepts either direct scalar ``jet_speed`` or a full :class:`AeroFlowState` sampled
    from Eden's 3D Navier–Stokes ``MACGrid`` aero solver, and reports instantaneous
    ``bell_exhaust_speed`` (m/s) for backward coupling into the fluid field.
    """

    def __init__(
        self,
        spec: str | WindSpec = "flute",
        *,
        use_quadrants: bool = True,
        seed: int = 19,
    ) -> None:
        self.spec = get_wind_spec(spec)
        self._exciter_id = _EXCITER_IDS[self.spec.exciter]
        self._use_qd = bool(use_quadrants)
        self._qd_kernels: dict | None = None
        if self._use_qd:
            import torch

            if ensure_quadrants(torch.device("cpu")):
                self._qd_kernels = _get_wind_kernels()
            else:
                self._use_qd = False

        # Control states
        self._pitch_hz = float(self.spec.default_pitch_hz)
        self._valves: tuple[bool, bool, bool] = (False, False, False)
        self._slide_semitones: float = 0.0
        self._lip_partial: int = self.spec.default_partial
        self._hand_stopped: bool = False
        self._vib_depth: float = 0.0
        self._vib_rate_hz: float = 5.2
        self._vib_phase: float = 0.0
        self._seed = int(seed)

        # Compile fixed parameters & formant SVF bank before computing initial delays
        self._build_params()
        self._build_formants()

        # Previous block targets for click-free parameter ramping
        self._prev_pm = 0.0
        self._prev_d_half = self._compute_half_delay(self._pitch_hz, 343.0)
        self._prev_d_jet = self._compute_jet_delay(self.spec.nominal_jet_speed, self._pitch_hz)
        self._prev_w_lip = 2.0 * math.pi * self._pitch_hz
        self._prev_turb = 0.0
        self._prev_uj = 0.0

        # Observable outputs for backward aero coupling & UI visualization
        self.bell_exhaust_speed: float = 0.0
        self.bore_pressure_rms: float = 0.0
        self.last_aero: AeroFlowState = AeroFlowState()

        self.reset()

    def _build_params(self) -> None:
        s = self.spec
        a_bell = _lp_alpha(s.bell_cutoff_hz, _FS_INTERNAL)
        a_cone = _lp_alpha(s.cone_cutoff_hz, _FS_INTERNAL)
        self._a_bell = a_bell
        # Group delay of 1-pole bell low-pass at low frequencies: (1 - a) / a samples
        self._lp_group_delay = (1.0 - a_bell) / max(a_bell, 1.0e-4)
        self._params = np.array(
            [
                s.r_bell,
                a_bell,
                a_cone,
                s.r_emb,
                s.reed_offset,
                s.reed_slope,
                s.lip_q,
                s.lip_drive,
                s.lip_y0,
                s.lip_gain,
                s.beta_brass,
                s.rad_leak,
                s.breath_gain,
                s.jet_gain,
                0.0085,  # delay_slew: smooth ~2 ms glissando without pitch zipping
            ],
            dtype=np.float64,
        )

    def _build_formants(self) -> None:
        formants = self.spec.formants
        n_m = len(formants)
        self._n_formants = n_m
        self._svf_g = np.zeros(n_m, dtype=np.float64)
        self._svf_d = np.zeros(n_m, dtype=np.float64)
        self._svf_gl = np.zeros(n_m, dtype=np.float64)
        self._svf_gr = np.zeros(n_m, dtype=np.float64)
        pan_l = math.cos(0.5 * math.pi * self.spec.pan)
        pan_r = math.sin(0.5 * math.pi * self.spec.pan)
        for i, (f_hz, q, gain) in enumerate(formants):
            f_eff = min(f_hz * (1.35 if self._hand_stopped else 1.0), 0.42 * SAMPLE_RATE)
            q_eff = q * (1.45 if self._hand_stopped else 1.0)
            g = math.tan(math.pi * f_eff / SAMPLE_RATE)
            k = 1.0 / max(q_eff, 0.5)
            d = 1.0 / (1.0 + g * (g + k))
            self._svf_g[i] = g
            self._svf_d[i] = d
            self._svf_gl[i] = gain * pan_l
            self._svf_gr[i] = gain * pan_r
        self._pan_l = pan_l
        self._pan_r = pan_r

    def reset(self) -> None:
        """Clear bore waveguides, mechanical lip state, formant filters, and room delay."""
        self._p_fwd = np.zeros(_RING_SIZE, dtype=np.float64)
        self._p_bwd = np.zeros(_RING_SIZE, dtype=np.float64)
        self._jet_buf = np.zeros(_JET_SIZE, dtype=np.float64)
        self._state = np.zeros(10, dtype=np.float64)
        self._state[6] = self._compute_half_delay(self._pitch_hz, 343.0)
        self._rng = np.array([max(1, (self._seed * 2654435761) & 0xFFFFFFFF)], dtype=np.uint32)
        self._t_cur = 0
        self._ic1 = np.zeros(self._n_formants, dtype=np.float64)
        self._ic2 = np.zeros(self._n_formants, dtype=np.float64)
        self._hall_buf = np.zeros((2048, 2), dtype=np.float64)
        self._hall_pos = 0
        self._prev_pm = 0.0
        self._prev_d_half = float(self._state[6])
        self._prev_d_jet = self._compute_jet_delay(self.spec.nominal_jet_speed, self._pitch_hz)
        self._prev_w_lip = 2.0 * math.pi * self._pitch_hz
        self._prev_turb = 0.0
        self._prev_uj = 0.0
        self.bell_exhaust_speed = 0.0
        self.bore_pressure_rms = 0.0

    @property
    def pitch_hz(self) -> float:
        return self._pitch_hz

    def set_pitch(self, pitch_hz: float) -> None:
        """Set target sounding pitch directly (in Hz)."""
        if not math.isfinite(pitch_hz) or not 40.0 <= pitch_hz <= 4200.0:
            raise ValueError(f"Expected finite pitch_hz in [40, 4200], got {pitch_hz!r}.")
        self._pitch_hz = float(pitch_hz)

    def set_valves(self, v1: bool = False, v2: bool = False, v3: bool = False, *, partial: int | None = None) -> float:
        """Set brass piston valves (``v1=-2st, v2=-1st, v3=-3st``) and optional harmonic partial."""
        self._valves = (bool(v1), bool(v2), bool(v3))
        if partial is not None:
            if type(partial) is not int or not 1 <= partial <= 12:
                raise ValueError(f"Expected brass partial integer in 1..12, got {partial!r}.")
            self._lip_partial = partial
        drop_semi = (2 if self._valves[0] else 0) + (1 if self._valves[1] else 0) + (3 if self._valves[2] else 0)
        stop_shift = 1.0 if self._hand_stopped else 0.0
        bore_f = self.spec.open_bore_hz * (2.0 ** ((-drop_semi + stop_shift) / 12.0))
        self._pitch_hz = bore_f * self._lip_partial
        return self._pitch_hz

    def set_slide(self, semitones_down: float, *, partial: int | None = None) -> float:
        """Set continuous trombone slide extension in ``[0.0, 6.0]`` semitones (positions 1..7)."""
        if not math.isfinite(semitones_down) or not 0.0 <= semitones_down <= 6.5:
            raise ValueError(f"Expected trombone slide semitones in [0, 6.5], got {semitones_down!r}.")
        self._slide_semitones = float(semitones_down)
        if partial is not None:
            if type(partial) is not int or not 1 <= partial <= 10:
                raise ValueError(f"Expected brass partial integer in 1..10, got {partial!r}.")
            self._lip_partial = partial
        bore_f = self.spec.open_bore_hz * (2.0 ** (-self._slide_semitones / 12.0))
        self._pitch_hz = bore_f * self._lip_partial
        return self._pitch_hz

    def set_hand_stop(self, stopped: bool) -> None:
        """Toggle French horn right-hand stopping (+1 semitone & brassy muted formants)."""
        if bool(stopped) == self._hand_stopped:
            return
        self._hand_stopped = bool(stopped)
        self._build_formants()
        if self.spec.name == "french_horn":
            self.set_valves(*self._valves, partial=self._lip_partial)

    def set_vibrato(self, depth_semitones: float = 0.0, rate_hz: float = 5.2) -> None:
        if not math.isfinite(depth_semitones) or depth_semitones < 0.0:
            raise ValueError(f"Expected nonnegative vibrato depth, got {depth_semitones!r}.")
        self._vib_depth = float(depth_semitones)
        self._vib_rate_hz = float(rate_hz)

    def _compute_half_delay(self, pitch_hz: float, speed_of_sound: float) -> float:
        # Warm air raises c slightly -> pitch rises naturally as c / 343.0!
        f_eff = max(40.0, pitch_hz * (speed_of_sound / 343.0))
        if self._exciter_id == 0:
            # Account for small jet-edge phase advance (~1%) so concert pitch sits dead-on
            raw = 0.50 * (_FS_INTERNAL / (f_eff * 0.990)) - 0.5 * self._lp_group_delay
        elif self._exciter_id == 1:
            # Quarter-wave closed-open cylindrical clarinet: 2 * d_half + lp_gd = T / 2
            raw = 0.25 * (_FS_INTERNAL / f_eff) - 0.5 * self._lp_group_delay
        elif self._exciter_id == 2:
            # Half-wave conical oboe: 2 * d_half + lp_gd = T
            raw = 0.50 * (_FS_INTERNAL / f_eff) - 0.5 * self._lp_group_delay
        else:
            # Flared brass bore: compensate outward-striking lip phase advance (~1.150x) so concert pitch is exact
            raw = 0.50 * (_FS_INTERNAL / (f_eff / 1.150)) - 0.5 * self._lp_group_delay
        return float(np.clip(raw, 4.0, _RING_SIZE - 8.0))

    def _compute_jet_delay(self, jet_speed: float, pitch_hz: float) -> float:
        if self._exciter_id != 0:
            return 8.0
        # Physical Coltman/Verge convective jet delay: tau_jet = L_jet / (0.48 * U_jet)
        # Centered near 0.5 * T0 at nominal jet speed; doubling U_jet halves tau_jet -> 2nd octave overblow!
        t0_samp = _FS_INTERNAL / max(pitch_hz, 80.0)
        u_nom = max(self.spec.nominal_jet_speed, 1.0)
        # Map physical jet_speed ratio onto jet transit delay while respecting L_jet / (0.48 * U)
        u_eff = max(jet_speed, 0.25 * u_nom)
        ratio = u_nom / u_eff
        d_jet = 0.49 * t0_samp * ratio
        return float(np.clip(d_jet, 3.0, _JET_SIZE - 8.0))

    def _step_numpy(self, ctrl: np.ndarray, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
        """Exact NumPy reference loop matching ``_step_wind_qd`` bit-for-bit."""
        p_fwd = self._p_fwd
        p_bwd = self._p_bwd
        jet_buf = self._jet_buf
        st = self._state
        pr = self._params
        exc = self._exciter_id
        t_cur = self._t_cur
        inv_total = 1.0 / max(n_samples * 2, 1)
        dt_sub = 1.0 / _FS_INTERNAL

        r_bell, a_bell, a_cone, r_emb = pr[0], pr[1], pr[2], pr[3]
        reed_off, reed_slope, lip_q, lip_drive = pr[4], pr[5], pr[6], pr[7]
        lip_y0, lip_gain, beta_brass, rad_leak = pr[8], pr[9], pr[10], pr[11]
        breath_gain, jet_gain, delay_slew = pr[12], pr[13], pr[14]

        pm0, pm1, dh0, dh1, dj0, dj1, wl0, wl1, turb0, turb1, uj0, uj1 = ctrl
        bell_lp, cone_lp, dc_lp, prev_pf, lip_y, lip_v, d_cur, noise_lp, noise_hp, prev_rad = st
        rng = int(self._rng[0])

        out_rad = np.empty(n_samples, dtype=np.float64)
        out_exh = np.empty(n_samples, dtype=np.float64)

        for samp in range(n_samples):
            rad_acc = 0.0
            exh_acc = 0.0
            for sub in range(2):
                frac = (samp * 2 + sub + 1) * inv_total
                pm = pm0 + frac * (pm1 - pm0)
                d_tgt = dh0 + frac * (dh1 - dh0)
                d_jet = dj0 + frac * (dj1 - dj0)
                w_lip = wl0 + frac * (wl1 - wl0)
                turb = turb0 + frac * (turb1 - turb0)
                u_jet = uj0 + frac * (uj1 - uj0)

                d_cur += delay_slew * (d_tgt - d_cur)
                t_idx = t_cur & _RING_MASK

                rng = (rng ^ ((rng << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
                rng = (rng ^ (rng >> 17)) & 0xFFFFFFFF
                rng = (rng ^ ((rng << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
                rnd = rng * (1.0 / 2147483648.0) - 1.0
                noise_lp += 0.24 * (rnd - noise_lp)
                noise_hp += 0.045 * (noise_lp - noise_hp)
                n_breath = (noise_lp - noise_hp) * turb * breath_gain

                idx_f = t_cur - d_cur
                i0 = math.floor(idx_f)
                fr = idx_f - i0
                pf_raw = (1.0 - fr) * p_fwd[i0 & _RING_MASK] + fr * p_fwd[(i0 + 1) & _RING_MASK]

                dp_f = pf_raw - prev_pf
                prev_pf = pf_raw
                pf = pf_raw + beta_brass * math.tanh(pf_raw * dp_f * 8.0) * 0.42 if beta_brass > 0.0 else pf_raw

                bell_lp += a_bell * (pf - bell_lp)
                p_rad = (pf - bell_lp) + rad_leak * bell_lp
                if beta_brass > 0.0:
                    p_rad = p_rad + 0.55 * beta_brass * math.tanh(pf_raw * dp_f * 20.0)
                elif exc == 2:
                    p_rad = p_rad + 0.65 * pf * pf

                if exc == 0 or exc == 1:
                    p_bwd[t_idx] = -r_bell * bell_lp
                else:
                    cone_lp += a_cone * (bell_lp - cone_lp)
                    p_bwd[t_idx] = r_bell * (bell_lp - cone_lp)

                pb = (1.0 - fr) * p_bwd[i0 & _RING_MASK] + fr * p_bwd[(i0 + 1) & _RING_MASK]

                if exc == 0:
                    jet_buf[t_cur & _JET_MASK] = math.tanh((pb * 0.85 + n_breath * 0.35) * 1.4)
                    jf = t_cur - d_jet
                    j0 = math.floor(jf)
                    jfr = jf - j0
                    xj = (1.0 - jfr) * jet_buf[j0 & _JET_MASK] + jfr * jet_buf[(j0 + 1) & _JET_MASK]
                    xc = min(1.18, max(-1.18, xj * 1.35 + 0.15))
                    jet_exc = pm * jet_gain * (xc - 0.68 * xc * xc * xc - 0.148)
                    raw_f = -r_emb * pb + jet_exc + n_breath * (0.45 + 0.55 * pm)
                    dc_lp += 0.0025 * (raw_f - dc_lp)
                    p_out_fwd = math.tanh((raw_f - dc_lp) * 1.1) / 1.1
                    p_rad = p_rad + 0.38 * (jet_exc + n_breath * 0.85)
                elif exc == 1 or exc == 2:
                    pm_eff = pm * (1.0 + 0.14 * n_breath)
                    dp = pb - pm_eff
                    r_reed = min(1.0, max(-1.0, reed_off + reed_slope * dp))
                    raw_f = pm_eff + r_reed * dp + n_breath * 0.18 * pm
                    p_out_fwd = math.tanh(raw_f * 0.92) / 0.92
                else:
                    pb_ac = pb - dc_lp
                    dc_lp += 0.0015 * (pb - dc_lp)
                    dp = pm - 0.72 * pb_ac
                    lip_a = (w_lip * w_lip) * (dp * lip_drive - lip_y) - (w_lip / lip_q) * lip_v
                    lip_v += dt_sub * lip_a
                    lip_y += dt_sub * lip_v
                    if lip_y < -lip_y0:
                        lip_y = -lip_y0 + 0.25 * (lip_y + lip_y0)
                        lip_v *= 0.60
                    lip_y = min(1.4, max(-1.4, lip_y))
                    y_open = max(0.0, lip_y + lip_y0)
                    sgn = 1.0 if dp >= 0.0 else -1.0
                    u_lip = lip_gain * y_open * sgn * math.sqrt(abs(dp) + 1.0e-5)
                    raw_f = r_emb * pb_ac + u_lip + n_breath * 0.16 * pm
                    p_out_fwd = math.tanh(raw_f * 0.88) / 0.88

                p_fwd[t_idx] = p_out_fwd
                prev_rad += 0.003 * (p_rad - prev_rad)
                rad_acc += p_rad - prev_rad
                exh_acc += 0.22 * u_jet + 1.6 * abs(p_rad - prev_rad)
                t_cur += 1

            out_rad[samp] = 0.5 * rad_acc
            out_exh[samp] = 0.5 * exh_acc

        self._t_cur = t_cur
        self._rng[0] = rng
        st[:] = (bell_lp, cone_lp, dc_lp, prev_pf, lip_y, lip_v, d_cur, noise_lp, noise_hp, prev_rad)
        return out_rad, out_exh

    def _apply_formants_and_hall(self, rad: np.ndarray) -> np.ndarray:
        n = len(rad)
        if self._use_qd and self._qd_kernels is not None:
            formant_out = np.empty((n, 2), dtype=np.float64)
            self._qd_kernels["corpus"](
                rad,
                self._svf_g,
                self._svf_d,
                self._svf_gl,
                self._svf_gr,
                self._ic1,
                self._ic2,
                formant_out,
                n,
                self._n_formants,
            )
        else:
            formant_out = np.zeros((n, 2), dtype=np.float64)
            for i in range(n):
                u = rad[i]
                al = 0.0
                ar = 0.0
                for m in range(self._n_formants):
                    gm = self._svf_g[m]
                    v3 = u - self._ic2[m]
                    v1 = self._svf_d[m] * (self._ic1[m] + gm * v3)
                    v2 = self._ic2[m] + gm * v1
                    self._ic1[m] = 2.0 * v1 - self._ic1[m]
                    self._ic2[m] = 2.0 * v2 - self._ic2[m]
                    al += v1 * self._svf_gl[m]
                    ar += v1 * self._svf_gr[m]
                formant_out[i, 0] = al
                formant_out[i, 1] = ar

        # Direct radiated bell wave + resonant body/bell formants
        direct_w = 0.55 if self.spec.name != "oboe" else 0.35
        stereo = np.empty((n, 2), dtype=np.float64)
        stereo[:, 0] = direct_w * rad * self._pan_l + formant_out[:, 0]
        stereo[:, 1] = direct_w * rad * self._pan_r + formant_out[:, 1]

        # Subtle concert-stage stereo early reflections (4 prime taps in a 2048-sample ring buffer)
        hbuf = self._hall_buf
        hpos = self._hall_pos
        hlen = len(hbuf)
        idxs = (hpos + np.arange(n)) % hlen
        hbuf[idxs] = stereo
        wet = self.spec.wet_mix
        refl = np.zeros_like(stereo)
        for tap_d, gl, gr in ((353, 0.40, 0.22), (631, 0.22, 0.38), (1049, 0.24, 0.18), (1559, 0.15, 0.22)):
            r_idx = (idxs - tap_d) % hlen
            refl[:, 0] += hbuf[r_idx, 1] * (wet * gl)
            refl[:, 1] += hbuf[r_idx, 0] * (wet * gr)
        self._hall_pos = int((hpos + n) % hlen)

        return np.tanh((stereo + refl) * self.spec.output_gain).astype(np.float32)

    def step(
        self,
        samples: int,
        *,
        jet_speed: float | None = None,
        aero: AeroFlowState | None = None,
    ) -> np.ndarray:
        """Advance the wind/brass waveguide by ``samples`` 48 kHz frames and return stereo audio.

        Provide either ``aero`` (sampled from Eden's 3D ``MACGrid``) or a direct scalar
        ``jet_speed`` in m/s (defaulting to ``0.0`` when neither is supplied).
        """
        if type(samples) is not int or samples <= 0:
            raise ValueError(f"Expected positive integer sample count, got {samples!r}.")
        if aero is None:
            u_j = 0.0 if jet_speed is None else float(jet_speed)
            if not math.isfinite(u_j):
                raise ValueError(f"Expected finite jet_speed, got {jet_speed!r}.")
            flow = AeroFlowState(jet_speed=max(0.0, u_j))
        else:
            if not isinstance(aero, AeroFlowState):
                raise TypeError(f"Expected AeroFlowState, got {type(aero).__name__}.")
            flow = aero
        self.last_aero = flow

        # Physical Bernoulli driving pressure: P_m = 0.5 * rho * u_jet^2 normalized to instrument's nominal jet!
        u_pos = max(0.0, flow.jet_speed)
        q_nom = 0.5 * 1.2 * (self.spec.nominal_jet_speed**2)
        q_dyn = 0.5 * flow.air_density * (u_pos**2)
        pm_raw = q_dyn / max(q_nom, 1.0e-6)
        # Smoothly saturate driving pressure inside each exciter's active oscillation band so high
        # blowing velocities (ff blasts or flute overblow) brighten timbre instead of choking silent.
        if self._exciter_id == 0:
            pm_tgt = float(1.06 * math.tanh(0.95 * (pm_raw**0.68)))
        elif self._exciter_id in (1, 2):
            pm_tgt = float(0.84 * math.tanh(1.18 * (pm_raw**0.68)))
        else:
            pm_tgt = float(0.92 * math.tanh(1.08 * (pm_raw**0.68)))
            # Fortissimo nonlinear brass wave steepening ("cuivre") grows quadratically with dynamic pressure:
            # warm & round at pp (pm_raw < 0.6), blazing harmonic brilliance at ff (pm_raw > 1.5)!
            self._params[10] = float(self.spec.beta_brass * np.clip(0.12 + 0.95 * (pm_raw**1.8), 0.08, 3.2))

        # Crosswind across a flute embouchure perturbs jet efficiency & boosts turbulent breath chiff!
        cross_ratio = flow.cross_speed / max(self.spec.nominal_jet_speed, 1.0)
        if self._exciter_id == 0 and cross_ratio > 0.05:
            pm_tgt *= max(0.40, 1.0 - 0.30 * min(cross_ratio, 1.5))

        # Aero turbulence scales with jet Reynolds speed + local fluid vorticity + crosswind shear
        turb_tgt = float(
            np.clip(
                (u_pos / max(self.spec.nominal_jet_speed, 1.0))
                * (1.0 + 0.008 * min(flow.vorticity, 80.0) + 0.75 * cross_ratio),
                0.0,
                2.4,
            )
        )

        # Expressive pitch vibrato
        dt_blk = samples / SAMPLE_RATE
        vib_mul = 1.0
        if self._vib_depth > 0.0:
            self._vib_phase = (self._vib_phase + 2.0 * math.pi * self._vib_rate_hz * dt_blk) % (2.0 * math.pi)
            vib_mul = 2.0 ** (self._vib_depth * math.sin(self._vib_phase) / 12.0)

        f_now = self._pitch_hz * vib_mul
        d_half_tgt = self._compute_half_delay(f_now, flow.speed_of_sound)
        d_jet_tgt = self._compute_jet_delay(u_pos, f_now)
        # Helmholtz outward-striking brass lip resonates below sounding pitch so coupled lip-bore locks dead-on f_now
        w_lip_tgt = 2.0 * math.pi * (0.84 * f_now) * (flow.speed_of_sound / 343.0)

        ctrl = np.array(
            [
                self._prev_pm,
                pm_tgt,
                self._prev_d_half,
                d_half_tgt,
                self._prev_d_jet,
                d_jet_tgt,
                self._prev_w_lip,
                w_lip_tgt,
                self._prev_turb,
                turb_tgt,
                self._prev_uj,
                u_pos,
            ],
            dtype=np.float64,
        )
        # Natural tonguing release ("ta!") on fresh breath onset so reeds & brass lips speak crisply (<30 ms)
        if self._prev_pm < 0.15 and pm_tgt > 0.30:
            if self._exciter_id in (1, 2):
                n_puff = min(40, max(10, round(0.5 * d_half_tgt)))
                for k_p in range(n_puff):
                    self._p_fwd[(self._t_cur - 1 - k_p) & _RING_MASK] += 0.10 * math.sin(math.pi * k_p / n_puff)
            elif self._exciter_id == 3:
                self._state[5] += 0.06 * w_lip_tgt
        self._prev_pm = pm_tgt
        self._prev_d_half = d_half_tgt
        self._prev_d_jet = d_jet_tgt
        self._prev_w_lip = w_lip_tgt
        self._prev_turb = turb_tgt
        self._prev_uj = u_pos

        if self._use_qd and self._qd_kernels is not None:
            out_rad = np.empty(samples, dtype=np.float64)
            out_exh = np.empty(samples, dtype=np.float64)
            self._qd_kernels["step"](
                self._p_fwd,
                self._p_bwd,
                self._jet_buf,
                self._state,
                self._rng,
                self._params,
                ctrl,
                out_rad,
                out_exh,
                samples,
                self._t_cur,
                self._exciter_id,
            )
            self._t_cur += samples * 2
        else:
            out_rad, out_exh = self._step_numpy(ctrl, samples)

        self.bore_pressure_rms = float(np.sqrt(np.mean(out_rad * out_rad)))
        self.bell_exhaust_speed = float(np.mean(out_exh))
        return self._apply_formants_and_hall(out_rad)

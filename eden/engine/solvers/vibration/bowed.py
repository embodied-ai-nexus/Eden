"""Bowed string waveguide solver with Stribeck rosin stick-slip friction and corpus radiation.

Models four coupled full-length velocity waveguides on a shared mobile bridge (violin, viola,
cello, double bass) at 2x audio oversampling (96 kHz -> 48 kHz). Supports continuous bow
velocity/force/position (``sul ponticello`` to ``sul tasto``), dissipative fingerboard stopping
(scales, glissando, vibrato, natural harmonics), pizzicato plucks, and instrument-specific
acoustic corpus radiation (A0 air resonance, B1-/B1+ corpus modes, bridge hill, and rosin grain).

Accelerated with a zero-dependency Quadrants ``@qd.kernel`` when Quadrants is initialized,
with an algebraically identical NumPy reference fallback.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

from eden.engine.solvers.vibration.solver import SAMPLE_RATE

_OVERSAMPLE = 2
_INTERNAL_RATE = SAMPLE_RATE * _OVERSAMPLE
_BUF = 4096
_MASK = _BUF - 1
_STRINGS = 4


@dataclass(frozen=True)
class BowedStringSpec:
    """Physical parameters for one bowed string course (SI units)."""

    name: str
    midi: int
    pitch: float
    length: float
    linear_density: float  # kg/m
    radius: float  # m
    young_modulus: float  # Pa
    core_fraction: float = 0.5
    loss: float = 1.6  # 1/s
    hf_damping: float = 0.14  # 1-pole nut low-pass coefficient at 96 kHz

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("String name must be non-empty.")
        for key in ("pitch", "length", "linear_density", "radius", "young_modulus"):
            val = getattr(self, key)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Expected positive finite {key}, got {val!r}.")
        if not math.isfinite(self.loss) or self.loss < 0.0:
            raise ValueError(f"Expected nonnegative finite loss, got {self.loss!r}.")
        if not math.isfinite(self.hf_damping) or not 0.0 <= self.hf_damping < 0.85:
            raise ValueError(f"Expected hf_damping in [0, 0.85), got {self.hf_damping!r}.")

    @property
    def wave_speed(self) -> float:
        """Ideal transverse wave speed c = 2 L f0 (m/s)."""
        return 2.0 * self.length * self.pitch

    @property
    def tension(self) -> float:
        """String tension T = mu c^2 (N)."""
        return self.linear_density * (self.wave_speed**2)

    @property
    def impedance(self) -> float:
        """Characteristic transverse wave impedance Z = mu c = sqrt(T mu) (N s / m)."""
        return self.linear_density * self.wave_speed


@dataclass(frozen=True)
class BowedInstrumentSpec:
    """Complete physical and acoustic specification for a 4-string bowed instrument."""

    name: str
    scale_length: float  # m (nut to bridge)
    body_length: float  # m
    strings: tuple[BowedStringSpec, ...]
    signature_hz: tuple[float, ...]
    signature_q: tuple[float, ...]
    signature_gain: tuple[float, ...]
    bridge_hill_hz: float
    bridge_resistance_scale: float = 26.0
    rosin_grain: float = 0.35

    def __post_init__(self) -> None:
        if len(self.strings) != _STRINGS:
            raise ValueError(f"Expected {_STRINGS} strings for {self.name!r}, got {len(self.strings)}.")
        if not (len(self.signature_hz) == len(self.signature_q) == len(self.signature_gain) >= 2):
            raise ValueError("signature_hz, signature_q, and signature_gain must share length >= 2.")
        if not math.isfinite(self.scale_length) or self.scale_length <= 0.0:
            raise ValueError(f"Expected positive scale_length, got {self.scale_length!r}.")
        if not math.isfinite(self.bridge_hill_hz) or self.bridge_hill_hz <= 0.0:
            raise ValueError(f"Expected positive bridge_hill_hz, got {self.bridge_hill_hz!r}.")


@dataclass(frozen=True)
class BowContact:
    """Continuous bow-hair contact on one string (SI units).

    Parameters
    ----------
    string : int
        String index from lowest (0) to highest (3).
    velocity : float
        Signed bow speed across the string in m/s (typical playing range 0.05-0.8 m/s).
    force : float
        Normal downward bow load in N (typical playing range 0.15-2.5 N; 0 lifts bow).
    position : float
        Distance from the bridge in metres (smaller = brighter ``sul ponticello``,
        larger = warmer ``sul tasto``; typical 0.02-0.06 m on violin, 0.04-0.11 m on cello).
    """

    string: int
    velocity: float
    force: float
    position: float

    def __post_init__(self) -> None:
        if type(self.string) is not int or not 0 <= self.string < _STRINGS:
            raise ValueError(f"Expected string index in 0..{_STRINGS - 1}, got {self.string!r}.")
        if not math.isfinite(self.velocity):
            raise ValueError(f"Expected finite bow velocity (m/s), got {self.velocity!r}.")
        if not math.isfinite(self.force) or self.force < 0.0:
            raise ValueError(f"Expected nonnegative finite bow force (N), got {self.force!r}.")
        if not math.isfinite(self.position) or self.position <= 0.0:
            raise ValueError(f"Expected positive finite bow position from bridge (m), got {self.position!r}.")


@dataclass(frozen=True)
class FingerContact:
    """Left-hand fingerboard stop on one string (SI units).

    Parameters
    ----------
    string : int
        String index from lowest (0) to highest (3).
    position : float
        Distance from the nut in metres (0 < position < string.length).
    force : float
        Normal finger pressing force in N (typical 1.0-5.0 N for a clean stop;
        0.05-0.25 N at rational nodes excites natural harmonics).
    """

    string: int
    position: float
    force: float = 2.5

    def __post_init__(self) -> None:
        if type(self.string) is not int or not 0 <= self.string < _STRINGS:
            raise ValueError(f"Expected string index in 0..{_STRINGS - 1}, got {self.string!r}.")
        if not math.isfinite(self.position) or self.position <= 0.0:
            raise ValueError(f"Expected positive finite finger position from nut (m), got {self.position!r}.")
        if not math.isfinite(self.force) or self.force < 0.0:
            raise ValueError(f"Expected nonnegative finite finger force (N), got {self.force!r}.")


def _midi_hz(midi: int, a4: float = 440.0) -> float:
    return float(a4 * (2.0 ** ((midi - 69) / 12.0)))


def _make_course(
    name: str,
    midi: int,
    length: float,
    density_g_m: float,
    radius_mm: float,
    young_gpa: float,
    *,
    core_fraction: float = 0.5,
    loss: float = 1.6,
    hf_damping: float = 0.14,
) -> BowedStringSpec:
    return BowedStringSpec(
        name=name,
        midi=midi,
        pitch=_midi_hz(midi),
        length=length,
        linear_density=density_g_m * 1.0e-3,
        radius=radius_mm * 1.0e-3,
        young_modulus=young_gpa * 1.0e9,
        core_fraction=core_fraction,
        loss=loss,
        hf_damping=hf_damping,
    )


# Physically measured string courses (Desvages 2018) and corpus resonances (Woodhouse / Orchestra Menagerie).
BOWED_INSTRUMENTS: dict[str, BowedInstrumentSpec] = {
    "violin": BowedInstrumentSpec(
        name="violin",
        scale_length=0.325,
        body_length=0.356,
        strings=(
            _make_course("G3", 55, 0.325, 2.79, 0.425, 4.79, loss=1.55, hf_damping=0.14),
            _make_course("D4", 62, 0.325, 1.61, 0.440, 4.56, loss=1.65, hf_damping=0.13),
            _make_course("A4", 69, 0.325, 0.72, 0.300, 19.5, loss=1.75, hf_damping=0.12),
            _make_course("E5", 76, 0.325, 0.41, 0.165, 62.5, core_fraction=1.0, loss=1.90, hf_damping=0.11),
        ),
        signature_hz=(271.0, 396.0, 460.0, 477.0, 522.0),
        signature_q=(21.0, 17.0, 24.0, 21.0, 18.0),
        signature_gain=(2.3, 0.77, 1.8, 1.2, 1.9),
        bridge_hill_hz=2550.0,
        bridge_resistance_scale=28.0,
        rosin_grain=0.34,
    ),
    "viola": BowedInstrumentSpec(
        name="viola",
        scale_length=0.370,
        body_length=0.410,
        strings=(
            _make_course("C3", 48, 0.370, 4.87, 0.360, 18.1, loss=1.45, hf_damping=0.15),
            _make_course("G3", 55, 0.370, 2.17, 0.335, 8.01, loss=1.55, hf_damping=0.14),
            _make_course("D4", 62, 0.370, 1.26, 0.220, 55.3, loss=1.65, hf_damping=0.13),
            _make_course("A4", 69, 0.370, 0.82, 0.180, 81.3, loss=1.75, hf_damping=0.12),
        ),
        signature_hz=(233.0, 360.0, 404.0, 499.0),
        signature_q=(21.0, 17.0, 24.0, 18.0),
        signature_gain=(2.3, 0.77, 1.8, 1.9),
        bridge_hill_hz=1980.0,
        bridge_resistance_scale=28.0,
        rosin_grain=0.32,
    ),
    "cello": BowedInstrumentSpec(
        name="cello",
        scale_length=0.690,
        body_length=0.755,
        strings=(
            _make_course("C2", 36, 0.690, 21.20, 0.720, 22.4, loss=1.15, hf_damping=0.16),
            _make_course("G2", 43, 0.690, 6.16, 0.605, 8.60, loss=1.25, hf_damping=0.15),
            _make_course("D3", 50, 0.690, 2.50, 0.440, 25.0, loss=1.35, hf_damping=0.14),
            _make_course("A3", 57, 0.690, 1.66, 0.375, 25.0, loss=1.45, hf_damping=0.13),
        ),
        signature_hz=(94.0, 171.0, 197.0),
        signature_q=(21.0, 24.0, 18.0),
        signature_gain=(2.3, 1.8, 1.9),
        bridge_hill_hz=1440.0,
        bridge_resistance_scale=26.0,
        rosin_grain=0.28,
    ),
    "double_bass": BowedInstrumentSpec(
        name="double_bass",
        scale_length=1.060,
        body_length=1.110,
        strings=(
            _make_course("E1", 28, 1.060, 40.72, 1.286, 200.0, loss=0.90, hf_damping=0.18),
            _make_course("A1", 33, 1.060, 22.16, 0.950, 200.0, loss=1.00, hf_damping=0.17),
            _make_course("D2", 38, 1.060, 12.04, 0.699, 200.0, loss=1.05, hf_damping=0.16),
            _make_course("G2", 43, 1.060, 6.62, 0.518, 200.0, loss=1.15, hf_damping=0.15),
        ),
        signature_hz=(63.0, 98.0),
        signature_q=(21.0, 18.0),
        signature_gain=(2.3, 1.9),
        bridge_hill_hz=820.0,
        bridge_resistance_scale=24.0,
        rosin_grain=0.22,
    ),
}

_BOWED_ALIASES = {
    "bass_viol": "double_bass",
    "contrabass": "double_bass",
    "upright_bass": "double_bass",
    "fiddle": "violin",
}


def get_bowed_instrument(instrument: str | BowedInstrumentSpec) -> BowedInstrumentSpec:
    """Resolve a :class:`BowedInstrumentSpec` preset by name or pass an instance through."""
    if isinstance(instrument, BowedInstrumentSpec):
        return instrument
    if not isinstance(instrument, str):
        raise TypeError(f"Expected a bowed instrument name or BowedInstrumentSpec, got {type(instrument).__name__}.")
    key = instrument.strip().lower().replace("-", "_").replace(" ", "_")
    key = _BOWED_ALIASES.get(key, key)
    if key not in BOWED_INSTRUMENTS:
        avail = ", ".join(sorted(BOWED_INSTRUMENTS))
        raise ValueError(
            f"Unknown bowed instrument {instrument!r}. Available presets: {avail}. "
            "Pass one of these names or construct a custom BowedInstrumentSpec."
        )
    return BOWED_INSTRUMENTS[key]


def _rosin_friction_scalar(dv: float, load: float) -> float:
    """Implicit Stribeck/Friedlander rosin stick-slip velocity jump delta (m/s).

    Solves x + load * mu(x) = |dv| where mu(x) = 0.35 + 0.45*exp(-10*x) + 0.40*exp(-100*x),
    giving static friction mu_s = 1.20 and sliding friction mu_d = 0.35.
    """
    u = abs(dv)
    if load <= 0.0:
        return 0.0
    if u <= 1.2 * load:
        return dv
    lo = 0.0
    hi = u
    for _ in range(18):
        x = 0.5 * (lo + hi)
        mu = 0.35 + 0.45 * math.exp(-10.0 * x) + 0.40 * math.exp(-100.0 * x)
        if x + load * mu > u:
            hi = x
        else:
            lo = x
    mag = u - 0.5 * (lo + hi)
    return mag if dv >= 0.0 else -mag


def _corpus_bank(spec: BowedInstrumentSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build instrument-specific acoustic corpus resonances (freq Hz, Q, relative gain)."""
    ratio = spec.bridge_hill_hz / 2550.0
    n_upper = 64
    i = np.arange(n_upper, dtype=np.float64)
    spacing = 88.0 * ratio
    start = spec.signature_hz[-1] + 95.0 * ratio
    upper = start + spacing * i + 18.0 * ratio * np.cos(i * 3.73)
    upper = upper[upper < 0.44 * SAMPLE_RATE]
    i = np.arange(len(upper), dtype=np.float64)
    q_up = 14.0 + 18.0 * (1.0 - np.exp(-i / 13.0)) + 6.0 * (np.sin(1.7 * i) ** 2)
    if spec.name == "cello":
        env = np.interp(
            upper, [215.0, 500.0, 1000.0, 1500.0, 2150.0, 2800.0, 4400.0], [1.32, 0.88, 1.32, 0.94, 1.26, 0.72, 0.28]
        )
    else:
        anchors = ratio * np.array([550.0, 850.0, 1350.0, 1820.0, 2550.0, 3000.0, 3950.0, 5000.0, 7400.0])
        anchors[0] = spec.signature_hz[-1] + 28.0 * ratio
        env = np.interp(upper, anchors, [1.32, 1.02, 0.88, 0.84, 1.34, 1.26, 1.02, 0.72, 0.28])
    peak = env * (1.0 + 0.24 * np.sin(2.39 * i + 0.7)) * np.sqrt(2.0 * spacing * q_up / (np.pi * upper))
    freqs = np.concatenate([np.asarray(spec.signature_hz, dtype=np.float64), upper])
    qs = np.concatenate([np.asarray(spec.signature_q, dtype=np.float64), q_up])
    gains = np.concatenate([np.asarray(spec.signature_gain, dtype=np.float64), peak])
    return freqs, qs, gains


class BowedStringSolver:
    """Real-time 48 kHz bowed-string waveguide & acoustic corpus solver (violin/viola/cello/bass).

    Advance block-by-block with :meth:`step` by passing active :class:`BowContact` and
    :class:`FingerContact` lists. Returns stereo audio ``(n_samples, 2)`` (or raw bridge
    forces when ``radiation="bridge"``). Uses Quadrants when initialized, otherwise falls
    back cleanly to the identical NumPy reference loop.
    """

    def __init__(
        self,
        instrument: str | BowedInstrumentSpec = "violin",
        *,
        radiation: str = "corpus",
        seed: int = 0,
        use_quadrants: bool | None = None,
    ) -> None:
        self.spec = get_bowed_instrument(instrument)
        if radiation not in ("corpus", "bridge"):
            raise ValueError(f"Expected radiation='corpus' or 'bridge', got {radiation!r}.")
        self.radiation = radiation
        self._seed = int(seed)
        self._use_quadrants_pref = use_quadrants

        # Per-string waveguide geometry & fractional Thiran allpass calibration at 96 kHz
        params = np.zeros((_STRINGS, 9), dtype=np.float64)
        int_params = np.zeros((_STRINGS, 2), dtype=np.int32)
        z_sum = 0.0
        for i, st in enumerate(self.spec.strings):
            cpm = _INTERNAL_RATE / st.wave_speed
            lp_a = st.hf_damping
            lp_delay = lp_a / max(1.0 - lp_a, 1.0e-6)
            rt_exact = _INTERNAL_RATE / st.pitch - lp_delay
            n_tot = math.floor(rt_exact - 0.35)
            n_up = n_tot // 2
            n_dn = n_tot - n_up
            if n_up < 4 or n_tot >= _BUF - 4:
                raise ValueError(f"String {st.name!r} ({st.pitch:.1f} Hz) out of delay range ({n_tot} cells).")
            d_ap = rt_exact - n_tot  # in [0.35, 1.35)
            ap_c = (1.0 - d_ap) / (1.0 + d_ap)
            retain = math.exp(-st.loss / st.pitch)
            params[i] = [st.length, cpm, st.impedance, retain, lp_a, ap_c, st.pitch, st.tension, st.linear_density]
            int_params[i] = [n_up, n_dn]
            z_sum += st.impedance
        self._params = params
        self._int_params = int_params
        z_avg = z_sum / _STRINGS
        self._z_avg = z_avg
        self._bridge_denom = z_sum + self.spec.bridge_resistance_scale * z_avg

        # Acoustic corpus SVF resonant mode bank at 48 kHz
        f_m, q_m, g_m = _corpus_bank(self.spec)
        self._mode_freq = f_m
        self._mode_g = np.tan(np.pi * f_m / SAMPLE_RATE)
        self._mode_k = 1.0 / q_m
        self._mode_d = 1.0 / (1.0 + self._mode_g * (self._mode_g + self._mode_k))
        self._mode_gain = g_m
        # Spread modes gently across L/R for natural wooden-body stereo radiation
        rng_pan = np.random.default_rng(17 + len(self.spec.name))
        pan_m = np.clip(0.5 + rng_pan.normal(0.0, 0.14, size=len(f_m)), 0.22, 0.78)
        self._mode_gl = g_m * np.cos(pan_m * np.pi * 0.5) * 1.414
        self._mode_gr = g_m * np.sin(pan_m * np.pi * 0.5) * 1.414

        # High-frequency rosin grain & woody low-cut / silk-rolloff filters
        self._grain_sos = butter(2, [1500.0, 5600.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        self._hp_sos = butter(
            2, max(28.0, self.spec.signature_hz[0] * 0.45), btype="highpass", fs=SAMPLE_RATE, output="sos"
        )
        self._lp_sos = butter(
            2, min(6800.0, self.spec.bridge_hill_hz * 2.45), btype="lowpass", fs=SAMPLE_RATE, output="sos"
        )
        self.reset()

    def reset(self) -> None:
        """Zero all waveguides, bridge/corpus filter states, and control smoothing."""
        self._up = np.zeros((_STRINGS, _BUF), dtype=np.float64)
        self._down = np.zeros((_STRINGS, _BUF), dtype=np.float64)
        self._lp_state = np.zeros(_STRINGS, dtype=np.float64)
        self._ap_x = np.zeros(_STRINGS, dtype=np.float64)
        self._ap_y = np.zeros(_STRINGS, dtype=np.float64)
        self._rough = np.zeros(_STRINGS, dtype=np.float64)
        self._rng_state = np.array(
            [(self._seed + 0x9E3779B9 * (i + 1)) & 0xFFFFFFFF or 1 for i in range(_STRINGS)], dtype=np.uint32
        )
        self._t = 0
        self._prev_bow = np.zeros((_STRINGS, 3), dtype=np.float64)  # vel, force, pos_from_bridge
        self._prev_fin = np.zeros((_STRINGS, 2), dtype=np.float64)  # force, pos_from_bridge
        self._svf_ic1 = np.zeros(len(self._mode_freq), dtype=np.float64)
        self._svf_ic2 = np.zeros(len(self._mode_freq), dtype=np.float64)
        self._grain_zi = np.zeros((self._grain_sos.shape[0], 2), dtype=np.float64)
        self._hp_zi = np.zeros((self._hp_sos.shape[0], 2, 2), dtype=np.float64)
        self._lp_zi = np.zeros((self._lp_sos.shape[0], 2, 2), dtype=np.float64)
        self._slip_env = 0.0
        self._work_env = 0.0
        self._noise_rng = np.random.default_rng(self._seed + 1337)
        self.last_bridge_force = np.zeros((0, _STRINGS), dtype=np.float64)

    def _should_use_quadrants(self) -> bool:
        if self._use_quadrants_pref is False:
            return False
        import sys

        if "quadrants" not in sys.modules:
            return False
        from quadrants.lang import impl

        return impl.get_runtime()._prog is not None

    def pluck(self, string: int, *, fraction: float = 0.22, velocity: float = 0.35) -> None:
        """Excite a pizzicato velocity wave on ``string`` at ``fraction`` of length from the bridge."""
        if type(string) is not int or not 0 <= string < _STRINGS:
            raise ValueError(f"Expected string index in 0..{_STRINGS - 1}, got {string!r}.")
        if not 0.04 < fraction < 0.96 or not math.isfinite(velocity):
            raise ValueError("Expected fraction in (0.04, 0.96) and finite pluck velocity (m/s).")
        n_up = int(self._int_params[string, 0])
        n_dn = int(self._int_params[string, 1])
        # A plucked triangular displacement corresponds to a piecewise-constant velocity profile;
        # inject a smooth Hann-windowed impulse centered at the pluck station into both waves.
        k_center = max(2, min(n_up - 2, round(fraction * n_up)))
        half_w = max(2, min(6, n_up // 10))
        for dk in range(-half_w, half_w + 1):
            w = 0.5 * (1.0 + math.cos(math.pi * dk / (half_w + 1))) * velocity
            ku = k_center + dk
            if 1 <= ku < n_up:
                self._up[string, (self._t - ku) & _MASK] += 0.5 * w
            if 1 <= ku < n_dn:
                self._down[string, (self._t + ku) & _MASK] += 0.5 * w

    def _step_numpy(
        self,
        bow_ctrl: np.ndarray,
        fin_ctrl: np.ndarray,
        n_samples: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        up = self._up
        down = self._down
        lp_state = self._lp_state
        ap_x = self._ap_x
        ap_y = self._ap_y
        rough = self._rough
        rng_state = self._rng_state
        params = self._params
        int_params = self._int_params
        bridge_denom = self._bridge_denom
        out_bridge = np.empty((n_samples, _STRINGS), dtype=np.float64)
        out_slip = np.empty(n_samples, dtype=np.float64)
        out_work = np.empty(n_samples, dtype=np.float64)

        t_cur = self._t
        inv_total = 1.0 / max(n_samples * _OVERSAMPLE, 1)
        for samp in range(n_samples):
            bf = [0.0, 0.0, 0.0, 0.0]
            slip_acc = 0.0
            work_acc = 0.0
            for sub in range(_OVERSAMPLE):
                frac = (samp * _OVERSAMPLE + sub + 1) * inv_total
                t_idx = t_cur & _MASK
                for s in range(_STRINGS):
                    n_up = int(int_params[s, 0])
                    n_dn = int(int_params[s, 1])
                    retain = params[s, 3]
                    lp_a = params[s, 4]
                    ap_c = params[s, 5]
                    w_in = up[s, (t_cur - n_up) & _MASK]
                    lp_y = (1.0 - lp_a) * w_in + lp_a * lp_state[s]
                    lp_state[s] = lp_y
                    ap_out = ap_c * lp_y + ap_x[s] - ap_c * ap_y[s]
                    ap_x[s] = lp_y
                    ap_y[s] = ap_out
                    down[s, (t_cur + n_dn) & _MASK] = -retain * ap_out

                for s in range(_STRINGS):
                    cpm = params[s, 1]
                    z_str = params[s, 2]
                    max_x = float(int_params[s, 0] - 2)
                    ff = fin_ctrl[s, 0] + frac * (fin_ctrl[s, 1] - fin_ctrl[s, 0])
                    if ff > 0.0:
                        xf_m = fin_ctrl[s, 2] + frac * (fin_ctrl[s, 3] - fin_ctrl[s, 2])
                        uf = min(max_x, max(1.0, xf_m * cpm))
                        kf = math.floor(uf)
                        bf_w = math.sqrt(max(0.0, uf - kf))
                        af_w = 1.0 - bf_w
                        nf = af_w * af_w + bf_w * bf_w
                        iu0, id0 = (t_cur - kf) & _MASK, (t_cur + kf) & _MASK
                        iu1, id1 = (t_cur - kf - 1) & _MASK, (t_cur + kf + 1) & _MASK
                        v_inc_f = af_w * (up[s, iu0] + down[s, id0]) + bf_w * (up[s, iu1] + down[s, id1])
                        df = -v_inc_f * ff / (nf * ff + 0.012)
                        up[s, iu0] += af_w * df
                        down[s, id0] += af_w * df
                        up[s, iu1] += bf_w * df
                        down[s, id1] += bf_w * df

                    fb = bow_ctrl[s, 2] + frac * (bow_ctrl[s, 3] - bow_ctrl[s, 2])
                    if fb > 0.0:
                        vb = bow_ctrl[s, 0] + frac * (bow_ctrl[s, 1] - bow_ctrl[s, 0])
                        xb_m = bow_ctrl[s, 4] + frac * (bow_ctrl[s, 5] - bow_ctrl[s, 4])
                        ub = min(max_x, max(1.0, xb_m * cpm))
                        kb = math.floor(ub)
                        bb = ub - kb
                        ab = 1.0 - bb
                        nb = ab * ab + bb * bb
                        r = int(rng_state[s])
                        r = (r ^ ((r << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
                        r = (r ^ (r >> 17)) & 0xFFFFFFFF
                        r = (r ^ ((r << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
                        rng_state[s] = r
                        rnd = r * (1.0 / 2147483648.0) - 1.0
                        rough[s] += 0.22 * (rnd - rough[s])
                        v_eff = vb * (1.0 + 0.025 * rough[s])
                        iu0, id0 = (t_cur - kb) & _MASK, (t_cur + kb) & _MASK
                        iu1, id1 = (t_cur - kb - 1) & _MASK, (t_cur + kb + 1) & _MASK
                        v_inc = ab * (up[s, iu0] + down[s, id0]) + bb * (up[s, iu1] + down[s, id1])
                        delta = _rosin_friction_scalar(v_eff - v_inc, nb * fb / (2.0 * z_str)) / nb
                        up[s, iu0] += ab * delta
                        down[s, id0] += ab * delta
                        up[s, iu1] += bb * delta
                        down[s, id1] += bb * delta
                        v_str = v_inc + nb * delta
                        trac = 2.0 * z_str * delta
                        slip_acc += abs(trac * (vb - v_str))
                        work_acc += abs(trac * vb)

                f_blocked = 0.0
                for s in range(_STRINGS):
                    f_blocked += 2.0 * params[s, 2] * down[s, t_idx]
                v_bridge = f_blocked / bridge_denom
                for s in range(_STRINGS):
                    d_val = down[s, t_idx]
                    up[s, t_idx] = v_bridge - d_val
                    bf[s] += params[s, 2] * (2.0 * d_val - v_bridge)
                t_cur += 1

            out_bridge[samp] = (0.5 * bf[0], 0.5 * bf[1], 0.5 * bf[2], 0.5 * bf[3])
            out_slip[samp] = 0.5 * slip_acc
            out_work[samp] = 0.5 * work_acc
        self._t = t_cur
        return out_bridge, out_slip, out_work

    def _render_corpus(self, bridge_force: np.ndarray, slip: np.ndarray, work: np.ndarray) -> np.ndarray:
        """Pass summed bridge force + rosin slip grain through the instrument's SVF corpus bank."""
        n = len(bridge_force)
        total_f = bridge_force.sum(axis=1)
        # Smooth slip power envelope -> realistic rosin bow-hair noise modulated by actual slip dissipation
        slip_smooth = np.empty(n, dtype=np.float64)
        env = self._slip_env
        for i in range(n):
            env += 0.012 * (slip[i] - env)
            slip_smooth[i] = env
        self._slip_env = env

        raw_noise = self._noise_rng.standard_normal(n)
        grain, self._grain_zi = sosfilt(self._grain_sos, raw_noise, zi=self._grain_zi)
        drive = np.ascontiguousarray(
            total_f + (self.spec.rosin_grain * 0.55) * np.sqrt(np.maximum(slip_smooth, 0.0)) * grain,
            dtype=np.float64,
        )

        out = np.empty((n, 2), dtype=np.float64)
        if self._should_use_quadrants():
            from eden.engine.solvers.vibration._kernels import get_bowed_kernels

            corpus_kernel = get_bowed_kernels()["corpus"]
            corpus_kernel(
                drive,
                self._mode_g,
                self._mode_d,
                self._mode_gl,
                self._mode_gr,
                self._svf_ic1,
                self._svf_ic2,
                out,
                n,
                len(self._mode_freq),
            )
        else:
            g = self._mode_g
            d = self._mode_d
            ic1 = self._svf_ic1
            ic2 = self._svf_ic2
            gl = self._mode_gl
            gr = self._mode_gr
            for i in range(n):
                v3 = drive[i] - ic2
                v1 = d * (ic1 + g * v3)
                v2 = ic2 + g * v1
                ic1 = 2.0 * v1 - ic1
                ic2 = 2.0 * v2 - ic2
                out[i, 0] = float(v1 @ gl)
                out[i, 1] = float(v1 @ gr)
            self._svf_ic1 = ic1
            self._svf_ic2 = ic2

        # Keep direct unfiltered bridge leak tiny (2.5%) so the wooden corpus & bridge hill dominate
        direct = total_f * 0.025
        out[:, 0] += direct
        out[:, 1] += direct
        out, self._hp_zi = sosfilt(self._hp_sos, out, axis=0, zi=self._hp_zi)
        out, self._lp_zi = sosfilt(self._lp_sos, out, axis=0, zi=self._lp_zi)
        return (out * 0.095).astype(np.float32)

    def step(
        self,
        samples: int,
        *,
        bow_contacts: tuple[BowContact, ...] | list[BowContact] = (),
        finger_contacts: tuple[FingerContact, ...] | list[FingerContact] = (),
    ) -> np.ndarray:
        """Advance the 4 coupled strings by ``samples`` 48 kHz frames.

        Returns stereo ``float32`` audio ``(samples, 2)`` when ``radiation='corpus'``,
        or per-string bridge forces ``(samples, 4)`` in Newtons when ``radiation='bridge'``.
        """
        if type(samples) is not int or samples <= 0:
            raise ValueError(f"Expected a positive integer sample count, got {samples!r}.")

        # Assemble end-of-block targets and ramp smoothly from previous block to avoid clicks
        new_bow = np.zeros((_STRINGS, 3), dtype=np.float64)
        for bc in bow_contacts:
            if not isinstance(bc, BowContact):
                raise TypeError(f"Expected BowContact, got {type(bc).__name__}.")
            if bc.position >= self.spec.strings[bc.string].length:
                raise ValueError(
                    f"Bow position {bc.position:.4f} m exceeds string {bc.string} length "
                    f"{self.spec.strings[bc.string].length:.4f} m."
                )
            new_bow[bc.string] = (bc.velocity, bc.force, bc.position)

        new_fin = np.zeros((_STRINGS, 2), dtype=np.float64)
        for fc in finger_contacts:
            if not isinstance(fc, FingerContact):
                raise TypeError(f"Expected FingerContact, got {type(fc).__name__}.")
            s_len = self.spec.strings[fc.string].length
            if fc.position >= s_len:
                raise ValueError(
                    f"Finger position {fc.position:.4f} m exceeds string {fc.string} length {s_len:.4f} m."
                )
            # Store finger position measured from the bridge internally
            new_fin[fc.string] = (fc.force, s_len - fc.position)

        bow_ctrl = np.zeros((_STRINGS, 6), dtype=np.float64)
        fin_ctrl = np.zeros((_STRINGS, 4), dtype=np.float64)
        for s in range(_STRINGS):
            # When contact engages from rest, snap position immediately so bow/finger doesn't sweep from x=0
            xb0 = new_bow[s, 2] if self._prev_bow[s, 1] <= 0.0 else self._prev_bow[s, 2]
            xb1 = xb0 if new_bow[s, 1] <= 0.0 else new_bow[s, 2]
            vb0 = new_bow[s, 0] if self._prev_bow[s, 1] <= 0.0 else self._prev_bow[s, 0]
            vb1 = vb0 if new_bow[s, 1] <= 0.0 else new_bow[s, 0]
            bow_ctrl[s] = (vb0, vb1, self._prev_bow[s, 1], new_bow[s, 1], xb0, xb1)

            xf0 = new_fin[s, 1] if self._prev_fin[s, 0] <= 0.0 else self._prev_fin[s, 1]
            xf1 = xf0 if new_fin[s, 0] <= 0.0 else new_fin[s, 1]
            fin_ctrl[s] = (self._prev_fin[s, 0], new_fin[s, 0], xf0, xf1)

        self._prev_bow = new_bow
        self._prev_fin = new_fin

        if self._should_use_quadrants():
            from eden.engine.solvers.vibration._kernels import get_bowed_kernels

            kernel = get_bowed_kernels()["step"]
            out_bridge = np.empty((samples, _STRINGS), dtype=np.float64)
            out_slip = np.empty(samples, dtype=np.float64)
            out_work = np.empty(samples, dtype=np.float64)
            kernel(
                self._up,
                self._down,
                self._lp_state,
                self._ap_x,
                self._ap_y,
                self._rough,
                self._rng_state,
                self._params,
                self._int_params,
                bow_ctrl,
                fin_ctrl,
                out_bridge,
                out_slip,
                out_work,
                samples,
                self._t,
                self._bridge_denom,
            )
            self._t += samples * _OVERSAMPLE
        else:
            out_bridge, out_slip, out_work = self._step_numpy(bow_ctrl, fin_ctrl, samples)

        self.last_bridge_force = out_bridge
        if self.radiation == "bridge":
            return out_bridge
        return self._render_corpus(out_bridge, out_slip, out_work)

    def string_profile(self, string: int, n_points: int = 33) -> np.ndarray:
        """Sample instantaneous transverse displacement proxy (m) along ``string`` from bridge to nut.

        Integrates spatial velocity along the waveguide (removing linear endpoint drift) so
        visualizers can animate live Helmholtz waves at 60 FPS.
        """
        if type(string) is not int or not 0 <= string < _STRINGS:
            raise ValueError(f"Expected string index in 0..{_STRINGS - 1}, got {string!r}.")
        n_up = int(self._int_params[string, 0])
        ks = np.linspace(0, n_up - 1, n_points).astype(int)
        v = self._up[string, (self._t - ks) & _MASK] + self._down[string, (self._t + ks) & _MASK]
        # Convert wave velocity (m/s) to displacement envelope (m) ~ v / (2*pi*f0) with pinned ends
        disp = v / (2.0 * math.pi * self._params[string, 6])
        env = np.sin(np.linspace(0.0, math.pi, n_points))
        disp = disp * env
        disp[0] = 0.0
        disp[-1] = 0.0
        return disp.astype(np.float32)

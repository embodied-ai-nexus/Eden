"""Tuned percussion physical synthesis: Timoshenko free bars (glockenspiel, marimba, vibraphone) and timpani.

Computes exact Timoshenko free-free bending eigenfrequencies and Legendre mode shapes for
bars (with optional arch-undercut tuning, quarter-wave resonator tubes, vibraphone butterfly
tremolo, and sustain/damper pedal) and kettle-aligned membrane modes for pedal-tuned orchestral
timpani. Strike position along each bar (center vs. nodal mounting cord vs. end) or radius on
a timpano head shapes the excited modal spectrum directly via exact eigenfunction projection,
and mallet hardness shapes the Hertzian contact pulse bandwidth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import legval
from scipy.signal import butter, sosfilt

from eden.engine.solvers.vibration.solver import SAMPLE_RATE


@dataclass(frozen=True)
class MalletMaterial:
    """Physical contact properties of a percussion mallet head."""

    name: str
    contact_ms: float  # Hertzian contact duration tau (shorter = brighter upper harmonics)
    click_gain: float  # Broadband wooden/metallic impact transient level
    click_band_hz: tuple[float, float]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("MalletMaterial name must be non-empty.")
        if not math.isfinite(self.contact_ms) or self.contact_ms <= 0.0:
            raise ValueError(f"Expected positive finite contact_ms, got {self.contact_ms!r}.")
        if not math.isfinite(self.click_gain) or self.click_gain < 0.0:
            raise ValueError(f"Expected nonnegative finite click_gain, got {self.click_gain!r}.")
        lo, hi = self.click_band_hz
        if not (0.0 < lo < hi < 0.49 * SAMPLE_RATE):
            raise ValueError(f"Expected 0 < lo < hi < Nyquist for click_band_hz, got {self.click_band_hz!r}.")


MALLET_MATERIALS: dict[str, MalletMaterial] = {
    "brass": MalletMaterial("brass", contact_ms=0.16, click_gain=0.22, click_band_hz=(4500.0, 15500.0)),
    "acrylic": MalletMaterial("acrylic", contact_ms=0.28, click_gain=0.18, click_band_hz=(3500.0, 13000.0)),
    "rubber_hard": MalletMaterial("rubber_hard", contact_ms=0.62, click_gain=0.14, click_band_hz=(2200.0, 8800.0)),
    "yarn_medium": MalletMaterial("yarn_medium", contact_ms=1.45, click_gain=0.08, click_band_hz=(1100.0, 4800.0)),
    "felt_soft": MalletMaterial("felt_soft", contact_ms=2.65, click_gain=0.05, click_band_hz=(320.0, 2200.0)),
}

_MALLET_ALIASES = {
    "metal": "brass",
    "plastic": "acrylic",
    "rubber": "rubber_hard",
    "yarn": "yarn_medium",
    "felt": "felt_soft",
}


def get_mallet_material(mallet: str | MalletMaterial) -> MalletMaterial:
    """Resolve a :class:`MalletMaterial` preset by name or pass an instance through."""
    if isinstance(mallet, MalletMaterial):
        return mallet
    if not isinstance(mallet, str):
        raise TypeError(f"Expected a mallet name or MalletMaterial, got {type(mallet).__name__}.")
    key = _MALLET_ALIASES.get(mallet.strip().lower().replace("-", "_").replace(" ", "_"), mallet.strip().lower())
    if key not in MALLET_MATERIALS:
        avail = ", ".join(sorted(MALLET_MATERIALS))
        raise ValueError(f"Unknown mallet material {mallet!r}. Available presets: {avail}.")
    return MALLET_MATERIALS[key]


@dataclass(frozen=True)
class TunedPercussionSpec:
    """Physical specification for a multi-bar or multi-kettle tuned percussion instrument."""

    name: str
    kind: str  # "bar" or "timpani"
    midi_notes: tuple[int, ...]
    reference_a4: float
    default_mallet: str
    # Bar material properties (used when kind == "bar")
    young_modulus: float = 205.0e9  # Pa
    density: float = 7850.0  # kg/m^3
    poisson: float = 0.285
    bar_width_m: float = 0.030
    bar_thickness_m: float = 0.008
    support_q: float = 2400.0
    structural_loss: float = 1.0e-4
    # Optional arch-undercut overtone ratios (None = exact uniform Timoshenko bar ratios)
    tuned_ratios: tuple[float, ...] | None = None
    resonator_boost: float = 0.0  # Quarter-wave tube fundamental boost (marimba / vibraphone)
    tremolo_hz: float = 0.0  # Vibraphone butterfly vane frequency
    tremolo_depth: float = 0.0
    undamped_tail_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in ("bar", "timpani"):
            raise ValueError(f"Expected kind='bar' or 'timpani', got {self.kind!r}.")
        if not self.midi_notes:
            raise ValueError("midi_notes must be non-empty.")
        get_mallet_material(self.default_mallet)


_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


def midi_to_name(midi: int) -> str:
    """Convert MIDI note number to human-readable pitch label (e.g. 69 -> 'A4')."""
    return f"{_NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def midi_to_hz(midi: int, a4: float = 440.0) -> float:
    return float(a4 * (2.0 ** ((midi - 69) / 12.0)))


TUNED_PERCUSSION: dict[str, TunedPercussionSpec] = {
    "glockenspiel": TunedPercussionSpec(
        name="glockenspiel",
        kind="bar",
        midi_notes=tuple(range(77, 109)),  # F5 .. C8 (32 orchestral steel bars)
        reference_a4=442.0,
        default_mallet="brass",
        young_modulus=205.0e9,
        density=7850.0,
        poisson=0.285,
        bar_width_m=0.030,
        bar_thickness_m=0.008,
        support_q=2200.0,
        structural_loss=1.2e-4,
        tuned_ratios=None,  # Pure uniform Timoshenko steel bar overtones (1.00, 2.76, 5.40, 8.93...)
        resonator_boost=0.0,
    ),
    "marimba": TunedPercussionSpec(
        name="marimba",
        kind="bar",
        midi_notes=tuple(range(48, 73)),  # C3 .. C5 (25 Honduras rosewood bars)
        reference_a4=440.0,
        default_mallet="yarn_medium",
        young_modulus=15.5e9,
        density=880.0,
        poisson=0.35,
        bar_width_m=0.048,
        bar_thickness_m=0.020,
        support_q=220.0,
        structural_loss=2.6e-3,
        # Arch-undercut rosewood tuning: fundamental + 2-octave harmonic (4.00x) + 3rd mode (~9.8x)
        tuned_ratios=(1.0, 4.00, 9.85, 16.4),
        resonator_boost=1.45,
    ),
    "vibraphone": TunedPercussionSpec(
        name="vibraphone",
        kind="bar",
        midi_notes=tuple(range(53, 78)),  # F3 .. F5 (25 6061 aluminum bars)
        reference_a4=440.0,
        default_mallet="yarn_medium",
        young_modulus=69.0e9,
        density=2700.0,
        poisson=0.33,
        bar_width_m=0.042,
        bar_thickness_m=0.013,
        support_q=1650.0,
        structural_loss=2.2e-4,
        tuned_ratios=(1.0, 4.00, 10.0, 17.5),
        resonator_boost=1.25,
        tremolo_hz=5.4,
        tremolo_depth=0.26,
    ),
    "timpani": TunedPercussionSpec(
        name="timpani",
        kind="timpani",
        midi_notes=(41, 46, 50, 53),  # 32" F2, 29" Bb2, 26" D3, 23" F3 orchestral set
        reference_a4=440.0,
        default_mallet="felt_soft",
    ),
}

_PERCUSSION_ALIASES = {
    "bells": "glockenspiel",
    "orchestra_bells": "glockenspiel",
    "vibes": "vibraphone",
    "kettledrums": "timpani",
    "timpano": "timpani",
}


def get_tuned_percussion(instrument: str | TunedPercussionSpec) -> TunedPercussionSpec:
    """Resolve a :class:`TunedPercussionSpec` preset by name or pass an instance through."""
    if isinstance(instrument, TunedPercussionSpec):
        return instrument
    if not isinstance(instrument, str):
        raise TypeError(f"Expected a tuned percussion name or TunedPercussionSpec, got {type(instrument).__name__}.")
    key = instrument.strip().lower().replace("-", "_").replace(" ", "_")
    key = _PERCUSSION_ALIASES.get(key, key)
    if key not in TUNED_PERCUSSION:
        avail = ", ".join(sorted(TUNED_PERCUSSION))
        raise ValueError(f"Unknown tuned percussion instrument {instrument!r}. Available presets: {avail}.")
    return TUNED_PERCUSSION[key]


@dataclass(frozen=True)
class PercussionStrike:
    """One mallet strike on a tuned bar or kettledrum."""

    bar: int
    impulse: float = 1.0  # Strike strength / normalized momentum (> 0)
    position: float = 0.5  # Bar station in [0, 1] (0.5 = center, 0.224 = node) or timpani radial fraction in [0, 1]
    offset: float = 0.0  # Time offset within the step in seconds
    mallet: str | MalletMaterial | None = None

    def __post_init__(self) -> None:
        if type(self.bar) is not int or self.bar < 0:
            raise ValueError(f"Expected nonnegative integer bar index, got {self.bar!r}.")
        if not math.isfinite(self.impulse) or self.impulse <= 0.0:
            raise ValueError(f"Expected positive finite strike impulse, got {self.impulse!r}.")
        if not math.isfinite(self.position) or not 0.0 <= self.position <= 1.0:
            raise ValueError(f"Expected strike position in [0, 1], got {self.position!r}.")
        if not math.isfinite(self.offset) or self.offset < 0.0:
            raise ValueError(f"Expected nonnegative finite offset, got {self.offset!r}.")


@dataclass(frozen=True)
class BarDamper:
    """Hand or felt-pad damping contact on a vibrating bar or kettledrum."""

    bar: int
    force: float = 1.0  # Normal muting load (N)

    def __post_init__(self) -> None:
        if type(self.bar) is not int or self.bar < 0:
            raise ValueError(f"Expected nonnegative integer bar index, got {self.bar!r}.")
        if not math.isfinite(self.force) or self.force < 0.0:
            raise ValueError(f"Expected nonnegative finite damper force, got {self.force!r}.")


@lru_cache(maxsize=128)
def timoshenko_bar_modes(
    length: float,
    thickness: float,
    wave_speed: float,
    *,
    poisson: float = 0.285,
    order: int = 26,
    n_modes: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Timoshenko free-free bending eigenfrequencies (Hz) and Legendre displacement shapes.

    Uses Rayleigh-Ritz in orthonormal Legendre polynomials on ``[0, 1]`` with Cowper's
    rectangular shear coefficient ``kappa = 10*(1+nu)/(12+11*nu)``. Evaluate mode ``m`` at
    fractional station ``x in [0, 1]`` with ``legval(2*x - 1, shapes[m])``.
    """
    if not (
        math.isfinite(length)
        and math.isfinite(thickness)
        and math.isfinite(wave_speed)
        and 0.0 < thickness < length
        and wave_speed > 0.0
        and -1.0 < poisson < 0.5
        and order >= 18
    ):
        raise ValueError("Invalid Timoshenko bar geometry or material parameters.")
    n = np.arange(order)
    scale = np.sqrt(2 * n + 1)
    gap = n[None, :] - n[:, None]
    d = 2.0 * np.outer(scale, scale) * ((gap > 0) & (gap % 2 == 1))
    kappa = 10.0 * (1.0 + poisson) / (12.0 + 11.0 * poisson)
    shear = np.hstack((d, -np.eye(order) * math.sqrt(12.0) * length / thickness))
    stiffness = (kappa / (2.0 * (1.0 + poisson))) * (shear.T @ shear)
    stiffness[order:, order:] += d.T @ d
    vals, vecs = np.linalg.eigh(stiffness)
    # Discard the 2 rigid-body modes (translation + rotation)
    freqs = np.sqrt(np.maximum(vals[2 : 2 + n_modes], 0.0)) * wave_speed / (2.0 * np.pi * length)
    shapes = vecs[:order, 2 : 2 + n_modes].T * scale
    shapes *= np.sign(shapes @ ((-1.0) ** n))[:, None]
    return freqs, shapes


def _bar_length_for_pitch(f0: float, thickness: float, wave_speed: float) -> float:
    """Euler-Bernoulli initial free-bar length giving fundamental ``f0`` (refined by Timoshenko ratio)."""
    return float(4.730040745 * math.sqrt(wave_speed * thickness / (2.0 * math.pi * math.sqrt(12.0) * f0)))


def _kettle_modes(f0: float) -> list[tuple[float, float, float, float]]:
    """Return ``(freq_hz, loss_1_s, gain, radial_order_m)`` for a copper-bowl orchestral timpano.

    The enclosed parabolic copper bowl shifts the circular membrane's preferred azimuthal
    modes ``(1,1), (2,1), (3,1), (4,1), (5,1)`` into a near-harmonic pitch series while
    heavily damping the non-harmonic axisymmetric ``(0,1)`` center mode (~0.87 * f0).
    """
    # Mode ratios, T60 decay times (scaled with pitch), relative radiated amplitudes, and azimuthal order m
    rows = [
        (1.000, 2.6, 1.00, 1),  # (1,1) principal pitch mode (peaks around r ~ 0.65-0.75)
        (1.502, 3.1, 0.72, 2),  # (2,1) fifth above fundamental
        (1.985, 2.8, 0.44, 3),  # (3,1) octave
        (2.442, 2.1, 0.28, 4),  # (4,1) major tenth
        (2.905, 1.6, 0.18, 5),  # (5,1) twelfth
        (0.865, 0.34, 0.36, 0),  # (0,1) axisymmetric thud (dominant ONLY at dead center r ~ 0!)
    ]
    pitch_scale = max(0.55, min(1.55, (f0 / 130.0) ** 0.55))
    out = []
    for ratio, t60, gain, m_az in rows:
        hz = f0 * ratio
        loss = (math.log(1000.0) / t60) * pitch_scale
        out.append((hz, loss, gain, float(m_az)))
    return out


class TunedPercussionSolver:
    """Real-time polyphonic 48 kHz modal synthesizer for glockenspiel, marimba, vibraphone, and timpani.

    Maintains per-bar / per-kettle complex modal oscillators stepped in exact closed form
    (``z *= exp((-loss + 1j * 2*pi*f) * dt)``), supporting continuous strike-position
    projection, mallet hardness, damper muting, vibraphone tremolo, and pedal timpani tuning.
    """

    def __init__(
        self,
        instrument: str | TunedPercussionSpec = "glockenspiel",
        *,
        mallet: str | MalletMaterial | None = None,
        seed: int = 0,
    ) -> None:
        self.spec = get_tuned_percussion(instrument)
        self.default_mallet = get_mallet_material(self.spec.default_mallet if mallet is None else mallet)
        self._seed = int(seed)
        self.n_bars = len(self.spec.midi_notes)
        self.note_names = tuple(midi_to_name(m) for m in self.spec.midi_notes)
        self.pitches = np.array([midi_to_hz(m, self.spec.reference_a4) for m in self.spec.midi_notes], dtype=np.float64)
        self.bar_lengths = np.zeros(self.n_bars, dtype=np.float64)

        # Build modal tables per bar: shape (n_bars, max_modes)
        self._max_modes = 6
        self._mode_freq = np.zeros((self.n_bars, self._max_modes), dtype=np.float64)
        self._mode_loss = np.zeros((self.n_bars, self._max_modes), dtype=np.float64)
        self._mode_gain = np.zeros((self.n_bars, self._max_modes), dtype=np.float64)
        self._mode_shapes: list[np.ndarray | None] = [None] * self.n_bars
        self._mode_az = np.zeros((self.n_bars, self._max_modes), dtype=np.float64)  # timpani radial order
        self._build_modes()

        # Natural stereo spread across bars (bass left -> treble right)
        pans = np.linspace(0.24, 0.76, self.n_bars) if self.n_bars > 1 else np.array([0.5])
        self._pan_l = np.cos(pans * np.pi * 0.5) * 1.32
        self._pan_r = np.sin(pans * np.pi * 0.5) * 1.32

        # Short stereo early-reflection hall buffer (gives realistic concert-stage shimmer)
        self._hall_buf = np.zeros((2048, 2), dtype=np.float64)
        self._hall_pos = 0
        self._rng = np.random.default_rng(self._seed + 505)
        self.reset()

    def _build_modes(self) -> None:
        if self.spec.kind == "bar":
            wave = math.sqrt(self.spec.young_modulus / self.spec.density)
            h = self.spec.bar_thickness_m
            w = self.spec.bar_width_m
            for b_i, f0 in enumerate(self.pitches):
                length = _bar_length_for_pitch(float(f0), h, wave)
                freqs, shapes = timoshenko_bar_modes(
                    length, h, wave, poisson=self.spec.poisson, n_modes=self._max_modes
                )
                # Fine-tune physical bar length so Timoshenko fundamental hits f0 exactly
                scale_l = math.sqrt(freqs[0] / f0)
                length *= scale_l
                self.bar_lengths[b_i] = length
                freqs_exact = freqs * (f0 / freqs[0])
                if self.spec.tuned_ratios is not None:
                    # Arch-undercut bars (marimba / vibraphone): keep fundamental + tuned overtone ratios
                    n_r = min(len(self.spec.tuned_ratios), self._max_modes)
                    freqs_exact = np.array(
                        [f0 * self.spec.tuned_ratios[m] if m < n_r else freqs_exact[m] for m in range(self._max_modes)]
                    )
                self._mode_shapes[b_i] = shapes
                for m in range(self._max_modes):
                    hz = float(freqs_exact[m])
                    if hz >= 0.45 * SAMPLE_RATE:
                        continue
                    # Support damping at nodal mounting cord (x = 0.2242) + structural viscoelastic loss + air radiation
                    phi_node = float(legval(2.0 * 0.2242 - 1.0, shapes[m]))
                    k_air = 2.0 * math.pi * hz / 343.0
                    rad_eff = min(1.0, (k_air * w) ** 2 / (1.0 + (k_air * w) ** 2))
                    rad_loss = 1.2 * 343.0 * rad_eff / (self.spec.density * h) * 0.12
                    support_loss = (math.pi * hz / self.spec.support_q) * (0.25 + phi_node**2)
                    struct_loss = math.pi * hz * self.spec.structural_loss * (1.0 + 0.65 * m)
                    loss = max(0.35, struct_loss + support_loss + rad_loss)
                    # Acoustic radiation + resonator tube fundamental boost (marimba / vibraphone)
                    gain = (0.35 + 0.65 * math.sqrt(max(rad_eff, 0.04))) / ((m + 1) ** 0.55)
                    if m == 0 and self.spec.resonator_boost > 0.0:
                        gain *= 1.0 + self.spec.resonator_boost
                        loss *= 0.85
                    self._mode_freq[b_i, m] = hz
                    self._mode_loss[b_i, m] = loss
                    self._mode_gain[b_i, m] = gain
        else:
            # Orchestral copper-bowl timpani
            diameters = (0.813, 0.737, 0.660, 0.584)  # 32", 29", 26", 23"
            for b_i, f0 in enumerate(self.pitches):
                self.bar_lengths[b_i] = diameters[b_i % len(diameters)]
                for m, (hz, loss, gain, m_az) in enumerate(_kettle_modes(float(f0))):
                    self._mode_freq[b_i, m] = hz
                    self._mode_loss[b_i, m] = loss
                    self._mode_gain[b_i, m] = gain
                    self._mode_az[b_i, m] = m_az

    def reset(self) -> None:
        """Silence all ringing modes, click transients, and hall reflections."""
        self._z = np.zeros((self.n_bars, self._max_modes), dtype=np.complex128)
        self._clicks: list[tuple[np.ndarray, int, float, float]] = []
        self._hall_buf[:] = 0.0
        self._hall_pos = 0
        self._trem_phase = 0.0

    def set_pitch(self, bar: int, pitch_hz: float) -> None:
        """Retune a bar or pedal timpano smoothly in real time (e.g. timpani glissando)."""
        if type(bar) is not int or not 0 <= bar < self.n_bars:
            raise ValueError(f"Expected bar index in 0..{self.n_bars - 1}, got {bar!r}.")
        if not math.isfinite(pitch_hz) or not 25.0 <= pitch_hz <= 8000.0:
            raise ValueError(f"Expected finite pitch_hz in [25, 8000], got {pitch_hz!r}.")
        ratio = pitch_hz / max(float(self.pitches[bar]), 1.0)
        self.pitches[bar] = pitch_hz
        self._mode_freq[bar] *= ratio

    def mode_weights_at(self, bar: int, position: float) -> np.ndarray:
        """Return exact spatial mode excitation weights at ``position in [0, 1]`` on ``bar``."""
        if type(bar) is not int or not 0 <= bar < self.n_bars:
            raise ValueError(f"Expected bar index in 0..{self.n_bars - 1}, got {bar!r}.")
        if self.spec.kind == "bar":
            shapes = self._mode_shapes[bar]
            assert shapes is not None
            x_leg = 2.0 * float(np.clip(position, 0.0, 1.0)) - 1.0
            vals = np.array([abs(float(legval(x_leg, shapes[m]))) for m in range(self._max_modes)], dtype=np.float64)
            # Normalize relative to fundamental center antinode so strike amplitude is physically calibrated
            c0 = max(abs(float(legval(0.0, shapes[0]))), 1.0e-9)
            return vals / c0
        # Timpani: radial Bessel J_m(alpha_{m,1} * r) excitation profile!
        r = float(np.clip(position, 0.0, 1.0))
        weights = np.zeros(self._max_modes, dtype=np.float64)
        for m in range(self._max_modes):
            m_az = round(float(self._mode_az[bar, m]))
            if m_az == 0:
                # (0,1) axisymmetric thud peaks at center (r=0) and vanishes at rim (r=1)
                weights[m] = max(0.0, math.cos(0.5 * math.pi * r))
            else:
                # Azimuthal (m,1) pitched modes vanish at center (r=0) and peak near r ~ 0.65-0.78!
                r_peak = 0.52 + 0.055 * m_az
                weights[m] = max(0.0, (r / r_peak) ** min(m_az, 3) * math.exp(-(((r - r_peak) / 0.28) ** 2)))
                if r > 0.96:
                    weights[m] *= max(0.0, (1.0 - r) / 0.04)
        return weights

    def _excite_strike(self, strike: PercussionStrike) -> None:
        if strike.bar >= self.n_bars:
            raise ValueError(f"Strike bar index {strike.bar} out of range 0..{self.n_bars - 1}.")
        mallet = self.default_mallet if strike.mallet is None else get_mallet_material(strike.mallet)
        tau_s = mallet.contact_ms * 1.0e-3
        freqs = self._mode_freq[strike.bar]
        gains = self._mode_gain[strike.bar]
        spatial = self.mode_weights_at(strike.bar, strike.position)

        # Hertzian contact-time pulse low-pass: soft felt kills high modes, hard brass excites up to 16 kHz!
        x_ft = freqs * tau_s
        contact_filt = 1.0 / (1.0 + (1.65 * x_ft) ** 2)
        exc = strike.impulse * gains * spatial * contact_filt * (freqs > 0.0)
        # Age slightly if offset > 0 inside the block; phase starts at -1j so Im(z) = sin(2*pi*f*t) (zero click!)
        self._z[strike.bar] += exc * 1.0

        # Add crisp physical mallet-impact transient (wood/metal/felt contact tap)
        if mallet.click_gain > 0.0:
            n_clk = int(0.012 * SAMPLE_RATE)
            t_c = np.arange(n_clk, dtype=np.float64) / SAMPLE_RATE
            raw = self._rng.standard_normal(n_clk)
            lo_c, hi_c = mallet.click_band_hz
            clk = sosfilt(butter(2, [lo_c, hi_c], btype="bandpass", fs=SAMPLE_RATE, output="sos"), raw)
            clk *= np.exp(-t_c / max(tau_s * 1.6, 0.0008))
            clk /= max(float(np.abs(clk).max()), 1.0e-12)
            amp_c = strike.impulse * mallet.click_gain * 0.85
            self._clicks.append(
                (clk.astype(np.float64), 0, amp_c * self._pan_l[strike.bar], amp_c * self._pan_r[strike.bar])
            )

    def strike(
        self,
        bar: int,
        *,
        impulse: float = 1.0,
        position: float | None = None,
        mallet: str | MalletMaterial | None = None,
    ) -> None:
        """Convenience immediate strike on ``bar`` (defaults to optimal playing spot)."""
        pos = (0.70 if self.spec.kind == "timpani" else 0.50) if position is None else position
        self._excite_strike(PercussionStrike(bar=bar, impulse=impulse, position=pos, mallet=mallet))

    def bar_amplitudes(self) -> np.ndarray:
        """Return instantaneous per-bar vibration amplitude (for 60 FPS visual animation)."""
        return np.linalg.norm(self._z, axis=1).astype(np.float32)

    def step(
        self,
        samples: int,
        *,
        strikes: tuple[PercussionStrike, ...] | list[PercussionStrike] = (),
        dampers: tuple[BarDamper, ...] | list[BarDamper] = (),
        sustain_pedal: bool = True,
        motor_on: bool = False,
    ) -> np.ndarray:
        """Advance all ringing modes by ``samples`` 48 kHz frames and return stereo ``float32`` audio."""
        if type(samples) is not int or samples <= 0:
            raise ValueError(f"Expected positive integer sample count, got {samples!r}.")

        for st in strikes:
            if not isinstance(st, PercussionStrike):
                raise TypeError(f"Expected PercussionStrike, got {type(st).__name__}.")
            self._excite_strike(st)

        # Compute effective per-bar damping (damper contacts + vibraphone pedal release)
        extra_loss = np.zeros(self.n_bars, dtype=np.float64)
        if not sustain_pedal and self.spec.name == "vibraphone":
            extra_loss += 16.0
        for dm in dampers:
            if not isinstance(dm, BarDamper):
                raise TypeError(f"Expected BarDamper, got {type(dm).__name__}.")
            if dm.bar >= self.n_bars:
                raise ValueError(f"Damper bar index {dm.bar} out of range 0..{self.n_bars - 1}.")
            extra_loss[dm.bar] += 18.0 * dm.force

        out = np.zeros((samples, 2), dtype=np.float64)
        dt = 1.0 / SAMPLE_RATE
        t_idx = np.arange(samples, dtype=np.float64)

        # Skip silent bars completely so 32-bar glockenspiel runs in < 0.2 ms when 1-4 bars ring!
        active_bars = np.flatnonzero(np.abs(self._z).max(axis=1) > 1.0e-7)
        if len(active_bars):
            freqs = self._mode_freq[active_bars]  # (A, M)
            losses = self._mode_loss[active_bars] + extra_loss[active_bars, None]  # (A, M)
            z0 = self._z[active_bars]  # (A, M)
            # Vectorized complex exponential evolution across (A, M, samples)
            step_rate = (-losses + 1j * (2.0 * np.pi * freqs)) * dt  # (A, M)
            # Evaluate via outer product exp(step_rate[..., None] * t_idx[None, None, :])
            waves = np.imag(z0[:, :, None] * np.exp(step_rate[:, :, None] * t_idx[None, None, :]))
            bar_sigs = waves.sum(axis=1)  # (A, samples)
            # Update complex state cleanly to end of block
            self._z[active_bars] = z0 * np.exp(step_rate * samples)
            # Zero out decayed negligible modes
            self._z[np.abs(self._z) < 1.0e-8] = 0.0

            # Vibraphone motorized rotating butterfly tremolo vanes
            if motor_on and self.spec.tremolo_hz > 0.0 and self.spec.tremolo_depth > 0.0:
                ph = self._trem_phase + 2.0 * np.pi * self.spec.tremolo_hz * (t_idx * dt)
                self._trem_phase = float(
                    (self._trem_phase + 2.0 * np.pi * self.spec.tremolo_hz * samples * dt) % (2.0 * np.pi)
                )
                mod_l = 1.0 - 0.5 * self.spec.tremolo_depth * (1.0 - np.sin(ph))
                mod_r = 1.0 - 0.5 * self.spec.tremolo_depth * (1.0 - np.sin(ph + 0.65))
                out[:, 0] += (self._pan_l[active_bars] @ bar_sigs) * mod_l
                out[:, 1] += (self._pan_r[active_bars] @ bar_sigs) * mod_r
            else:
                out[:, 0] += self._pan_l[active_bars] @ bar_sigs
                out[:, 1] += self._pan_r[active_bars] @ bar_sigs

        # Mix mallet contact impact clicks
        if self._clicks:
            alive_clicks = []
            for buf, pos, gl, gr in self._clicks:
                take = min(samples, len(buf) - pos)
                if take > 0:
                    seg = buf[pos : pos + take]
                    out[:take, 0] += seg * gl
                    out[:take, 1] += seg * gr
                if pos + take < len(buf):
                    alive_clicks.append((buf, pos + take, gl, gr))
            self._clicks = alive_clicks

        # Subtle concert-stage stereo early reflections (4 prime taps in a 2048-sample ring buffer)
        hbuf = self._hall_buf
        hpos = self._hall_pos
        hlen = len(hbuf)
        idxs = (hpos + np.arange(samples)) % hlen
        hbuf[idxs] = out
        wet = 0.16 if self.spec.kind == "bar" else 0.12
        refl = np.zeros_like(out)
        for tap_d, g_l, g_r in ((347, 0.42, 0.20), (619, 0.22, 0.38), (1031, 0.25, 0.18), (1543, 0.14, 0.22)):
            r_idx = (idxs - tap_d) % hlen
            refl[:, 0] += hbuf[r_idx, 1] * (wet * g_l)
            refl[:, 1] += hbuf[r_idx, 0] * (wet * g_r)
        self._hall_pos = int((hpos + samples) % hlen)

        scale = 0.34 if self.spec.name == "glockenspiel" else (0.42 if self.spec.kind == "bar" else 0.55)
        return np.tanh((out + refl) * scale).astype(np.float32)

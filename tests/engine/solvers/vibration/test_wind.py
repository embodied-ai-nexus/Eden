"""Tests for woodwind/brass physical waveguide solver and two-way MACGrid aero coupling."""

import numpy as np
import pytest

from eden.engine.couplers import AeroWindCoupler
from eden.engine.solvers.vibration import (
    SAMPLE_RATE,
    WIND_INSTRUMENTS,
    AeroFlowState,
    WindInstrumentSolver,
    get_wind_spec,
)


def _peak_and_harmonics(audio: np.ndarray, f_ref: float) -> tuple[float, float, float, float, float]:
    mono = audio[len(audio) // 3 :, 0].astype(np.float64)
    w = np.hanning(len(mono))
    spec = np.abs(np.fft.rfft(mono * w))
    freqs = np.fft.rfftfreq(len(mono), 1.0 / SAMPLE_RATE)
    lo = int(np.searchsorted(freqs, 55.0))
    f_pk = float(freqs[lo + int(np.argmax(spec[lo:]))])
    centroid = float(np.sum(freqs[lo:] * spec[lo:]) / max(float(np.sum(spec[lo:])), 1.0e-12))

    def band(f: float) -> float:
        idx = round(f * len(mono) / SAMPLE_RATE)
        sl = spec[max(1, idx - 4) : min(len(spec), idx + 5)]
        return float(np.max(sl)) if len(sl) else 0.0

    h1 = max(band(f_ref), 1.0e-12)
    return f_pk, band(2.0 * f_ref) / h1, band(3.0 * f_ref) / h1, float(np.sqrt(np.mean(mono * mono))), centroid


def test_presets_and_validation():
    assert set(WIND_INSTRUMENTS) == {"flute", "clarinet", "oboe", "trumpet", "french_horn", "trombone"}
    assert get_wind_spec("flute").exciter == "jet"
    with pytest.raises(ValueError, match="Unknown wind/brass preset"):
        get_wind_spec("bagpipes")
    with pytest.raises(ValueError, match="air_density"):
        AeroFlowState(air_density=0.0)
    with pytest.raises(ValueError, match="speed_of_sound"):
        AeroFlowState(speed_of_sound=50.0)

    s = WindInstrumentSolver("trumpet", use_quadrants=False)
    with pytest.raises(ValueError, match="positive integer"):
        s.step(0)
    with pytest.raises(ValueError, match="pitch_hz"):
        s.set_pitch(10.0)
    with pytest.raises(ValueError, match="slide"):
        s.set_slide(9.0)


@pytest.mark.parametrize("name", ("flute", "clarinet", "oboe", "trumpet", "french_horn", "trombone"))
def test_all_six_instruments_tune_and_match_numpy_parity(name: str):
    sq = WindInstrumentSolver(name, use_quadrants=True)
    sn = WindInstrumentSolver(name, use_quadrants=False)
    u = sq.spec.nominal_jet_speed
    aq = np.concatenate([sq.step(1024, jet_speed=u) for _ in range(18)])
    an = np.concatenate([sn.step(1024, jet_speed=u) for _ in range(18)])

    assert aq.shape == (18 * 1024, 2)
    assert aq.dtype == np.float32
    assert np.isfinite(aq).all()
    assert float(np.max(np.abs(aq - an))) < 1.0e-5

    f_pk, _, _, rms, _ = _peak_and_harmonics(aq, sq.spec.default_pitch_hz)
    assert rms > 0.04
    assert abs(f_pk - sq.spec.default_pitch_hz) / sq.spec.default_pitch_hz < 0.035


def test_clarinet_odd_harmonics_vs_oboe_conical_all_harmonics():
    cl = WindInstrumentSolver("clarinet", use_quadrants=False)
    cl.set_pitch(293.66)
    a_cl = np.concatenate([cl.step(1024, jet_speed=14.0) for _ in range(20)])
    f_cl, h2_cl, h3_cl, _, _ = _peak_and_harmonics(a_cl, 293.66)
    assert abs(f_cl - 293.66) / 293.66 < 0.03
    # Closed-open cylindrical clarinet suppresses even harmonics strongly relative to odd 3rd
    assert h3_cl > 5.0 * max(h2_cl, 1.0e-4)

    ob = WindInstrumentSolver("oboe", use_quadrants=False)
    ob.set_pitch(440.0)
    a_ob = np.concatenate([ob.step(1024, jet_speed=18.0) for _ in range(20)])
    f_ob, h2_ob, _, _, _ = _peak_and_harmonics(a_ob, 440.0)
    assert abs(f_ob - 440.0) / 440.0 < 0.03
    # Conical double-reed oboe has prominent 2nd harmonic unlike cylindrical clarinet
    assert h2_ob > 4.0 * max(h2_cl, 1.0e-4)


def test_flute_jet_velocity_overblows_to_second_octave():
    fl = WindInstrumentSolver("flute", use_quadrants=False)
    fl.set_pitch(440.0)
    a_low = np.concatenate([fl.step(1024, jet_speed=16.0) for _ in range(18)])
    f_low, _, _, _, _ = _peak_and_harmonics(a_low, 440.0)

    fl.reset()
    fl.set_pitch(440.0)
    a_high = np.concatenate([fl.step(1024, jet_speed=34.0) for _ in range(18)])
    f_high, _, _, _, _ = _peak_and_harmonics(a_high, 880.0)

    assert abs(f_low - 440.0) / 440.0 < 0.03
    assert abs(f_high / f_low - 2.0) < 0.05


def test_brass_valves_slide_hand_stop_and_fortissimo_brassiness():
    # Fortissimo nonlinear wave steepening raises trumpet spectral centroid sharply
    tr = WindInstrumentSolver("trumpet", use_quadrants=False)
    tr.set_pitch(466.16)
    a_pp = np.concatenate([tr.step(1024, jet_speed=14.0) for _ in range(18)])
    tr.reset()
    tr.set_pitch(466.16)
    a_ff = np.concatenate([tr.step(1024, jet_speed=30.0) for _ in range(18)])
    _, _, _, _, c_pp = _peak_and_harmonics(a_pp, 466.16)
    _, _, _, _, c_ff = _peak_and_harmonics(a_ff, 466.16)
    assert c_ff > 1.45 * c_pp

    # Valve 1 lowers trumpet pitch by 2 semitones
    f_open = tr.set_valves(False, False, False, partial=4)
    f_v1 = tr.set_valves(True, False, False, partial=4)
    assert abs(f_v1 / f_open - 2.0 ** (-2.0 / 12.0)) < 1.0e-6

    # Continuous trombone slide from position 1 (0 st) to position 6 (-5 st)
    tb = WindInstrumentSolver("trombone", use_quadrants=False)
    f_pos1 = tb.set_slide(0.0, partial=4)
    f_pos6 = tb.set_slide(5.0, partial=4)
    assert abs(f_pos6 / f_pos1 - 2.0 ** (-5.0 / 12.0)) < 1.0e-6
    a_pos6 = np.concatenate([tb.step(1024, jet_speed=21.0) for _ in range(20)])
    f_meas, _, _, _, _ = _peak_and_harmonics(a_pos6, f_pos6)
    assert abs(f_meas - f_pos6) / f_pos6 < 0.04

    # French horn hand-stopping shifts pitch +1 semitone
    fh = WindInstrumentSolver("french_horn", use_quadrants=False)
    f_nat = fh.set_valves(False, False, False, partial=4)
    fh.set_hand_stop(True)
    assert abs(fh.pitch_hz / f_nat - 2.0 ** (1.0 / 12.0)) < 1.0e-6


def test_aero_wind_coupler_two_way_macgrid_jet_crosswind_and_bell_plume():
    """Verify genuine two-way coupling between Eden's 3D MACGrid aero solver and WindInstrumentSolver."""
    solver = WindInstrumentSolver("flute", use_quadrants=False)
    solver.set_pitch(523.25)
    coupler = AeroWindCoupler(
        solver,
        mouthpiece_pos=(-0.22, 0.0, 0.0),
        mouthpiece_dir=(1.0, 0.0, 0.0),
        bell_pos=(0.24, 0.0, 0.0),
        bell_dir=(1.0, 0.0, 0.0),
        dt=1.0 / 60.0,
        spacing=0.05,
        margin=0.25,
    )

    # 1. With zero blowing jet, MACGrid is still and flute is silent
    a_idle = np.concatenate([coupler.step() for _ in range(6)])
    assert coupler.last_flow.jet_speed < 1.0e-3
    assert float(np.sqrt(np.mean(a_idle * a_idle))) < 1.0e-4

    # 2. Turning on the mouth AirSource(kind="jet") drives 3D MACGrid flow -> self-oscillates flute!
    coupler.set_mouth_jet(18.0)
    chunks = [coupler.step() for _ in range(24)]
    a_play = np.concatenate(chunks)
    assert coupler.last_flow.jet_speed > 8.0
    f_pk, _, _, rms, _ = _peak_and_harmonics(a_play, 523.25)
    assert rms > 0.04
    assert abs(f_pk - 523.25) / 523.25 < 0.05

    # 3. Backward coupling: radiated bell exhaust launches a real 3D airflow plume downstream of the bell!
    bell_probe = np.array([[0.32, 0.0, 0.0]], dtype=float)
    u_bell = coupler.sample_flow_vectors(bell_probe)[0]
    assert u_bell[0] > 0.4, f"Expected measurable +X exhaust plume downstream of bell, got {u_bell}"

    # 4. Real 3D crosswind fan across embouchure adds cross_speed and vorticity in MACGrid
    vort_before = coupler.last_flow.vorticity
    coupler.set_crosswind(9.0, direction=(0.0, 1.0, 0.0))
    for _ in range(8):
        coupler.step()
    assert coupler.last_flow.cross_speed > 1.0
    assert coupler.last_flow.vorticity > vort_before * 0.5 + 1.0

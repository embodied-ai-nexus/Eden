"""Physics and coupler tests for bowed strings (violin, viola, cello, double bass)."""

import math

import numpy as np
import pytest

import eden as en
from eden.engine.couplers.acoustics import BowedCoupler
from eden.engine.solvers.vibration import (
    BOWED_INSTRUMENTS,
    SAMPLE_RATE,
    BowContact,
    BowedStringSolver,
    FingerContact,
    get_bowed_instrument,
)


def _peak_hz(sig: np.ndarray, f_lo: float, f_hi: float) -> float:
    win = np.hanning(len(sig))
    freqs = np.fft.rfftfreq(len(sig), 1.0 / SAMPLE_RATE)
    mag = np.abs(np.fft.rfft(sig * win))
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    return float(freqs[mask][int(np.argmax(mag[mask]))])


def _spectral_centroid(sig: np.ndarray) -> float:
    freqs = np.fft.rfftfreq(len(sig), 1.0 / SAMPLE_RATE)
    pw = np.abs(np.fft.rfft(sig)) ** 2
    return float((freqs * pw).sum() / max(float(pw.sum()), 1.0e-12))


@pytest.fixture(scope="module", autouse=True)
def _init_genesis_cpu():
    import genesis as gs

    if not getattr(gs, "_initialized", False):
        en.init(backend=gs.cpu)


def test_presets_and_validation():
    """All four bowed instrument presets resolve cleanly and reject bad contacts upfront."""
    assert set(BOWED_INSTRUMENTS) == {"violin", "viola", "cello", "double_bass"}
    assert get_bowed_instrument("fiddle") is BOWED_INSTRUMENTS["violin"]
    assert get_bowed_instrument("contrabass") is BOWED_INSTRUMENTS["double_bass"]

    with pytest.raises(ValueError, match="Available presets"):
        get_bowed_instrument("kazoo")
    with pytest.raises(ValueError, match="radiation"):
        BowedStringSolver("violin", radiation="speaker")
    with pytest.raises(ValueError, match="string index"):
        BowContact(4, 0.2, 0.5, 0.03)
    with pytest.raises(ValueError, match="nonnegative"):
        BowContact(0, 0.2, -0.1, 0.03)
    with pytest.raises(ValueError, match="positive"):
        FingerContact(0, 0.0, 2.0)

    solver = BowedStringSolver("violin", use_quadrants=False)
    with pytest.raises(ValueError, match="exceeds string"):
        solver.step(128, bow_contacts=[BowContact(0, 0.2, 0.5, 0.99)])
    with pytest.raises(ValueError, match="exceeds string"):
        solver.step(128, finger_contacts=[FingerContact(0, 0.99, 2.0)])


@pytest.mark.parametrize("instrument", ("violin", "cello"))
def test_helmholtz_fundamental_pitch(instrument: str):
    """Bowing each open string self-sustains Helmholtz motion at the exact target pitch."""
    solver = BowedStringSolver(instrument, radiation="corpus", seed=3)
    fb = 0.45 if instrument == "violin" else 1.25
    vb = 0.24 if instrument == "violin" else 0.20
    for s_idx, st in enumerate(solver.spec.strings):
        solver.reset()
        xb = st.length * 0.105
        blocks = [solver.step(1024, bow_contacts=[BowContact(s_idx, vb, fb, xb)]) for _ in range(28)]
        sig = np.vstack(blocks)[int(0.18 * SAMPLE_RATE) :, 0]
        assert np.isfinite(sig).all()
        assert float(np.sqrt(np.mean(sig**2))) > 0.05
        f_meas = _peak_hz(sig, st.pitch * 0.75, st.pitch * 1.25)
        cents = abs(1200.0 * math.log2(f_meas / st.pitch))
        assert cents < 35.0, (
            f"{instrument} {st.name}: target={st.pitch:.2f} Hz, got {f_meas:.2f} Hz ({cents:.1f} cents)"
        )


def test_finger_stopping_and_sul_ponticello_timbre():
    """Finger stopping raises pitch accurately, and bowing near the bridge brightens timbre."""
    solver = BowedStringSolver("violin", radiation="corpus", seed=11)
    L = solver.spec.scale_length
    a4 = solver.spec.strings[2].pitch  # 440 Hz

    # Stop A4 string +5 semitones (D5 ~ 587.33 Hz)
    x_nut = L * (1.0 - 2.0 ** (-5.0 / 12.0))
    blocks = [
        solver.step(
            1024,
            bow_contacts=[BowContact(2, 0.24, 0.45, 0.036)],
            finger_contacts=[FingerContact(2, x_nut, 3.0)],
        )
        for _ in range(26)
    ]
    sig_stop = np.vstack(blocks)[int(0.16 * SAMPLE_RATE) :, 0]
    f_target = a4 * (2.0 ** (5.0 / 12.0))
    f_stop = _peak_hz(sig_stop, f_target * 0.85, f_target * 1.15)
    assert abs(1200.0 * math.log2(f_stop / f_target)) < 35.0

    # Compare sul ponticello (18 mm from bridge) vs sul tasto (72 mm, over fingerboard) inside Schelleng window
    solver.reset()
    pont = np.vstack([solver.step(1024, bow_contacts=[BowContact(0, 0.24, 0.45, 0.018)]) for _ in range(22)])[
        int(0.15 * SAMPLE_RATE) :, 0
    ]
    solver.reset()
    tasto = np.vstack([solver.step(1024, bow_contacts=[BowContact(0, 0.24, 0.22, 0.072)]) for _ in range(22)])[
        int(0.15 * SAMPLE_RATE) :, 0
    ]
    assert _spectral_centroid(pont) > _spectral_centroid(tasto) * 1.5


def test_pizzicato_silence_and_quadrants_parity():
    """Zero bow stays silent, pizzicato rings cleanly, and Quadrants matches NumPy reference."""
    s_np = BowedStringSolver("violin", radiation="corpus", seed=7, use_quadrants=False)
    quiet = s_np.step(512)
    assert quiet.shape == (512, 2) and float(np.abs(quiet).max()) == 0.0

    # Pizzicato pluck rings and excites string_profile
    s_np.pluck(1, fraction=0.25, velocity=0.4)
    plucked = np.vstack([s_np.step(512) for _ in range(10)])
    assert float(np.sqrt(np.mean(plucked**2))) > 0.01
    prof = s_np.string_profile(1, n_points=33)
    assert prof.shape == (33,) and prof[0] == 0.0 and prof[-1] == 0.0

    # Quadrants vs NumPy numerical parity (if Quadrants runtime is active in this process)
    s_qd = BowedStringSolver("violin", radiation="corpus", seed=7, use_quadrants=True)
    if s_qd._should_use_quadrants():
        s_ref = BowedStringSolver("violin", radiation="corpus", seed=7, use_quadrants=False)
        bc = [BowContact(2, 0.25, 0.45, 0.036)]
        fc = [FingerContact(2, 0.06, 2.5)]
        out_qd = s_qd.step(512, bow_contacts=bc, finger_contacts=fc)
        out_ref = s_ref.step(512, bow_contacts=bc, finger_contacts=fc)
        np.testing.assert_allclose(out_qd, out_ref, rtol=1e-6, atol=1e-6)


def test_bowed_coupler_genesis_scene():
    """BowedCoupler reads a moving Genesis rigid bow link and excites sustained violin audio."""
    import genesis as gs

    if not getattr(gs, "_initialized", False):
        en.init(backend=gs.cpu)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 120.0, substeps=1, gravity=(0.0, 0.0, 0.0)),
        show_viewer=False,
    )
    body = scene.add_entity(gs.morphs.Box(size=(0.35, 0.20, 0.04), pos=(0.0, 0.0, 0.5), fixed=True))
    bow = scene.add_entity(gs.morphs.Box(size=(0.01, 0.64, 0.01), pos=(-0.12, 0.0, 0.525), fixed=False))
    scene.build()
    try:
        solver = BowedStringSolver("violin", radiation="corpus", seed=5)
        L = solver.spec.scale_length
        # Four parallel strings on top of the violin body (+Z = 0.025 in body local frame)
        endpoints = np.zeros((4, 2, 3), dtype=float)
        for i in range(4):
            y_off = (i - 1.5) * 0.010
            endpoints[i, 0] = [-L * 0.5, y_off, 0.025]  # bridge
            endpoints[i, 1] = [L * 0.5, y_off, 0.025]  # nut
        coupler = BowedCoupler(solver, body.links[0], endpoints)

        # Draw the bow across the A4 string at +0.25 m/s along +Y with 1.5 mm penetration
        bow.set_pos(np.array([-L * 0.5 + 0.036, 0.0, 0.525 + 0.0045]))
        bow.set_dofs_velocity(np.array([0.0, 0.25, 0.0, 0.0, 0.0, 0.0]))
        blocks = []
        for _ in range(30):
            scene.step()
            # Keep bow pressed at steady height & speed across the string for test determinism
            bow.set_dofs_velocity(np.array([0.0, 0.25, 0.0, 0.0, 0.0, 0.0]))
            blocks.append(coupler.step(bow.links[0]))
        assert len(coupler.last_bow_contacts) > 0
        audio = np.vstack(blocks)
        assert audio.shape == (30 * 400, 2) and np.isfinite(audio).all()
        assert float(np.sqrt(np.mean(audio**2))) > 0.02
    finally:
        scene.destroy()

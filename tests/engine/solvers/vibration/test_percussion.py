"""Physics and coupler tests for tuned percussion (glockenspiel, marimba, vibraphone, timpani)."""

import math

import numpy as np
import pytest

import eden as en
from eden.engine.couplers.acoustics import TunedPercussionCoupler
from eden.engine.solvers.vibration import (
    MALLET_MATERIALS,
    SAMPLE_RATE,
    TUNED_PERCUSSION,
    BarDamper,
    PercussionStrike,
    TunedPercussionSolver,
    get_mallet_material,
    get_tuned_percussion,
    timoshenko_bar_modes,
)


def _peak_hz(sig: np.ndarray, f_lo: float, f_hi: float) -> float:
    win = np.hanning(len(sig))
    freqs = np.fft.rfftfreq(len(sig), 1.0 / SAMPLE_RATE)
    mag = np.abs(np.fft.rfft(sig * win))
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    return float(freqs[mask][int(np.argmax(mag[mask]))])


def _centroid(sig: np.ndarray) -> float:
    freqs = np.fft.rfftfreq(len(sig), 1.0 / SAMPLE_RATE)
    pw = np.abs(np.fft.rfft(sig)) ** 2
    return float((freqs * pw).sum() / max(float(pw.sum()), 1.0e-12))


def test_presets_timoshenko_ratios_and_validation():
    """Tuned percussion presets, Timoshenko free-bar ratios, and input validation work cleanly."""
    assert set(TUNED_PERCUSSION) == {"glockenspiel", "marimba", "vibraphone", "timpani"}
    assert set(MALLET_MATERIALS) >= {"brass", "acrylic", "rubber_hard", "yarn_medium", "felt_soft"}
    assert get_tuned_percussion("bells") is TUNED_PERCUSSION["glockenspiel"]
    assert get_tuned_percussion("vibes") is TUNED_PERCUSSION["vibraphone"]
    assert get_mallet_material("metal") is MALLET_MATERIALS["brass"]

    # Thin uniform steel free-free bar matches analytical Euler-Bernoulli ratio f2/f1 ~ 2.756
    freqs, shapes = timoshenko_bar_modes(0.24, 0.004, 5100.0)
    assert freqs[1] / freqs[0] == pytest.approx(2.756, rel=0.02)
    assert shapes.shape[0] == 6

    with pytest.raises(ValueError, match="Available presets"):
        get_tuned_percussion("cowbell")
    with pytest.raises(ValueError, match="Available presets"):
        get_mallet_material("marshmallow")
    with pytest.raises(ValueError, match="positive"):
        PercussionStrike(bar=0, impulse=0.0)
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        PercussionStrike(bar=0, impulse=1.0, position=1.5)


@pytest.mark.parametrize("instrument", ("glockenspiel", "marimba", "vibraphone", "timpani"))
def test_pitched_fundamentals_and_mallet_hardness(instrument: str):
    """Struck bars/kettles ring at their exact fundamental pitch, and harder mallets sound brighter."""
    solver = TunedPercussionSolver(instrument, seed=1)
    bar = min(7, solver.n_bars - 1)
    target = float(solver.pitches[bar])
    solver.strike(bar, impulse=1.0)
    audio = solver.step(int(0.45 * SAMPLE_RATE))
    assert audio.shape == (int(0.45 * SAMPLE_RATE), 2) and np.isfinite(audio).all()
    f_meas = _peak_hz(audio.mean(1), target * 0.75, target * 1.25)
    assert abs(1200.0 * math.log2(f_meas / target)) < 25.0

    # Hard brass mallet excites brighter attack & upper harmonics than soft felt mallet
    solver.reset()
    solver.strike(bar, impulse=1.0, mallet="brass")
    bright = solver.step(int(0.06 * SAMPLE_RATE)).mean(1)
    solver.reset()
    solver.strike(bar, impulse=1.0, mallet="felt_soft")
    warm = solver.step(int(0.06 * SAMPLE_RATE)).mean(1)
    assert _centroid(bright) > _centroid(warm) * 1.12


def test_bar_strike_position_node_vs_center_and_damping():
    """Striking a bar's nodal mounting cord suppresses the fundamental, and dampers silence ringing."""
    g = TunedPercussionSolver("glockenspiel", seed=2)
    w_center = g.mode_weights_at(4, 0.50)
    w_node = g.mode_weights_at(4, 0.2242)
    w_end = g.mode_weights_at(4, 0.05)
    # Center strongly excites mode 0 (fundamental), nodal point kills mode 0, end excites asymmetric mode 1!
    assert w_center[0] > 0.95
    assert w_node[0] < 0.05
    assert w_end[1] > w_center[1] * 10.0

    # Vibraphone damper/pedal release damps ringing rapidly
    v = TunedPercussionSolver("vibraphone", seed=3)
    v.strike(5, impulse=1.0)
    ring_open = v.step(int(0.35 * SAMPLE_RATE), sustain_pedal=True)
    v.reset()
    v.strike(5, impulse=1.0)
    ring_muted = v.step(int(0.35 * SAMPLE_RATE), dampers=[BarDamper(5, force=2.0)], sustain_pedal=False)
    rms_open = float(np.sqrt(np.mean(ring_open[-4800:] ** 2)))
    rms_muted = float(np.sqrt(np.mean(ring_muted[-4800:] ** 2)))
    assert rms_open > rms_muted * 5.0


def test_timpani_radial_position_and_pedal_glissando():
    """Timpani rim-zone strike sings at principal pitch; live set_pitch retunes smoothly."""
    tp = TunedPercussionSolver("timpani", seed=4)
    w_center = tp.mode_weights_at(0, 0.02)
    w_play = tp.mode_weights_at(0, 0.72)
    # Center excites (0,1) thud (mode 5) while playing spot excites pitched (1,1) principal mode (mode 0)
    assert w_center[5] > w_center[0] * 5.0
    assert w_play[0] > w_play[5]

    tp.strike(0, impulse=1.0, position=0.72)
    tp.set_pitch(0, 130.81)  # Retune F2 -> C3
    sig = tp.step(int(0.45 * SAMPLE_RATE)).mean(1)
    f_meas = _peak_hz(sig, 100.0, 165.0)
    assert abs(1200.0 * math.log2(f_meas / 130.81)) < 25.0


def test_tuned_percussion_coupler_genesis_scene():
    """TunedPercussionCoupler detects a moving Genesis mallet striking a glockenspiel bar."""
    import genesis as gs

    if not getattr(gs, "_initialized", False):
        en.init(backend=gs.cpu)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 120.0, substeps=1, gravity=(0.0, 0.0, 0.0)),
        show_viewer=False,
    )
    frame = scene.add_entity(gs.morphs.Box(size=(0.60, 0.25, 0.04), pos=(0.0, 0.0, 0.5), fixed=True))
    mallet = scene.add_entity(gs.morphs.Sphere(radius=0.012, pos=(0.0, 0.0, 0.56), fixed=False))
    scene.build()
    try:
        solver = TunedPercussionSolver("glockenspiel", seed=7)
        segs = np.zeros((solver.n_bars, 2, 3), dtype=float)
        for i in range(solver.n_bars):
            x = (i - solver.n_bars / 2) * 0.018
            segs[i, 0] = [x, -0.06, 0.025]
            segs[i, 1] = [x, 0.06, 0.025]
        coupler = TunedPercussionCoupler(solver, frame.links[0], segs, bar_radius=0.012)

        # Drop mallet cleanly onto middle bar at -0.8 m/s
        mallet.set_pos(np.array([0.0, 0.0, 0.548]))
        mallet.set_dofs_velocity(np.array([0.0, 0.0, -0.8, 0.0, 0.0, 0.0]))
        blocks = []
        triggered = 0
        for _ in range(15):
            scene.step()
            blocks.append(coupler.step(mallet_tips=((mallet.links[0], (0.0, 0.0, 0.0), 0.012, "brass"),)))
            triggered += len(coupler.last_strikes)
        assert triggered >= 1
        audio = np.vstack(blocks)
        assert audio.shape == (15 * 400, 2) and np.isfinite(audio).all()
        assert float(np.sqrt(np.mean(audio**2))) > 0.01
    finally:
        scene.destroy()

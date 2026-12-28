"""Physical and signal checks for the independently stepped vibration solver."""

import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from eden.engine.solvers.vibration import SAMPLE_RATE, LinkTip, String, VibrationSolver, render_bridge, write_wav

BLOCK = 96
DT = BLOCK / SAMPLE_RATE
RADIUS = 0.009
ARM = 0.058
HARP = {"G3": 196.0, "A3": 220.0, "C4": 261.63, "D4": 293.66, "E4": 329.63, "G4": 392.0, "A4": 440.0, "C5": 523.25}
SPACING = 0.042
BEAT = 0.5

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend")


def _simulate_pick(case, steps, device, notes=None):
    """Drive a native Genesis free sphere or hinged finger across a string bank."""
    import genesis as gs

    x, z = 0.14, 0.0055
    strings = (
        [String(220)]
        if case != "harp"
        else [String(f, (0, i * SPACING, 0), length=0.76 * (196 / f) ** 0.75) for i, f in enumerate(HARP.values())]
    )
    if case == "pick":
        body = (
            f'<body name="pick" pos="{x} -0.04 {z}"><freejoint/><geom type="sphere" size="{RADIUS}" mass=".02"/></body>'
        )
    else:
        body = (
            f'<body name="carriage" pos="{x} 0 {z + ARM}"><joint type="slide" axis="0 1 0"/>'
            '<geom type="box" size=".016 .016 .01" mass=".1"/><body name="pick"><joint type="hinge" axis="1 0 0"/>'
            f'<geom type="capsule" fromto="0 0 0 0 0 {-ARM}" size=".004" mass=".01"/>'
            f'<geom type="sphere" pos="0 0 {-ARM}" size="{RADIUS}" mass=".01"/></body></body>'
        )
    solver = VibrationSolver(strings, device=device)
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, gravity=(0.0, 0.0, 0.0)), show_viewer=False)
    scene.options.profiling.show_FPS = False
    try:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pick.xml"
            path.write_text(f"<mujoco><worldbody>{body}</worldbody></mujoco>")
            driver = scene.add_entity(gs.morphs.MJCF(file=str(path), default_armature=0.0))
            scene.build(n_envs=1)
        tip = LinkTip(driver.get_link("pick"), RADIUS, (0.0, 0.0, -ARM if case == "harp" else 0.0))
        forces, centers, pivots = [], [], []
        for i in range(steps + 1):
            t = i * DT
            if case == "pick":
                qpos = [
                    [
                        x,
                        float(np.interp(t, [0, 0.25, 0.5, 1.35, 1.56], [-0.04, -0.04, 0.04, 0.04, -0.04])),
                        z,
                        1,
                        0,
                        0,
                        0,
                    ]
                ]
            elif notes:
                beat = min(int(t / BEAT), len(notes) - 1)
                phase = t - BEAT * beat
                target = tuple(HARP).index(notes[beat]) * SPACING
                prev = tuple(HARP).index(notes[beat - 1]) * SPACING + 0.016 if beat else -0.04
                y = np.interp(phase, [0, 0.18, 0.26, 0.41], [prev, target - 0.016, target - 0.016, target + 0.016])
                angle = np.interp(phase, [0, 0.18, 0.26, 0.41, 0.5], [0.8, 0.8, 0, 0, 0.8])
                qpos = [[y - ARM * np.sin(angle), angle]]
            else:
                y = np.interp(t, [0, 0.15, 2.25], [-0.04, -0.04, 0.334])
                qpos = [[y, 0.0]]
            driver.set_qpos(torch.tensor(qpos, device=gs.device, dtype=gs.tc_float), zero_velocity=True)
            if i:
                scene.step()
            current = tip.center()
            centers.append(current[0])
            pivots.append(tip.link.get_pos(relative=True)[0])
            if i:
                forces.append(solver.advance(BLOCK, start=centers[-2][None], end=current, radius=tip.radius)[0])
        return {
            "force": torch.stack(forces).cpu().numpy().reshape(-1, len(strings), 2),
            "tip": torch.stack(centers).cpu().numpy(),
            "pivot": torch.stack(pivots).cpu().numpy(),
        }
    finally:
        scene.destroy()


@pytest.mark.parametrize("kwargs", [{"pitch": 0}, {"linear_density": -1}, {"rigidity": float("nan")}, {"loss": -1}])
def test_invalid_string(kwargs):
    with pytest.raises(ValueError):
        String(**{"pitch": 220, **kwargs})


def test_invalid_link_tip():
    with pytest.raises(ValueError, match="radius"):
        LinkTip(link=None, radius=0.0)
    with pytest.raises(ValueError, match="radius"):
        LinkTip(link=None, radius=float("nan"))
    with pytest.raises(ValueError, match="offset"):
        LinkTip(link=None, radius=0.009, offset=(0.0, 0.0))
    with pytest.raises(ValueError, match="offset"):
        LinkTip(link=None, radius=0.009, offset=(0.0, float("inf"), 0.0))


def test_validation():
    with pytest.raises(TypeError, match="String"):
        VibrationSolver(["not-a-string"], device="cpu")
    with pytest.raises(ValueError, match="oversample"):
        VibrationSolver([String(2000)], device="cpu", oversample=1)
    solver = VibrationSolver([String(220)], device="cpu")
    with pytest.raises(ValueError, match="radius"):
        solver.advance(1, start=[[0, 0, 0]])
    with pytest.raises(ValueError, match=r"start.*\(3,\)"):
        solver.advance(1, start=[0, 0, 0], end=[[0, 0, 0]], radius=0.009)
    with pytest.raises(ValueError, match=r"end.*\(2, 3\)"):
        solver.advance(1, start=[[0, 0, 0]], end=[[0, 0, 0], [0, 0, 0]], radius=0.009)
    with pytest.raises(ValueError, match="finite"):
        solver.advance(1, start=[[0, float("nan"), 0]], end=[[0, 0, 0]], radius=0.009)
    with pytest.raises(ValueError, match="index"):
        solver.pluck(-1)
    with pytest.raises(ValueError, match="index"):
        solver.pluck(1)
    with pytest.raises(ValueError, match="fraction"):
        solver.pluck(0, fraction=1.0)
    # Passing envs=None selects all environments in both pluck and reset.
    solver.pluck(0, envs=None)
    assert solver.state[:, 0, :2].any()
    solver.reset(None)
    assert not solver.state.any()


def test_pinned_endpoints_and_force():
    s = String(220)
    solver = VibrationSolver([s, s], device="cpu", batch=2, oversample=1)
    solver.pluck(1, fraction=0.25, displacement=(0.002, 0.001), envs=[0])
    force = solver.advance(20)
    expected = s.tension * np.array([0.002, 0.001]) / (s.length * 0.25)
    np.testing.assert_allclose(force[0, 0, 1].numpy(), expected, rtol=1e-5)
    assert not solver.state[..., [0, -1]].any()
    assert not force[1].any() and not force[:, :, 0].any()
    old = solver.state[0].clone()
    solver.reset([1])
    torch.testing.assert_close(solver.state[0], old)
    solver.reset()
    assert not solver.advance(4).any()


def test_contact_transfer_and_miss():
    solver = VibrationSolver([String(220)], device="cpu", batch=2)
    start = [[0.14, -0.007, 0.004], [0.14, -0.007, 0.03]]
    end = [[0.14, -0.003, 0.004], [0.14, -0.003, 0.03]]
    force = solver.advance(96, start=start, end=end, radius=0.009)
    assert force[0].abs().max() > 0.01 and not force[1].any()
    assert not force[0, 0].any()  # the wave must travel from the contact to the anchor


def test_stationary_contact_friction_no_chatter():
    """Semi-implicit tangential friction must damp slow slip rather than limit-cycling."""
    start = [[0.14, 0.0, 0.007]]
    end = [[0.14, 0.0, 0.007]]
    solver = VibrationSolver([String(220)], device="cpu", friction=0.18)
    solver.state[0, 0, 2, 16] = 1e-4
    force = solver.advance(200, start=start, end=end, radius=0.009)
    assert solver.state[0, 0, 2].abs().max().item() < 2e-4
    assert force[0, :, 0, 0].abs().max().item() < 2e-4


def test_contact_mesh_invariance():
    """Distributed contact stiffness/damping converges across mesh refinement when the sphere is resolved."""
    start = [[0.14, -0.007, 0.004]]
    end = [[0.14, -0.003, 0.004]]
    coarse = VibrationSolver([String(220)], device="cpu", intervals=64, oversample=4)
    fine = VibrationSolver([String(220)], device="cpu", intervals=128, oversample=4)
    f_coarse = coarse.advance(96, start=start, end=end, radius=0.02)
    f_fine = fine.advance(96, start=start, end=end, radius=0.02)
    assert f_coarse.abs().max() > 0.01
    ratio = (f_fine.norm() / f_coarse.norm()).item()
    assert 0.95 < ratio < 1.05


def test_link_tip_uses_authored_frame(tmp_path):
    """LinkTip.center() uses the authored link frame (relative=True) even when Genesis aligns CoM."""
    import genesis as gs

    xml = tmp_path / "offset_pick.xml"
    xml.write_text(
        '<mujoco><worldbody><body name="pick" pos="0 0 0"><freejoint/>'
        '<geom type="sphere" pos="0 0 -0.05" size="0.009" mass="0.02"/>'
        "</body></worldbody></mujoco>"
    )
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.002, gravity=(0.0, 0.0, 0.0)), show_viewer=False)
    scene.options.profiling.show_FPS = False
    try:
        driver = scene.add_entity(gs.morphs.MJCF(file=str(xml), default_armature=0.0))
        scene.build(n_envs=1)
        link = driver.get_link("pick")
        # Confirm align=True shifted the internal solver frame to the off-center CoM.
        torch.testing.assert_close(link.get_pos(relative=False).cpu(), torch.tensor([[0.0, 0.0, -0.05]]))
        # LinkTip must still return the authored geom center, not double-apply the offset.
        tip = LinkTip(link, radius=0.009, offset=(0.0, 0.0, -0.05))
        torch.testing.assert_close(tip.center().cpu(), torch.tensor([[0.0, 0.0, -0.05]]))
    finally:
        scene.destroy()


@cuda
def test_cuda_matches_cpu():
    def run(device):
        solver = VibrationSolver([String(220), String(330, (0, 0.04, 0))], device=device, batch=2, intervals=50)
        solver.pluck(1, envs=[1])
        force = solver.advance(96, start=[[0.14, -0.009, 0.004]] * 2, end=[[0.14, -0.005, 0.004]] * 2, radius=0.009)
        return force.cpu(), solver.state.cpu()

    expected, reference = run("cpu")
    actual, state = run("cuda")
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-3)
    torch.testing.assert_close(state, reference, atol=5e-4, rtol=1e-3)


@cuda
def test_pitch_loss_and_block_continuity():
    solver = VibrationSolver([String(220), String(330)], device="cuda", batch=2)
    solver.pluck(0)
    solver.pluck(1)
    first = solver.advance(BLOCK)
    solver.reset([1])
    second = solver.advance(BLOCK)
    assert not second[1].any()
    solver.reset()
    solver.pluck(0)
    solver.pluck(1)
    force = solver.advance(SAMPLE_RATE)[0]
    torch.testing.assert_close(force[: BLOCK * 2], torch.cat((first[0], second[0])), atol=1e-4, rtol=1e-4)
    f = force[:, :, 1].cpu().numpy()
    np.testing.assert_allclose(np.abs(np.fft.rfft(f, axis=0)).argmax(0), [220, 330], atol=1)
    assert np.linalg.norm(f[-4800:]) < 0.4 * np.linalg.norm(f[:4800])


def test_stereo_and_pcm(tmp_path):
    force = np.zeros((4800, 2, 2))
    assert not render_bridge(force).any()
    force[50, 0, 1] = 1
    sound = render_bridge(force)
    assert not sound[:50].any()
    assert np.linalg.norm(sound[:, 0]) > np.linalg.norm(sound[:, 1])
    np.testing.assert_allclose(render_bridge(force * 2), 2 * sound)
    path = tmp_path / "pluck.wav"
    write_wav(path, sound)
    with wave.open(str(path), "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getnframes()) == (48000, 2, len(force))
        samples = np.frombuffer(f.readframes(len(force)), dtype="<i2")
        assert 26000 < np.max(abs(samples)) < 30000
    with pytest.raises(ValueError, match="finite"):
        render_bridge(force * np.nan)
    with pytest.raises(ValueError, match="shape"):
        render_bridge(np.zeros((10, 2)))
    # Near-silent residual below the floor must stay silent rather than normalizing noise to 85% FS.
    silent_path = tmp_path / "silent.wav"
    write_wav(silent_path, np.full((64, 2), 1e-9))
    with wave.open(str(silent_path), "rb") as f:
        assert not np.frombuffer(f.readframes(64), dtype="<i2").any()
    # Single-sample WAV fades cleanly without error.
    one_path = tmp_path / "one.wav"
    write_wav(one_path, np.array([[0.5, -0.5]]))
    with wave.open(str(one_path), "rb") as f:
        assert f.getnframes() == 1 and not np.frombuffer(f.readframes(1), dtype="<i2").any()


@pytest.mark.parametrize("case", ["pick", "harp"])
def test_genesis_pick(case):
    import genesis as gs

    data = _simulate_pick(case, 300, gs.device)
    assert data["tip"][:, 1].min() < -0.03 and data["tip"][:, 1].max() > 0.01
    assert not data["force"][: BLOCK * 50].any()
    assert abs(data["force"][:, 0]).max() > 0.01
    if case == "harp":
        np.testing.assert_allclose(np.linalg.norm(data["tip"] - data["pivot"], axis=1), ARM, atol=1e-6)
        assert not data["force"][:, 2:].any()


def test_selected_notes_only():
    import genesis as gs

    data = _simulate_pick("harp", 500, gs.device, ["E4", "A3"])
    peaks = np.abs(data["force"]).max(axis=2)
    np.testing.assert_array_equal(np.flatnonzero(peaks.max(0) > 0.001), [1, 4])
    assert np.argmax(peaks[:, 4] > 0.001) < SAMPLE_RATE // 2 < np.argmax(peaks[:, 1] > 0.001)
    assert not peaks[:, [0, 2, 3, 5, 6, 7]].any()


@pytest.mark.parametrize("stride", [0, -1, 1.5, True, 5])
def test_invalid_trace_stride(stride):
    solver = VibrationSolver([String(220)], device="cpu")
    with pytest.raises(ValueError, match="trace_stride"):
        solver.advance(12, trace_stride=stride)


def test_pick_reaction_and_pinned_end():
    string = String(220, length=0.64)
    solver = VibrationSolver([string], device="cpu", intervals=32, oversample=1)
    tip = [[0.16, 0.003, 0]]
    trace = solver.advance(1, start=tip, end=tip, radius=0.005, trace_stride=1)
    # One interior node with 2 mm indentation. Reaction opposes its momentum change.
    force = 7e5 * 0.002 * string.length / solver.intervals
    torch.testing.assert_close(trace.reaction[0, 0, 0], torch.tensor([force, 0.0]))
    assert trace.normal_load.item() == pytest.approx(force)
    mass = string.linear_density * string.length / solver.intervals
    torch.testing.assert_close(trace.reaction[:, 0], -mass * solver.state[:, :, 2:].sum(-1) / solver.dt)
    solver.reset()
    tip = [[0, 0.003, 0]]
    pinned = solver.advance(1, start=tip, end=tip, radius=0.005, trace_stride=1)
    assert not pinned.reaction.any() and not pinned.normal_load.any()
    assert not pinned.displacement.any()


def test_pick_reaction_includes_friction():
    """Sliding contact reaction (including tangential friction) matches interior-node momentum change."""
    string = String(220, length=0.64)
    solver = VibrationSolver([string], device="cpu", intervals=32, oversample=1, friction=0.25)
    # Move pick tangentially along Z while indenting along Y so friction contributes to Z reaction.
    trace = solver.advance(1, start=[[0.16, 0.003, 0.0]], end=[[0.16, 0.003, 0.0005]], radius=0.005, trace_stride=1)
    assert trace.reaction[0, 0, 0, 1].item() != 0.0
    mass = string.linear_density * string.length / solver.intervals
    torch.testing.assert_close(trace.reaction[:, 0], -mass * solver.state[:, :, 2:].sum(-1) / solver.dt)


def test_quadrants_cpu_matches_pytorch_reference():
    """Verify Quadrants CPU kernel matches the pure-PyTorch _reference path bit-for-bit within fp32 tolerance."""
    from eden.engine.solvers.vibration._kernels import can_use_quadrants

    strings = [String(220), String(330, origin=(0, 0.042, 0))]
    tips = {
        "start": [[0.14, -0.009, 0.004], [0.14, 0.033, 0.004]],
        "end": [[0.14, -0.005, 0.004], [0.14, 0.037, 0.004]],
        "radius": 0.009,
    }
    s_qd = VibrationSolver(strings, device="cpu", batch=2)
    s_ref = VibrationSolver(strings, device="cpu", batch=2)
    if not can_use_quadrants(s_qd.state.device):
        pytest.skip("Quadrants CPU backend not active in this process")
    actual = s_qd.advance(96, **tips, trace_stride=12)
    tip_tensor = torch.tensor(
        [[tips["start"][0], tips["end"][0]], [tips["start"][1], tips["end"][1]]],
        dtype=torch.float32,
    )
    out = s_ref.state.new_empty(2, 96, 2, 2)
    from eden.engine.solvers.vibration import StringTrace

    expected = StringTrace(out, torch.zeros_like(out), out.new_zeros(2, 96, 2), out.new_empty(2, 8, 2, 2, 65))
    s_ref._reference(tip_tensor, 0.009, out, expected, 12)
    for field in ("bridge", "displacement", "normal_load", "reaction"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field), atol=5e-4, rtol=1e-3)
    torch.testing.assert_close(s_qd.state, s_ref.state, atol=5e-4, rtol=1e-3)


def test_quadrants_ndarray_limit_fails_before_allocation(monkeypatch):
    """Exceeding Quadrants's 32-bit ndarray element limit raises before allocating output buffers."""
    import eden.engine.solvers.vibration._kernels as kernels_mod

    solver = VibrationSolver([String(220)], device="cpu", batch=1)
    if not kernels_mod.can_use_quadrants(solver.state.device):
        pytest.skip("Quadrants CPU backend not active in this process")
    monkeypatch.setattr(kernels_mod, "MAX_NDARRAY_ELEMENTS", 10)
    with pytest.raises(ValueError, match="32-bit ndarray"):
        solver.advance(12)
    with pytest.raises(ValueError, match="32-bit ndarray"):
        solver.advance(4, trace_stride=4)


def _trace_block(device):
    strings = [String(220), String(330, origin=(0, 0.042, 0))]
    solver = VibrationSolver(strings, device=device, batch=2)
    tips = {
        "start": [[0.14, -0.009, 0.004], [0.14, 0.033, 0.004]],
        "end": [[0.14, -0.005, 0.004], [0.14, 0.037, 0.004]],
        "radius": 0.009,
    }
    trace = solver.advance(96, **tips, trace_stride=12)
    assert trace.displacement.shape == (2, 8, 2, 2, 65)
    torch.testing.assert_close(trace.displacement[:, -1], solver.state[:, :, :2])
    assert not trace.displacement[..., [0, -1]].any()
    assert trace.normal_load[0, :, 0].max() > 0 and trace.normal_load[1, :, 1].max() > 0
    assert not trace.normal_load[0, :, 1].any() and not trace.normal_load[1, :, 0].any()
    solver.reset()
    torch.testing.assert_close(trace.bridge, solver.advance(96, **tips))
    torch.testing.assert_close(trace.displacement[:, -1], solver.state[:, :, :2])
    tail = solver.advance(12, trace_stride=4)
    assert not tail.normal_load.any() and not tail.reaction.any()
    assert tail.displacement.any()
    return trace


def test_trace_matches_partial_steps():
    trace = _trace_block("cpu")
    solver = VibrationSolver([String(220)], device="cpu")
    for i in range(8):
        start = [[0.14, -0.009 + i * 0.0005, 0.004]]
        end = [[0.14, -0.009 + (i + 1) * 0.0005, 0.004]]
        solver.advance(12, start=start, end=end, radius=0.009)
        torch.testing.assert_close(trace.displacement[0, i, 0], solver.state[0, 0, :2])


@cuda
def test_cuda_trace_matches_cpu():
    expected, actual = _trace_block("cpu"), _trace_block("cuda")
    for field in ("bridge", "displacement", "normal_load", "reaction"):
        torch.testing.assert_close(getattr(actual, field).cpu(), getattr(expected, field), atol=5e-4, rtol=1e-3)


@cuda
def test_cuda_max_intervals_and_check_finite():
    """Verify the 256-interval (MAX_N=257) GPU bucket and opt-in CUDA finiteness validation."""
    solver = VibrationSolver([String(110)], device="cuda", intervals=256, oversample=6)
    solver.pluck(0)
    force = solver.advance(
        12, start=[[0.14, -0.005, 0.004]], end=[[0.14, 0.005, 0.004]], radius=0.009, check_finite=True
    )
    assert torch.isfinite(force).all() and force.abs().max() > 0
    with pytest.raises(ValueError, match="finite"):
        solver.advance(4, start=[[0.0, float("nan"), 0.0]], end=[[0.0, 0.0, 0.0]], radius=0.009, check_finite=True)


@cuda
def test_cuda_quadrants_warp_kernel():
    """Run the GPU Quadrants warp kernel in a fresh CUDA process (unaffected by conftest debug=True CPU init)."""
    import subprocess
    import sys

    code = """
import numpy as np
import torch
from eden.engine.solvers.vibration import SAMPLE_RATE, String, VibrationSolver
from eden.engine.solvers.vibration._kernels import can_use_quadrants

# can_use_quadrants() must be strictly read-only and NOT initialize Quadrants on its own.
assert not can_use_quadrants(torch.device("cuda")), "can_use_quadrants() must be read-only before init"

strings = [String(220), String(330, origin=(0, 0.042, 0))]
tips = {
    "start": [[0.14, -0.009, 0.004], [0.14, 0.033, 0.004]],
    "end": [[0.14, -0.005, 0.004], [0.14, 0.037, 0.004]],
    "radius": 0.009,
}
ref = VibrationSolver(strings, device="cpu", batch=2)
gpu = VibrationSolver(strings, device="cuda", batch=2)
expected = ref.advance(96, **tips, trace_stride=12)
actual = gpu.advance(96, **tips, trace_stride=12)
assert can_use_quadrants(torch.device("cuda")), "advance() should lazily activate Quadrants CUDA"
for field in ("bridge", "displacement", "normal_load", "reaction"):
    torch.testing.assert_close(getattr(actual, field).cpu(), getattr(expected, field), atol=5e-4, rtol=1e-3)
torch.testing.assert_close(gpu.state.cpu(), ref.state, atol=5e-4, rtol=1e-3)

# Verify no-contact tail, trace_stride=None, pitch/decay continuity, and MAX_N=257 (intervals=256) bucket on GPU.
tail_ref = ref.advance(12, trace_stride=4)
tail_gpu = gpu.advance(12, trace_stride=4)
assert not tail_gpu.reaction.any() and not tail_gpu.normal_load.any()
torch.testing.assert_close(tail_gpu.displacement.cpu(), tail_ref.displacement, atol=5e-4, rtol=1e-3)

gpu.reset()
ref.reset()
torch.testing.assert_close(gpu.advance(96, **tips).cpu(), ref.advance(96, **tips), atol=5e-4, rtol=1e-3)

gpu.reset()
gpu.pluck(0)
gpu.pluck(1)
b1 = gpu.advance(96)
b2 = gpu.advance(96)
gpu.reset()
gpu.pluck(0)
gpu.pluck(1)
full = gpu.advance(SAMPLE_RATE)[0]
torch.testing.assert_close(full[:192], torch.cat((b1[0], b2[0])), atol=1e-4, rtol=1e-4)
f = full[:, :, 1].cpu().numpy()
np.testing.assert_allclose(np.abs(np.fft.rfft(f, axis=0)).argmax(0), [220, 330], atol=1)

fine_ref = VibrationSolver([String(110)], device="cpu", intervals=256, oversample=6)
fine_gpu = VibrationSolver([String(110)], device="cuda", intervals=256, oversample=6)
fine_ref.pluck(0)
fine_gpu.pluck(0)
f_ref = fine_ref.advance(12, start=[[0.14, -0.005, 0.004]], end=[[0.14, 0.005, 0.004]], radius=0.009)
f_gpu = fine_gpu.advance(12, start=[[0.14, -0.005, 0.004]], end=[[0.14, 0.005, 0.004]], radius=0.009, check_finite=True)
torch.testing.assert_close(f_gpu.cpu(), f_ref, atol=5e-4, rtol=1e-3)
print("CUDA QUADRANTS WARP KERNEL VERIFIED")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CUDA QUADRANTS WARP KERNEL VERIFIED" in proc.stdout

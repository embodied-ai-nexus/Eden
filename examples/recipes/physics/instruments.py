"""Play 3D drum kit, guitar, or bass assets from ``Kashu7100/eden_assets`` with Eden vibration solvers.

---
tier: recipe
capabilities: [solver.vibration, solver.rigid]
hardware: gpu
optional_deps: []
run: uv run python examples/recipes/physics/instruments.py
---
"""

import argparse
import json
from pathlib import Path

import numpy as np

import eden as en
from eden.engine.solvers.vibration import Asset, Region, String, VibrationSolver, render_bridge, write_wav
from eden.utils.assets import get_asset_path

DT = 0.001  # 1 ms rigid step = 48 audio samples at 48 kHz
SAMPLES_PER_STEP = 48


def load_spec(name: str) -> dict:
    return json.loads(Path(get_asset_path(f"objects/instruments/{name}/instrument.json")).read_text())


def load_drum_patches(spec: dict):
    asset = Asset(get_asset_path("objects/instruments/drums/active.glb"), transform=spec["glb_to_link"])
    patches = {}
    for name, part in spec["parts"].items():
        pins = None
        if part["pin_radius_m"]:
            v = asset.parts[name].vertices
            r = v - v.mean(0)
            axis = np.linalg.svd(r, full_matrices=False)[2][-1]
            pins = np.linalg.norm(r - np.outer(r @ axis, axis), axis=1) < part["pin_radius_m"]
        region = Region(
            node=name,
            tension=part["tension"],
            rigidity=part["rigidity"],
            density=part["density"],
            pins=pins,
            count=48 if part["tension"] else 96,
        )
        (patches[name],) = asset.select(region)
    return asset, patches


def _strike_site(patch) -> np.ndarray:
    amp = np.linalg.norm(patch.vectors[patch.mesh.faces].mean(axis=1), axis=1)
    return patch.mesh.triangles_center[int(np.argmax(amp))]


def run_drums(steps: int, *, use_cpu: bool, show_viewer: bool) -> dict:
    import genesis as gs
    import torch

    from eden.engine.couplers import AcousticCoupler

    en.init(backend=gs.cpu if use_cpu else gs.gpu)
    spec = load_spec("drums")
    _, patches = load_drum_patches(spec)
    urdf = get_asset_path("objects/instruments/drums/drums.urdf")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0.0, 0.0, 0.0)),
        show_viewer=show_viewer,
    )
    scene.options.profiling.show_FPS = False
    radius = 0.008
    try:
        kit = scene.add_entity(gs.morphs.URDF(file=urdf, fixed=True))
        tips = {}
        for name, patch in patches.items():
            normal = np.asarray(spec["parts"][name]["normal"], dtype=float)
            center = _strike_site(patch)
            tips[name] = scene.add_entity(
                gs.morphs.Sphere(
                    radius=radius, pos=tuple(center + normal * (radius + 0.001)), contype=0, conaffinity=0
                ),
                material=gs.materials.Rigid(rho=850.0),
            )
        scene.build(n_envs=1)

        couplers = {
            name: AcousticCoupler(patch, kit.links[0], damping=spec["parts"][name]["damping"])
            for name, patch in patches.items()
        }
        for name, ball in tips.items():
            vel = torch.zeros((1, 6), device=gs.device, dtype=gs.tc_float)
            vel[0, :3] = -0.8 * torch.tensor(spec["parts"][name]["normal"], device=gs.device, dtype=gs.tc_float)
            ball.set_dofs_velocity(vel)

        accel = {name: [] for name in couplers}
        peaks = {name: 0.0 for name in couplers}
        for _ in range(steps):
            for name, coupler in couplers.items():
                block = coupler.sphere(tips[name].links[0], radius)
                accel[name].append(block.acceleration)
                peaks[name] = max(peaks[name], float(np.abs(block.force).max()))
            scene.step()

        stereo = np.zeros((steps * SAMPLES_PER_STEP, 2), dtype=float)
        for name, coupler in couplers.items():
            part_audio = coupler.patch.listen(np.vstack(accel[name]))
            stereo += part_audio
            print(f"  {name:9s}  f0={coupler.patch.frequency[0]:6.1f} Hz  peak={peaks[name]:6.2f} N", flush=True)
        return {"stereo": stereo, "peaks": peaks}
    finally:
        scene.destroy()


def run_strings(case: str, steps: int, *, use_cpu: bool) -> dict:
    import torch

    spec = load_spec(case)
    device = "cpu" if use_cpu or not torch.cuda.is_available() else "cuda"
    names = sorted(spec["parts"], key=lambda k: int(k.split("_")[1]))
    per_string_blocks = []
    for idx, name in enumerate(names):
        s = spec["parts"][name]
        wire = String(
            s["pitch_hz"],
            length=s["length_m"],
            linear_density=s["linear_density"],
            rigidity=s["rigidity"],
            loss=s["loss"],
            diffusion=s["diffusion"],
        )
        solver = VibrationSolver([wire], device=device, intervals=32, oversample=2)
        t_mat = np.asarray(s["link_to_string"], dtype=float)
        pick_x = wire.length * 5 / 32
        start_s = np.array([[pick_x, -0.005, 0.0008]])
        end_s = np.array([[pick_x, 0.005, 0.0008]])
        sweep_steps = min(steps, 3)
        tail_steps = steps - sweep_steps
        # Sweep pick across the string over the opening steps, then let it ring.
        trace = solver.advance(SAMPLES_PER_STEP * sweep_steps, start=start_s, end=end_s, radius=0.004, trace_stride=12)
        pick_reaction = trace.reaction[0, :, 0].mean(0).cpu().numpy() @ t_mat[1:3, :3]
        if tail_steps > 0:
            tail = solver.advance(tail_steps * SAMPLES_PER_STEP)
            force = torch.cat([trace.bridge[0], tail[0]], dim=0).cpu().numpy()
        else:
            force = trace.bridge[0].cpu().numpy()
        # Stagger each string slightly so chords arpeggiate audibly.
        pad_before = idx * SAMPLES_PER_STEP * (2 if en.is_smoke() else 60)
        per_string_blocks.append((pad_before, force[:, 0, :]))
        print(
            f"  {name:8s}  f0={s['pitch_hz']:6.1f} Hz  bridge_peak={np.abs(force).max():6.3f} N  "
            f"pick_reaction={np.linalg.norm(pick_reaction):6.3f} N",
            flush=True,
        )

    total = max(pad + len(f) for pad, f in per_string_blocks)
    bank_force = np.zeros((total, len(names), 2), dtype=float)
    for idx, (pad, f) in enumerate(per_string_blocks):
        bank_force[pad : pad + len(f), idx, :] = f
    return {"stereo": render_bridge(bank_force), "force": bank_force}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=("drums", "guitar", "bass"), default="drums", help="Instrument to simulate")
    parser.add_argument("-s", "--steps", type=int, default=600, help="Number of 1 ms simulation steps")
    parser.add_argument("-c", "--cpu", action="store_true", help="Run simulation on CPU")
    parser.add_argument("-v", "--vis", action="store_true", help="Show Genesis viewer (drums case)")
    parser.add_argument("-r", "--record", action="store_true", help="Save stereo WAV recording")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("renders/instruments"), help="Directory for recordings"
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Use a positive step count.")
    steps = (20 if args.case == "drums" else 10) if en.is_smoke() else args.steps
    print(f"Simulating {args.case} ({steps} steps)...", flush=True)
    if args.case == "drums":
        data = run_drums(steps, use_cpu=args.cpu, show_viewer=args.vis and not en.is_smoke())
    else:
        data = run_strings(args.case, steps, use_cpu=args.cpu)
    if args.record:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        wav_path = args.output_dir / f"{args.case}.wav"
        write_wav(wav_path, data["stereo"])
        print(f"Saved {wav_path}", flush=True)


if __name__ == "__main__":
    main()

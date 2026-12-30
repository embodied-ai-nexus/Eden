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
from scipy.signal import butter, sosfilt

import eden as en
from eden.engine.solvers.vibration import (
    MEMBRANE_MATERIALS,
    SHEET_MATERIALS,
    Asset,
    MembraneMaterial,
    Region,
    SheetMaterial,
    String,
    VibrationSolver,
    get_membrane_material,
    get_sheet_material,
    render_bridge,
    write_wav,
)
from eden.utils.assets import get_asset_path

DT = 0.001  # 1 ms rigid step = 48 audio samples at 48 kHz
SAMPLE_RATE = 48000
SAMPLES_PER_STEP = 48

# Per-cymbal geometry & playing parameters: (thickness_m, bow_radius_frac, damping_scale, shimmer_scale)
CYMBAL_GEOMETRY = {
    "hat": (0.00115, 0.70, 6.0, 0.85),  # Closed/half-open hi-hat pair adds strong mechanical damping
    "crash": (0.00105, 0.74, 1.0, 1.25),
    "ride": (0.00155, 0.60, 0.7, 0.55),
}

# Per-drumhead kit tuning & acoustic setup: (tension_scale, snare_wires, pitch_drop_override, pan, mix_gain)
DRUMHEAD_SETUP = {
    "kick": (0.85, 0.0, 0.46, 0.50, 1.05),
    "snare": (0.95, 1.05, 0.18, 0.44, 0.98),
    "highTom": (0.82, 0.0, 0.16, 0.42, 0.78),
    "midTom": (0.80, 0.0, 0.18, 0.54, 0.80),
    "floorTom": (0.76, 0.0, 0.22, 0.68, 0.88),
}
KIT_ORDER = ("kick", "hat", "snare", "highTom", "midTom", "floorTom", "crash", "ride")
CYMBAL_MIX_GAIN = {"hat": 0.52, "crash": 0.70, "ride": 0.62}


def load_spec(name: str) -> dict:
    return json.loads(Path(get_asset_path(f"objects/instruments/{name}/instrument.json")).read_text())


def resolve_cymbal_material(material: str, cu_fraction: float | None) -> SheetMaterial:
    if cu_fraction is not None:
        return SheetMaterial.cu_zn(cu_fraction)
    return get_sheet_material(material)


def load_drum_patches(spec: dict, cymbal_material: SheetMaterial, head_material: MembraneMaterial):
    asset = Asset(get_asset_path("objects/instruments/drums/active.glb"), transform=spec["glb_to_link"])
    patches = {}
    cymbal_modes = 96 if en.is_smoke() else 360
    kick_head = get_membrane_material("mylar_2ply") if head_material.name == "mylar_coated" else head_material
    for name in KIT_ORDER:
        part = spec["parts"][name]
        pins = None
        if part["pin_radius_m"]:
            v = asset.parts[name].vertices
            r = v - v.mean(0)
            axis = np.linalg.svd(r, full_matrices=False)[2][-1]
            pins = np.linalg.norm(r - np.outer(r @ axis, axis), axis=1) < part["pin_radius_m"]
        if name in CYMBAL_GEOMETRY:
            thickness_m = CYMBAL_GEOMETRY[name][0]
            region = Region(node=name, sheet=cymbal_material, thickness=thickness_m, pins=pins, count=cymbal_modes)
        else:
            t_scale = DRUMHEAD_SETUP[name][0]
            mem = kick_head if name == "kick" else head_material
            region = Region(node=name, membrane=mem, tension=float(part["tension"]) * t_scale, pins=pins, count=48)
        (patches[name],) = asset.select(region)
    return asset, patches


def _strike_site(patch, name: str) -> np.ndarray:
    if name in CYMBAL_GEOMETRY:
        r_frac = CYMBAL_GEOMETRY[name][1]
        v = patch.mesh.vertices
        center = v.mean(0)
        axis = np.linalg.svd(v - center, full_matrices=False)[2][-1]
        rad_v = np.linalg.norm((v - center) - np.outer((v - center) @ axis, axis), axis=1)
        c_tri = patch.mesh.triangles_center - center
        rad_tri = np.linalg.norm(c_tri - np.outer(c_tri @ axis, axis), axis=1)
        return patch.mesh.triangles_center[int(np.argmin(np.abs(rad_tri - r_frac * rad_v.max())))]
    amp = np.linalg.norm(patch.vectors[patch.mesh.faces].mean(axis=1), axis=1)
    return patch.mesh.triangles_center[int(np.argmax(amp))]


def _add_room_ambience(stereo: np.ndarray) -> np.ndarray:
    """Subtle short studio early reflections so the drum kit sits naturally in room air."""
    if len(stereo) < int(0.05 * SAMPLE_RATE):
        return stereo
    room = np.zeros_like(stereo)
    for delay_ms, g_l, g_r in ((11.3, 0.14, 0.09), (19.7, 0.08, 0.13), (29.1, 0.09, 0.07), (43.5, 0.06, 0.08)):
        d = int(delay_ms * 1.0e-3 * SAMPLE_RATE)
        room[d:, 0] += stereo[:-d, 1] * g_l
        room[d:, 1] += stereo[:-d, 0] * g_r
    room = sosfilt(butter(2, 5500.0, btype="lowpass", fs=SAMPLE_RATE, output="sos"), room, axis=0)
    return stereo + room * 0.50


def run_drums(
    steps: int,
    *,
    cymbal_material: SheetMaterial,
    head_material: MembraneMaterial,
    use_cpu: bool,
    show_viewer: bool,
) -> dict:
    import genesis as gs
    import torch

    from eden.engine.couplers import AcousticCoupler

    en.init(backend=gs.cpu if use_cpu else gs.gpu)
    spec = load_spec("drums")
    _, patches = load_drum_patches(spec, cymbal_material, head_material)
    urdf = get_asset_path("objects/instruments/drums/drums.urdf")

    # On full runs (>= 800 ms), stagger hits across the kit as a musical fill; on short/smoke runs strike together.
    stagger = steps >= 800
    lead_s = 0.08 if stagger else 0.001
    hit_times = {}
    if stagger:
        span_s = min(steps * DT * 0.62, 2.35)
        for idx, name in enumerate(KIT_ORDER):
            hit_times[name] = 0.10 + span_s * (idx / max(len(KIT_ORDER) - 1, 1))
    else:
        for name in KIT_ORDER:
            hit_times[name] = lead_s

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0.0, 0.0, 0.0)),
        show_viewer=show_viewer,
    )
    scene.options.profiling.show_FPS = False
    try:
        kit = scene.add_entity(gs.morphs.URDF(file=urdf, fixed=True))
        tips, radii, speeds, dampings, normals = {}, {}, {}, {}, {}
        for name, patch in patches.items():
            is_cym = name in CYMBAL_GEOMETRY
            radius = 0.007 if is_cym else 0.014
            speed = 2.2 if is_cym else 1.4
            radii[name], speeds[name] = radius, speed
            dampings[name] = (
                min(0.95, cymbal_material.damping * CYMBAL_GEOMETRY[name][2])
                if is_cym
                else (patch.membrane.damping * (1.8 if name == "snare" else 1.0))
            )
            normal = np.asarray(spec["parts"][name]["normal"], dtype=float)
            normal = normal / np.linalg.norm(normal)
            normals[name] = normal
            center = _strike_site(patch, name)
            gap = speed * lead_s if stagger else 0.001
            tips[name] = scene.add_entity(
                gs.morphs.Sphere(radius=radius, pos=tuple(center + normal * (radius + gap)), contype=0, conaffinity=0),
                material=gs.materials.Rigid(rho=2800.0 if is_cym else 950.0),
            )
        scene.build(n_envs=1)

        couplers = {
            name: AcousticCoupler(patch, kit.links[0], damping=dampings[name]) for name, patch in patches.items()
        }
        launched = {name: False for name in KIT_ORDER}
        zero_vel = torch.zeros((1, 6), device=gs.device, dtype=gs.tc_float)

        accel = {name: [] for name in couplers}
        forces = {name: [] for name in couplers}
        peaks = {name: 0.0 for name in couplers}
        for step in range(steps):
            t_s = step * DT
            for name, coupler in couplers.items():
                if not launched[name] and t_s >= hit_times[name] - lead_s:
                    launched[name] = True
                    vel = torch.zeros((1, 6), device=gs.device, dtype=gs.tc_float)
                    vel[0, :3] = -speeds[name] * torch.tensor(normals[name], device=gs.device, dtype=gs.tc_float)
                    tips[name].set_dofs_velocity(vel)
                elif not launched[name]:
                    tips[name].set_dofs_velocity(zero_vel)

                if name in CYMBAL_GEOMETRY:
                    block = coupler.sphere(
                        tips[name].links[0], radii[name], stiffness=cymbal_material.contact_stiffness, loss=0.22
                    )
                else:
                    block = coupler.sphere(tips[name].links[0], radii[name])
                accel[name].append(block.acceleration)
                forces[name].append(block.force)
                peaks[name] = max(peaks[name], float(np.abs(block.force).max()))
            scene.step()

        stereo = np.zeros((steps * SAMPLES_PER_STEP, 2), dtype=float)
        for idx, (name, coupler) in enumerate(couplers.items()):
            acc_v = np.vstack(accel[name])
            frc_v = np.concatenate(forces[name])
            if name in CYMBAL_GEOMETRY:
                part_audio = coupler.patch.listen(
                    acc_v, force=frc_v, damping=dampings[name], shimmer_scale=CYMBAL_GEOMETRY[name][3], seed=200 + idx
                )
                gain = CYMBAL_MIX_GAIN[name]
            else:
                _, wires, pdrop, pan, gain = DRUMHEAD_SETUP[name]
                part_audio = coupler.patch.listen(
                    acc_v,
                    force=frc_v,
                    damping=dampings[name],
                    snare_wires=wires,
                    pitch_drop=pdrop,
                    pan=pan,
                    seed=300 + idx,
                )
            pk = float(np.abs(part_audio).max())
            if pk > 1e-12:
                part_audio = part_audio / pk
            stereo += part_audio * gain
            print(f"  {name:9s}  f0={coupler.patch.frequency[0]:6.1f} Hz  peak={peaks[name]:6.2f} N", flush=True)
        return {"stereo": _add_room_ambience(stereo), "peaks": peaks}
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
    parser.add_argument(
        "--cymbal-material",
        default="brass_cuzn37",
        help=f"SheetMaterial preset for cymbals (default: brass_cuzn37; presets: {', '.join(sorted(SHEET_MATERIALS))})",
    )
    parser.add_argument(
        "--cu-fraction",
        type=float,
        help="Optional Cu mass fraction in [0.55, 1.0] to build a custom Cu-Zn brass alloy via SheetMaterial.cu_zn()",
    )
    parser.add_argument(
        "--head-material",
        default="mylar_coated",
        help=f"MembraneMaterial preset for drumheads (default: mylar_coated; presets: {', '.join(sorted(MEMBRANE_MATERIALS))})",
    )
    parser.add_argument(
        "-s",
        "--steps",
        type=int,
        default=None,
        help="Number of 1 ms simulation steps (default: 3400 for drums, 600 for strings)",
    )
    parser.add_argument("-c", "--cpu", action="store_true", help="Run simulation on CPU")
    parser.add_argument("-v", "--vis", action="store_true", help="Show Genesis viewer (drums case)")
    parser.add_argument("-r", "--record", action="store_true", help="Save stereo WAV recording")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("renders/instruments"), help="Directory for recordings"
    )
    args = parser.parse_args()
    default_steps = 3400 if args.case == "drums" else 600
    raw_steps = default_steps if args.steps is None else args.steps
    if raw_steps < 1:
        parser.error("Use a positive step count.")
    steps = (20 if args.case == "drums" else 10) if en.is_smoke() else raw_steps
    if args.case == "drums":
        cymbal_material = resolve_cymbal_material(args.cymbal_material, args.cu_fraction)
        head_material = get_membrane_material(args.head_material)
        print(
            f"Simulating drums ({steps} steps, heads={head_material.name}, cymbals={cymbal_material.name}: "
            f"E={cymbal_material.young_modulus / 1e9:.1f} GPa, rho={cymbal_material.density:.0f} kg/m^3)...",
            flush=True,
        )
        data = run_drums(
            steps,
            cymbal_material=cymbal_material,
            head_material=head_material,
            use_cpu=args.cpu,
            show_viewer=args.vis and not en.is_smoke(),
        )
    else:
        print(f"Simulating {args.case} ({steps} steps)...", flush=True)
        data = run_strings(args.case, steps, use_cpu=args.cpu)
    if args.record:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        wav_path = args.output_dir / f"{args.case}.wav"
        write_wav(wav_path, data["stereo"])
        print(f"Saved {wav_path}", flush=True)


if __name__ == "__main__":
    main()

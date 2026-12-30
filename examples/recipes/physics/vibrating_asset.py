"""Couple a vibrating 3D asset region from ``Kashu7100/eden_assets`` (or a custom GLB) to Genesis rigid links.

---
tier: recipe
capabilities: [solver.vibration, solver.rigid]
hardware: gpu
optional_deps: []
run: uv run python examples/recipes/physics/vibrating_asset.py
---
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh as tm

import eden as en
from eden.engine.solvers.vibration import SHEET_MATERIALS, Asset, Region, get_sheet_material, write_wav
from eden.utils.assets import get_asset_path

DT = 1 / 2000  # 0.5 ms rigid step = 24 audio samples at 48 kHz
RADIUS = 0.012
DRUM_PARTS = ("snare", "crash", "kick", "highTom", "midTom", "floorTom", "ride", "hat")


def _strike_site_and_normal(patch, normal: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pick an unpinned interior triangle with peak modal amplitude and its outward strike normal."""
    amp = np.linalg.norm(patch.vectors[patch.mesh.faces].mean(axis=1), axis=1)
    face_idx = int(np.argmax(amp))
    site = patch.mesh.triangles_center[face_idx]
    if normal is None:
        normal = np.asarray(patch.mesh.face_normals[face_idx], dtype=float)
        normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    return site, normal


def _solid_collider_mesh(mesh: tm.Trimesh, thickness: float = 0.015) -> tm.Trimesh:
    """Close an open thin sheet behind its outward surface so Genesis SDF contacts stay exact."""
    if mesh.is_watertight:
        return mesh
    verts = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=int)
    n = len(verts)
    back = verts - thickness * np.asarray(mesh.vertex_normals, dtype=float)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, idx, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = edges[idx[counts == 1]]
    side1 = np.column_stack([boundary[:, 0], boundary[:, 0] + n, boundary[:, 1]])
    side2 = np.column_stack([boundary[:, 1], boundary[:, 0] + n, boundary[:, 1] + n])
    out = tm.Trimesh(np.vstack([verts, back]), np.vstack([faces, faces[:, ::-1] + n, side1, side2]), process=True)
    tm.repair.fix_normals(out)
    return out


def load_patch(
    part: str,
    *,
    glb_path: Path | None = None,
    node: str = "*",
    material: str | None = None,
    thickness_mm: float = 1.2,
):
    """Load a vibrating patch from ``objects/instruments/drums`` or a user-supplied GLB."""
    sheet = get_sheet_material(material) if material is not None else None
    thickness_m = thickness_mm * 1.0e-3
    if glb_path is not None:
        asset = Asset(glb_path)
        region = (
            Region(node=node, sheet=sheet, thickness=thickness_m, count=96)
            if sheet is not None
            else Region(node=node, rigidity=64.0, density=5.0, count=48)
        )
        selected = asset.select(region)
        if len(selected) != 1:
            matched = sorted(p.name for p in selected)
            raise ValueError(
                f"Pattern {node!r} matched {len(selected)} nodes ({matched}) in {glb_path}; "
                f"pass --node <name> to select one of {sorted(asset.parts)}."
            )
        return asset, selected[0], None, sheet.damping if sheet is not None else 0.008, None

    spec = json.loads(Path(get_asset_path("objects/instruments/drums/instrument.json")).read_text())
    cfg = spec["parts"][part]
    asset = Asset(get_asset_path("objects/instruments/drums/active.glb"), transform=spec["glb_to_link"])
    pins = None
    if cfg["pin_radius_m"]:
        v = asset.parts[part].vertices
        r = v - v.mean(0)
        axis = np.linalg.svd(r, full_matrices=False)[2][-1]
        pins = np.linalg.norm(r - np.outer(r @ axis, axis), axis=1) < cfg["pin_radius_m"]
    if sheet is not None:
        region = Region(node=part, sheet=sheet, thickness=thickness_m, pins=pins, count=96 if en.is_smoke() else 360)
        damping = sheet.damping
    else:
        region = Region(
            node=part,
            tension=cfg["tension"],
            rigidity=cfg["rigidity"],
            density=cfg["density"],
            pins=pins,
            count=48 if cfg["tension"] else 96,
        )
        damping = float(cfg["damping"])
    (patch,) = asset.select(region)
    urdf = get_asset_path("objects/instruments/drums/drums.urdf")
    return asset, patch, np.asarray(cfg["normal"], dtype=float), damping, urdf


def simulate(
    patch,
    normal: np.ndarray | None,
    damping: float,
    urdf: str | None,
    steps: int,
    *,
    mode: str,
    show_viewer: bool,
):
    import genesis as gs
    import torch

    from eden.engine.couplers import AcousticCoupler

    native = mode == "native"
    site, normal = _strike_site_and_normal(patch, normal)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0.0, 0.0, 0.0)),
        show_viewer=show_viewer,
    )
    scene.options.profiling.show_FPS = False
    try:
        with TemporaryDirectory() as tmp:
            if not native and urdf is not None:
                body = scene.add_entity(gs.morphs.URDF(file=urdf, fixed=True))
            else:
                collider = Path(tmp) / "collider.obj"
                _solid_collider_mesh(patch.mesh).export(str(collider))
                body = scene.add_entity(gs.morphs.Mesh(file=str(collider), fixed=True, convexify=False, decimate=False))

            start_pos = site + normal * (RADIUS + 0.004)
            ball = scene.add_entity(
                gs.morphs.Sphere(radius=RADIUS, pos=tuple(start_pos), contype=int(native), conaffinity=int(native)),
                material=gs.materials.Rigid(rho=850.0),
            )
            scene.build(n_envs=1)

        vel = torch.zeros((1, 6), device=gs.device, dtype=gs.tc_float)
        vel[0, :3] = -0.8 * torch.tensor(normal, device=gs.device, dtype=gs.tc_float)
        ball.set_dofs_velocity(vel)

        coupler = AcousticCoupler(patch, body.links[0], damping=damping)
        accel, forces, coords = [], [], []
        for _ in range(steps):
            if native:
                scene.step()
                block = coupler.contacts(other=ball)
            elif patch.sheet is not None:
                block = coupler.sphere(ball.links[0], RADIUS, stiffness=patch.sheet.contact_stiffness, loss=0.22)
                scene.step()
            else:
                block = coupler.sphere(ball.links[0], RADIUS)
                scene.step()
            accel.append(block.acceleration)
            forces.append(block.force)
            coords.append(block.coordinates)

        force_cat = np.concatenate(forces)
        return {
            "force": force_cat,
            "q": np.vstack(coords),
            "stereo": patch.listen(np.vstack(accel), force=force_cat, damping=damping),
            "frequency": patch.frequency,
            "ball_vel": ball.get_vel()[0].cpu().numpy(),
        }
    finally:
        scene.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=DRUM_PARTS, default="snare", help="Drum-kit region to excite")
    parser.add_argument(
        "--mode", choices=("sphere", "native"), default="sphere", help="Two-way sphere or native contact"
    )
    parser.add_argument("--input", type=Path, help="Optional custom GLB asset instead of objects/instruments/drums")
    parser.add_argument("--node", default="*", help="Node wildcard when using --input")
    parser.add_argument(
        "--material",
        help=f"Optional SheetMaterial preset override (presets: {', '.join(sorted(SHEET_MATERIALS))})",
    )
    parser.add_argument("--thickness-mm", type=float, default=1.2, help="Sheet thickness in mm when using --material")
    parser.add_argument("-s", "--steps", type=int, default=2000, help="Number of 0.5 ms simulation steps")
    parser.add_argument("-c", "--cpu", action="store_true", help="Run Genesis on CPU")
    parser.add_argument("-v", "--vis", action="store_true", help="Show Genesis viewer")
    parser.add_argument("-r", "--record", action="store_true", help="Save stereo WAV and NPZ traces")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("renders/regions"), help="Directory for recordings"
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Use a positive step count.")
    _, patch, normal, damping, urdf = load_patch(
        args.part,
        glb_path=args.input,
        node=args.node,
        material=args.material,
        thickness_mm=args.thickness_mm,
    )
    import genesis as gs

    en.init(backend=gs.cpu if args.cpu else gs.gpu)
    steps = 40 if en.is_smoke() else args.steps
    data = simulate(patch, normal, damping, urdf, steps, mode=args.mode, show_viewer=args.vis and not en.is_smoke())
    label = args.input.stem if args.input else args.part
    print(
        f"{label} ({args.mode})  f0={patch.frequency[0]:.1f} Hz  "
        f"peak_force={np.abs(data['force']).max():.2f} N  ball_vel={np.round(data['ball_vel'], 3)}",
        flush=True,
    )
    if args.record:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out = args.output_dir / f"{label}_{args.mode}"
        write_wav(out.with_suffix(".wav"), data["stereo"])
        np.savez_compressed(out.with_suffix(".npz"), **data)
        print(f"Saved {out.with_suffix('.wav')} and {out.with_suffix('.npz')}", flush=True)


if __name__ == "__main__":
    main()

"""Measure a paper airplane launch, card drop, flutter and A4 landing in still air.

---
tier: recipe
capabilities: [solver.aero, solver.mochi]
hardware: gpu-fp64
optional_deps: []
run: uv run python examples/recipes/physics/aero_benchmarks.py
---
"""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import eden as en

# Duration in 5 ms samples, mesh subdivisions, grid spacing, grid size and lower corner.
CASES = {
    "plane": (600, (10, 8), 0.01, (48, 32, 48), (-0.24, -0.16, 0.6975)),
    "card": (160, (8, 8), 0.003, (48, 48, 56), (-0.072, -0.072, 1.416)),
    "flutter": (160, (8, 20), 0.003, (48, 72, 56), (-0.072, -0.108, 1.416)),
    "landing": (140, (10, 8), 0.03, (22, 18, 14), (-0.33, -0.27, -0.015)),
}
DT = 0.0025

# Published single runs, not acceptance thresholds. See docs/guides/aero-benchmarks.md.
STRING = {
    "plane": {"glide_ratio": 0.809},
    "card": {"release_ratio": 0.8827, "net_pitch_deg": 276.0, "regime": "tumble"},
    "flutter": {"release_ratio": 0.8388, "net_pitch_deg": 17.4, "regime": "flutter"},
    "landing": {"first_contact_s": 0.56372},
}


def paper(case):
    import trimesh
    from scipy.spatial import Delaunay

    nx, ny = CASES[case][1]
    u, v = np.mgrid[0 : nx + 1, 0 : ny + 1]
    u, v = u / nx, v / ny - 0.5
    if case == "plane":
        x = 0.297 * u
        y = 2 * v * (0.08727 - 0.073 * u)
        z = np.where(v == 0, 0, 0.02 + np.abs(y) * np.tan(np.deg2rad(7.5)))
        pitch, height, mass = 5, 0.9375, 0.0049896
    else:
        dx, dy = {"landing": (0.297, 0.21), "card": (0.05, 0.05), "flutter": (0.05, 0.125)}[case]
        x, y, z = u * dx, v * dy, u * 0
        pitch, height, mass = (0, 0.2, dx * dy * 0.08) if case == "landing" else (-10, 1.5, dx * dy * 0.2)
    vertices = np.column_stack([a.ravel() for a in (x, y, z)])
    if case == "plane":
        # Reduce the number of panels across the narrowing nose so that
        # adjacent constraints do not sample the same air cell.
        keep = (u < 0.5) | ((u < 0.8) & (np.abs(v) != 0.375)) | (np.abs(v) == 0.5) | (np.abs(v) == 0.125) | (v == 0)
        vertices = vertices[keep.ravel()]
        right = np.flatnonzero(vertices[:, 1] >= 0)
        left = np.flatnonzero(vertices[:, 1] <= 0)
        left = left[np.lexsort((-vertices[left, 1], vertices[left, 0]))]
        wing = Delaunay(vertices[right, :2]).simplices
        faces = np.vstack((right[wing], left[wing[:, ::-1]]))
    else:
        faces = []
        for i in range(nx):
            for j in range(ny):
                a = i * (ny + 1) + j
                b = a + ny + 1
                faces.extend([(a, b, b + 1), (a, b + 1, a + 1)] if (i + j) % 2 else [(a, b, a + 1), (a + 1, b, b + 1)])
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.apply_translation(-mesh.centroid)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(-pitch), [0, 1, 0]))
    mesh.apply_translation([0, 0, height])
    return mesh, mass


def follow(grid, center):
    """Recenter a source-free, still-air box in whole cells, without periodic wrap.

    Copy overlapping MAC faces in world coordinates. Incoming air is at rest.
    Reproject the truncation at the boundary before the next simulation step.
    """
    import torch

    opt = grid.options
    shift = np.rint((center - opt.origin) / grid.dx - np.array(opt.resolution) / 2).astype(int)
    if np.any(np.abs(shift) >= opt.resolution):
        raise ValueError("Air windows do not overlap")
    if not shift.any():
        return
    moved = torch.zeros_like(grid.velocity)
    for j in range(3):
        src = grid.box.component(grid.velocity, j)
        dst = grid.box.component(moved, j)
        for axis, delta in enumerate(shift, 1):
            length = src.size(axis) - abs(int(delta))
            src = src.narrow(axis, max(int(delta), 0), length)
            dst = dst.narrow(axis, max(-int(delta), 0), length)
        dst.copy_(src)
    grid.velocity.copy_(grid.box.project(moved))
    grid.options = opt.model_copy(update={"origin": tuple(opt.origin + shift * grid.dx)})


def simulate(case, samples):
    import genesis as gs

    from eden.engine.solvers.aero import AeroOptions
    from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
    from eden.engine.solvers.mochi.materials import Rigid, Shell

    _, _, h, size, origin = CASES[case]
    card = case in ("card", "flutter")
    subdivisions = 2 if card else 1
    air = AeroOptions(
        resolution=size,
        spacing=h,
        origin=origin,
        anderson_depth=0 if card else 8,
        coupling="strong",
        iterations=120,
        tolerance=1e-7,
        coupling_iterations=180,
        coupling_tolerance=0.002,
        boundaries=("open",) * 4 + ("wall" if case == "landing" else "open", "open"),
    )
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=DT / subdivisions, substeps=1, gravity=(0, 0, -9.81)),
        mochi_options=MochiOptions(
            aero=air,
            boundary_element_type="vertex" if case == "landing" else "P1Q3",
            step_kernel="pipeline",
            n_newton_iterations=64,
            pcg_abs_tol=1e-12,
            newton_abs_tol=1e-4,
            linear_tolerance_strategy="constant",
        ),
        show_viewer=False,
    )
    scene.options.profiling.show_FPS = False
    if case == "landing":
        scene.add_entity(
            gs.morphs.Plane(), material=Rigid(penalty_threshold=0.00015, penalty_smoothing_half_distance=0.00005)
        )
    mesh, mass = paper(case)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "paper.obj"
        mesh.export(path)
        sheet = scene.add_entity(
            gs.morphs.Mesh(file=str(path)),
            material=Shell(
                E={"plane": 5e6, "landing": 3.5e6}.get(case, 3.5e9),
                nu=0.3,
                rho=800 if card else mass / mesh.area / 0.001,
                thickness=0.00025 if card else 0.001,
                penalty_coefficient=1e8 if case == "landing" else 1e6,
                collider_type="none",
                mass_damping=0.0,
            ),
        )
        try:
            scene.build(n_envs=1)
            if case == "plane":
                sheet.set_velocity([[2.789, 0, 0.244]])
            records = []
            aero = scene.mochi_solver.aero
            sweeps = []
            residuals = []
            for i in range(2 * samples + 1):
                if i:
                    for _ in range(subdivisions):
                        scene.step()
                        sweeps.append(aero.sweeps.item())
                        residuals.append(aero.residual.item())
                x = sheet.get_vertices_position()[0].cpu().numpy().copy()
                contact = case == "landing" and bool(sheet.get_vertices_contact_force().abs().max().item())
                if case != "landing":
                    follow(aero.grid, (x.min(0) + x.max(0)) / 2)
                    origin = aero.grid.options.origin
                if np.any(x < origin) or np.any(x > np.array(origin) + h * np.array(size)):
                    raise RuntimeError(f"Left air domain at {i * DT}s")
                records.append((i * DT, x, sheet.get_vertices_velocity()[0].cpu().numpy().copy(), contact))
                if case == "plane" and x[:, 2].min() <= 0:
                    break
            return dict(
                faces=sheet.elems,
                sweeps=np.array(sweeps),
                residuals=np.array(residuals),
                **{k: np.asarray(v) for k, v in zip(("time", "vertices", "velocity", "contact"), zip(*records))},
            )
        finally:
            scene.destroy()


def turns(angles):
    """Count direction changes confirmed by a pitch excursion over two degrees."""
    low = high = angles[0]
    direction = count = 0
    for angle in angles[1:]:
        low, high = min(low, angle), max(high, angle)
        if direction <= 0 and angle - low > 2:
            count += int(direction != 0)
            high, direction = angle, 1
        elif direction >= 0 and high - angle > 2:
            count += int(direction != 0)
            low, direction = angle, -1
    return count


def trajectory(data):
    """Integrate over rest triangles, so stretching does not redistribute mass."""
    vertices = data["vertices"]
    faces = data["faces"]
    a, b, c = vertices[0, faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    weights = np.bincount(faces.ravel(), weights=area.repeat(3), minlength=vertices.shape[1])
    weights /= weights.sum()
    return tuple(np.einsum("i,tij->tj", weights, data[key]) for key in ("vertices", "velocity"))


def pitch_history(vertices):
    x = vertices[0, :, 0]
    chord = vertices[:, np.isclose(x, x.max())].mean(1) - vertices[:, np.isclose(x, x.min())].mean(1)
    return np.rad2deg(np.unwrap(np.arctan2(chord[:, 2], chord[:, 0])))


def card_motion(vertices, vx):
    """Classify the specified observation window at STRING's 5 ms cadence."""
    pitch = pitch_history(vertices[::2])
    net = float(pitch[-1] - pitch[0])
    vx = vx[2::2]
    reversals = int(np.count_nonzero(np.diff(np.sign(vx[np.abs(vx) > 0.01]))))
    n = turns(pitch)
    regime = "tumble" if abs(net) >= 180 else "flutter" if n >= 2 and reversals else "transient"
    return dict(net_pitch_deg=net, pitch_turns=n, drift_reversals=reversals, regime=regime)


def measure(case, data):
    t, x = data["time"], data["vertices"]
    center, v = trajectory(data)
    if not all(np.isfinite(a).all() for a in (t, x, center, v)):
        raise ValueError("Non-finite trajectory")
    result = dict(case=case, duration_s=float(t[-1]), drop_m=float(center[0, 2] - center[-1, 2]))
    if "sweeps" in data:
        result.update(max_sweeps=int(data["sweeps"].max()), max_residual_m_s=float(data["residuals"].max()))
    if case == "plane":
        distance = float(np.linalg.norm(center[-1, :2] - center[0, :2]))
        result.update(
            range_m=distance,
            glide_ratio=distance / result["drop_m"] if x[-1, :, 2].min() <= 0 and result["drop_m"] > 0 else None,
        )
    elif case == "landing":
        hits = t[data["contact"]]
        result.update(
            first_contact_s=float(hits[0]) if hits.size else None, minimum_clearance_m=float(x[:, :, 2].min())
        )
    else:
        # STRING V5 saves frames every 5 ms. Use its ten-step release window.
        last = np.searchsorted(t, 0.5, side="right")
        result["release_ratio"] = float(-v[20, 2] / (9.81 * t[20])) if len(t) > 20 else None
        result.update(card_motion(x[:last], v[:last, 0]))
        if t[-1] < 0.5:
            result["regime"] = None
        if last < len(t):
            result["extended"] = card_motion(x, v[:, 0])
    result["string"] = STRING[case]
    result["eden_minus_string"] = {
        key: result[key] - value
        for key, value in STRING[case].items()
        if isinstance(value, float) and result[key] is not None and (key != "net_pitch_deg" or t[-1] >= 0.5)
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, "all"), default="card", help="Benchmark to run")
    parser.add_argument("-s", "--steps", type=int, help="Limit the number of 5 ms samples")
    parser.add_argument("-c", "--cpu", action="store_true", help="Run on CPU")
    parser.add_argument("-r", "--record", action="store_true", help="Save NPZ and JSON")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("renders/aero"), help="Recording directory")
    parser.add_argument("--video", action="store_true", help="Record and render MP4")
    parser.add_argument("--replay", action="store_true", help="Render saved NPZ")
    args = parser.parse_args()
    if (args.steps is not None and args.steps < 1) or (
        args.replay and (args.video or args.record or args.steps is not None)
    ):
        parser.error("Use positive steps and replay separately from recording.")
    if (args.video or args.replay) and not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg with libx264 or use --record.")
    if not args.replay:
        import genesis as gs

        en.init(backend=gs.cpu if args.cpu else gs.gpu, precision="64")
    for case in CASES if args.case == "all" else (args.case,):
        path = args.output_dir / f"aero_bench_{case}.npz"
        if args.replay:
            with np.load(path) as archive:
                data = dict(archive)
        else:
            data = simulate(case, 3 if en.is_smoke() else min(args.steps or CASES[case][0], CASES[case][0]))
        report = json.dumps(measure(case, data), indent=2, allow_nan=False)
        print(report)
        if args.record or args.video:
            path.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(path, **data)
            path.with_suffix(".json").write_text(report + "\n")
        if args.video or args.replay:
            if __package__:
                from examples.recipes.physics._benchmark_video import render
            else:
                from _benchmark_video import render
            render(path, case, data)


if __name__ == "__main__":
    main()

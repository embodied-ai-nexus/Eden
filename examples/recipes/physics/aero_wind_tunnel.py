"""Measure lift and drag on three fixed plates in a virtual wind tunnel.

---
tier: recipe
capabilities: [solver.aero]
hardware: gpu-fp64
optional_deps: []
run: uv run python examples/recipes/physics/aero_wind_tunnel.py --video
---

Use --cpu for CPU simulation or --record and --replay on separate machines.
Each angle has its own periodic grid. A uniform body force drives the mean
flow before each projection. The free-slip panels have no skin friction.
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch

import eden as en
from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import exchange

DT = 0.002
CHORD = 0.2
SPAN = 0.15


@torch.no_grad()
def simulate(device, steps, speed, angles=(0, 15, 35)):
    options = AeroOptions(resolution=(96, 32, 32), spacing=0.0125, origin=(-0.6, -0.2, -0.2), iterations=100)
    grid = MACGrid(options, len(angles), device=device, dtype=torch.float64)
    u = grid.velocity
    # The upstream edge is high at positive incidence. Sample each mid-surface once.
    theta = u.new_tensor(angles).deg2rad()
    zero = torch.zeros_like(theta)
    chord = torch.stack((theta.cos(), zero, -theta.sin()), dim=1)
    normal = torch.stack((theta.sin(), zero, theta.cos()), dim=1)
    xy = torch.cartesian_prod((u.new_tensor(range(12)) - 5.5) * CHORD / 12, (u.new_tensor(range(9)) - 4) * SPAN / 9)
    points = chord[:, None] * xy[:, :1] + u.new_tensor([0, 1, 0]) * xy[:, 1:]
    normals = normal[:, None].expand_as(points)
    fixed = torch.zeros_like(points)
    inverse_mass = torch.zeros_like(points[..., 0])
    frames = []
    for i in range(steps + 1):
        target = speed * (1 - math.cos(math.pi * min(i / 40, 1))) / 2
        if i:
            # A constant velocity increment preserves discrete incompressibility.
            air = grid.advance(DT)
            air += (u.new_tensor([target, 0, 0]) - air.mean((2, 3, 4)))[:, :, None, None, None]
            projected, _, impulse, slip = exchange(grid, air, points, fixed, normals, inverse_mass)
            u.copy_(projected)
            if not torch.isfinite(slip).all() or slip.abs().max() > options.tolerance:
                raise RuntimeError("Wind tunnel projection failed to converge. Reduce the wind speed.")
        else:
            impulse, slip = fixed, inverse_mass
        # Average the staggered x and z faces to cell centers, then interpolate to y=0.
        mid = u.shape[3] // 2
        section = u[:, :, :, mid - 1 : mid + 1].mean(3)
        field = torch.stack([(section[:, k] + section[:, k].roll(-1, axis)) / 2 for k, axis in [(0, 1), (2, 2)]], 1)
        force = impulse.sum(1) / DT
        frames.append(
            (field.float(), force, u.mean((2, 3, 4)), slip.abs().amax(1), grid.divergence(u).abs().flatten(1).amax(1))
        )
    fields = ("air", "force", "mean_velocity", "slip", "divergence")
    return dict(
        time=np.arange(steps + 1) * DT,
        angles=np.array(angles),
        speed=speed,
        dx=grid.dx,
        chord=CHORD,
        **{name: torch.stack(values).cpu().numpy() for name, values in zip(fields, zip(*frames))},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--cpu", action="store_true", help="Simulate on CPU instead of CUDA")
    parser.add_argument("--speed", type=float, default=2.0, help="Target mean air speed in m/s")
    parser.add_argument("-s", "--steps", type=int, default=200, help="Number of 2 ms steps")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("renders/aero"), help="Recording directory")
    parser.add_argument("-r", "--record", action="store_true", help="Save flow and force histories")
    parser.add_argument("--video", action="store_true", help="Save the recording and render MP4")
    parser.add_argument("--replay", action="store_true", help="Render an existing recording")
    args = parser.parse_args()
    if args.steps < 1 or not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("Use positive steps and finite positive speed.")
    if args.replay and (args.record or args.video):
        parser.error("Use --replay alone with --output-dir.")
    if (args.video or args.replay) and not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg with libx264 or use --record.")
    path = args.output_dir / "wind_tunnel.npz"
    if not args.replay:
        data = simulate("cpu" if args.cpu else "cuda", 3 if en.is_smoke() else args.steps, args.speed)
        for j, angle in enumerate(data["angles"]):
            drag, _, lift = data["force"][-50:, j].mean(0)
            print(
                json.dumps(
                    {
                        "angle_deg": int(angle),
                        "drag_N": drag,
                        "lift_N": lift,
                        "slip": data["slip"][:, j].max(),
                        "divergence": data["divergence"][:, j].max(),
                    },
                    allow_nan=False,
                )
            )
        if args.record or args.video:
            path.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(path, **data)
    if args.video or args.replay:
        from _aero_video import render

        render(path, "wind_tunnel")


if __name__ == "__main__":
    main()

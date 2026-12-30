"""Drape different cloth grids over boxes in one NeDO batch and rewind a single environment.

---
tier: recipe
capabilities: [solver.nedo, scene.heterogeneous]
hardware: cpu
optional_deps: []
run: uv run python examples/recipes/nedo/batch.py --cpu
---

Environments 0 and 2 share a native scene. Compare their corner heights after
pulling only in environment 2, then compare their clocks after restoring it.
"""

import argparse
import logging
from functools import partial

import eden  # isort: skip
import genesis as gs
import torch

from eden.engine.solvers.nedo import NedoBatch, NedoCloth, NedoClothGrid, NedoOptions, NedoRigid, create_nedo_scene


def make_scene(count, *, columns, box_x):
    """Build one parallel scene for all environments with the same layout."""
    scene = create_nedo_scene(
        nedo_options=NedoOptions(network_backend="quadrants", precision="fp32", soft_contact_gap=0.01),
        sim_options=gs.options.SimOptions(dt=1 / 300),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane(), name="ground")
    for i, x in enumerate(box_x):
        box = gs.morphs.Box(size=(0.08, 0.08, 0.10), pos=(x, 0, 0.055))
        scene.add_entity(box, material=NedoRigid(), name=f"box{i}")
    rows, cell = 8, 0.02
    corner = (-columns * cell / 2, -rows * cell / 2, 0.12)
    scene.add_entity(
        NedoClothGrid(dim_x=columns, dim_y=rows, cell_x=cell, cell_y=cell, pos=corner),
        material=NedoCloth(density=0.2, particle_radius=0.003),
        name="cloth",
    )
    scene.build(n_envs=count)
    return scene


def report(batch, stage):
    particles = batch.get_particles_pos()
    bodies, _ = batch.get_bodies_pose()
    print(f"\n{stage}")
    print("env  layout   particles  boxes  time (ms)  corner z (mm)  mean box z (mm)")
    for env, key in enumerate(batch.layouts):
        scene, lane = batch.locate(env)
        time_ms = 1000 * scene.get_time()[lane].item()
        start, end = batch.particle_offsets[env : env + 2]
        first, last = batch.body_offsets[env : env + 2]
        boxes = bodies[first:last]
        corner_z = 1000 * particles[start, 2].item()
        box_z = 1000 * boxes[:, 2].mean().item()
        print(f"{env:3}  {key:7}  {end - start:9}  {len(boxes):5}  {time_ms:9.2f}  {corner_z:13.2f}  {box_z:15.2f}")


def advance(batch, steps):
    for _ in range(steps):
        batch.step()
    # Surface errors from the last step before a reset can clear them.
    for _, scene, _ in batch.groups():
        scene.sim.check_errno()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--cpu", action="store_true", help="Use the CPU even when CUDA is available")
    parser.add_argument("-s", "--steps", type=int, default=24, help="Steps per phase, before and during the pull")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    steps = min(args.steps, 2) if eden.is_smoke() else args.steps
    factories = {
        "narrow": partial(make_scene, columns=8, box_x=(0.0,)),
        "wide": partial(make_scene, columns=12, box_x=(-0.06, 0.06)),
    }
    backend = gs.cpu if args.cpu or not torch.cuda.is_available() else gs.cuda
    eden.init(backend=backend, logging_level=logging.WARNING)
    try:
        with NedoBatch(["narrow", "wide", "narrow"], factories) as batch:
            advance(batch, steps)
            saved = batch.get_state()
            report(batch, "Checkpoint")

            # Each cloth starts at its own offset in the packed particle tensor.
            force = torch.zeros_like(batch.get_particles_pos())
            force[batch.particle_offsets[2], 2] = 0.002  # 2 mN upward on the first corner
            batch.set_particles_external_force(force)
            advance(batch, steps)
            report(batch, "After pulling the corner in environment 2")

            batch.reset([2], state=saved)
            report(batch, "After restoring only environment 2")
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()

from pathlib import Path

import pytest
import torch

from eden.engine.solvers.nedo import install_nedo_solver
from eden.engine.solvers.nedo.morphs import cloth_grid
from tests.engine.solvers.nedo.free_fall import NedoFreeFallStepper

pytestmark = pytest.mark.usefixtures("genesis_on_cpu")


def test_cape_tracks_only_its_own_wearer():
    from eden.envs.base import EnvBase
    from eden.options import EnvOptions, SceneOptions
    from eden.options.entities import BoxOptions
    from examples.recipes.nedo.robot_garment import add_cape, add_shirt

    env = EnvBase(
        env_options=EnvOptions(num_envs=2, sim_dt=1 / 300, decimation=1),
        scene_options=SceneOptions(wearer=BoxOptions(default_root_pos=(0, 0, 1))),
    )
    try:
        solver = install_nedo_solver(env.scene)
        # A small unpinned mesh exercises the shared scene without a Hub download.
        mesh = cloth_grid(dim_x=2, dim_y=2, cell_x=0.05, cell_y=0.05, mass=0.01)
        shirt = add_shirt(env, mesh, robot_name="wearer")
        cape = add_cape(env, robot_name="wearer", collar=(-0.12, 0, 0.25), width=0.3, length=0.5)
        solver.set_stepper(NedoFreeFallStepper())
        env.build()
        assert len(shirt.fixed_particles) == 0
        wearer = env.entities["wearer"]
        wearer.set_pos(torch.tensor([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]]))
        wearer.set_quat(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]))
        # Gravity moves the wearer during step(). A pre-step target would miss this motion.
        initial_z = cape.get_particles_pos()[0, :, 2]
        env.step()
        first, second = cape.get_particles_pos()
        # The second collar turns 180 degrees about Z and translates. Both hems fall freely.
        pins = cape.fixed_particles
        assert 0 < len(pins) < len(first)
        dz = wearer.get_pos()[0, 2] - 1
        assert dz < 0
        torch.testing.assert_close(first[pins, 2], initial_z[pins] + dz)
        expected = first.clone()
        expected[pins, :2] = -first[pins, :2]
        expected[pins, 0] += 0.1
        torch.testing.assert_close(second, expected)
    finally:
        env.destroy()


def test_oli_shirt_fit():
    import trimesh

    from eden.utils.misc import get_assets_dir
    from examples.recipes.nedo.robot_garment import SHIRT_ASSET, shirt_mesh

    if not Path(get_assets_dir(SHIRT_ASSET)).is_file():
        pytest.skip("Run the T-shirt recipe once to cache the Mochi mesh.")

    shirt = shirt_mesh()
    mesh = trimesh.Trimesh(shirt.positions, shirt.faces, process=False)
    assert shirt.active.all()
    assert mesh.body_count == 1 and mesh.is_winding_consistent
    assert len(mesh.outline().entities) == 4
    assert mesh.extents[1] == pytest.approx(0.9)  # cuff to cuff along the torso's Y axis
    assert mesh.bounds[1, 2] == pytest.approx(0.44)

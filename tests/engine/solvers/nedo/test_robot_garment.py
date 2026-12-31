import pytest
import torch

from tests.engine.solvers.nedo.free_fall import NedoFreeFallStepper

pytestmark = pytest.mark.usefixtures("genesis_on_cpu")


def test_cape_tracks_only_its_own_wearer():
    from eden.envs.base import EnvBase
    from eden.options import EnvOptions, SceneOptions
    from eden.options.entities import BoxOptions
    from examples.recipes.nedo.robot_garment import add_cape

    env = EnvBase(
        env_options=EnvOptions(num_envs=2, sim_dt=1 / 300, decimation=1),
        scene_options=SceneOptions(wearer=BoxOptions(default_root_pos=(0, 0, 1))),
    )
    try:
        cape = add_cape(env, robot_name="wearer", collar=(-0.12, 0, 0.25), width=0.3, length=0.5)
        env.scene.nedo_solver.set_stepper(NedoFreeFallStepper())
        env.build()
        wearer = env.entities["wearer"]
        wearer.set_pos(torch.tensor([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]]))
        wearer.set_quat(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]))
        env.step()
        first, second = cape.get_particles_pos()
        # The second collar turns 180 degrees about Z and translates. Both hems fall freely.
        pins = cape.fixed_particles
        assert 0 < len(pins) < len(first)
        expected = first.clone()
        expected[pins, :2] = -first[pins, :2]
        expected[pins, 0] += 0.1
        torch.testing.assert_close(second, expected)
    finally:
        env.destroy()


def test_shirt_has_open_neck_hem_and_armholes():
    import trimesh

    from examples.recipes.nedo.robot_garment import shirt_mesh

    shirt = shirt_mesh()
    mesh = trimesh.Trimesh(shirt.positions, shirt.faces, process=False)
    assert mesh.body_count == 1
    assert mesh.is_winding_consistent
    assert len(mesh.outline().entities) == 4
    assert shirt.active.all()

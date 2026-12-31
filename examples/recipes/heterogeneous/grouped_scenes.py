"""Plan and simulate every left and right object pair in two different layouts.

---
tier: recipe
capabilities: [scene.heterogeneous]
hardware: cpu
optional_deps: []
run: uv run python examples/recipes/heterogeneous/grouped_scenes.py --cpu
---
"""

from argparse import ArgumentParser

import eden as en
import genesis as gs

from eden.envs.grouped import GroupedEnv
from eden.options import (
    BoxOptions,
    EnvOptions,
    GroupedEntityOptions,
    GroupedSceneOptions,
    PlaneOptions,
    SceneOptions,
    SphereOptions,
)


def make_layout(*, walled: bool) -> SceneOptions:
    left = GroupedEntityOptions(
        default_root_pos=(-0.3, 0.0, 0.5),
        grouped_entities=[BoxOptions(), SphereOptions(radius=0.08)],
    )
    variants = [BoxOptions(), SphereOptions(radius=0.08)]
    if walled:
        variants.append(BoxOptions(size=(0.2, 0.2, 0.2)))
    right = GroupedEntityOptions(default_root_pos=(0.3, 0.0, 0.5), grouped_entities=variants)
    scene = SceneOptions(plane=PlaneOptions(), left=left, right=right)
    if walled:
        scene.wall = BoxOptions(size=(1.5, 0.1, 0.5), is_fixed_base=True, default_root_pos=(0.0, 0.5, 0.25))
    return scene


def main():
    parser = ArgumentParser()
    parser.add_argument("-c", "--cpu", action="store_true", help="Run on CPU instead of the GPU")
    parser.add_argument("-s", "--steps", type=int, default=100, help="Number of simulation steps")
    args = parser.parse_args()

    scenes = GroupedSceneOptions(grouped_scenes=[make_layout(walled=False), make_layout(walled=True)], weights=[2, 3])
    env = EnvOptions(num_envs=10)
    plan = scenes.plan(env.num_envs)
    for layout in plan.layouts:
        print(f"Layout {layout.scene_idx} covers {layout.names} in this order: {layout.choices}")
    print(f"Building {len(plan.groups)} native scenes for {env.num_envs} rows")

    en.init(backend=gs.cpu if args.cpu else gs.gpu)
    with GroupedEnv(env_options=env, scene_options=scenes, plan=plan, max_groups=2) as batch:
        batch.reset()
        for _ in range(5 if en.is_smoke() else args.steps):
            batch.step()
        print("Layout by global row", batch.env_variant_idx.tolist())
        for name in ("left", "right"):
            ids = batch.gather(lambda child, key=name: child.entities[key].env_variant_idx)
            print(f"{name} variant by global row", ids.tolist())


if __name__ == "__main__":
    main()

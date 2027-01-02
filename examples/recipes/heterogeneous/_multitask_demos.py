"""Optional behavior cloning with dataset aggregation for the two-task Franka example.

The scripted controller only labels training data. PPO and deployment use the same
51-input MLP as the from-scratch recipe. No demonstration files are required.
"""

from pathlib import Path

import torch

from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper
from eden.utils.geom import quat_box_minus, quat_from_euler_xyz, quat_mul

# Both layouts use identical policy and clean critic slices, with the goal last.
EE_POSITION = slice(21, 24)
EE_ORIENTATION = slice(24, 28)
FINGERS = slice(28, 30)
OBJECT = slice(32, 35)
RELATIVE = slice(39, 42)
PREVIOUS_GRIPPER = 48
GOAL = slice(49, 51)


def expert_action(state: torch.Tensor) -> torch.Tensor:
    """Reach from above, close across the object's sides, lift, then deliver only the can."""
    hand = state[:, EE_POSITION]
    quat = state[:, EE_ORIENTATION]
    width = state[:, FINGERS].mean(-1)
    obj = state[:, OBJECT]
    can = state[:, GOAL][:, 1].bool()
    closed = state[:, PREVIOUS_GRIPPER] > 0
    grasp_z = torch.where(can, 0.865, 0.822)
    xy_error = torch.linalg.vector_norm(hand[:, :2] - obj[:, :2], dim=1)
    # The near side of the target quadrant is within easy reach of the Panda.
    target = torch.zeros_like(hand)
    target[:, 0] = can * 0.166
    target[:, 1] = can * 0.345
    target[:, 2] = torch.where(can, 1.008, 0.94)
    aligned = (xy_error < 0.012) & ((hand[:, 2] - grasp_z).abs() < 0.008)
    at_bin = can & (obj[:, 1] > 0.276) & (obj[:, 0] > 0.115)
    ready = can & ((hand[:, :2] - target[:, :2]).norm(dim=-1) < 0.026)
    release = at_bin & (~closed | ready)
    hold = (aligned | closed) & ~release
    grasp = hold & (width < torch.where(can, 0.027, 0.022))
    # Descend after alignment. Move horizontally only once the can clears the rim.
    aim = obj.clone()
    aim[:, 2] = grasp_z + ((xy_error - 0.014) * 5.0).clamp(0, 0.105) * (~hold)
    up = aim.clone()
    up[:, 2] = target[:, 2]
    carry = ((hand[:, 2] - torch.where(can, 0.963, 0.89)) / 0.025).clamp(0, 1)
    up[:, :2] = aim[:, :2] + (target[:, :2] - aim[:, :2]) * carry[:, None]
    aim = torch.where(grasp[:, None], up, aim)
    target[:, 2] = 1.073
    aim = torch.where(release[:, None], target, aim)
    # Tilt as the arm extends to keep the wrist within its joint limits.
    angle = (0.15 + 0.31 * ((hand[:, 1] + 0.04) / 0.30).clamp(0, 1)) * can
    down = torch.zeros_like(quat)
    down[:, 2] = -1.0
    orientation = quat_mul(quat_from_euler_xyz((angle - 0.15) * 0.9, -angle, torch.zeros_like(angle)), down)
    delta = (aim - hand) / 0.031
    rot = quat_box_minus(orientation, quat) / 0.5
    gripper = torch.where(hold, 1.0, -1.0)[:, None]
    return torch.cat([delta.clamp(-1.8, 1.8), rot.clamp(-0.7, 0.7), gripper], 1)


def initialize_actor(env: RslRlVecEnvWrapper, runner, output: Path) -> None:
    """Label progressively more learner-visited states before starting standard PPO."""
    actor = runner.alg.actor
    inputs, labels = [], []
    mask = torch.zeros(51, device=env.device)
    for selected in (EE_POSITION, EE_ORIENTATION, FINGERS, OBJECT, RELATIVE, PREVIOUS_GRIPPER, GOAL):
        mask[selected] = 1
    schedule = [(1.0, 0.07), (0.5, 0.07), (0.2, 0.10), (0.1, 0.10), (0.0, 0.07), (0.0, 0.10)]
    for i, (mix, noise) in enumerate(schedule):
        with torch.no_grad():
            obs, _ = env.reset()
            if obs["policy"].shape != (env.num_envs, 51):
                raise ValueError("The expert expects the Lift and PickPlace-can recipe's 51 observations.")
            for _ in range(env.max_episode_length):
                expert = expert_action(obs["critic"])
                inputs.append(obs["policy"].clone())
                labels.append(expert)
                action = expert if i == 0 else mix * expert + (1.0 - mix) * actor(obs)
                obs, *_ = env.step(action + noise * torch.randn_like(action))
            x, y = torch.cat(inputs), torch.cat(labels)
            if i == 0:
                actor.obs_normalizer.update(x)
                # Keep the learner's input scale fixed as the visited states change.
                actor.obs_normalizer.until = 1
                actor.mlp[0].weight.mul_(mask)
            x = actor.obs_normalizer(x) * mask
        steps = 2600 if i == 0 else 1500
        optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=0.001 if i == 0 else 0.00035)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=2e-5)
        for _ in range(steps):
            idx = torch.randint(0, len(x), (1024,), device=env.device)
            loss = (actor.mlp(x[idx]) - y[idx]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        print(f"Demonstration round {i + 1} trained on {len(x)} pairs, last minibatch MSE {float(loss.detach()):.5f}")
    runner.save(str(output / "warm.pt"))
    env.reset()

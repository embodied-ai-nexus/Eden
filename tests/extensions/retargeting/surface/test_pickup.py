"""Real composite rigs, without a GRAB dataset dependency."""

import numpy as np
import pytest
import torch

from eden.extensions.retargeting.common.kinematics import RigKinematics
from eden.extensions.retargeting.surface.evaluation import replay_tracking
from eden.extensions.retargeting.surface.pickup import BottlePickupPlanner, plan_bottle_pickup
from eden.extensions.retargeting.surface.rig import SurfaceRig
from eden.extensions.retargeting.surface.solver import BatchResult
from eden.options import EnvOptions, SceneOptions
from eden.options.entities import BoxOptions, CylinderOptions
from eden.options.materials import RigidMaterialOptions
from eden.options.robots.composite import G1Wuji, OliWuji
from eden.utils.configs import EdenConfig
from eden.utils.geom import quat_from_axis_angle
from tests.support.envs import build_env


@pytest.fixture(scope="module", params=[G1Wuji, OliWuji])
def pickup_scene(request):
    robot = request.param
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1, friction_cone="elliptic", sim_substeps=5, constraint_timeconst=0.002),
            scene_options=SceneOptions(
                robot=robot(),
                support=BoxOptions(size=(0.45, 0.54, 0.03), fixed=True, default_root_pos=(-0.04, -0.09, 1.1245)),
                cylinder=CylinderOptions(
                    radius=0.0301,
                    height=0.12,
                    default_root_pos=(3.0, 0.0, 1.0),
                    material=RigidMaterialOptions(rho=187.0),
                ),
            ),
        )
    )
    kin = RigKinematics(env, ["robot", "left_hand", "right_hand"])
    g1 = robot is G1Wuji
    seed = np.zeros(kin.n_q)
    seed[:3] = (0.0, 0.6, 0.8 if g1 else 0.91)
    seed[3:7] = quat_from_axis_angle(np.array([0.0, 0.0, -1.45]))
    for joint, angle in {
        "waist_yaw": 0.30,
        "waist_pitch": 0.32,
        "right_shoulder_pitch": -1.2 if g1 else -0.7,
        "right_shoulder_roll": -1.0 if g1 else -0.5,
        "right_elbow": 0.5 if g1 else -1.4,
        "right_wrist_pitch": 0.45,
        "right_wrist_roll": -0.4,
    }.items():
        seed[kin.n_base_q + kin.var_names[kin.n_base_v :].index(joint + "_joint")] = angle
    center = np.array([-0.04, 0.0, 1.2])
    return env, kin, seed, center


def test_pickup_plan_and_actuated_replay(pickup_scene):
    env, kin, seed, center = pickup_scene
    plan = plan_bottle_pickup(kin, seed, center, duration=3.0)
    rig = SurfaceRig(kin)
    assert plan.qpos.shape == (91, kin.n_q)
    assert (plan.qpos[:, 7:] >= kin.joint_lower - 1e-6).all()
    assert (plan.qpos[:, 7:] <= kin.joint_upper + 1e-6).all()
    np.testing.assert_allclose(plan.centers[0], center)
    np.testing.assert_allclose(plan.centers[-1] - center, [0.0, 0.06, 0.10])
    np.testing.assert_array_equal(plan.qpos[-1], plan.qpos[-15])
    p, R = rig.fk(rig.tensor(plan.qpos[[0, -1]]))
    wrist = rig.names.index("r_wrist")
    x = p[:, wrist] + R[:, wrist] @ rig.tensor([0.006, 0.055, -0.092])
    np.testing.assert_allclose(x.cpu().numpy(), center + np.array([[0.0, 0.0, 0.007], [0.0, 0.060, 0.118]]), atol=0.002)
    with pytest.raises(ValueError, match="offsets"):
        replay_tracking(env, kin, plan.qpos[:4], plan.fps, feedback=plan.feedback)
    # Both paths coincide at the seating check and only diverge afterwards.
    np.testing.assert_allclose(plan.feedback.tilt_delta[:34], 0, atol=1e-7)
    assert np.abs(plan.feedback.tilt_delta[-1]).max() > 0.01
    prop = env.entities["cylinder"]
    heights = []

    def observe(i, measured):
        heights.append(prop.get_pos()[0, 2].item())

    # Only the first frame can initialize the cylinder. Even a deliberately
    # wrong scoring path must leave it free under gravity.
    scoring = plan.centers.copy()
    scoring[1:, 2] -= 0.30
    stats = replay_tracking(
        env, kin, plan.qpos, plan.fps, feedback=plan.feedback, prop=prop, centers=scoring, observe=observe
    )
    assert len(heights) == stats["steps"] == 600
    # Check every sample of the last second. A bounce cannot satisfy this.
    assert stats["right_hand_prop_contact_fraction"] > 0.75
    assert abs(heights[19] - center[2]) < 0.003
    assert min(heights[-200:]) > center[2] + 0.05
    with pytest.raises(ValueError, match="xyz"):
        plan_bottle_pickup(kin, seed, [0.0, np.nan, 1.0])
    with pytest.raises(ValueError, match="2.5 seconds"):
        plan_bottle_pickup(kin, seed, center, duration=2)
    with pytest.raises(ValueError, match="workspace"):
        plan_bottle_pickup(kin, seed, [10.0, 0.0, 1.2])


def _clip(seed, center):
    q = torch.tensor(np.stack((seed, seed)))
    q[0, 0] += 0.1
    pose = torch.tensor(np.array([[*center, 1.0, 0.0, 0.0, 0.0], [*center, 1.0, 0.0, 0.0, 0.0]]))
    pose[1, 2] += 0.15
    zero = torch.zeros(1, 2)
    return BatchResult(q[None], {"waterbottle": pose[None]}, zero == 0, zero, zero, zero.bool(), zero.bool())


def test_surface_pickups_skip_unrelated_clips_and_preserve_order(pickup_scene):
    env, kin, seed, center = pickup_scene
    env.reset()
    planner = BottlePickupPlanner(kin)
    first = _clip(seed, center + [0.0, 0.0, 0.008])
    other = _clip(seed, center)
    other.object_poses.clear()
    shifted = seed.copy()
    shifted[1] += 0.02
    second = _clip(shifted, center + [0.002, 0.02, 0.008])
    before = first.qpos.clone()
    obj = first.object_poses["waterbottle"].clone()
    plans = planner.from_surface([second, other, first], seed_frame=1, duration=3)
    assert plans[1] is None
    assert planner.from_surface([], seed_frame=1) == []
    assert planner.from_surface([other], seed_frame=1) == [None]
    assert torch.equal(first.qpos, before) and torch.equal(first.object_poses["waterbottle"], obj)
    for plan, pose, origin in ((plans[0], shifted, center + [0.002, 0.02, 0.0]), (plans[2], seed, center)):
        solo = plan_bottle_pickup(kin, pose, origin, duration=3.0)
        np.testing.assert_allclose(plan.centers, solo.centers)
        np.testing.assert_allclose(plan.initial_quat, [1, 0, 0, 0])
        np.testing.assert_allclose(plan.qpos, solo.qpos, atol=1e-9, rtol=0)
        np.testing.assert_allclose(plan.feedback.offset, solo.feedback.offset, atol=1e-9, rtol=0)
        np.testing.assert_allclose(plan.feedback.tilt_delta, solo.feedback.tilt_delta, atol=1e-9, rtol=0)
    with pytest.raises(ValueError, match="frame 2"):
        planner.from_surface([first], seed_frame=2)
    first.failed[0, 1] = True
    with pytest.raises(ValueError, match="successful solve"):
        planner.from_surface([first], seed_frame=1)


def test_arm_only_kinematics_agree_with_full_rig(pickup_scene):
    from eden.extensions.retargeting.surface.pickup import _Arm

    env, kin, seed, _ = pickup_scene
    env.reset()
    planner = BottlePickupPlanner(kin)
    rig, cols = planner.rig, planner.arm
    q = rig.tensor(seed).repeat(4, 1)
    arm = _Arm(rig, q[:1], cols)
    joint = q[:, 7 + cols] + rig.tensor(np.random.default_rng(17).normal(0, 0.1, (4, 7)))
    q[:, 7 + cols] = joint
    p, R = rig.fk(q)
    wrist = rig.index([rig.names.index("r_wrist")])
    point = p[:, wrist] + R[:, wrist] @ rig.tensor([0.006, 0.055, -0.092])
    v, w = rig.jacobian(q, p, R, wrist, point)
    actual, basis, axis, lever = arm.state(joint[None])
    torch.testing.assert_close(actual[0], point[:, 0])
    torch.testing.assert_close(basis[0], R[:, wrist[0]])
    torch.testing.assert_close(axis[0].mT, w[:, 0, :, 6 + cols])
    torch.testing.assert_close(torch.linalg.cross(axis, lever)[0].mT, v[:, 0, :, 6 + cols])

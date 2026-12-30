"""Integration tests with real Genesis scenes and independent FK."""

import numpy as np
import pytest
import torch

import eden as en
from eden.extensions.retargeting.otretarget.kinematics import RigKinematics
from eden.extensions.retargeting.surface.rig import SurfaceRig
from eden.options import EnvOptions, SceneOptions
from eden.options.robots.composite import G1Wuji
from eden.utils.configs import EdenConfig
from tests.support.envs import build_env


@pytest.fixture(scope="module", params=["g1", "wuji", "both"])
def kin(request):
    robot = {"g1": en.robots.G1Dofs29, "wuji": lambda: en.robots.WujiHand2_2_R(is_fixed_base=True), "both": G1Wuji}[
        request.param
    ]()
    env = build_env(EdenConfig(env_options=EnvOptions(num_envs=1), scene_options=SceneOptions(robot=robot)))
    return RigKinematics(env, ["robot", "left_hand", "right_hand"] if request.param == "both" else ["robot"])


def poses(kin, n=5):
    rng = np.random.default_rng(1)
    joint = rng.uniform(
        np.maximum(kin.joint_lower, -0.6), np.minimum(kin.joint_upper, 0.6), size=(n, len(kin.joint_lower))
    )
    if kin.floating:
        quat = rng.normal(size=(n, 4))
        return np.column_stack((rng.normal(size=(n, 3)), quat / np.linalg.norm(quat, axis=1, keepdims=True), joint))
    return joint


def test_fk_and_jacobian(kin):
    q = poses(kin)
    reference = []
    for pose in q:
        kin.set_configuration(pose)
        p, R = kin.link_poses()
        reference.append((p, R, kin.link_jacobians(p, R)))
    rig = SurfaceRig(kin, dtype=torch.float64)
    x = rig.tensor(q)
    with pytest.raises(ValueError, match="Expected q"):
        rig.fk(x[:, : rig.offset + 1], fused=True)
    p, R = rig.fk(x)
    jv, jw = rig.jacobian(x, p, R, rig.index(np.arange(len(rig.names))), p)
    for actual, expected in zip((p, R, torch.cat((jv, jw), 2)), zip(*reference)):
        np.testing.assert_allclose(actual.cpu(), np.stack(expected), atol=1e-5)


def _problem(kin):
    from eden.extensions.retargeting.surface.solver import SurfaceRetargeter, Targets

    rig = SurfaceRig(kin, dtype=torch.float64)
    rng = np.random.default_rng(6)
    links = rig.index(np.arange(len(rig.names)))
    local = rig.tensor(rng.normal(size=(len(links), 8, 3)) * 0.02)
    normals = torch.nn.functional.normalize(local, dim=-1)
    solver = SurfaceRetargeter(rig, links, local, normals)
    q = rig.tensor(poses(kin, 6))
    p, R = rig.fk(q)
    shape = (2, 3, *local.shape)
    target = Targets((p.unsqueeze(-2) + local @ R.mT).reshape(shape), (normals @ R.mT).reshape(shape))
    return rig, solver, q.reshape(2, 3, -1), target


def test_moments_equal_all_rows(kin):
    _rig, solver, q, target = _problem(kin)
    H, g, c, R, v, w = solver._system(q.flip(1).flatten(0, 1), *solver._moments(target))
    from eden.utils.geom import skew

    d = solver.dx @ R.mT
    n = solver.normals @ R.mT
    J = torch.cat((v.unsqueeze(2) - skew(d) @ w.unsqueeze(2), -0.03 * skew(n) @ w.unsqueeze(2)), 2).flatten(1, 3)
    r = torch.cat(
        (c.unsqueeze(2) + d - target.points.flatten(0, 1), 0.03 * (n - target.normals.flatten(0, 1))), 2
    ).flatten(1)
    torch.testing.assert_close(H, J.mT @ J / solver.k, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(g, (J.mT @ r.unsqueeze(-1)).squeeze(-1) / solver.k, atol=1e-9, rtol=1e-9)


def test_batch_fixed_and_free(kin):
    from eden.extensions.retargeting.surface.solver import Anchors, ObjectTrack, Targets

    rig, solver, q, target = _problem(kin)
    start = q.clone()
    start[..., rig.offset :] += 0.08
    sample = rig.index([0, 3, 7])
    a = target.points[:, :, 0, sample].clone()
    pose = rig.tensor([0, 0, 0, 1, 0, 0, 0]).expand(2, 3, 7).clone()
    pose[..., 0] += 0.02
    weight = torch.full_like(a[..., 0], 2.0)
    grasp = Anchors(sample, a, weight)
    held = ObjectTrack(pose, grasp, False)
    fixed = ObjectTrack(pose, Anchors(sample, a - pose[:, :, :1, None], weight * 0), True)
    valid = torch.tensor([[True, True, True], [True, True, False]], device=q.device)
    result = solver.retarget_motion(target, start, objects={"free": held, "fixed": fixed}, valid=valid, smooth=0)
    assert not result.failed.any()
    assert result.object_poses["free"][valid][:, 0].abs().mean() < 0.015
    assert torch.equal(result.object_poses["fixed"], pose)
    assert (result.qpos[..., rig.offset :] <= rig.upper).all()
    assert (result.qpos[..., rig.offset :] >= rig.lower).all()
    assert result.position_rmse_m[valid].mean() < 0.004
    alone = solver.retarget_motion(Targets(target.points[1:, :2], target.normals[1:, :2]), start[1:, :2])
    together = solver.retarget_motion(target, start, valid=valid)
    torch.testing.assert_close(alone.qpos, together.qpos[1:, :2], atol=1e-7, rtol=1e-6)
    with pytest.raises(ValueError, match="valid"):
        solver.retarget_motion(target, start, valid=~valid)


def test_mesh_and_landmark_terms(kin):
    import trimesh

    from eden.extensions.retargeting.surface import Anchors, ObjectField, mesh_track

    rig, solver, q, target = _problem(kin)
    field = ObjectField.bake(trimesh.creation.box((0.08,) * 3), rig, resolution=28)
    d, normal = field.query(rig.tensor([[0.037, 0, 0], [0, 0.043, 0], [0.20, 0, 0]]))
    torch.testing.assert_close(d[:2], rig.tensor([-0.003, 0.003]), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(normal[:2], rig.eye[:2], atol=1e-6, rtol=1e-6)
    assert d[2].isinf()
    x = target.points[:, :, 0, 0]
    pose = rig.tensor([0, 0, 0, 1, 0, 0, 0]).expand(2, 3, 7).clone()
    pose[:, :, :3] = x + rig.tensor([0.04, 0, 0])
    track = mesh_track(target.points, pose, field, fixed=False)
    assert track.anchors.sample[0] == 0
    assert (track.anchors.weight[..., 0] > 0.49).all()
    landmarks = Anchors(rig.index([0]), x.unsqueeze(-2), torch.ones_like(x[..., :1]))
    out = solver.retarget_motion(target, q, landmarks=landmarks, objects={"prop": track}, iterations=3)
    assert not out.failed.any() and torch.isfinite(out.object_poses["prop"]).all()


def test_template_transfer_and_padded_batch():
    from dataclasses import replace

    from eden.extensions.retargeting.otretarget import RigPreset
    from eden.extensions.retargeting.surface import SurfaceMap, box_track
    from tests.extensions.retargeting.otretarget.conftest import identity_options, robot_demonstration, squat

    env = build_env(
        EdenConfig(env_options=EnvOptions(num_envs=1), scene_options=SceneOptions(robot=en.robots.G1Dofs29()))
    )
    kin = RigKinematics(env, ["robot"])
    q = squat(kin, n_frames=5)
    demo = robot_demonstration(kin, q)
    opts = identity_options(kin)
    preset = RigPreset(("robot",), {}, tuple(opts["correspondences"]), opts["style_links"])
    mapping = SurfaceMap(kin, preset, demo)
    shifted = demo.translated(np.array([0.25, 0.0, 0.0]))
    short = replace(
        shifted, vertices=shifted.vertices[:2], joint_pos=shifted.joint_pos[:2], joint_rot=shifted.joint_rot[:2]
    )
    goal, raw, initial, valid = mapping.encode_batch([demo, short])
    assert valid.sum(1).tolist() == [5, 2]
    with pytest.raises(ValueError, match="Recalibrate"):
        mapping.encode(replace(demo, rest_vertices=demo.rest_vertices * 1.2))
    r = mapping.rig
    obj = r.tensor([2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).expand(2, 5, 7)
    track = box_track(raw, obj, r.tensor([0.025] * 3))
    assert not track.anchors.sample.numel()
    out = mapping.solver.retarget_motion(goal, initial, valid=valid, objects={"box": track}, floor=0.0)
    assert out.position_rmse_m[valid].max() < 0.001
    torch.testing.assert_close(out.qpos[1, :2, 0] - out.qpos[0, :2, 0], r.tensor([0.25, 0.25]), atol=2e-4, rtol=0)

    import trimesh

    from eden.extensions.retargeting.otretarget.retargeter import InteractionObject
    from eden.extensions.retargeting.surface import SurfacePipeline

    opts = {"iterations": 2, "refinement": 2, "floor": None, "self_collision": False, "interactions": "v4"}
    stable = mapping.retarget([short, demo], **opts)
    alone = mapping.retarget([short], **opts)
    assert stable.valid.sum(1).tolist() == [2, 5]
    torch.testing.assert_close(stable.qpos[:1, :2], alone.qpos, rtol=0, atol=0)
    with pytest.raises(ValueError, match="batch_mode"):
        mapping.retarget([short], batch_mode="other")
    for bad in (-1, 0, 1.4, True):
        with pytest.raises(ValueError, match="keyframe_stride"):
            mapping.retarget([short], keyframe_stride=bad, **opts)
    from eden.extensions.retargeting.surface import ObjectField

    field = ObjectField.bake(trimesh.creation.box((0.1,) * 3), r, resolution=10)
    # A full-rate fixed obstacle must keep its exact input. The movable
    # prop exercises dense verification after expansion, including padding.
    fixed = obj.clone()
    fixed[..., 1] = r.tensor([0.0, 0.03, 0.07, 0.09, 0.12])
    mixed = mapping.retarget(
        [demo, short],
        {"free": (obj, field, False), "fixed": (fixed, field, True)},
        batch_mode="packed",
        keyframe_stride=3,
        **opts,
    )
    # Nonuniform motion between knots, including a non-knot extremum. Keep
    # it even with grasp detection, full-rate collision checking and repair.
    prescribed = fixed.clone()
    prescribed[:, 1, 1] = 0.18
    for mode in ("packed", "stable"):
        kept = mapping.retarget(
            [demo, short],
            {"box": (prescribed, field, False)},
            batch_mode=mode,
            object_motion="source",
            keyframe_stride=3,
            **opts,
        )
        torch.testing.assert_close(kept.object_poses["box"][valid], prescribed[valid], atol=0, rtol=0)
        assert kept.checked_depth_m is not None and not kept.failed.any()
    frozen = mapping.retarget(
        [demo, short],
        {"box": (prescribed, field, False)},
        object_motion="bounded",
        max_object_shift=0,
        keyframe_stride=3,
        **opts,
    )
    torch.testing.assert_close(frozen.object_poses, kept.object_poses, rtol=0, atol=0)
    torch.testing.assert_close(frozen.qpos, kept.qpos, rtol=0, atol=0)
    with pytest.raises(ValueError, match="interactions"):
        mapping.retarget([demo], object_motion="bounded")
    with pytest.raises(ValueError, match="fit_tool_height"):
        mapping.retarget([demo], object_motion="source", fit_tool_height=True, repair_passes=2, **opts)
    for limit in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_object_shift"):
            mapping.retarget([demo], object_motion="bounded", max_object_shift=limit, **opts)
    _check_bounded_box(mapping, field, kept)
    with pytest.raises(ValueError, match="object_motion"):
        mapping.retarget([demo], object_motion="unknown")
    with pytest.raises(ValueError, match="object_meshes"):
        mapping.retarget([demo], {"box": (prescribed[:1], field, False)}, object_motion="source")
    invalid = obj.clone()
    invalid[0, 1, 3:] = 0.0
    with pytest.raises(ValueError, match="unit pose"):
        mapping.retarget([demo], {"free": (invalid[:1], field, False)}, keyframe_stride=3, **opts)
    assert not mixed.failed.any()
    assert mixed.valid.sum(1).tolist() == [5, 2]
    torch.testing.assert_close(mixed.object_poses["fixed"], fixed, atol=0, rtol=0)
    assert not mixed.checked_depth_m[~mixed.valid].any()
    torch.testing.assert_close(mixed.qpos[..., 3:7].norm(dim=-1), torch.ones_like(fixed[..., 0]))
    assert (mixed.qpos[..., 7:] <= r.upper).all() and (mixed.qpos[..., 7:] >= r.lower).all()
    pipe = SurfacePipeline(kin, preset, max_fields=1, samples=16)
    box = trimesh.creation.box((0.1,) * 3)

    def track(n):
        return InteractionObject("table", box, obj[0, :n].cpu().numpy(), fixed=True)

    jobs = [(short, [track(2)]), (demo, []), (demo, [track(5)])]
    out = pipe.retarget_many(jobs, batch_size=2, batch_mode="packed", **opts)
    assert [v.qpos.shape[1] for v in out] == [2, 5, 5]
    assert "table" not in out[1].object_poses
    assert out[0].object_poses["table"].shape == (1, 2, 7)
    assert all(r.valid.all() and not r.failed.any() for r in out)
    assert len(pipe._fields) == len(pipe._maps) == 1
    assert pipe.retarget_many([]) == []
    with pytest.raises(ValueError, match="xyz"):
        pipe.retarget_many([(demo, [track(2)])])
    # Different rest meshes, object meshes, names and durations share the
    # same target rig. Verify routing after length sorting and cache eviction.
    small = replace(short, rest_vertices=short.rest_vertices * 0.96)
    other = trimesh.creation.box((0.16, 0.05, 0.09))
    a = InteractionObject("a", box, obj[0, :2].cpu().numpy(), fixed=False)
    b = InteractionObject("b", other, fixed[0].cpu().numpy(), fixed=False)
    jobs = [(small, [a]), (demo, [b])]

    # Mixed workloads fingerprint large immutable host arrays concurrently.
    # Compare submission indices, calibration keys and object signatures with
    # the serial iterator, and ensure a worker error retains the clip index.
    def signatures(items):
        return [[(i, key, sig) for i, _, _, key, sig in group] for group in pipe._schedule(items, "mixed", 6)]

    assert signatures(jobs * 8) == signatures(iter(jobs * 8))
    with pytest.raises(ValueError, match="Clip 12"):
        signatures(jobs * 6 + [(demo, [a])])
    # Two frames use the full-rate solve and must never borrow the
    # longer clip's knot schedule.
    assert len(list(pipe._schedule(jobs, "mixed", 2))) == 2
    assert len(list(pipe._schedule(jobs, "packed", 2))) == 2
    got = pipe.retarget_many(jobs, batch_size=2, batch_mode="mixed", repair_passes=2, **opts)
    for (human, objects), result in zip(jobs, got, strict=True):
        solo = pipe.retarget_many([(human, objects)], repair_passes=2, **opts)[0]
        assert set(result.object_poses) == {objects[0].name}
        assert result.valid.shape == (1, human.num_frames)
        assert not result.failed.any() and torch.isfinite(result.qpos).all()
        torch.testing.assert_close(result.object_poses, solo.object_poses, atol=1e-5, rtol=1e-5)
    # Mix templates, meshes and names at the same temporal resolution.
    # Neither row fills the time bucket. Swapping inputs also changes
    # which map is used first and which row fills the unused lanes.
    motion = robot_demonstration(kin, squat(kin, n_frames=14))
    other_demo = replace(motion.slice(0, 12), rest_vertices=motion.rest_vertices * 0.96)
    a = replace(a, poses=obj[0, :1].expand(12, 7).cpu().numpy())
    b = replace(b, poses=obj[0, :1].expand(14, 7).cpu().numpy())
    pair = [(other_demo, [a]), (motion, [b])]
    assert len(list(pipe._schedule(pair, "mixed", 2))) == 1
    together = pipe.retarget_many(pair, batch_size=2, batch_mode="mixed", repair_passes=2, **opts)
    separate = pipe.retarget_many(pair[::-1], batch_size=1, batch_mode="mixed", repair_passes=2, **opts)
    for x, y in zip(together, reversed(separate), strict=True):
        for key in ("qpos", "object_poses", "valid", "checked_depth_m", "repaired"):
            torch.testing.assert_close(getattr(x, key), getattr(y, key), rtol=0, atol=0)
    assert [x.qpos.shape[1] for x in together] == [12, 14]

    # Mixed lanes use their own support geometry, including padded poses.
    grounded = pipe.retarget_many(
        pair, batch_size=2, batch_mode="mixed", repair_passes=2, object_motion="source", **{**opts, "floor": 0.0}
    )
    bounded = pipe.retarget_many(
        pair, batch_size=2, batch_mode="mixed", repair_passes=2, object_motion="bounded", **{**opts, "floor": 0.0}
    )
    ordered = pipe.retarget_many(
        pair, batch_size=2, batch_mode="mixed", priority="object_hand_body", **{**opts, "floor": 0.0}
    )
    for source, prioritized in zip(grounded, ordered, strict=True):
        torch.testing.assert_close(source.object_poses, prioritized.object_poses, atol=0, rtol=0)
        torch.testing.assert_close(source.qpos, prioritized.qpos, atol=0, rtol=0)
    with pytest.raises(ValueError, match="object_hand_body"):
        pipe.retarget_many(pair, priority="object_hand_body", object_motion="adaptive", **opts)
    with pytest.raises(ValueError, match="priority"):
        pipe.retarget_many(pair, priority="unknown", **opts)
    for original, adjusted in zip(grounded, bounded, strict=True):
        torch.testing.assert_close(adjusted.qpos, original.qpos, atol=0, rtol=0)
        torch.testing.assert_close(adjusted.object_poses, original.object_poses, atol=0, rtol=0)
        torch.testing.assert_close(adjusted.checked_depth_m, original.checked_depth_m)
    for result, prop in zip(grounded, (a, b), strict=True):
        expected = r.tensor(prop.poses).clone()
        expected[:, 2] = -prop.mesh.bounds[0, 2]
        torch.testing.assert_close(result.object_poses[prop.name][0], expected)
        assert not result.failed.any() and result.checked_depth_m is not None
    with pytest.raises(ValueError, match="repair_passes"):
        pipe.retarget_many(jobs, repair_passes=3, **opts)
    pipe.clear()
    assert not pipe._fields and not pipe._maps


def test_canonical_surface_mappings(kin):
    """A synthetic skinned ellipsoid per anatomical part exercises the actual preset names."""
    import trimesh

    from eden.extensions.retargeting.otretarget import PRESETS, HumanSurfaceMotion
    from eden.extensions.retargeting.otretarget.human import SMPLX_JOINT_NAMES
    from eden.extensions.retargeting.surface import SurfaceMap, wuji_hand_preset

    preset = PRESETS["g1_wuji" if len(kin.entities) > 1 else "g1"] if kin.floating else wuji_hand_preset("right")
    names = list(SMPLX_JOINT_NAMES)
    j = len(names)
    sphere = trimesh.creation.icosphere(subdivisions=1)
    local = sphere.vertices * np.array([0.017, 0.013, 0.025])
    centers = np.zeros((j, 3))
    ref = np.zeros(kin.n_q)
    if kin.floating:
        ref[3] = 1
    for name, val in preset.tpose.items():
        ref[kin.n_base_q + kin.var_names.index(name) - kin.n_base_v] = val
    kin.set_configuration(ref)
    p, _ = kin.link_poses()
    for group, links in preset.correspondences:
        centers[[names.index(n) for n in group]] = p[kin.link_index(links[0])]
    for link, joint in preset.style_links.items():
        centers[names.index(joint)] = p[kin.link_index(link)]
    V = (centers[:, None] + local).reshape(-1, 3)
    F = np.concatenate([sphere.faces + len(local) * i for i in range(j)])
    R = np.tile(np.eye(3), (j, 1, 1))
    human = HumanSurfaceMotion(
        V[None], F, np.eye(j).repeat(len(local), axis=0), names, centers[None], R[None], V, centers, R, 30.0
    )
    m = SurfaceMap(kin, preset, human, samples=6)
    goal, _, seed = m.encode(human)
    pos, rot = m.rig.fk(m.rig.tensor(ref[None]))
    links = m.solver.links
    expected = pos[:, links, None] + m.solver.local @ rot[:, links].mT
    torch.testing.assert_close(goal.points[0], expected, rtol=0, atol=1e-5)
    assert goal.points.shape[2] > 10
    result = m.solver.retarget_motion(goal, seed, iterations=2)
    assert not result.failed.any()
    if kin.floating:
        from dataclasses import replace

        from eden.extensions.retargeting.surface.contact import body_landmarks

        # Translation and actor size cancel independently of a padded lane.
        scaled = replace(
            human,
            rest_vertices=V * 1.5,
            joint_pos=np.repeat(centers[None] * 1.5 + [0.35, -0.2, 0.1], 2, axis=0),
            joint_rot=np.stack([R, R]),
            vertices=np.stack([V, V]) * 1.5 + [0.35, -0.2, 0.1],
        )
        mask = torch.arange(2, device=m.rig.device)[None] < m.rig.index([1, 2])[:, None]
        markers = body_landmarks(m, [human, scaled], mask, None)
        torch.testing.assert_close(markers.target[0], markers.target[1], atol=1e-6, rtol=0)
        assert not markers.weight[0, 1].any() and (markers.weight[1] > 0).all()
        torch.testing.assert_close(markers.offsets[0, 0], -m.solver.center[markers.sample // m.solver.k])
        sequence = replace(
            human, joint_pos=np.stack([centers] * 5), joint_rot=np.stack([R] * 5), vertices=np.stack([V] * 5)
        )
        tracked = m.retarget(
            [human, sequence], interactions="v4", repair_passes=2, batch_mode="packed", iterations=2, refinement=2
        )
        assert not tracked.failed.any() and tracked.qpos.isfinite().all()

        from eden.extensions.retargeting.surface.contact import free_reach
        from eden.extensions.retargeting.surface.field import ObjectField
        from eden.extensions.retargeting.surface.solver import ObjectTrack
        from eden.extensions.retargeting.surface.temporal import TemporalFilter

        valid = torch.ones((1, 5), dtype=torch.bool, device=m.rig.device)
        targets = body_landmarks(m, [sequence], valid, None, wrists_only=True)
        start = m.rig.tensor(np.tile(ref, (5, 1)))
        desired = start.clone()
        for side in ("left", "right"):
            desired[:, 7 + m.rig.joints.index(side + "_shoulder_pitch_joint")] += 0.08
        wrists = m.solver.links[targets.sample // m.solver.k]
        xyz = m.rig.fk(desired)[0]
        targets.target = (xyz[:, wrists] - xyz[:, m.solver.links[targets.relative_to]])[None]
        locks = replace(targets, weight=targets.weight.clone())
        locks.weight[..., 1] = 0
        far = m.rig.tensor([4, 4, 4, 1, 0, 0, 0]).repeat(5, 1)
        field = ObjectField(m.rig.tensor(np.ones((4, 6, 6, 6))), m.rig.tensor([-1] * 3), m.rig.tensor([1] * 3))
        prop = ObjectTrack(far[None], locks, fixed=False, field=field)

        def correct():
            return free_reach(
                m.solver,
                start,
                targets,
                {"p": prop},
                {"p": far},
                valid,
                TemporalFilter(valid, start.dtype, 30, 64),
                m.solver.collision_offsets,
                None,
            )

        changed = correct()
        assert torch.equal(changed[:, :7], start[:, :7])
        assert torch.equal(
            changed[:, 7:][:, m.rig.moves[wrists[0]].bool()], start[:, 7:][:, m.rig.moves[wrists[0]].bool()]
        )
        assert (m.rig.fk(changed)[0][:, wrists[1]] - xyz[:, wrists[1]]).norm() < (
            m.rig.fk(start)[0][:, wrists[1]] - xyz[:, wrists[1]]
        ).norm()
        locks.weight[:, 1, 1] = 1.0
        assert torch.equal(correct(), start)

    # Full pipeline, including a one-frame clip and the standalone fixed wrist.
    fitted = m.retarget([human], floor=None, iterations=2, refinement=2)
    assert not fitted.failed.any() and fitted.qpos.isfinite().all()
    assert (fitted.qpos[..., m.rig.offset :] >= m.rig.lower).all()
    assert (fitted.qpos[..., m.rig.offset :] <= m.rig.upper).all()
    if "r_index_finger_pip" in m.rig.joints:
        from dataclasses import replace

        # A geometrically defined curl should transfer even with identical
        # rest skin and a short budget, for a single hand and the composite.
        positions = np.stack([centers, centers])
        ids = [human.joint_index("right_index" + str(i)) for i in (1, 2, 3)]
        positions[:, ids[1]] = positions[:, ids[0]] + [0.030, 0, 0]
        positions[:, ids[2]] = positions[:, ids[1]] + [[0.020, 0, 0], [0, 0.020, 0]]
        moving = replace(human, joint_pos=positions, vertices=np.stack([V, V]), joint_rot=np.stack([R, R]))
        flex = m.retarget([moving], floor=None, iterations=3, refinement=2, acceleration=0.0, self_collision=False)
        from eden.extensions.retargeting.surface.contact import opposition

        # Compact rows must reproduce the same weighted relative material
        # constraints as masking every other clip's pairs.
        rng = np.random.default_rng(811)
        sample = m.rig.tensor(rng.normal(0, 0.02, (3, 4, *m.solver.local.shape)))
        mask = torch.arange(4, device=sample.device)[None] < m.rig.index([4, 3, 2])[:, None]
        full = opposition(m, sample, mask)
        compact = opposition(m, sample, mask, compact=True)
        assert len(full.sample) == 3 * len(compact.sample)
        for row in range(3):
            block = slice(row * len(compact.sample), (row + 1) * len(compact.sample))
            torch.testing.assert_close(compact.weight[row], full.weight[row, :, block])
            torch.testing.assert_close(compact.target[row], full.target[row, :, block])
            torch.testing.assert_close(compact.offsets[row, 0], m.solver.dx.flatten(0, 1)[full.sample[block]])
            torch.testing.assert_close(
                compact.relative_offsets[row, 0], m.solver.dx.flatten(0, 1)[full.relative_to[block]]
            )
        col = m.rig.offset + m.rig.joints.index("r_index_finger_pip")
        assert flex.qpos[0, 1, col] - flex.qpos[0, 0, col] > 0.5
    # Device encoder and the NumPy reference should agree even for a one-frame bucket.
    ref_goal, _ref_raw, ref_seed = m._encode_device(human)
    torch.testing.assert_close(ref_goal.points, goal.points, atol=1e-5, rtol=0)
    torch.testing.assert_close(ref_goal.normals, goal.normals, atol=1e-4, rtol=0)
    torch.testing.assert_close(ref_seed, seed, atol=1e-5, rtol=0)


def test_temporal_projection_mask_and_sign():
    from eden.extensions.retargeting.surface.temporal import TemporalFilter

    valid = torch.arange(11)[None, :] < torch.tensor([11, 7, 1])[:, None]
    smoother = TemporalFilter(valid, torch.float64, 30, 12.0)
    x = torch.zeros((3, 11, 8), dtype=torch.float64)
    x[..., 3] = 1.0
    x[:, ::2, 3] = -1.0
    x[:, ::2, -1] = 1.0
    x[1, 7:, -1] = 1e4
    y = smoother.pose(x).view_as(x)
    torch.testing.assert_close(y[..., 3].abs(), torch.ones_like(y[..., 3]))
    assert (y[:, 1:, 3] * y[:, :-1, 3] > 0).all()
    assert y[0, :, -1].diff(n=2).norm() < 0.05 * x[0, :, -1].diff(n=2).norm()
    one = TemporalFilter(valid[1:2, :7], torch.float64, 30, 12.0)
    torch.testing.assert_close(y[1, :7, -1], one.apply(x[1:2, :7])[0, :, -1])
    torch.testing.assert_close(y[2, 0], x[2, 0])
    with pytest.raises(ValueError):
        TemporalFilter(valid, torch.float32, 0.0, 1.0)
    with pytest.raises(ValueError):
        TemporalFilter(valid, torch.float32, 30, 0, jerk=-1)


def test_jerk_projection_preserves_quadratic_motion_and_ignores_padding():
    from eden.extensions.retargeting.surface.temporal import TemporalFilter

    t = torch.arange(20, dtype=torch.float64)
    valid = t[None] < torch.tensor([20, 13, 2])[:, None]
    x = torch.stack((t.square(), (t % 2) * 0.1), -1).expand(3, -1, -1).clone()
    x[~valid] = 1.0e4
    y = TemporalFilter(valid, x.dtype, 30, 0, velocity=0, jerk=8).apply(x)
    torch.testing.assert_close(y[..., 0], x[..., 0])
    torch.testing.assert_close(y[~valid], x[~valid])
    torch.testing.assert_close(y[2], x[2])
    for i, count in enumerate((20, 13)):
        assert y[i, :count, 1].diff(n=3).norm() < 0.02 * x[i, :count, 1].diff(n=3).norm()


def test_contact_hysteresis_and_release():
    from eden.extensions.retargeting.surface.temporal import stick_intervals

    y = torch.arange(9, dtype=torch.float32).view(1, -1, 1, 1) * 0.002
    enter = torch.tensor([False, True, False, False, False, True, False, False, True]).view(1, -1, 1)
    stay = torch.ones_like(enter)
    stay[:, 3] = False
    valid = torch.arange(9)[None, :] < 8
    out, on = stick_intervals(y, enter, stay, max_slide=0.01, valid=valid)
    assert on.flatten().tolist() == [False, True, True, False, False, True, True, True, False]
    torch.testing.assert_close(out[:, 2], y[:, 1])
    torch.testing.assert_close(out[:, 7], y[:, 5])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA parity")
def test_fused_distance_and_witness():
    from eden.extensions.retargeting.surface import ObjectField
    from eden.extensions.retargeting.surface._cuda import deepest

    gen = torch.Generator(device="cuda").manual_seed(12)
    x = torch.rand((5, 7, 178, 3), device="cuda", dtype=torch.float32, generator=gen)
    field = ObjectField(
        torch.rand((4, 11, 13, 15), device=x.device, dtype=x.dtype, generator=gen), x.new_zeros(3), x.new_ones(3)
    )
    x[0] = 2.0
    dist, grad = field.query(x)
    amount, idx, normal = deepest(x, field)
    d, i = dist.min(-1)
    torch.testing.assert_close(amount, -d, atol=3e-6, rtol=1e-5)
    assert torch.equal(idx, i)
    g = grad.gather(-2, i[..., None, None].expand(-1, -1, 1, 3)).squeeze(-2)
    torch.testing.assert_close(normal[1:], g[1:], atol=3e-6, rtol=1e-5)


def test_fitted_contacts_reset_on_release_and_padding():
    from eden.extensions.retargeting.surface.temporal import contact_centers

    values = torch.tensor([[1, 3, 51, 12, 16, 80], [4, 6, 8, 10, 101, 100]], dtype=torch.float64)
    points = values[..., None, None].expand(-1, -1, 2, 3)
    depth = torch.zeros_like(points[..., 0])
    depth[0, 2, 0] = -torch.inf
    depth[0, :, 1] = -0.030
    valid = torch.arange(6)[None, :] < torch.tensor([[5], [4]])
    y, w = contact_centers(points, depth, valid, 30.0)
    torch.testing.assert_close(y[0, :, 0, 0], values.new_tensor([2, 2, 51, 14, 14, 80]))
    torch.testing.assert_close(y[1, :4], torch.full_like(y[1, :4], 7))
    assert not w[~valid].any() and not w[0, :, 1].any() and not w[0, 2, 0]
    assert y.isfinite().all()
    # The local window still follows long intentional slides.
    y, _ = contact_centers(points, depth, valid, 1.0)
    torch.testing.assert_close(y[1, :4, 0, 0], values.new_tensor([5, 6, 8, 9]))
    y, _ = contact_centers(points, depth, valid, 1.0, steady_grip=True)
    expected = values[1, :4]
    for _ in range(3):
        expected = torch.stack([expected[max(i - 1, 0) : i + 2].mean() for i in range(4)])
    torch.testing.assert_close(y[1, :4, 0, 0], expected)


def test_grip_tapers_noise_without_freezing_continuous_motion():
    from eden.extensions.retargeting.surface.temporal import contact_centers

    fps = 20
    t = torch.arange(201, dtype=torch.float64)
    points = torch.zeros((1, len(t), 1, 3), dtype=t.dtype)
    points[0, :, 0, 0] = 0.02 * t / fps
    points[0, 100, 0, 1] = 0.01
    valid = torch.ones((1, len(t)), dtype=torch.bool)
    y, w = contact_centers(points, torch.zeros_like(points[..., 0]), valid, fps, steady_grip=True)
    torch.testing.assert_close(y[:, 75:126, :, 0], points[:, 75:126, :, 0])
    assert w.eq(1).all()
    # A 10 mm outlier previously caused a 0.32 mm target step at this fps.
    assert 0 < y[..., 1].diff(dim=1).abs().max() < 0.00001
    assert not y[:, :25, :, 1].any()


def test_field_removes_degenerate_faces_but_rejects_open_surfaces():
    import trimesh

    from eden.extensions.retargeting.surface import ObjectField

    box = trimesh.creation.box()
    vertices = box.vertices.copy()
    faces = box.faces.copy()
    dirty = trimesh.Trimesh(vertices, np.vstack([faces, [0, 0, 1]]), process=False)
    field = ObjectField.bake(dirty, torch, resolution=8)
    assert field.grid[0, 4, 4, 4] < 0
    assert len(dirty.faces) == len(faces) + 1
    with pytest.raises(ValueError, match="closed"):
        ObjectField.bake(trimesh.Trimesh(vertices, faces[:-1], process=False), torch, resolution=8)


@pytest.mark.parametrize(("steady_grip", "constrained"), [(False, False), (True, False), (False, True)])
def test_contact_polish_respects_clip_boundaries(kin, steady_grip, constrained):
    import trimesh

    from eden.extensions.retargeting.surface import ObjectField, mesh_track
    from eden.extensions.retargeting.surface.constraints import region_budget
    from eden.extensions.retargeting.surface.solver import Targets

    rig, solver, q, target = _problem(kin)
    field = ObjectField.bake(trimesh.creation.box((0.08,) * 3), rig, resolution=28)
    pose = rig.tensor([0, 0, 0, 1, 0, 0, 0]).expand(2, 3, 7).clone()
    pose[..., :3] = target.points[:, :, 0, 0] + rig.tensor([0.04, 0, 0])

    def fit(x, y, n):
        prop = mesh_track(y.points, pose[: len(x), : x.shape[1]], field, fixed=False)
        return solver.retarget_motion(
            y,
            x,
            objects={"p": prop},
            iterations=2,
            polish=5,
            clearance=0.002,
            contact_stability=14.0,
            steady_grip=steady_grip,
            constraints=(region_budget(rig.names, rig), solver.dx) if constrained else None,
            acceleration=64.0,
            valid=n,
        )

    valid = torch.tensor([[True, True, False], [True, True, True]], device=q.device)
    batch = fit(q, target, valid)
    solo = fit(q[:1, :2], Targets(target.points[:1, :2], target.normals[:1, :2]), valid[:1, :2])
    assert not batch.failed.any()
    if constrained:
        assert batch.checked_depth_m.shape == valid.shape
        assert not batch.checked_depth_m[~valid].any()
        assert batch.repaired.shape == (2,)
    torch.testing.assert_close(batch.qpos[:1, :2], solo.qpos, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(batch.object_poses["p"][:1, :2], solo.object_poses["p"], rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="clearance"):
        solver.retarget_motion(target, q, clearance=-0.001)
    with pytest.raises(ValueError, match="finger_pose"):
        solver.retarget_motion(target, q, finger_pose=(rig.index([0, 0]), q[..., :2]))


def test_graph_prop_gradient_and_inactive_clip(kin):
    """Compare the robust graph gradient to autograd through a free prop."""
    from types import SimpleNamespace

    from eden.utils.geom import quat_from_axis_angle, quat_to_R

    rig, solver, q, target = _problem(kin)
    _, _, *geom = solver._system(q.flatten(0, 1), *solver._moments(target))
    c, R, _, _ = geom
    i = rig.index([0])
    offsets = solver.dx[:1, :2]
    p = c[:, :1, None] + offsets @ R[:, :1].mT
    pose = torch.zeros(6, 7, dtype=q.dtype)
    pose[:, 3] = 1
    pose[:, :3] = c[:, 0]
    graph = SimpleNamespace(
        patches=i,
        offsets=offsets,
        target=(offsets + 0.012).expand(2, 3, -1, -1, -1),
        direct=rig.tensor([0.8, 0.2]).expand(2, 3, 1, 2),
        context=rig.tensor([0.6, 0.4]).expand(2, 3, 1, 2),
        strength=rig.tensor([1.0, 0.0])[:, None, None].expand(2, 3, 1),
    )
    g = q.new_zeros(6, rig.nv + 6)
    H = q.new_zeros(6, rig.nv + 6, rig.nv + 6)
    solver._graph(H, g, geom, pose, rig.nv, graph, 1.0)
    assert not H[3:].any() and not g[3:].any()
    delta = q.new_full((6, 6), 1e-7, requires_grad=True)
    rot = quat_to_R(quat_from_axis_angle(delta[:, 3:]))
    r = p - (pose[:, :3] + delta[:, :3])[:, None, None] - graph.target.flatten(0, 1) @ rot[:, None].mT
    avg = (graph.context.flatten(0, 1)[..., None] * r).sum(2)

    def rho(x):
        return 0.08**2 * (1 + x.square().sum(-1) / 0.08**2).sqrt()

    loss = (48 * (rho(r) * graph.direct.flatten(0, 1)).sum(2) + 24 * rho(avg))[:3].sum()
    (expected,) = torch.autograd.grad(loss, delta)
    torch.testing.assert_close(g[:, rig.nv :], expected, atol=2e-5, rtol=1e-5)


def test_graph_contact_gate():
    from types import SimpleNamespace

    from eden.extensions.retargeting.surface.graph import build

    # A single close frame or a second observation in padding cannot activate a graph.
    mapping = SimpleNamespace(
        rig=SimpleNamespace(tensor=torch.as_tensor),
        solver=SimpleNamespace(center=torch.zeros(1, 3)),
        _atlas=(("lower_face",), torch.tensor([0]), np.array([[0]]), torch.zeros(1, 1, 3), None, None),
    )

    def clip(x):
        v = np.zeros((len(x), 1, 3), dtype=np.float32)
        v[:, 0, 0] = x
        return SimpleNamespace(vertices=v, fps=30)

    clips = [clip([0.3, 0.04, 0.04, 0.06, 0.3]), clip([0.3, 0.04, 0.3, 0.04])]
    field = SimpleNamespace(
        low=torch.full((3,), -1.0), high=torch.ones(3), query=lambda x: (x[..., 0], torch.zeros_like(x))
    )
    valid = torch.ones(2, 5, dtype=torch.bool)
    valid[1, -1] = False
    poses = torch.zeros(2, 5, 7)
    poses[..., 3] = 1
    graph = build(mapping, clips, poses, field, valid, 0.002)
    assert graph.active.tolist() == [True, False]
    assert not graph.strength[1].any()
    assert graph.strength[0, 1:4].min() > 0
    assert build(mapping, clips[1:], poses[1:], field, valid[1:], 0.002) is None
    # Replacing the only active neighbor in a mixed batch must keep the
    # collision system shape fixed, with the inactive rows fully masked.
    inactive = build(mapping, [clip([0.3] * 5), clips[1]], poses, field, valid, 0.002, maps=[mapping] * 2)
    assert inactive.enabled.shape == graph.enabled.shape and not inactive.enabled.any()
    assert not inactive.strength.any()
    torch.testing.assert_close(inactive.target[1], graph.target[1])


def test_constraint_acceptance_respects_clip_bounds():
    from eden.extensions.retargeting.surface.constraints import accept

    old = torch.tensor([[6.0, 1.0, 0.0], [1.0, 2.0, 3.0], [7.0, 6.0, 0.0], [4.0, 0.0, 0.0]])
    new = torch.tensor([[3.0, 1.0, 99.0], [1.0, 3.0, 0.0], [7.5, 2.0, 0.0], [4.0, 0.0, 0.0]])
    valid = torch.tensor([[True, True, False]] * 4)
    assert accept(old * 0.001, new * 0.001, valid, 0.002).tolist() == [True, False, False, False]


def test_digit_capacity(kin):
    from eden.extensions.retargeting.surface.constraints import normalize, region_budget

    rig = SurfaceRig(kin, dtype=torch.float64)
    names = ["l_index_proximal", "l_index_middle", "l_index_tip", "r_index_tip", "torso_link"]
    budget = region_budget(names, rig)
    w = normalize(rig.tensor([[1.0, 1.0, 1.0, 0.1, 1.0]]), budget)
    assert w[0, 2] > w[0, 0]
    assert w[0, 4] == 1
    torch.testing.assert_close(w[0, :3].sum(), rig.tensor(3.2))
    torch.testing.assert_close(w[0, 3], rig.tensor(0.12))
    dense = region_budget(["r_index_middle"] * 6, rig)
    for initial, cap in ((True, 4.0), (False, 3.25)):
        total = normalize(rig.tensor([[1.0] * 6]), dense, initial=initial).sum()
        torch.testing.assert_close(total, rig.tensor(cap))


@pytest.mark.parametrize(("local_only", "sparse"), [(False, False), (True, False), (False, True)])
def test_v4_repair_decreases_penetration_and_keeps_free_root(kin, local_only, sparse, monkeypatch):
    from eden.extensions.retargeting.surface import constraints
    from eden.extensions.retargeting.surface.temporal import TemporalFilter

    if local_only:
        # Exercise the fallback independently of the ordinary line search.
        monkeypatch.setattr(constraints, "accept", lambda old, *_: torch.zeros_like(old[:, 0], dtype=torch.bool))

    import trimesh

    from eden.extensions.retargeting.surface import ObjectField, mesh_track
    from eden.extensions.retargeting.surface.constraints import recover
    from eden.extensions.retargeting.surface.solver import SurfaceRetargeter

    rig, solver, q, _target = _problem(kin)
    q = q[0, :1].clone()
    q[:, rig.offset :] = (rig.lower + rig.upper) / 2
    p, R = rig.fk(q)
    c = p + (R @ solver.center[..., None]).squeeze(-1)
    J, _ = rig.jacobian(q, p, R, solver.links, c)
    # Place one face of a box 6 mm past a mobile point along its best axis.
    axes = J[0, :, :, 6 if rig.floating else 0 :].norm(dim=-1)
    link, axis = divmod(int(axes.argmax()), 3)
    x = c[0, link]
    pose = rig.tensor([0, 0, 0, 1, 0, 0, 0])
    pose[:3] = x
    pose[axis] -= 0.034
    field = ObjectField.bake(trimesh.creation.box((0.08,) * 3), rig, resolution=32)
    part = SurfaceRetargeter(
        rig, rig.index([link]), solver.center[link][None, None], solver.normals[link : link + 1, :1]
    )
    valid = torch.tensor([[True, True, False], [True, False, False]], device=q.device)
    poses = pose.repeat(6, 1)
    poses[3, 0] += 1.0
    prop = mesh_track(x.expand(2, 3, 1, 1, 3), poses.view(2, 3, 7), field, fixed=False)
    q = q.repeat(6, 1)
    out, depth, repaired = recover(
        part,
        q,
        {"box": prop},
        {"box": poses},
        valid,
        TemporalFilter(valid, q.dtype, 30, 0.4),
        part.dx,
        sparse=sparse,
    )
    assert repaired.tolist() == [True, False]
    assert depth[0, :2].max() < 0.006
    assert not depth[~valid].any()
    torch.testing.assert_close(out[2:], q[2:])
    torch.testing.assert_close(out[:, : rig.offset], q[:, : rig.offset])
    assert (out[:, rig.offset :] >= rig.lower).all() and (out[:, rig.offset :] <= rig.upper).all()

    if sparse:
        # A moving face passes through the hand, then retreats. Compare
        # the final constrained motion to the exact first-pass trajectory.
        from eden.extensions.retargeting.surface.constraints import _motion_safe

        frames = 11
        valid = torch.arange(frames, device=q.device)[None] < rig.index([frames, 2])[:, None]
        path = pose.repeat(2, frames, 1)
        path[0, :, axis] += rig.tensor([0, 1, 3, 8, 12, 15, 10, 6, 3, 1, 0]) * 0.001
        path[1, :, 0] += 1.0
        prop = mesh_track(x.expand(2, frames, 1, 1, 3), path, field, fixed=False)
        seed = q[:1].repeat(2 * frames, 1)
        args = (
            part,
            seed,
            {"box": prop},
            {"box": path.flatten(0, 1)},
            valid,
            TemporalFilter(valid, q.dtype, 30, 0.4),
            part.dx,
        )
        first, prior, _ = recover(*args, sparse=True)
        final, checked, changed = recover(*args, sparse=True, passes=2)
        assert changed.tolist() == [True, False]
        assert _motion_safe(first[:, rig.offset :], final[:, rig.offset :], valid).all()
        assert (checked.amax(1) <= prior.amax(1)).all()
        assert ((checked <= 0.005) | (prior > 0.005)).all()
        torch.testing.assert_close(final[frames:], seed[frames:])
        torch.testing.assert_close(final[:, : rig.offset], seed[:, : rig.offset])
        pos, rot = rig.fk(final[:frames])
        points = pos[:, link] + (rot[:, link] @ part.center[0])
        measured = -field.query(points - path[0, :, :3])[0].clamp_max(0)
        torch.testing.assert_close(checked[0], measured)


def test_winding_cache_and_internal_cavity(tmp_path, kin):
    import trimesh

    from eden.extensions.retargeting.surface import ObjectField

    rig = SurfaceRig(kin, dtype=torch.float64)
    outer = trimesh.creation.box((1.0,) * 3)
    inner = trimesh.creation.box((0.5,) * 3)
    inner.invert()
    shell = trimesh.util.concatenate((outer, inner))
    opts = {"resolution": 23, "cache_dir": tmp_path}
    field = ObjectField.from_mesh(shell, rig, **opts)
    cached = ObjectField.from_mesh(shell.copy(), rig, **opts)
    torch.testing.assert_close(field.grid, cached.grid)
    x = rig.tensor([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.53, 0.0, 0.0]])
    d, _ = field.query(x)
    assert d[0] > 0.2 and d[1] < -0.09 and d[2] > 0.02
    assert len(list(tmp_path.glob("*.npz"))) == 1
    shifted = shell.copy().apply_translation([1.0, 0.0, 0.0])
    ObjectField.from_mesh(shifted, rig, **opts)
    ObjectField.from_mesh(shell, rig, resolution=24, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("*.npz"))) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA transformed guards and capsules")
def test_gpu_guards_and_capsules():
    from eden.extensions.retargeting.surface import ObjectField
    from eden.extensions.retargeting.surface._cuda import capsule_gaps, deepest
    from eden.utils.geom import quat_from_axis_angle, quat_to_R, segment_closest_points

    gen = torch.Generator(device="cuda").manual_seed(391)

    def rnd(*shape):
        return torch.rand(shape, device="cuda", dtype=torch.float32, generator=gen)

    def rotations(*shape):
        return quat_to_R(quat_from_axis_angle(rnd(*shape, 3)))

    guards = rnd(11, 498, 3) * 0.2
    centers = rnd(5, 11, 3) * 0.2 + 0.35
    rot = rotations(5, 11)
    origin = rnd(5, 3) * 0.03
    Q = rotations(5)
    field = ObjectField(rnd(4, 17, 21, 13), guards.new_full((3,), -1.5), guards.new_full((3,), 1.5))
    local = (centers[:, :, None] + guards @ rot.mT - origin[:, None, None]) @ Q[:, None]
    d, idx, normal = deepest(guards, field, (centers, rot, origin, Q))
    ref, grad = field.query(local)
    val, index = ref.min(-1)
    torch.testing.assert_close(d, -val, atol=4e-6, rtol=1e-5)
    assert torch.equal(idx, index)
    expected = grad.gather(-2, index[..., None, None].expand(-1, -1, 1, 3)).squeeze(-2)
    torch.testing.assert_close(normal, expected, atol=1e-5, rtol=1e-5)
    a, b = rnd(7, 30, 3), rnd(7, 30, 3)
    b[:, :4] = a[:, :4]
    pairs = torch.combinations(torch.arange(30, device=a.device))
    i, j = pairs.T
    radii = rnd(30) * 0.05
    x, y = segment_closest_points(a[:, i], b[:, i], a[:, j], b[:, j])
    expected = (x - y).norm(dim=-1) - radii[i] - radii[j]
    torch.testing.assert_close(capsule_gaps(a, b, pairs, radii), expected, atol=3e-6, rtol=1e-5)


def test_trajectory_prefixes_and_rotations(kin):
    from eden.extensions.retargeting.surface.trajectory import TrajectoryGrid

    rig = SurfaceRig(kin, dtype=torch.float64)
    grid = TrajectoryGrid(rig, [12, 1, 6], 4)
    assert grid.valid.sum(1).tolist() == [4, 1, 3]
    x = rig.tensor(np.zeros((3, 12, 7)))
    x[..., 3] = 1
    x[:, 4:, 3] *= -1
    x[..., 0] = rig.tensor(np.arange(12))
    x[1, 1:, 0] = 1234
    x[2, 6:, 0] = 1234
    y = grid.expand(grid.take(x), True, None).view_as(x)
    for row, n in enumerate((12, 1, 6)):
        torch.testing.assert_close(y[row, :n, 0], x[row, :n, 0])
        torch.testing.assert_close(y[row, n:, 0], x[row, n - 1, 0].expand(12 - n))
    torch.testing.assert_close(y[..., 3], torch.ones_like(y[..., 3]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_trajectory_kernels():
    from eden.extensions.retargeting.surface._cuda import normal_rows, pair_rows, spd
    from eden.utils.geom import skew

    gen = torch.Generator(device="cuda").manual_seed(671)

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=gen, dtype=torch.float32)

    for n in (21, 75, 81, 96):
        a = rand(17, n, n)
        H = a @ a.mT + torch.eye(n, device="cuda", dtype=a.dtype) * 2
        b = rand(17, n)
        if hasattr(torch.cuda, "_compile_kernel"):
            x, info = spd(H, b)
            assert not info.any()
            torch.testing.assert_close(x, torch.linalg.solve(H.double(), b.double()).float(), atol=8e-6, rtol=1e-4)
            _, info = spd(H.zero_(), b)
            assert (info > 0).all()
        v, w = rand(3, 11, 3, n), rand(3, 11, 3, n)
        r, axis = rand(3, 11, 3), rand(3, 11, 3)
        J = normal_rows(v, w, r, axis, n + 6)
        ref = (axis.unsqueeze(-2) @ (v - skew(r) @ w)).squeeze(-2)
        torch.testing.assert_close(J[..., :n], ref, atol=4e-6, rtol=1e-5)
        assert not J[..., n:].any()
        head = 4
        owner = [*range(11), head, head]
        d, normal = rand(3, 13, 3), rand(3, 13, 3)
        ref = (normal.unsqueeze(-2) @ (v[:, owner] - skew(d) @ w[:, owner])).squeeze(-2)
        with pytest.raises(ValueError, match="head patch"):
            normal_rows(v, w, d, normal, n)
        torch.testing.assert_close(normal_rows(v, w, d, normal, n, head=head), ref, atol=5e-6, rtol=1e-5)

        links = torch.randint(11, (3, 7, 2), device="cuda", generator=gen)
        i, j = links.unbind(-1)
        c, x, y, normal = rand(3, 11, 3), rand(3, 7, 3), rand(3, 7, 3), rand(3, 7, 3)
        batch = torch.arange(3, device="cuda")[:, None]
        left = v[batch, i] - skew(x - c[batch, i]) @ w[batch, i]
        right = v[batch, j] - skew(y - c[batch, j]) @ w[batch, j]
        ref = (normal.unsqueeze(-2) @ (left - right)).squeeze(-2)
        torch.testing.assert_close(pair_rows(v, w, c, x, y, i, j, normal), ref, atol=7e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_trajectory_fk(kin):
    rig = SurfaceRig(kin, device="cuda")
    q = rig.tensor(poses(kin, n=37))
    torch.testing.assert_close(rig.fk(q, fused=True), rig.fk(q), atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize(
    ("reserved", "kept", "releases"),
    [([59], 11, 0), ([72, 43], 11, 1), ([72, 68], 3, 2)],
)
def test_replay_eviction_before_capture(monkeypatch, reserved, kept, releases):
    from collections import OrderedDict
    from types import SimpleNamespace

    from eden.extensions.retargeting.surface.replay import _make_room

    # Only the allocator boundary is simulated. The actual CUDA integration
    # tests exercise capture and replay on hosts with a device.
    samples = iter(reserved)
    events = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=100))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: next(samples))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("release"))
    programs = OrderedDict.fromkeys(range(12))
    programs.move_to_end(0)
    _make_room(programs, torch.device("cuda:0"))
    assert list(programs) == [*range(13 - kept, 12), 0]
    assert len(events) == releases


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_mixed_fields_dense_and_sparse(device):
    from eden.extensions.retargeting.surface import ObjectField
    from eden.extensions.retargeting.surface.constraints import deepest

    gen = torch.Generator(device=device).manual_seed(33)

    def rnd(*dims):
        return torch.rand(*dims, device=device, generator=gen, dtype=torch.float32)

    fields = [ObjectField(rnd(4, 8, 9, 10) + i, rnd(3) * 0.1 + i, rnd(3) * 0.1 + 1 + i) for i in range(3)]
    field = ObjectField.stack(fields)
    x = rnd(3, 5, 4, 18, 3) * 0.6 + 0.2 + torch.arange(3, device=device)[:, None, None, None, None]
    d, n = field.query(x)
    with pytest.raises(ValueError, match="per clip"):
        field.for_clip(0, 2)
    with pytest.raises(ValueError, match="index per sparse"):
        field.query(x, clips=torch.tensor([0, 1, 3], device=device))
    for i, f in enumerate(fields):
        torch.testing.assert_close(field.for_clip(i, len(fields)).grid, f.grid)
        torch.testing.assert_close((d[i], n[i]), f.query(x[i]))
    rows = torch.tensor([0, 2, 6, 10, 12, 14], device=device)
    for idx in (None, rows):
        v = x.flatten(0, 1)
        if idx is not None:
            v = v[idx]
        a, j, norm = deepest(v, field, clips=None if idx is None else idx // 5)
        if v.is_cuda:
            from eden.extensions.retargeting.surface._cuda import deepest as reduce_guards

            depth, index, gradient = reduce_guards(v, field, clips=None if idx is None else idx // 5, depth_only=True)
            torch.testing.assert_close(depth, a, rtol=0, atol=0)
            assert index is None and gradient is None
            assert (
                reduce_guards(v + 8, field, clips=None if idx is None else idx // 5, depth_only=True)[0]
                .isneginf()
                .all()
            )
        ref = d.flatten(0, 1)
        normal = n.flatten(0, 1)
        if idx is not None:
            ref = ref[idx]
            normal = normal[idx]
        value, ids = ref.min(-1)
        torch.testing.assert_close(a, -value, atol=4e-6, rtol=1e-5)
        assert torch.equal(j, ids)
        torch.testing.assert_close(
            norm, normal.gather(-2, ids[..., None, None].expand(-1, -1, 1, 3)).squeeze(-2), atol=1e-5, rtol=1e-5
        )


def test_extra_pass_jerk_and_step_guard():
    from eden.extensions.retargeting.surface.constraints import _motion_safe

    valid = torch.arange(8)[None] < torch.tensor([8, 4, 6])[:, None]
    old = torch.arange(8, dtype=torch.float64)[None, :, None].expand(3, -1, -1) * 0.01
    new = old.clone()
    new[0, 4] = 0.5
    new[1, 4:] = 0.5
    new[2, 3] += 0.001
    assert _motion_safe(old, new, valid).tolist() == [False, True, False]
    # Small oscillations can leave the peak step within tolerance while
    # still increasing third-difference energy by less than one percent.
    wave = torch.arange(8)[None, :, None].remainder(2).double() * 0.01
    assert not _motion_safe(wave, wave * 1.003, valid[:1]).item()
    assert _motion_safe(wave, wave * 0.995, valid[:1]).item()


def test_mixed_time_buckets():
    from eden.extensions.retargeting.surface.offline import _time_bucket

    sizes = [_time_bucket(n) for n in range(1, 1001)]
    assert sizes[:2] == [1, 2]
    assert sizes == sorted(sizes)
    assert all(n <= t < n + 30 and _time_bucket(t) == t for n, t in enumerate(sizes, start=1))
    assert _time_bucket(146) == _time_bucket(150)


def test_panel_classification_respects_each_field():
    from eden.extensions.retargeting.surface import ObjectField

    grid = torch.zeros(4, 2, 2, 2)
    fields = [
        ObjectField(grid, torch.zeros(3), torch.tensor(extent))
        for extent in [(0.65, 0.55, 0.23), (0.09, 0.6, 0.5), (0.60, 0.10, 0.08), (0.6, 0.6, 0.6), (0.15, 0.16, 0.05)]
    ]
    assert fields[0].broad_surface().item()
    assert ObjectField.stack(fields).broad_surface().tolist() == [True, True, False, False, False]


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_sparse_repair_blocks(device):
    from eden.extensions.retargeting.surface.constraints import _repair_blocks

    for count in [0, 1, 127, 128, 131, 256]:
        indices = torch.arange(count, device=device) * 3 + 1
        blocks = list(_repair_blocks(indices))
        if not count:
            assert not blocks
            continue
        assert all(len(rows) == (128 if device == "cuda" else count) for rows, n in blocks)
        assert all((rows[n:] == indices[-1]).all() for rows, n in blocks)
        torch.testing.assert_close(torch.cat([rows[:n] for rows, n in blocks]), indices)


def test_face_gain_preserves_contact_side_and_releases():
    from eden.extensions.retargeting.surface.graph import face_gain

    # The head faces world +y. Lateral error, penetration, weak approach
    # and complete release must not get the full correction.
    forward = torch.tensor([0.0, 1.0, 0.0]).expand(7, 3)
    residual = torch.tensor(
        [[0, -0.05, 0], [0, 0.05, 0], [0.1, 0, 0], [0, -0.004, 0], [0, -0.05, 0], [0, -0.05, 0], [0, -0.015, 0]]
    )
    strength = torch.tensor([1, 1, 1, 1, 0, 0.5, 1.0])[:, None]
    gain = face_gain(residual, forward, strength)
    assert gain.shape == (7, 1)
    torch.testing.assert_close(gain[1:5], torch.ones(4, 1))
    assert 1 < gain[5] < gain[6] < gain[0]
    assert gain[0] == face_gain(10 * residual, forward, strength)[0]


def test_link_confidence_resets_per_frame_and_clip():
    from eden.extensions.retargeting.surface.constraints import link_confidence
    from eden.extensions.retargeting.surface.solver import Anchors

    samples = torch.tensor([0, 1, 4])
    weight = torch.tensor([[[2.0, 8.0, 3.0], [0.0, 0.0, 2.0]], [[0.0, 0.0, 0.0], [1.0, 4.0, 0.0]]])
    anchors = Anchors(samples, torch.zeros(2, 2, 3, 3), weight)
    got = link_confidence(anchors, 2, 4)
    expected = torch.tensor([[8.0, 0.0, 3.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(got, expected)
    empty = Anchors(samples[:0], anchors.target[:, :, :0], weight[:, :, :0])
    assert not link_confidence(empty, 2, 4).any()


def test_contact_rows_respect_release_and_priority():
    from eden.extensions.retargeting.surface.constraints import contact_rows

    # First row carries a demonstrated contact, the second row is inactive.
    amount = torch.tensor([-torch.inf, -0.032, -0.019, -0.007, -0.003, -0.0002, 0.0, 0.001, 0.014, 0.08]).expand(2, -1)
    before = amount.clone()
    confidence = torch.tensor([[8.0], [0.0]]).expand_as(amount)
    residual, weight = contact_rows(amount, confidence)
    torch.testing.assert_close(amount, before)
    force = residual * weight
    assert torch.isfinite(force).all()
    assert not force[:, :2].any()
    assert not force[1, :7].any()
    assert force[0, 3] < force[0, 2] < 0
    assert force[0, 4] < 0
    assert weight[0, 4] < weight[0, 7]
    torch.testing.assert_close(force[0, 6:], force[1, 6:])
    assert residual[0, 7] == amount[0, 7]
    assert residual[0, 8] > amount[0, 8]
    assert residual[0, 9] - amount[0, 9] < 0.02


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_guard_block_outside_grid():
    from eden.extensions.retargeting.surface._cuda import deepest
    from eden.extensions.retargeting.surface.field import ObjectField

    grid = torch.zeros(4, 4, 4, 4, device="cuda")
    grid[0].fill_(0.003)
    grid[1].fill_(1.0)
    other = grid.clone()
    other[1].zero_()
    other[2].fill_(1.0)
    fields = ObjectField(torch.stack([grid, other]), torch.zeros(2, 3, device="cuda"), torch.ones(2, 3, device="cuda"))
    points = torch.full((3, 2, 178, 3), 2.0, device="cuda")
    points[1, 0, 177] = 0.5
    clips = torch.tensor([1, 0, 1], device="cuda")
    d, i, n = deepest(points, fields, clips=clips)
    assert i[1, 0] == 177
    assert d[1, 0].item() == pytest.approx(-0.003)
    missing = torch.ones_like(i, dtype=torch.bool)
    missing[1, 0] = False
    assert d[missing].isneginf().all()
    assert not i[missing].any()
    expected = torch.eye(3, device="cuda")[clips]
    torch.testing.assert_close(n, expected[:, None].expand_as(n))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_plane_support():
    from eden.extensions.retargeting.surface._cuda import support

    gen = torch.Generator(device="cuda").manual_seed(155)
    guards = torch.randn(11, 178, 3, generator=gen, device="cuda")
    # Noncontiguous views match rows extracted from FK rotations.
    direction = torch.randn(9, 11, 3, 3, generator=gen, device="cuda")[:, :, 2, :]
    z = direction[:, :, 2]
    guards[0] = guards[0, 0].clone()
    score = (guards @ direction.unsqueeze(-1)).squeeze(-1)
    for (d, i), ref in [
        (support(guards, direction), score),
        (support(guards, direction, z, -0.2), score + z[..., None] + 0.2),
    ]:
        expected, idx = ref.min(-1)
        torch.testing.assert_close(d, expected, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(i, idx)
        assert not i[:, 0].any()


def test_grip_retention_yields_to_penetration():
    from eden.extensions.retargeting.surface.constraints import grip_retention

    # Rows represent different frames, with one extra head guard column.
    depth = torch.tensor([[-torch.inf, -0.001], [0.0035, 0.0], [0.005, 0.0], [0.008, 0.0]])
    confidence = torch.tensor([[0.0, 8.0, 10.0]]).expand(len(depth), -1)
    w = grip_retention(depth, confidence)
    assert w.shape == (4, 2, 1)
    torch.testing.assert_close(w[:, 0], w[:1, 0].expand(4, 1))
    assert w[0, 1] > w[1, 1] > w[2, 1] == w[3, 1] == w[0, 0]
    assert torch.isfinite(w).all()


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_bound_constrained_correction(device):
    from eden.extensions.retargeting.surface.constraints import _correction

    # Freezing a saturated finger must route the remaining correction to
    # its wrist. A saturated finger moving away from its limit stays free.
    J = torch.tensor([[[1.0, 1.0], [0.0, 1.0]]], device=device).repeat(5, 1, 1)
    error = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], device=device)
    q = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0], [1.0, 1.0], [0.0, 0.0]], device=device)
    hi = q.new_ones(2)
    active = torch.arange(len(J), device=device) < 4
    actual = _correction(J, error, active, 0.02, 2.0, bounds=(q, -hi, hi))
    masked = J.clone()
    masked[:2, :, 0] = 0
    masked[3] = 0
    expected = _correction(masked, error, active, 0.02, 2.0)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert actual[0, 1] > 0.4 and actual[1, 1] < -0.4 and actual[2, 0] > 0.9
    assert not actual[3:].any()


def test_thin_surface_boost():
    from eden.extensions.retargeting.surface import ObjectField

    fields = []
    for i, (width, margin) in enumerate([(0.020, 0.01), (0.027, 0.015), (0.050, 0.038), (0.020, 0.04)]):
        # The center of each boundary plane is nearest the solid box.
        box = torch.full((3,), 0.10)
        box[i % 3] = width / 2
        high = box + margin
        pos = torch.stack(torch.meshgrid(*(torch.linspace(-r, r, 9) for r in high), indexing="ij"), -1)
        sdf = (pos.abs() - box).amax(-1)
        fields.append(ObjectField(sdf.expand(4, -1, -1, -1), -high, high))
    assert fields[0].thin_surface_boost().item() == 1.0
    torch.testing.assert_close(ObjectField.stack(fields).thin_surface_boost(), torch.tensor([1.0, 0.5, 0.0, 1.0]))


def test_relax_curvature_prefix_and_endpoints():
    from eden.extensions.retargeting.surface.constraints import _relax_curvature

    t = torch.arange(11, dtype=torch.float64)
    valid = t[None] < torch.tensor([11, 7, 2, 1])[:, None]
    joints = torch.stack((t * 0.125, (t % 2) * 0.08), -1).repeat(4, 1, 1)
    joints[~valid] = 100.0
    out = _relax_curvature(joints, valid)
    # Constant velocity is in the null space, including at both boundaries.
    torch.testing.assert_close(out[..., 0], joints[..., 0])
    torch.testing.assert_close(out[2:], joints[2:])
    torch.testing.assert_close(out[~valid], joints[~valid])
    for row, n in enumerate([11, 7]):
        solo = _relax_curvature(joints[row : row + 1, :n], valid[row : row + 1, :n])
        torch.testing.assert_close(out[row, :n], solo[0])
        assert solo.diff(n=3, dim=1).norm() < 0.25 * joints[row, :n].diff(n=3, dim=0).norm()


def test_constrain_motion_checks_after_reverting_contacts():
    from eden.extensions.retargeting.surface.constraints import _constrain_motion

    valid = torch.ones(3, 8, dtype=torch.bool)
    valid[2, 7] = False
    old = torch.arange(8).remainder(2).float()[None, :, None].repeat(3, 1, 1) * 0.05
    old[1] = 0.0
    new = torch.zeros_like(old)
    new[1] = 0.02
    depth = torch.tensor([[4.99, 9.99, 12.0, 7.0, 0.0, 0.0, 7.0, 0.0]]).repeat(3, 1) * 0.001
    after = torch.tensor([[5.01, 10.01, 12.01, 7.50, torch.inf, 1.0, 5.0, 0.0]]).repeat(3, 1) * 0.001
    result, measured = _constrain_motion(old, new, depth, after, valid, 0.002)
    # New deep or severe frames, a higher peak, larger breaches and a
    # dropped anchor (infinity) must each restore the original frame.
    torch.testing.assert_close(result[:, :5], old[:, :5])
    torch.testing.assert_close(measured[:, :5], depth[:, :5])
    torch.testing.assert_close(result[0, 5:], new[0, 5:])
    torch.testing.assert_close(measured[0, 5:], after[0, 5:])
    # A constant proposal would pass a jerk check before masking, but the
    # boundary between the original and the candidate is a sudden jump.
    torch.testing.assert_close(result[1], old[1])
    torch.testing.assert_close(measured[1], depth[1])
    torch.testing.assert_close(result[2, 7:], old[2, 7:])


def test_swing_activity_needs_sustained_grip_and_reversals():
    from eden.extensions.retargeting.surface.swing import _activity

    fps = 30
    t = torch.arange(120) / fps
    valid = torch.ones((5, len(t)), dtype=torch.bool)
    valid[:, -15:] = False
    x = torch.zeros((*valid.shape, 7))
    x[..., 3] = 1
    x[..., 0] = 0.08 * (t * 4 * torch.pi).sin()
    x[1, :, 0] = t  # A fast reach without reversals.
    x[2, :, 0] = t.clamp(max=1)  # Stop and hold.
    x[3, :105, 0] = 0  # Motion only in padding.
    mass = torch.zeros((*valid.shape, 2))
    mass[..., 0] = 80
    mass[0, 44:65, 0] = 0
    mass[4, :, 1] = 80  # Two hands on the same prop.
    mass[:, -15:, 1] = 10000
    side, gain = _activity(x, mass, valid, fps)
    assert side[0] == 0
    assert gain[0, 25] > 0.8 and gain[0, 84] > 0.8
    assert not gain[0, 44:65].any()
    assert not gain[~valid].any()
    assert not gain[1:].any()


@pytest.mark.parametrize("fps", [30, 60])
def test_separate_lifts_do_not_trigger_swing(fps):
    from eden.extensions.retargeting.surface.swing import _activity, _repeated_strokes

    t = torch.arange(6 * fps) / fps
    x = torch.zeros(2, len(t), 7)
    x[..., 3] = 1
    # Two fast lifts, each followed by a return to rest, produce substantial
    # excess travel but no sustained sequence of strikes.
    x[..., 2] = sum((0.26 - (t - peak).abs()).clamp_min(0) for peak in (1, 4))
    x[1, :, 2] = 0.07 * (t * 4 * torch.pi).sin()
    valid = torch.ones(x.shape[:2], dtype=torch.bool)
    valid[0, 5 * fps :] = False
    x[0, 5 * fps :] = x[1, 5 * fps :]
    mass = x.new_zeros(2, len(t), 2)
    mass[..., 1] = 120
    burst = _repeated_strokes(x[..., :3], valid, fps)
    assert not burst[0].any() and burst[1, 3 * fps]
    _, gain = _activity(x, mass, valid, fps)
    assert not gain[0].any() and gain[1, 3 * fps] > 0.9


def test_striking_tool_requires_a_narrow_shaft_in_each_orientation():
    from eden.extensions.retargeting.surface import ObjectField
    from eden.extensions.retargeting.surface.swing import _striking_tool

    fields = []
    for axis in range(3):
        for shape in ("shaft", "pan", "rod"):
            high = torch.tensor([0.14, 0.09, 0.05])
            x, y, z = torch.meshgrid(*(torch.linspace(-r, r, 41) for r in high), indexing="ij")
            grip = torch.maximum(x.abs() - 0.10, y.abs() - 0.01)
            if shape == "shaft":
                grip = torch.minimum(grip, torch.maximum((x + 0.085).abs() - 0.015, y.abs() - 0.05))
            elif shape == "pan":
                grip = torch.minimum(grip, torch.maximum((x + 0.04).abs() - 0.06, y.abs() - 0.05))
            sdf = torch.maximum(grip, z.abs() - 0.01).transpose(0, axis)
            extent = high.clone()
            extent[0], extent[axis] = high[axis], high[0]
            fields.append(ObjectField(sdf.expand(4, -1, -1, -1), -extent, extent))
    assert _striking_tool(fields[0])
    assert _striking_tool(ObjectField.stack(fields)).tolist() == [True, False, False] * 3


def test_swing_preserves_wrist_transform_and_other_joints(kin):
    from eden.extensions.retargeting.surface import Anchors, ObjectField, ObjectTrack, SurfaceRetargeter
    from eden.extensions.retargeting.surface.rig import mv
    from eden.extensions.retargeting.surface.swing import fit_height, follow_tool, transfer
    from eden.utils.geom import R_to_quat, quat_to_R

    rig = SurfaceRig(kin, dtype=torch.float64)
    links = rig.index([rig.names.index(n) for n in ("l_wrist", "r_wrist") if n in rig.names] or [0])
    local = rig.tensor(np.zeros((len(links), 1, 3)))
    normals = local.clone()
    normals[..., 2] = 1
    solver = SurfaceRetargeter(rig, links, local, normals)
    q = rig.tensor(poses(kin, 1)).expand(180, -1).contiguous()
    p, R = rig.fk(q)
    wrist = links[-1]
    offset = rig.tensor([0.02, 0, 0.08]).expand(len(q), -1)
    pos = p[:, wrist] + mv(R[:, wrist], offset)
    pose = torch.cat((pos, R_to_quat(R[:, wrist])), -1)
    valid = torch.ones(2, 90, device=q.device, dtype=torch.bool)
    valid[:, 80:] = False
    src = pose.reshape(2, 90, 7).clone()
    t = torch.arange(90, device=q.device) / 30
    src[..., 1] += 0.065 * (t * 5 * torch.pi).sin()
    src[:, ::2, 3:] *= -1  # Same motion under a different quaternion lift.
    weight = q.new_full((2, 90, 1), 90.0)
    weight[1] = 0
    anchors = Anchors(rig.index([len(links) - 1]), q.new_zeros(2, 90, 1, 3), weight)
    half = rig.tensor([0.10, 0.05, 0.01])
    high = half + 0.04
    x, y, z = torch.meshgrid(*(rig.tensor(np.linspace(-1, 1, 41)) * r for r in high), indexing="ij")
    grip = torch.maximum(x.abs() - half[0], y.abs() - 0.01)
    head = torch.maximum((x + 0.085).abs() - 0.015, y.abs() - half[1])
    sdf = torch.maximum(torch.minimum(grip, head), z.abs() - half[2])
    field = ObjectField(sdf.expand(4, -1, -1, -1).contiguous(), -high, high)
    track = ObjectTrack(src, anchors, fixed=False, field=field)
    new, obj, depth = transfer(solver, q, pose, track, valid, 30, local, q.new_zeros(valid.shape))
    if len(links) < 2 or not rig.floating:
        assert torch.equal(new, q) and torch.equal(obj, pose)
        return

    assert torch.equal(new[80:], q[80:]) and torch.equal(obj[80:], pose[80:])
    assert torch.equal(new[:, :7], q[:, :7])
    unchanged = (rig.moves[wrist] == 0) | (rig.moves[links[0]] != 0)
    assert torch.equal(new[:, 7:][:, unchanged], q[:, 7:][:, unchanged])
    assert (new[:, 7:] >= rig.lower).all() and (new[:, 7:] <= rig.upper).all()
    assert depth.max() <= 0.0021
    after, rot = rig.fk(new)
    torch.testing.assert_close(mv(rot[:, wrist].mT, obj[:, :3] - after[:, wrist]), offset, atol=1e-6, rtol=0)
    torch.testing.assert_close(quat_to_R(obj[:, 3:]), rot[:, wrist], atol=1e-6, rtol=0)
    target = src[0, 15:65, 1]
    assert (obj[15:65, 1] - target).norm() < 0.65 * (pose[15:65, 1] - target).norm()
    assert (new - q).diff(dim=0).abs().max() <= 4.2 / 30 + 1e-6

    # Height fitting changes the plateau alone and retains the displacement
    # between any two strikes. No adjustment on a non-grasping or padded lane.
    overhead = src.clone()
    overhead[..., 2] = 1.9
    overhead[:, :5, 2] = 0.9
    overhead[:, 75:, 2] = 0.9
    overhead[:, 80:, 2] = 7
    overhead[:, 30:50, 2] -= 0.1
    track.poses = overhead
    reach = rig.tensor([1.55, 1.55])
    lowered = fit_height(solver, track, valid, 30, 0.0, reach)
    torch.testing.assert_close(lowered[0, 20:60, 2], overhead[0, 20:60, 2] - 0.35)
    assert torch.equal(lowered[1], overhead[1])
    assert torch.equal(lowered[:, 75:], overhead[:, 75:])
    assert torch.equal(lowered[:, :5], overhead[:, :5])
    assert torch.equal(lowered[..., :2], overhead[..., :2])
    assert torch.equal(lowered[..., 3:], overhead[..., 3:])
    assert torch.equal(fit_height(solver, track, valid, 30, 0.0, reach + 0.4), overhead)

    # Reverse the coupling for a prescribed path. The wrist now has to
    # follow the moving implement, including strokes between the knots.
    reference = q.clone()
    shoulder = rig.joints.index("right_shoulder_pitch_joint") + 7
    reference[:, shoulder] += 0.32 * (t * 4 * torch.pi).sin().repeat(2)
    rp, rR = rig.fk(reference)
    xyz = rp[:, wrist] + mv(rR[:, wrist], offset)
    src = torch.cat((xyz, R_to_quat(rR[:, wrist])), -1).reshape(2, 90, 7)
    src[:, ::2, 3:] *= -1
    track.poses = src
    track.prescribed = True
    grasp = ((p[:, links] - pos[:, None]) @ R[:, wrist]).reshape(2, 90, len(links), 3)
    track.hand_frame = grasp, weight
    before = src.clone()
    clearance = q.new_full(valid.shape, 0.12)
    clearance[:, :4] = 0.02
    clearance[:, 76:] = 0.0
    corrected, checked = follow_tool(
        solver, q, src.flatten(0, 1), track, valid, 30, local, q.new_zeros(valid.shape), clearance
    )
    assert torch.equal(src, before) and not checked.any()
    assert torch.equal(corrected[:4], q[:4]) and torch.equal(corrected[76:], q[76:])
    assert torch.equal(corrected[:, :7], q[:, :7])
    assert torch.equal(corrected[:, 7:][:, unchanged], q[:, 7:][:, unchanged])
    assert (corrected[:, 7:] >= rig.lower).all() and (corrected[:, 7:] <= rig.upper).all()
    p2, R2 = rig.fk(corrected)
    carried = p2[:, wrist] + mv(R2[:, wrist], offset)
    missed = (pos[15:65] - src[0, 15:65, :3]).norm()
    assert (carried[15:65] - src[0, 15:65, :3]).norm() < 0.25 * missed
    assert corrected.diff(dim=0).abs().max() <= 6.5 / 30 + 1e-6


def test_collision_retry_guards_motion_and_depth():
    from dataclasses import replace
    from types import SimpleNamespace

    from eden.extensions.retargeting.surface.offline import _prefer_retry
    from eden.extensions.retargeting.surface.solver import BatchResult

    pose = torch.zeros(1, 8, 7)
    pose[..., 3] = 1
    pose[:, ::2, 1] = 0.02
    prop = SimpleNamespace(name="prop", poses=pose[0].numpy())
    valid = torch.ones(1, 8, dtype=torch.bool)
    zero = torch.zeros(1, 8)
    old = BatchResult(torch.zeros(1, 8, 10), {"prop": pose}, valid, zero, zero, ~valid, ~valid, zero + 0.009)
    candidate = replace(old, checked_depth_m=zero + 0.003)

    def keep(**changes):
        return bool(_prefer_retry(old, replace(candidate, **changes), prop, 7))

    assert keep()
    assert not keep(checked_depth_m=old.checked_depth_m)
    # The mean improves but there is one new deep collision.
    depth = zero.clone()
    depth[0, 3] = 0.011
    assert not keep(checked_depth_m=depth)
    assert not keep(failed=valid)
    assert not keep(pair_overflow=valid)
    assert not keep(position_rmse_m=zero + 0.01)
    assert not keep(object_poses={"prop": pose[:, :1].expand_as(pose)})
    spinning = pose.clone()
    spinning[:, ::2, 3:7] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    assert not keep(object_poses={"prop": spinning})
    jump = old.qpos.clone()
    jump[0, 4, 7] = 0.05
    assert not keep(qpos=jump)


def test_supported_object_path():
    import trimesh

    from eden.extensions.retargeting.surface.support import supported_poses
    from eden.utils.geom import quat_from_axis_angle, quat_to_R

    # The lowest corner changes as the object rolls. Invalid rows must
    # neither lift the valid prefix nor change a neighboring lane.
    box = trimesh.creation.box((0.2, 0.1, 0.1))
    pose = torch.zeros(2, 6, 7, dtype=torch.float64)
    pose[..., 3] = 1
    pose[..., 2] = 0.20
    pose[0, 2, 2] = 0.06
    pose[0, 2, 3:] = quat_from_axis_angle(pose.new_tensor([0, 0.7, 0]))
    pose[1, 3:, 2] = -1
    valid = torch.arange(6) < torch.tensor([[6], [3]])
    tracks = {"box": (pose, None, False)}
    meshes = {"box": [box, box]}
    before = pose.clone()
    out, _ = supported_poses("box", tracks, meshes, 0.02, valid, 30.0)
    torch.testing.assert_close(pose, before, rtol=0, atol=0)
    torch.testing.assert_close(out[1], pose[1], rtol=0, atol=0)
    torch.testing.assert_close(out[..., :2], pose[..., :2], rtol=0, atol=0)
    torch.testing.assert_close(out[..., 3:], pose[..., 3:], rtol=0, atol=0)
    corners = pose.new_tensor(box.vertices) @ quat_to_R(out[0, 2, 3:]).T
    assert (corners[:, 2] + out[0, 2, 2]).min().item() == pytest.approx(0.02)

    # A pitched, offset slab with a downward local y axis. The second
    # object is outside its footprint even though its height is identical.
    table = trimesh.creation.box((1.1, 0.03, 0.8))
    table.apply_translation([0.05, 0.02, 0])
    slab = pose.clone()
    slab[..., 2] = 0.65
    slab[..., 3:] = quat_from_axis_angle(pose.new_tensor([-1.5, 0, 0]))
    tracks["table"] = (slab, None, True)
    meshes["table"] = [table, table]
    pose[..., 2] = 0.68
    pose[1, :, 0] = 1.5
    out, _ = supported_poses("box", tracks, meshes, 0.0, valid, 30.0)
    torch.testing.assert_close(out[1], pose[1], rtol=0, atol=0)
    corners = pose.new_tensor(box.vertices) @ quat_to_R(out[0, :, 3:]).mT + out[0, :, None, :3]
    local = (corners - slab[0, :, None, :3]) @ quat_to_R(slab[0, :, 3:])
    assert local[..., 1].max().item() == pytest.approx(table.bounds[0, 1])


def test_table_contact_survives_release_without_crossing_the_slab():
    import trimesh

    from eden.extensions.retargeting.surface.support import above_table

    table = trimesh.creation.box((0.8, 0.6, 0.03))
    slab = torch.tensor([0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0]).expand(2, 40, 7)
    valid = torch.arange(40) < torch.tensor([[40], [12]])
    # The hand briefly crosses the footprint from above. The second
    # patch is below the tabletop. Padding in lane two is unsupervised.
    raw = torch.zeros(2, 40, 2, 4, 3)
    raw[..., 0] = 1.0
    raw[:, 17:22, :, :, 0] = 0.0
    raw[:, :, 0, :, 2] = 0.8
    raw[:, :, 1, :, 2] = 0.6
    origin, normal, active = above_table(slab, [table, table], raw, valid, 30.0)
    assert (normal[..., 2] == 1).all() and (origin[..., 2] >= 0.765).all()
    assert active[0, 16:24, 0].all()
    assert not active[0, (0, -1), 0].any()
    assert not active[:, :, 1].any() and not active[1].any()


def test_source_lift_only_follows_demonstrated_face_contact():
    from eden.extensions.retargeting.surface.support import guide

    pose = torch.zeros(2, 150, 7)
    pose[..., 3] = 1
    pose[:, 20:51, 2] = 0.8
    pose[:, 110:, 2] = 0.5
    valid = torch.arange(150) < torch.tensor([[150], [100]])
    strength = torch.zeros_like(pose[..., 0])
    strength[0, 30:40] = 1
    strength[1, 115:] = 1
    offset = torch.zeros_like(pose[..., :3])
    offset[..., 2] = -0.3
    out = guide(pose, offset, strength, valid, 30)
    torch.testing.assert_close(out[0, 35, 2], torch.tensor(0.5))
    torch.testing.assert_close(out[0, 51:], pose[0, 51:], atol=0, rtol=0)
    torch.testing.assert_close(out[1], pose[1], atol=0, rtol=0)
    torch.testing.assert_close(out[..., 3:], pose[..., 3:], atol=0, rtol=0)


def test_bounded_motion_tracks_shared_slip():
    from eden.extensions.retargeting.surface.adjust import follow, project, shift_limit

    # A held prop rolls past two fingers together. Opposing slip cannot
    # be corrected by translation and must not drive a neighboring lane.
    t = torch.arange(80, dtype=torch.float64) / 30
    delta = torch.zeros(2, len(t), 2, 3, dtype=t.dtype)
    delta[..., 0] = (0.012 * torch.sin(12 * t))[:, None]
    delta[1, :, 1] *= -1
    weight = torch.ones_like(delta[..., 0])
    valid = torch.ones_like(weight[..., 0], dtype=torch.bool)
    valid[:, 60:] = False
    weight[:, 45:55] = 0
    gap = torch.full_like(weight[..., 0], 0.06)
    gap[:, :10] = 0.002
    gap[:, 10:15] = 0.011
    limit = shift_limit(gap, weight, valid, 30, 0.008)
    shift = project(follow(delta, weight, valid, 30), limit)
    assert not shift[:, :10].any() and not shift[:, 45:55].any() and not shift[:, 60:].any()
    assert not shift[1].any()
    assert (shift.norm(dim=-1) <= limit + 1e-9).all()
    assert (limit <= 0.008).all() and (limit <= gap).all()
    error = delta[0, 15:40, 0]
    assert (error - shift[0, 15:40]).diff(dim=0).norm() < 0.65 * error.diff(dim=0).norm()


def test_bounded_motion_rejects_jumps_and_new_deep_collisions():
    from eden.extensions.retargeting.surface.adjust import _limit_motion, _safe

    pose = torch.zeros(5, 12, 3)
    trial = pose.clone()
    trial[:, :, 0] = 0.002
    trial[1, 6, 1] = 0.005
    before = torch.zeros(5, 12)
    before[:, :3] = torch.tensor([0.014, 0.009, 0.004])
    after = before / 2
    after[2, :2] = 0.011
    after[3, 0] = 0.015
    # One valid frame followed by padding must not affect another lane.
    valid = torch.ones_like(before, dtype=torch.bool)
    valid[4, 1:] = False
    trial[4, 1:] = 10.0
    limited = _limit_motion(pose, trial, valid, 30.0)
    torch.testing.assert_close(limited[0], trial[0])
    torch.testing.assert_close(limited[4, 0], trial[4, 0])
    assert 0 < limited[1].diff(n=3, dim=0).square().mean().sqrt() * 30**3 <= 1.0001
    assert _safe(before, after).tolist() == [True, True, False, False, True]


def _check_bounded_box(mapping, field, fit):
    # Place the near wall of the 10 cm cube 4 mm inside an extremal guard
    # on a real robot. The first lane can move 2 mm, the other is locked.
    from dataclasses import replace

    from eden.extensions.retargeting.surface import Anchors, ObjectTrack
    from eden.extensions.retargeting.surface.adjust import adjust
    from eden.extensions.retargeting.surface.rig import mv

    rig, solver = mapping.rig, mapping.solver
    q = fit.qpos[:1, 0]
    p, R = rig.fk(q)
    rot = R[0, solver.links]
    guards = torch.cat((solver.collision_offsets, mapping.check_offsets), 1)
    centers = p[0, solver.links] + mv(rot, solver.center)
    points = centers[:, None] + guards @ rot.mT
    index = points[..., 0].flatten().argmax()
    wall = points.reshape(-1, 3)[index]
    box = rig.tensor([0.046, 0, 0, 1, 0, 0, 0]).expand(2, 20, 7).clone()
    box[..., :3] += wall
    sample = (index // guards.shape[1] * solver.k).reshape(1)
    anchors = Anchors(sample, (wall - box[..., :3]).unsqueeze(-2), box.new_full((2, 20, 1), 5))
    track = ObjectTrack(box, anchors, fixed=False, field=field, prescribed=True)
    valid = torch.ones_like(box[..., 0], dtype=torch.bool)
    result = replace(
        fit,
        qpos=q.expand(2, 20, -1).clone(),
        object_poses={"box": box},
        valid=valid,
        checked_depth_m=box.new_full((2, 20), 0.004),
    )
    limit = box.new_zeros(2, 20)
    limit[0] = 0.002
    adjust(mapping, result, {"box": track}, {}, {"box": limit}, 30.0)
    delta = result.object_poses["box"] - box
    assert (delta[0, :, 0] > 0.0015).all()
    assert (delta.norm(dim=-1) <= limit + 1e-7).all()
    assert not delta[1].any() and not delta[..., 3:].any()
    assert (result.checked_depth_m[0] < result.checked_depth_m[1] - 0.0015).all()
    torch.testing.assert_close(result.qpos, q.expand_as(result.qpos), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_wrist_replay_refreshes_hand_and_reference(kin):
    from eden.extensions.retargeting.surface.swing import _fit_wrist
    from eden.extensions.retargeting.surface.temporal import TemporalFilter

    rig = SurfaceRig(kin, device="cuda")
    if not rig.floating or not all(w in rig.names for w in ("l_wrist", "r_wrist")):
        return
    n = 24
    valid = torch.ones((2, n), device=rig.device, dtype=torch.bool)
    valid[1, -3:] = False
    q = rig.tensor(poses(kin, 2)).repeat_interleave(n, dim=0)
    p, R = rig.fk(q, fused=True)
    wrist = rig.index([rig.names.index(w) for w in ("l_wrist", "r_wrist")])
    pose = q.new_zeros((len(q), 7))
    pose[:, 3] = 1
    opts = {
        "temporal": TemporalFilter(valid, q.dtype, 30, 0.14, velocity=0, jerk=12.0),
        "polish": TemporalFilter(valid, q.dtype, 30, 0, velocity=0, jerk=0.035),
        "weight": 0.065,
    }
    # Reuse a program with the same shapes but different sides, key frames and targets.
    for i in range(2):
        side = rig.index([i, 1 - i])
        key = rig.index([1 + i, 3 + i])
        center = p[torch.arange(len(q), device=q.device), wrist[side.repeat_interleave(n)]]
        pose[:, 2] = torch.linspace(0, 0.03 * (1 + i), n, device=q.device).repeat(2)
        args = (rig, q, pose, valid, 30, side, key, center, p, R)
        eager = _fit_wrist(*args, **opts)
        replayed = _fit_wrist(*args, **opts, cuda_graphs=True)
        assert (eager - q).abs().amax() > 1e-4
        torch.testing.assert_close(replayed, eager, rtol=1e-5, atol=1e-6)


def test_priority_grasp_fade_respects_release_and_clip_boundaries():
    from eden.extensions.retargeting.surface.priority import _interval

    valid = torch.ones((4, 90), dtype=torch.bool)
    valid[1, 60:] = False
    held = valid.clone()
    held[:, 35:38] = False
    miss = torch.zeros_like(held, dtype=torch.float32)
    miss[0, 3:10] = 0.055
    miss[1, 55:60] = 0.060
    miss[1, 60:] = 1
    miss[2, 10] = 0.1
    miss[3, 35:38] = 0.050
    same, blend = _interval(held, valid, miss, 30)
    assert blend[0, 0] == blend[1, 59] == 1
    assert not same[0, 35:].any() and not same[1, :38].any()
    assert not blend[~held].any() and not blend[2:].any()
    for i, length in enumerate((90, 60)):
        ix = slice(i, i + 1), slice(length)
        assert torch.equal(_interval(held[ix], valid[ix], miss[ix], 30)[1], blend[ix])
        assert blend[ix].diff(dim=1).abs().max() < 0.12


def test_grasp_priority_requires_opposition_and_penalizes_penetration():
    from eden.extensions.retargeting.surface.priority import _grip

    depth = torch.tensor([[0.0, -0.002, -0.001]]).expand(4, -1).clone()
    thumb = torch.tensor([True, False, False])
    axis = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0], [-1.0, 0, 0]]).expand(4, -1, -1).clone()
    # Same-side contact, penetration and a detached thumb all lose to a pinch.
    axis[1, 2] *= -1
    depth[2, 0] = 0.010
    depth[3, 0] = -0.020
    cost = _grip(depth, axis, thumb, ~thumb)
    assert cost[0] < 0.002 and (cost[1:] > 0.010).all()


def test_priority_tracks_a_lift_without_body_or_prop_drift(kin):
    from types import SimpleNamespace

    from eden.extensions.retargeting.surface import Anchors, ObjectField, ObjectTrack, SurfaceRetargeter
    from eden.extensions.retargeting.surface.priority import prioritize_grasps
    from eden.extensions.retargeting.surface.rig import mv
    from eden.extensions.retargeting.surface.solver import Targets

    rig = SurfaceRig(kin, dtype=torch.float64)
    names = ["r_thumb_distal", "r_index_finger_distal"]
    if not rig.floating or "l_wrist" not in rig.names or not all(n in rig.names for n in names):
        return
    links = rig.index([rig.names.index(n) for n in names])
    # Put two material samples on opposite sides of a sphere. The initial
    # robot pose is exact at rest but fails to follow the subsequent lift.
    t = rig.tensor(np.arange(90))
    q = rig.tensor(poses(kin, 1)).expand(180, -1).contiguous()
    p, R = rig.fk(q)
    center = p[0, links].mean(0)
    unit = rig.tensor([[0, -1, 0], [0, 1, 0]])
    patch = center + 0.022 * unit
    points = mv(R[0, links].mT, patch - p[0, links])[:, None]
    normals = mv(R[0, links].mT, unit)[:, None]
    solver = SurfaceRetargeter(rig, links, points, normals)
    mapping = SimpleNamespace(solver=solver, rig=rig, link_names=names, check_offsets=solver.dx)
    axis = rig.tensor(np.linspace(-0.1, 0.1, 41))
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"))
    sdf = grid.norm(dim=0, keepdim=True) - 0.020
    high = rig.tensor([0.1] * 3)
    field = ObjectField(torch.cat((sdf, torch.nn.functional.normalize(grid, dim=0))), -high, high)
    pose = q.new_zeros((2, 90, 7))
    pose[..., :3] = center
    pose[..., 3] = 1
    pose[..., 2] += 0.05 * (0.5 - 0.5 * torch.cos(2 * torch.pi * t / 89))
    demo = (patch - center).expand(2, 90, 2, 3)
    mass = q.new_full((2, 90, 2), 30)
    mass[1, :, 0] = 0  # A nearby open hand must not be locked.
    track = ObjectTrack(
        pose, Anchors(rig.index([0, 1]), demo, mass), fixed=False, prescribed=True, field=field, hand_frame=(demo, mass)
    )
    valid = torch.ones((2, 90), device=q.device, dtype=torch.bool)
    goal = Targets(patch[:, None].expand(2, 90, 2, 1, 3), unit[:, None].expand(2, 90, 2, 1, 3))
    tracks = {"ball": track}
    before = solver._evaluate(
        q, goal, tracks, {"ball": pose.flatten(0, 1)}, valid, ~valid, ~valid, t.new_zeros(valid.shape), None
    )
    result = prioritize_grasps(mapping, before, tracks, goal, 30, None, False)
    assert torch.equal(result.object_poses["ball"], pose)
    assert torch.equal(result.qpos[1], before.qpos[1])
    assert torch.equal(result.qpos[0, :, :7], before.qpos[0, :, :7])
    fixed = rig.moves[rig.names.index("l_wrist")].bool()
    assert torch.equal(result.qpos[0, :, 7:][:, fixed], before.qpos[0, :, 7:][:, fixed])
    xyz, rot = rig.fk(result.qpos[0])
    moved = xyz[:, links] + mv(rot[:, links], solver.center)
    assert (moved[45].mean(0) - pose[0, 45, :3]).norm() < 0.008


@pytest.mark.parametrize(
    "whole_body, version, priority, motion, expected",
    [
        (True, None, None, None, ("v4", "object_hand_body", "source")),
        (True, "v4", None, "bounded", ("v4", "object_hand_body", "bounded")),
        (True, "v4", None, "source", ("v4", "object_hand_body", "source")),
        (True, "v4", None, "adaptive", ("v4", "balanced", "adaptive")),
        (True, "v4", "balanced", None, ("v4", "balanced", "adaptive")),
        (True, "v4", "balanced", "bounded", ("v4", "balanced", "bounded")),
        (False, None, None, None, ("v2", "balanced", "adaptive")),
        (False, "v4", None, None, ("v4", "balanced", "adaptive")),
        (True, "v2", None, None, ("v2", "balanced", "adaptive")),
        (True, "graph", None, None, ("graph", "balanced", "adaptive")),
    ],
)
def test_surface_priority_defaults(whole_body, version, priority, motion, expected):
    from eden.extensions.retargeting.surface.mapping import _object_policy

    assert _object_policy(version, priority, motion, whole_body=whole_body) == expected


def test_ordered_grasp_defaults_to_two_knot_passes_only():
    from eden.extensions.retargeting.surface.mapping import _default_passes

    assert _default_passes("object_hand_body", 30, None, 64) == 2
    assert _default_passes("object_hand_body", 10, None, 64) == 1
    assert _default_passes("object_hand_body", 30, 1, 64) == 1
    assert _default_passes("object_hand_body", 30, None, 0) == 1
    assert _default_passes("object_hand_body", 30, 4, 0) == 2
    assert _default_passes("balanced", 30, 4, 64) == 1

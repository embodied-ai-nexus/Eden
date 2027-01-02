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
    exported = mixed.to_result(kin, demo.fps, row=1)
    np.testing.assert_array_equal(exported.qpos, mixed.qpos[1, :2].cpu().numpy())
    np.testing.assert_array_equal(exported.entity_qpos["robot"], exported.qpos)
    np.testing.assert_array_equal(exported.object_poses["fixed"], fixed[1, :2].cpu().numpy())
    assert all(len(x) == 2 for x in exported.info.values())
    with pytest.raises(IndexError):
        mixed.to_result(kin, demo.fps, row=2)
    with pytest.raises(ValueError, match="frame rate"):
        mixed.to_result(kin, 0)
    with pytest.raises(RuntimeError, match="failed"):
        replace(mixed, failed=mixed.valid).to_result(kin, demo.fps)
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
        assert not result.qpos.is_inference()
        assert not result.object_poses[objects[0].name].is_inference()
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

    # A larger source and a smaller source share the same G1 solve. Only
    # the former should shorten its reach. Use an off-origin pelvis.
    def resized(h, ratio):
        factor = mapping.standing_height / (ratio * np.ptp(h.rest_vertices[:, 2]))
        return replace(h, rest_vertices=h.rest_vertices * factor)

    tall = resized(motion.translated(np.array([3.0, -2.0, 0.0])), 0.8)
    junior = resized(other_demo, 1.1)
    path = np.repeat([[4.0, -2.0, 0.8, 1.0, 0.0, 0.0, 0.0]], 14, axis=0)
    path[:, 2] += 0.02 * np.arange(14)
    original = path.copy()
    sized = [(tall, [replace(b, poses=path)]), (junior, [replace(a, poses=path[:12])])]
    params = {"iterations": 2, "refinement": 2, "self_collision": False, "adapt_lift": False}
    scaled = pipe.retarget_many(sized, batch_size=2, batch_mode="mixed", scale_object_motion=True, **params)
    baseline = pipe.retarget_many(sized, batch_size=2, batch_mode="mixed", object_motion="source", **params)
    expected = r.tensor(path.copy())
    center = r.tensor(tall.joint_pos[:, tall.joint_index(preset.human_root)]).clone()
    center[:, 2] = 0
    expected[:, :3] = center + 0.8 * (expected[:, :3] - center)
    torch.testing.assert_close(scaled[0].object_poses["b"][0], expected, atol=2e-6, rtol=0)
    torch.testing.assert_close(baseline[0].object_poses["b"][0], r.tensor(path), atol=0, rtol=0)
    torch.testing.assert_close(scaled[1].object_poses, baseline[1].object_poses, atol=0, rtol=0)
    torch.testing.assert_close(scaled[1].qpos, baseline[1].qpos, atol=0, rtol=0)
    assert np.array_equal(path, original)
    repeated = pipe.retarget_many(
        sized[::-1],
        batch_size=1,
        batch_mode="mixed",
        scale_object_motion=True,
        object_motion="bounded",
        max_object_shift=0,
        **params,
    )
    for x, y in zip(scaled, reversed(repeated), strict=True):
        torch.testing.assert_close(x.object_poses, y.object_poses, atol=0, rtol=0)
        assert not x.failed.any()
    with pytest.raises(ValueError, match="scale_object_motion"):
        pipe.retarget_many(sized, scale_object_motion=True, floor=None, **params)
    with pytest.raises(ValueError, match="scale_object_motion"):
        pipe.retarget_many(sized, scale_object_motion=True, object_motion="adaptive", **params)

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
    frames = m._body_frame([human], [m], 2)
    if kin.floating and len(kin.entities) == 1:
        weight, target = frames
        active = weight[:, 0, 0] > 0
        assert active.any()
        torch.testing.assert_close(target[0, 0, active], rot[0, links[active]], rtol=0, atol=1e-5)
        torch.testing.assert_close(target[0, 1], target[0, 0])
        inertia = m.solver.inertia.clone()
        # Rotate the frame targets only. A transposed moment would turn
        # the links away from the prescribed yaw, even on a static surface.
        yaw = m.rig.tensor([[24, -7, 0], [7, 24, 0], [0, 0, 25]]) / 25
        turned = yaw @ target[:, :1]
        fitted = m.solver.retarget_motion(goal, seed, iterations=4, _body_frame=(weight, turned))
        assert not fitted.failed.any()
        _, actual = m.rig.fk(fitted.qpos[0])
        desired = turned[0, 0, active]
        # The calibration T-pose can exceed elbow limits. Compare against the same feasible solve.
        plain = m.solver.retarget_motion(goal, seed, iterations=4)
        _, baseline = m.rig.fk(plain.qpos[0])
        assert (actual[0, links[active]] - desired).norm() < (baseline[0, links[active]] - desired).norm()
        torch.testing.assert_close(m.solver.inertia, inertia)
    else:
        assert frames is None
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

        if len(kin.entities) > 1:
            from eden.extensions.retargeting.surface.support import adaptive_scale

            # Compare the same held pose on a compact prop, a table and
            # an unattended prop. A remote wrist only matters on its own side.
            example = sequence.joint_pos.copy()
            side = names.index("left_wrist")
            example[:, side] = example[:, names.index("left_shoulder")] + [1.0, 0, 0]
            clips = [replace(sequence, joint_pos=example)] * 3
            strength = start.new_zeros(3, 5, len(m.link_names))
            strength[:2, :, [n.startswith("l_") for n in m.link_names]] = 1
            track = replace(prop, poses=far[None].expand(3, -1, -1), hand_frame=(None, strength))
            small = trimesh.creation.box([0.10, 0.12, 0.11])
            board = trimesh.creation.box([0.60, 0.50, 0.04])
            ratio = start.new_full((3, 1, 1), 0.75)
            actual = adaptive_scale(
                m, clips, track, start[None].expand(3, -1, -1), valid.expand(3, -1), ratio, [small, board, small], None
            )
            torch.testing.assert_close(actual.flatten(), start.new_tensor([0.75, 1.0, 1.0]))
            from eden.extensions.retargeting.surface.selection import select_scale
            from eden.extensions.retargeting.surface.support import motion_pivot

            meshes = [small] * 3
            roots = start[None].expand(3, -1, -1)
            mask = valid.expand(3, -1)
            # A far target and a demonstrably shorter desired grip favor
            # scaling. An identical unattended prop must remain at unity.
            poses = track.poses.clone()
            poses[..., :3] = roots[..., :3]
            poses[..., 0] += 0.9
            search_source = start.new_zeros(3, 5, len(m.link_names), 3, 3)
            search_goal = search_source.clone()
            search_goal[..., 0] -= 0.25
            track = replace(track, poses=poses)
            pivot = motion_pivot(poses, roots, 0, mask, meshes, None)
            optimal = select_scale(
                m, clips, track, roots, mask, ratio, meshes, None, pivot, search_source, search_goal, 0
            )
            assert 0.75 <= optimal[0].item() < 1 and optimal[2].item() == 1
            assert torch.equal(optimal[0], optimal[1])
            search_out = m.retarget(
                [sequence],
                {"prop": (far[None], field, False)},
                scale_object_motion="optimize",
                object_meshes={"prop": [small]},
                batch_mode="packed",
                interactions="v4",
                iterations=2,
                refinement=2,
            )
            assert search_out.qpos.isfinite().all() and not search_out.failed.any()
            torch.testing.assert_close(search_out.object_poses["prop"], far[None], atol=1e-6, rtol=0)
            # Hold the left arm and inject noise only into the free right arm.
            from eden.extensions.retargeting.surface.arm_tracking import follow

            neutral = start.clone()
            neutral[:, 7:] = neutral[:, 7:].clamp(m.rig.lower, m.rig.upper)
            pos = m.rig.fk(neutral)[0]
            reach = replace(targets, target=(pos[:, wrists] - pos[:, :1])[None])
            pitch = 7 + m.rig.joints.index("right_shoulder_pitch_joint")
            noisy = neutral.clone()
            noisy[1::2, pitch] += 0.08
            result = replace(search_out, qpos=noisy[None])

            def project_arm():
                return follow(m, result, [sequence], {"prop": prop}, reach, 30, None, False)

            corrected = project_arm()
            arm = m.wrist_branches[0][1]
            fixed = torch.ones(m.rig.nq, dtype=torch.bool, device=arm.device)
            fixed[arm] = False
            assert torch.equal(corrected[..., fixed], result.qpos[..., fixed])
            assert corrected[0, :, pitch].diff().norm() < noisy[:, pitch].diff().norm()
            locks.weight[:, 2, 1] = 1
            assert torch.equal(project_arm(), result.qpos)
            locks.weight[:, 2, 1] = 0
            # Thin tools resting just above the slab keep their full
            # correction. A crossing below the slab suppresses scaling.
            normal = start.new_tensor([0.0, 0.0, 1.0])
            origin = track.poses[..., :3] - 0.012 * normal
            for z, expected in [(0.0, 0.75), (0.025, 1.0)]:
                scale = adaptive_scale(
                    m,
                    clips,
                    track,
                    start[None].expand(3, -1, -1),
                    valid.expand(3, -1),
                    ratio,
                    [small] * 3,
                    (origin + z * normal, normal, None, None),
                )
                assert scale[0].item() == pytest.approx(expected)
        else:
            with pytest.raises(ValueError, match="Reach scaling needs"):
                m.retarget([sequence], {"prop": (far[None], field, False)}, scale_object_motion="reach")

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


def test_arm_contact_envelope():
    from eden.extensions.retargeting.surface.arm_tracking import _envelope

    valid = torch.arange(80)[None] < torch.tensor([[72], [80]])
    held = torch.zeros(2, 80, 2, dtype=torch.bool)
    held[:, 33:37, 0] = True
    held[0, 72:] = True
    weight = _envelope(held, valid, 30, torch.float32)
    assert not weight[:, 30:40, 0].any()
    assert (weight[:, :6, 0] == 1).all()
    assert (weight[:, 6:33, 0].diff(dim=1) <= 0).all()
    assert torch.equal(weight[..., 1], valid.float())
    assert torch.equal(weight[0, :72], weight[1, :72])
    assert not weight[0, 72:].any()


def test_arm_clearance_respects_per_clip_thin_support():
    from eden.extensions.retargeting.surface.arm_tracking import _near_support
    from eden.extensions.retargeting.surface.field import ObjectField

    # Two clips share a wrist trajectory but only one has a support under
    # the hand. The patch center clears the top while the pad crosses it.
    low = torch.tensor([[-1.0, -0.5, -0.015], [1.0, -0.5, -0.015]])
    high = low + torch.tensor([2.0, 1.0, 0.03])
    field = ObjectField(torch.ones(2, 4, 6, 6, 6), low, high)
    center = torch.tensor([[[0.0, 0.0, 0.030]], [[0.0, 0.0, 0.09]]]).expand(2, -1, -1, -1)
    radius = torch.tensor([0.02])
    near = _near_support(center, radius, field)
    assert near[..., 0].tolist() == [[True, False], [False, False]]
    for row in range(2):
        assert torch.equal(near[row : row + 1], _near_support(center[row : row + 1], radius, field.for_clip(row, 2)))


def test_arm_fraction_bounds_each_valid_prefix():
    from eden.extensions.retargeting.surface.arm_tracking import _fraction
    from eden.extensions.retargeting.surface.constraints import _motion_safe

    # The first arm reverses direction too far. The second tries to amplify
    # an existing oscillation. Only a fraction of the former is safe.
    x = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.float64)
    arms = x[None, :, None, None].expand(2, -1, 2, 7).clone()
    arms[1, 5:] = 100
    valid = torch.arange(8)[None] < torch.tensor([[8], [5]])
    change = arms * torch.tensor([-4.0, 2.0])[None, None, :, None]
    joints = arms.flatten(2)
    fraction = _fraction(joints, arms, change, valid)
    assert ((fraction[:, 0] > 0) & (fraction[:, 0] < 0.5)).all()
    assert not fraction[:, 1].any()
    torch.testing.assert_close(fraction[0], fraction[1])
    corrected = arms + fraction[:, None, :, None] * change
    assert _motion_safe(joints, corrected.flatten(2), valid, step_slack=0, check_peak=True).all()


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


def test_solver_rejects_invalid_batch_inputs_before_fitting(kin):
    from eden.extensions.retargeting.surface import Anchors, Targets

    rig, solver, q, target = _problem(kin)
    invalid = torch.ones(q.shape[:2], device=q.device, dtype=torch.bool)
    invalid[1, 1] = False
    with pytest.raises(ValueError, match="nonempty prefix"):
        solver.retarget_motion(target, q, valid=invalid)
    points = target.points.clone()
    points[1, -1, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="points must be finite"):
        solver.retarget_motion(Targets(points, target.normals), q)
    anchors = Anchors(rig.index([0]), q.new_zeros(2, 3, 1, 3), q.new_ones(2, 3, 1))
    anchors.weight[1, -1] = -1
    with pytest.raises(ValueError, match="weights must be nonnegative"):
        solver.retarget_motion(target, q, landmarks=anchors)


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
    from eden.extensions.retargeting.surface._cuda import add_gram, anchor_rows, normal_rows, pair_rows, rig_rows, spd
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
        left, right = rand(3, 47, n), rand(3, 47, n)
        matrix = rand(3, n, n)
        expected = matrix + left.mT @ right
        add_gram(matrix, left, right)
        torch.testing.assert_close(matrix, expected, atol=1e-5, rtol=1e-5)
        v, w = rand(3, 11, 3, n), rand(3, 11, 3, n)
        r, axis = rand(3, 11, 3), rand(3, 11, 3)
        links = torch.tensor([0, 4, 10, 4], device="cuda")
        sites = rand(3, 4, 5, 3)
        for offsets in (sites, sites[:, :, 0]):
            linear, angular = v[:, links], w[:, links]
            if offsets.ndim == 4:
                linear, angular = linear.unsqueeze(2), angular.unsqueeze(2)
            expected = linear - skew(offsets) @ angular
            torch.testing.assert_close(anchor_rows(v, w, links, offsets), expected, atol=2e-6, rtol=1e-5)

        moves = (rand(11, 1, n - 6) > 0).float()
        base = rand(3, 3)
        lin, ang = rand(3, n - 6, 3), rand(3, n - 6, 3)
        actual_v, actual_w = rig_rows(lin, ang, moves, r, base)
        jw = ang.mT[:, None] * moves
        jv = lin.mT[:, None] * moves - skew(r) @ jw
        eye = torch.eye(3, device="cuda", dtype=r.dtype).expand(*r.shape, 3)
        expected_v = torch.cat((eye, -skew(r - base[:, None]), jv), -1)
        expected_w = torch.cat((torch.zeros_like(eye), eye, jw), -1)
        torch.testing.assert_close(actual_v, expected_v, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(actual_w, expected_w)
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
    ("gib", "size", "reserved", "kept", "releases"),
    [
        (16, 12, [59], 11, 0),
        (16, 12, [72, 43], 11, 1),
        (16, 12, [72, 68], 3, 2),
        (32, 12, [59], 12, 0),
        (32, 32, [59], 31, 0),
        (48, 32, [59], 32, 0),
        (48, 48, [59], 47, 0),
        (48, 48, [72, 43], 47, 1),
        (48, 32, [72, 68], 3, 2),
    ],
)
def test_replay_eviction_before_capture(monkeypatch, gib, size, reserved, kept, releases):
    from collections import OrderedDict
    from types import SimpleNamespace

    from eden.extensions.retargeting.surface.replay import _make_room

    # Only the allocator boundary is simulated. The actual CUDA integration
    # tests exercise capture and replay on hosts with a device.
    total = gib * (1 << 30)
    samples = iter(total * pct / 100 for pct in reserved)
    events = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=total))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: next(samples))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("release"))
    programs = OrderedDict.fromkeys(range(size))
    programs.move_to_end(0)
    _make_room(programs, torch.device("cuda:0"))
    assert list(programs) == [*range(size + 1 - kept, size), 0]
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
@pytest.mark.parametrize("count", [24, 128, 178])
def test_selective_guard_trials(count):
    from eden.extensions.retargeting.surface._cuda import deepest
    from eden.extensions.retargeting.surface.field import ObjectField

    grid = torch.rand(3, 4, 5, 5, 5, device="cuda")
    fields = ObjectField(grid, torch.zeros(3, 3, device="cuda"), torch.ones(3, 3, device="cuda"))
    points = torch.rand(6, 2, count, 3, device="cuda")
    points[0, 0] = 2.0
    points[-1, 1] = 0.5
    depth, index, _ = deepest(points, fields)
    lanes = torch.tensor([True, False, True], device="cuda")
    active = lanes.repeat_interleave(2)
    for depth_only in (True, False):
        d, i, n = deepest(points, fields, trial_lanes=lanes, depth_only=depth_only)
        assert n is None and torch.equal(d[active], depth[active])
        assert d[~active].isneginf().all()
        if depth_only:
            assert i is None
        else:
            assert torch.equal(i[active], index[active]) and not i[~active].any()
    with pytest.raises(ValueError, match="Trial lanes"):
        deepest(points, fields, trial_lanes=lanes[:1].expand(4))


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


def test_grasp_rotation_is_fixed_in_the_tool_frame():
    from eden.extensions.retargeting.surface.swing import _grasp_rotation
    from eden.utils.geom import quat_from_axis_angle, quat_to_R

    # The two witness rotations straddle the quaternion sign boundary.
    # Their short-arc mean is a half turn. Ignore the released tail.
    t = torch.linspace(-1, 1, 5, dtype=torch.float64)
    turn = torch.zeros(2, 5, 3, dtype=t.dtype)
    turn[..., 1] = t
    tool = quat_to_R(quat_from_axis_angle(turn.flatten(0, 1)))
    local = torch.zeros_like(turn)
    local[0, :4, 0] = torch.pi + torch.tensor([-0.1, 0.1, -0.1, 0.1], dtype=t.dtype)
    wrist = tool @ quat_to_R(quat_from_axis_angle(local.flatten(0, 1)))
    gain = torch.zeros(2, 5, dtype=t.dtype)
    gain[0, :4] = 1
    target = _grasp_rotation(tool, wrist, gain[..., None], gain)
    local[0, :, 0] = torch.pi
    expected = tool @ quat_to_R(quat_from_axis_angle(local.flatten(0, 1)))
    torch.testing.assert_close(quat_to_R(target), expected, atol=1e-6, rtol=0)
    alone = _grasp_rotation(tool[:4], wrist[:4], gain[:1, :4, None], gain[:1, :4])
    torch.testing.assert_close(quat_to_R(alone), expected[:4], atol=1e-6, rtol=0)


def test_rotation_peak_damping_preserves_inactive_joints_and_padding():
    from eden.extensions.retargeting.surface.swing import _damp_peaks

    q = torch.zeros(2, 16, 3, dtype=torch.float64)
    q[0, 6, 0] = 0.01
    valid = torch.arange(16)[None, :] < torch.tensor([[12], [16]])
    strength = torch.zeros_like(q)
    strength[0, :12, 0] = 1
    trial = q.clone()
    trial[0, 6, 0] = 0.04
    trial[0, 12:, 0] = 2
    trial[1, 8, 2] = 1
    result = _damp_peaks(q, trial, valid, strength)
    assert torch.equal(result[strength == 0], trial[strength == 0])
    assert result[0, :12].diff(n=3, dim=0).abs().max() < trial[0, :12].diff(n=3, dim=0).abs().max()
    crop = _damp_peaks(q[:1, :12], trial[:1, :12], valid[:1, :12], strength[:1, :12])
    torch.testing.assert_close(result[:1, :12], crop)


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

    # A cut into an overhead stroke is not a pickup. Keep the same height
    # compensation at frame zero and throughout the first reversal.
    cropped = overhead.clone()
    cropped[:, :5, 2] = 1.9
    track.poses = cropped
    search = fit_height(solver, track, valid, 30, 0.0, reach, selecting_scale=True)
    assert torch.equal(search, cropped)
    shifted = fit_height(solver, track, valid, 30, 0.0, reach)
    torch.testing.assert_close(shifted[0, :20, 2], cropped[0, :20, 2] - 0.35)
    assert torch.equal(shifted[1], cropped[1])
    assert torch.equal(shifted[:, 75:], cropped[:, 75:])
    assert torch.equal(shifted[..., :2], cropped[..., :2])
    assert torch.equal(shifted[..., 3:], cropped[..., 3:])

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

    # A clipped stroke begins with the hand engaged. Bounded smoothing
    # must leave the ungrasped lane, orientation and all padding intact.
    path = src.clone()
    limit = q.new_full(valid.shape, 0.02) * valid
    opening = clearance.clone()
    opening[:, :76] = 0.5
    caught, _ = follow_tool(
        solver, q, path.flatten(0, 1), track, valid, 30, local, q.new_zeros(valid.shape), opening, limit=limit
    )
    assert torch.equal(path[1], before[1]) and torch.equal(caught[90:], q[90:])
    assert torch.equal(path[..., 3:], before[..., 3:])
    assert torch.equal(path[~valid], before[~valid])
    assert ((path[..., :3] - before[..., :3]).norm(dim=-1) <= limit + 1e-6).all()
    assert torch.equal(src, before)
    assert torch.equal(caught[:90, :7], q[:90, :7])
    assert not torch.equal(caught[:4], q[:4])

    # Run the tool pass on the same prescribed motion with real hand links.
    # A second, padded lane has neither grip evidence nor a valid reference.
    from eden.extensions.retargeting.surface.swing import stroke_grasp
    from eden.extensions.retargeting.surface.tool_grasp import stabilize

    names = [n for n in rig.names if n.startswith(("r_thumb", "r_index"))]
    if not names:
        return
    fingers = rig.index([rig.names.index(n) for n in names])
    samples = q.new_zeros(len(names), 1, 3)
    normals = samples.clone()
    normals[..., 2] = 1
    fit = SurfaceRetargeter(rig, fingers, samples, normals)
    track.anchors = Anchors(rig.index([0]), q.new_zeros(2, 90, 1, 3), weight)
    track.hand_frame = ((rp[:, fingers] - xyz[:, None]) @ rR[:, wrist]).view(2, 90, -1, 3), weight
    track.field = ObjectField.stack([field, field])
    stroke = stroke_grasp(fit, track, valid, 30)
    assert stroke is not None
    orig = corrected.view(2, 90, -1)
    stabilized, depths = stabilize(
        fit, names, samples, orig, checked, valid, {"prop": track}, {"prop": src}, 30, None, False, clearance, stroke
    )
    assert torch.equal(src, before)
    assert torch.equal(stabilized[~valid], orig[~valid])
    assert torch.equal(stabilized[1], orig[1]) and torch.equal(depths[1], checked[1])
    assert torch.equal(stabilized[..., :7], orig[..., :7])
    assert stabilized.isfinite().all() and depths.isfinite().all()


def test_offline_filter_reuse_is_scoped_to_matching_prefixes():
    from eden.extensions.retargeting.surface.temporal import TemporalFilter, _register_prefix, _reuse_filters

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def projection(lengths):
        valid = torch.arange(12, device=device) < torch.tensor(lengths, device=device)[:, None]
        _register_prefix(valid, lengths)
        return TemporalFilter(valid, torch.float32, 30, 1.5, jerk=2.0)

    with _reuse_filters():
        a = projection([12, 9])
        b = projection([12, 9])
        if a.valid.is_cuda:
            assert a.matrix is b.matrix
        c = projection([9, 12])
        torch.testing.assert_close(c.matrix, b.matrix.flip(0))
        boosted = TemporalFilter(c.valid, torch.float32, 30, 1.5, boost=c.matrix.new_ones(2), jerk=2.0)
        assert not torch.equal(c.matrix, boosted.matrix)
    d = projection([12, 9])
    assert d.matrix is not a.matrix
    torch.testing.assert_close(d.matrix, a.matrix)


def test_single_lift_excludes_releases_second_lifts_and_truncation():
    from eden.extensions.retargeting.surface.tool_grasp import _single_lift

    support = torch.zeros(6, 90)
    support[:, 20:61] = 0.3
    valid = torch.ones_like(support, dtype=torch.bool)
    held = valid.clone()
    held[1, 43] = False
    support[2, 47] = 0
    valid[3, 61:] = False
    support[4, :] = 0
    support[5, 70:] = 1  # Padding must not create a second lift.
    valid[5, 70:] = False
    first, last, ok = _single_lift(support, valid, held, 30)
    assert ok.tolist() == [True, False, False, False, False, True]
    assert first[ok].flatten().tolist() == [20, 20]
    assert last[ok].flatten().tolist() == [60, 60]


def test_tool_grasp_never_bridges_a_release_or_switches_hands():
    from eden.extensions.retargeting.surface.swing import _grasp_segment
    from eden.extensions.retargeting.surface.tool_grasp import _carry

    t = torch.arange(80)
    valid = t < torch.tensor([[72], [61]])
    side = torch.tensor([0, 1])
    mass = torch.zeros(2, 80, 2)
    mass[0, :, 0] = mass[1, :, 1] = 100
    mass[0, 42, 0] = 0
    mass[1, 9, 0] = 70
    gain = (t == 30).float().expand(2, -1)
    held = _grasp_segment(mass, valid, side, gain)
    assert torch.equal(held[0], t < 42)
    assert torch.equal(held[1], (t > 9) & (t < 61))
    blend = _carry(held, valid, 30)
    assert not blend[~held].any()
    assert blend[0, 0] == blend[1, 60] == 1
    assert blend[0, 41] == blend[1, 10] == 0
    assert (blend[0, 30:42].diff() <= 0).all() and (blend[1, 10:30].diff() >= 0).all()


def test_tool_grasp_requires_a_lifted_reference_inside_the_grasp():
    from eden.extensions.retargeting.surface.tool_grasp import _references

    score = torch.full((2, 50), 0.025)
    score[:, 10:15] = 0
    score[:, 22:28] = 0.001
    score[:, 42:] = 0
    held = torch.arange(50)[None].expand(2, -1) < 40
    gap = torch.zeros_like(score)
    gap[0, 17:] = 0.1
    key, usable = _references(score, held, gap, torch.zeros_like(score), 30)
    assert usable.tolist() == [True, False] and 22 <= key[0] < 28


def test_tool_grasp_rejects_extra_slip_collision_or_jerk():
    from eden.extensions.retargeting.surface.tool_grasp import _accept

    q = torch.zeros(6, 32, 9)
    proposal = q.clone()
    proposal[1, 15, 7] = 0.05
    valid = torch.ones(q.shape[:2], dtype=torch.bool)
    zero = torch.zeros_like(valid, dtype=q.dtype)
    loss = torch.ones(len(q))
    baseline = (loss, zero, zero, loss, loss)
    candidate = (loss * 0.5, zero.clone(), zero.clone(), loss.clone(), loss.clone())
    candidate[1][2, 1] = 0.011
    candidate[2][3, 12] = 0.002
    candidate[3][4] += 0.1
    candidate[4][5] += 0.1
    ok = _accept(baseline, candidate, valid, q, proposal)
    assert ok.tolist() == [True, False, False, False, False, False]


def test_table_recovery_requires_clearance_gain_and_bounded_travel():
    from eden.extensions.retargeting.surface.tool_grasp import _accept

    q = torch.zeros(5, 20, 9)
    valid = torch.ones(q.shape[:2], dtype=torch.bool)
    zero = torch.zeros_like(valid, dtype=q.dtype)
    gap = zero.clone()
    gap[:, 2] = 0.012
    loss = torch.ones(len(q))
    old = (loss, zero, gap, loss, loss)
    proposal = (0.9 * loss, zero.clone(), zero.clone(), loss + 0.002, loss.clone())
    proposal[2][1, 2] = 0.011
    proposal[3][2] += 0.003
    proposal[4][3] += 0.002
    proposal[1][4, 3] = 0.006
    assert not _accept(old, proposal, valid, q, q).any()
    assert _accept(old, proposal, valid, q, q, clear_table=True).tolist() == [True, False, False, False, False]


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


def test_short_reach_preserves_lift_direction_and_separate_pickup():
    from eden.extensions.retargeting.surface.support import guide

    pose = torch.zeros(2, 180, 7)
    pose[..., 3] = 1
    pose[:, 2:42, 2] = torch.linspace(0, 0.4, 40)
    pose[:, 42:62, 2] = 0.4
    pose[:, 62:102, 2] = torch.linspace(0.4, 0, 40)
    pose[:, 130:, 2] = 0.28
    valid = torch.arange(180) < torch.tensor([[180], [105]])
    strength = torch.zeros_like(pose[..., 0])
    strength[:, 50:57] = 1
    offset = torch.zeros_like(pose[..., :3])
    offset[..., 2] = -0.42
    out = guide(pose, offset, strength, valid, 30)
    assert torch.all(out[:, 2:42, 2].diff(dim=1) > 0)
    assert torch.all(out[:, 62:102, 2].diff(dim=1) < 0)
    assert torch.equal(out[0, :105], out[1, :105])
    assert torch.equal(out[:, 101:], pose[:, 101:])
    assert torch.equal(out[..., 3:], pose[..., 3:])
    assert torch.all((out[:, 52, 2] > 0) & (out[:, 52, 2] < 0.4))


def test_short_reach_guide_isolates_nearby_lifts():
    from eden.extensions.retargeting.surface.support import guide

    pose = torch.zeros(1, 50, 7)
    pose[..., 3] = 1
    pose[0, 5:15, 2] = 0.25
    pose[0, 18:27, 2] = 0.3
    pose[0, 32:43, 2] = 0.25
    valid = torch.ones_like(pose[..., 0], dtype=torch.bool)
    strength = torch.zeros_like(pose[..., 0])
    strength[0, 20:26] = 1
    delta = torch.zeros_like(pose[..., :3])
    delta[..., 2] = -0.35
    out, limited = guide(pose, delta, strength, valid, 30, return_limited=True)
    # Both unrelated lifts are within a second of the face interaction.
    assert torch.equal(limited, pose[..., 2] > 0.25)
    assert torch.equal(out[~limited], pose[~limited])


def test_short_reach_pickup_releases_without_reversing_the_lift():
    import trimesh

    from eden.extensions.retargeting.surface.support import guide, supported_poses

    # Two identical demonstrations, only the first rig needs a shorter lift.
    pose = torch.zeros(2, 90, 7)
    pose[..., 3] = 1
    pose[..., 2] = 0.05
    pose[:, 10:70, 2] += torch.linspace(0, 0.7, 60)
    pose[:, 70:, 2] += 0.7
    valid = torch.ones_like(pose[..., 0], dtype=torch.bool)
    strength = torch.zeros_like(pose[..., 0])
    strength[:, 70:] = 1
    offset = torch.zeros_like(pose[..., :3])
    offset[:, :, 0] = 0.08
    offset[0, :, 2] = -0.72
    offset[1, :, 2] = -0.5
    fitted, limited = guide(pose, offset, strength, valid, 30, return_limited=True)
    assert limited[0, 11:].all() and not limited[1].any()
    # A smaller correction still reaches the original face target.
    torch.testing.assert_close(fitted[1, 70:, 2], pose[1, 70:, 2] - 0.5)
    box = trimesh.creation.box([0.1] * 3)
    args = ("box", {"box": (pose, None, False)}, {"box": [box, box]}, 0, valid, 30, fitted)
    ordinary, _ = supported_poses(*args, preserve_pickup=True)
    fixed, _ = supported_poses(*args, preserve_pickup=True, limited_lift=limited)
    assert (ordinary[0, 10:70, 2].diff() < 0).any()
    assert (fixed[0, 10:70, 2].diff() > 0).all()
    assert torch.equal(fixed[:, :, :2], ordinary[:, :, :2])
    assert torch.equal(fixed[1], ordinary[1])
    torch.testing.assert_close(fixed[0, :11], pose[0, :11])
    torch.testing.assert_close(fixed[0, 70:], fitted[0, 70:])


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


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_bounded_jerk_budget_is_row_invariant(device):
    from eden.extensions.retargeting.surface.adjust import _limit_motion

    gen = torch.Generator().manual_seed(25)
    path = torch.randn(1, 150, 3, generator=gen).to(device) * 0.002
    correction = torch.randn(1, 150, 3, generator=gen).to(device) * 0.001
    valid = torch.ones_like(path[..., 0], dtype=torch.bool)
    for frames in (149, 150):
        a = path[:, :frames].repeat(6, 1, 1)
        b = correction[:, :frames].repeat(6, 1, 1)
        mask = valid[:, :frames].repeat(6, 1)
        result = _limit_motion(a, b, mask, 30.0)
        assert result.abs().max() > 0
        assert result.abs().max() < b.abs().max()
        assert torch.equal(result, result[:1].expand_as(result))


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


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_transition_depth_checks_each_hand_link_on_edited_rows(device):
    from types import SimpleNamespace

    from eden.extensions.retargeting.surface import ObjectField
    from eden.extensions.retargeting.surface.priority import _hand_depth_safe

    # A planar field and a duplicate vertex block exercise sparse grid
    # indexing, per-link reduction, padding and the unchanged peak case.
    valid = torch.tensor([[True, True, True], [True, True, False]], device=device)
    x = torch.linspace(-1, 1, 5, device=device)
    axis = torch.ones(3, device=device)
    grid = torch.zeros(4, 5, 5, 5, device=device)
    grid[0] = x[:, None, None]
    grid[1] = 1
    field = ObjectField.stack([ObjectField(grid, -axis, axis), ObjectField(-grid, -axis, axis)])
    rot = torch.eye(3, device=device).expand(6, 3, 3)
    limits = SimpleNamespace(valid=valid, pose=x.new_zeros(6, 7), rotation=rot)
    idx = torch.tensor([0, 1, 1], device=device)
    blocks = x.new_zeros(3, 256, 3)
    blocks[2, -1, 0] = 0.2
    mesh = idx, blocks
    old = x.new_zeros(6, 2, 3)
    old[:, 0, 0] = -0.5
    old[3:, 0, 0] = 0.5
    old[3:, 1, 0] = -0.3
    new = old.clone()
    new[1, 0, 0] += 0.1
    new[4, 1, 0] += 0.15
    new[5, 0, 0] += 0.2
    rotations = rot[:, None].expand(-1, 2, -1, -1)
    args = mesh, field, limits, (old, rotations), (new, rotations)
    edited = torch.ones_like(valid)
    assert _hand_depth_safe(*args, edited).tolist() == [True, False]
    edited[1, 1] = False
    assert _hand_depth_safe(*args, edited).all()
    assert _hand_depth_safe(*args, ~edited & ~valid).all()


def test_transition_windows_ignore_padding_release_and_truncated_holds():
    from eden.extensions.retargeting.surface.priority import _taper, _transition_window

    valid = torch.ones((4, 32), dtype=torch.bool)
    valid[1, 24:] = False
    same = valid.clone()
    same[0, :5] = False
    same[0, 23:] = False
    blend = same.double()
    blend[0, :6] = 0
    blend[0, 22:] = 0
    blend[1, :12] = 0
    blend[1, 24:] = 1
    blend[3] = 0
    distance, windows = _transition_window(blend, same, valid, 30, torch.float64)
    fade = _taper(distance.amin(1), radius=6)
    assert windows.sum(-1).tolist() == [[8, 8], [8, 0], [0, 0], [0, 0]]
    assert (fade[~same] == 0).all() and (fade[2:] == 0).all()
    assert fade[0, 6] == fade[0, 21] == fade[1, 12] == 1
    assert 0 < fade[0, 5] < 1
    short = (slice(1, 2), slice(24))
    w, m = _transition_window(blend[short], same[short], valid[short], 30, torch.float64)
    torch.testing.assert_close(_taper(w.amin(1), radius=6), fade[short])
    assert torch.equal(m, windows[1:2, :, :21])


def test_transition_cost_does_not_hide_a_worse_exit_behind_a_better_entry():
    from eden.extensions.retargeting.surface.priority import _transition_cost, _transition_window

    valid = torch.ones((1, 36), dtype=torch.bool)
    blend = torch.zeros_like(valid, dtype=torch.float64)
    blend[:, 8:28] = 1
    _, windows = _transition_window(blend, valid, valid, 30, torch.float64)
    before = torch.zeros(36, 2)
    before[8, 1] = 2
    after = torch.zeros_like(before)
    after[27, 1] = 1
    old, peak = _transition_cost(before, windows)
    new, trial = _transition_cost(after, windows)
    assert new.sum() < old.sum() and trial.max() < peak.max()
    assert new[0, 1] > old[0, 1] and trial[0, 1] > peak[0, 1]


def test_grasp_taper_stops_at_release_but_keeps_clip_boundaries():
    from eden.extensions.retargeting.surface.priority import _fade_edges

    valid = torch.ones((2, 12), dtype=torch.bool)
    valid[1, 9:] = False
    area = valid.clone()
    area[0, 5] = False
    area[1, :3] = False
    w = _fade_edges(area, valid, 30, torch.float64)
    assert w[0, 0] == w[0, -1] == w[1, 8] == 1
    assert (w[~area] == 0).all()
    torch.testing.assert_close(w[0, 1:5], w[0, 6:10].flip(0))
    assert (w[0, 1:6].diff() < 0).all()
    torch.testing.assert_close(w[1, :9], _fade_edges(area[1:, :9], valid[1:, :9], 30, torch.float64)[0])


def test_grasp_rejects_larger_jerk_peak_even_when_energy_and_speed_drop():
    from eden.extensions.retargeting.surface.constraints import _motion_safe

    # Third differences of the first trajectory alternate. The second
    # concentrates less total energy in a single larger peak.
    valid = torch.ones((1, 12), dtype=torch.bool)
    old = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0])[:, None]
    new = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])[:, None]
    assert _motion_safe(old, new, valid, step_slack=0).item()
    assert not _motion_safe(old, new, valid, step_slack=0, check_peak=True).item()


def test_grasp_slip_checks_the_edit_even_when_a_long_hold_masks_it():
    from eden.extensions.retargeting.surface.priority import _slip_safe

    active = torch.ones(1, 8, 1, dtype=torch.bool)
    original = torch.tensor([1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 9.0]).reshape(1, 7, 1)
    trial = torch.tensor([1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0]).reshape(1, 7, 1)
    edited = torch.tensor([[False] * 5 + [True] * 3])
    assert _slip_safe(active, original, trial, trial).item()
    assert not _slip_safe(active, original, trial, trial, edited=edited).item()


def test_grasp_travel_follows_material_even_when_closest_sample_changes():
    from eden.extensions.retargeting.surface.priority import _travel

    # An object-relative half turn carries +x to -x. Selecting a new
    # nearest point at the end would report zero travel instead of two.
    u = torch.zeros(2, 2, 1, 3)
    u[1, :, 0, 2] = 100
    rotation = torch.eye(3).expand(2, 2, 1, 3, 3).clone()
    rotation[0, 1, 0] = torch.diag(torch.tensor([-1.0, -1.0, 1.0]))
    z = torch.zeros_like(u)
    z[:, 0, :, 0] = 1
    z[:, 1, :, 0] = -1
    travel = _travel(u, rotation, z)
    torch.testing.assert_close(travel, torch.tensor([[[[-2.0, 0.0, 0.0]]], [[[0.0, 0.0, 0.0]]]]))


def test_grasp_slip_rejects_worse_median_mean_or_new_contact_selection():
    from eden.extensions.retargeting.surface.priority import _slip_safe

    # Three consecutive pairs, then a release and a padded frame.
    active = torch.tensor([True, True, True, True, False, True]).view(1, 6, 1).expand(5, -1, -1).clone()
    active[4] = False
    original = torch.tensor([1.0, 2.0, 9.0, 0.0, 0.0]).view(1, 5, 1).expand(5, -1, -1)
    fixed = torch.tensor([1.0, 1.0, 8.0, 100.0, 100.0]).view(1, 5, 1).expand_as(original).clone()
    reselected = fixed.clone()
    fixed[1, :3, 0] = torch.tensor([3.0, 3.0, 3.0])
    fixed[2, :3, 0] = torch.tensor([1.0, 1.0, 11.0])
    reselected[3, :3, 0] = torch.tensor([4.0, 4.0, 4.0])
    assert _slip_safe(active, original, fixed, reselected).tolist() == [True, False, False, False, False]


@pytest.mark.parametrize("jitter", [0.0, 0.001])
def test_priority_tracks_a_lift_without_body_or_prop_drift(kin, jitter):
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
    mapping = SimpleNamespace(
        solver=solver, rig=rig, link_names=names, check_offsets=solver.dx, hand_mesh={"r_": (links, points)}
    )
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
    fixed = rig.moves[rig.names.index("l_wrist")].bool()
    if jitter:
        # Add alternating arm error without moving the target sphere.
        arm = rig.moves[rig.names.index("r_wrist")].bool() & ~fixed
        q[:90, 7:][:, arm] += ((t % 2) * 2 - 1)[:, None] * jitter
    before = solver._evaluate(
        q, goal, tracks, {"ball": pose.flatten(0, 1)}, valid, ~valid, ~valid, t.new_zeros(valid.shape), None
    )
    result = prioritize_grasps(mapping, before, tracks, goal, 30, None, False)
    assert torch.equal(result.object_poses["ball"], pose)
    assert torch.equal(result.qpos[1], before.qpos[1])
    assert torch.equal(result.qpos[0, :, :7], before.qpos[0, :, :7])
    assert torch.equal(result.qpos[0, :, 7:][:, fixed], before.qpos[0, :, 7:][:, fixed])
    xyz, rot = rig.fk(result.qpos[0])
    moved = xyz[:, links] + mv(rot[:, links], solver.center)
    assert (moved[45].mean(0) - pose[0, 45, :3]).norm() < 0.008
    if jitter:
        replay = prioritize_grasps(mapping, before, tracks, goal, 30, None, False, smooth=False)

        def metrics(fit):
            p, R = rig.fk(fit.qpos[0])
            local = p[:, links] + mv(R[:, links], solver.center) - pose[0, :, None, :3]
            jerk = fit.qpos[0, :, 7:].diff(n=3, dim=0).square().sum()
            return jerk, local.diff(dim=0).norm(dim=-1), local.norm(dim=-1) < 0.040

        old, travel, near = metrics(replay)
        new, filtered, contact = metrics(result)
        pairs = near[1:] & near[:-1]
        assert pairs.any() and contact[near].all()
        assert new < old
        assert filtered[pairs].mean() <= travel[pairs].mean()
        assert filtered[pairs].median() <= travel[pairs].median()
        assert torch.equal(replay.qpos[1], result.qpos[1])
        assert result.checked_depth_m.max() <= replay.checked_depth_m.max() + 1e-6
        _check_lift_transitions(mapping, q, pose, demo, field, valid, arm)


def _check_lift_transitions(mapping, q, pose, demo, field, valid, arm):
    """Repair the noisy arm at two internal boundaries of a stationary pinch."""
    from functools import partial

    from eden.extensions.retargeting.surface.priority import _clearance, _GraspLimits, _project_grasp
    from eden.extensions.retargeting.surface.rig import mv
    from eden.utils.geom import quat_to_R

    solver = mapping.solver
    rig = solver.rig
    guards = torch.cat((solver.collision_offsets, mapping.check_offsets), 1)
    pose = pose[:, :1].expand(-1, 90, -1).flatten(0, 1)
    blend = q.new_zeros(valid.shape)
    blend[0, 20:71] = 1
    limits = _GraspLimits(
        valid,
        blend,
        pose,
        quat_to_R(pose[:, 3:]),
        demo,
        q.new_full((2,), 0.5),
        rig.eye[:2, :2].bool(),
        q.new_full((2,), 0.1),
        q.new_full((2,), 0.4),
    )
    clearance = partial(_clearance, solver, guards=guards, tracks={}, poses={}, floor=None, self_collision=False)
    before = q.clone()
    after, depth = _project_grasp(
        q,
        q.new_zeros(valid.shape),
        mapping,
        30,
        limits,
        valid,
        arm.expand(len(q), -1),
        "r_",
        field,
        guards,
        clearance,
        q.new_empty((len(q), 0)),
        state=None,
        transition=True,
    )
    assert torch.equal(q, before)
    # The second lane has no correction. Only the windows around the two
    # internal boundaries of the first lane may move.
    touched = (after != before).any(1)
    assert touched.any() and not touched[90:].any()
    assert not touched[:13].any() and not touched[28:63].any() and not touched[78:].any()
    assert (depth == 0).all()

    def measure(x):
        p, R = rig.fk(x[:90])
        contact = p[:, solver.links] + mv(R[:, solver.links], solver.center)
        return x[:90, 7:].diff(n=3, dim=0).square().sum(1), contact.diff(dim=0).norm(dim=-1)

    old, speed = measure(before)
    new, filtered = measure(after)
    assert new.sum() < old.sum()
    assert new.max() <= old.max()
    assert filtered.mean() <= speed.mean() and filtered.median() <= speed.median()
    for boundary in (20, 70):
        window = slice(boundary - 5, boundary + 3)
        assert new[window].sum() <= old[window].sum()
        assert new[window].max() <= old[window].max()


@pytest.mark.parametrize(
    "whole_body, version, priority, motion, expected",
    [
        (True, None, None, None, ("v4", "object_hand_body", "bounded")),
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


@pytest.mark.parametrize("scale", [True, "reach", "optimize"])
def test_scaling_respects_ordered_motion_default_and_explicit_source(scale):
    from eden.extensions.retargeting.surface.mapping import _object_policy

    options = {"whole_body": True, "scale_object_motion": scale}
    assert _object_policy("v4", None, None, **options) == ("v4", "object_hand_body", "bounded")
    assert _object_policy("v4", None, "source", **options) == ("v4", "object_hand_body", "source")
    assert _object_policy("v4", "balanced", None, **options) == ("v4", "balanced", "source")


def test_grasp_approach_defaults_to_bounded_single_prop_with_temporal_filtering():
    from eden.extensions.retargeting.surface.mapping import _default_grasp_approach

    ordered = "object_hand_body"
    assert _default_grasp_approach(ordered, "bounded", 1, 64, 20)
    assert not _default_grasp_approach(ordered, "source", 1, 64, 20)
    assert not _default_grasp_approach("balanced", "bounded", 1, 64, 20)
    assert not _default_grasp_approach(ordered, "bounded", 0, 64, 20)
    assert not _default_grasp_approach(ordered, "bounded", 2, 64, 20)
    assert not _default_grasp_approach(ordered, "bounded", 1, 0, 20)
    assert not _default_grasp_approach(ordered, "bounded", 1, 64, 0)


def test_ordered_grasp_defaults_to_two_knot_passes_only():
    from eden.extensions.retargeting.surface.mapping import _default_passes

    assert _default_passes("object_hand_body", 30, None, 64) == 2
    assert _default_passes("object_hand_body", 10, None, 64) == 1
    assert _default_passes("object_hand_body", 30, 1, 64) == 1
    assert _default_passes("object_hand_body", 30, None, 0) == 1
    assert _default_passes("object_hand_body", 30, 4, 0) == 2
    assert _default_passes("balanced", 30, 4, 64) == 1


def test_whole_body_refinement_holds_stance_and_skips_failed_lane(kin):
    from types import SimpleNamespace

    from eden.extensions.retargeting.surface import Anchors, ObjectField, ObjectTrack, SurfaceRetargeter
    from eden.extensions.retargeting.surface.rig import mv
    from eden.extensions.retargeting.surface.solver import Targets
    from eden.extensions.retargeting.surface.whole_body import refine_contacts

    rig = SurfaceRig(kin, dtype=torch.float64)
    names = ["left_ankle_roll_link", "right_ankle_roll_link", "r_thumb_distal", "r_index_finger_distal"]
    if not all(n in rig.names for n in names):
        return
    links = rig.index([rig.names.index(n) for n in names])
    t = rig.tensor(np.arange(48))
    q = rig.tensor(poses(kin, 1)).expand(96, -1).clone()
    p, R = rig.fk(q)
    center = p[0, links[2:]].mean(0)
    unit = rig.tensor([[0, 0, -1], [0, 0, -1], [0, -1, 0], [0, 1, 0]])
    patch = p[0, links].clone()
    patch[2:] = center + 0.023 * unit[2:]
    points = mv(R[0, links].mT, patch - p[0, links])[:, None]
    normals = mv(R[0, links].mT, unit)[:, None]
    solver = SurfaceRetargeter(rig, links, points, normals)
    mapping = SimpleNamespace(solver=solver, rig=rig, link_names=names, check_offsets=solver.dx)
    axis = rig.tensor(np.linspace(-0.1, 0.1, 41))
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"))
    sdf = grid.norm(dim=0, keepdim=True) - 0.020
    high = rig.tensor([0.1] * 3)
    field = ObjectField(torch.cat((sdf, torch.nn.functional.normalize(grid, dim=0))), -high, high)
    pose = q.new_zeros((2, 48, 7))
    pose[..., :3] = center
    pose[..., 3] = 1
    pose[..., 0] += 0.006 * torch.sin(t * 0.20)
    demo = (patch[2:] - center).expand(2, 48, 2, 3)
    mass = q.new_full((2, 48, 2), 30)
    anchors = Anchors(rig.index([2, 3]), demo, mass)
    track = ObjectTrack(pose, anchors, fixed=False, prescribed=True, field=field)
    tracks = {"ball": track}
    valid = torch.ones((2, 48), device=q.device, dtype=torch.bool)
    valid[0, -4:] = False
    failed = torch.zeros_like(valid)
    failed[1, 10] = True
    goal = Targets(patch[:, None].expand(2, 48, 4, 1, 3), unit[:, None].expand(2, 48, 4, 1, 3))
    # Alternating wrist error on a slower tangential translation.
    wrist = rig.joints.index("right_wrist_yaw_joint")
    q[:, 7 + wrist] += ((t % 2) * 2 - 1).repeat(2) * 0.002
    before = solver._evaluate(
        q, goal, tracks, {"ball": pose.flatten(0, 1)}, valid, failed, ~valid, t.new_zeros(valid.shape), None
    )
    original = before.qpos.clone()
    result = refine_contacts(mapping, before, tracks, goal, 30, None, False)
    assert torch.equal(before.qpos, original)
    assert torch.equal(result.object_poses["ball"], pose)
    assert torch.equal(result.qpos[1], original[1])
    assert torch.equal(result.qpos[~valid], original[~valid])
    assert torch.equal(result.qpos[..., 2:7], original[..., 2:7])
    delta = (result.qpos[0] - original[0]).abs()
    assert 0 < delta[:, :2].max() <= 0.005
    assert delta[:, 7:][:, rig.moves[links[0]].bool()].max() > 0
    assert delta[:, 7 + rig.joints.index("waist_yaw_joint")].max() > 0

    def metrics(x):
        p, R = rig.fk(x[0, :-4])
        points = p[:, links] + mv(R[:, links], solver.center)
        travel = (points[:, 2:] - pose[0, :-4, None, :3]).diff(dim=0).norm(dim=-1).mean()
        return points[:, :2], travel, x[0, :-4, 7:].diff(n=3, dim=0).square().sum()

    feet, slip, jerk = metrics(original)
    updated, now, energy = metrics(result.qpos)
    assert (updated - feet).norm(dim=-1).max() <= 0.00075
    assert now < slip and energy <= jerk
    assert result.checked_depth_m.max() == 0
    recovered = refine_contacts(mapping, before, tracks, goal, 30, None, False, persistent=True)
    assert torch.equal(recovered.object_poses["ball"], pose)
    assert torch.equal(recovered.qpos[..., :7], result.qpos[..., :7])
    assert torch.equal(recovered.qpos[1], original[1])
    assert torch.equal(recovered.qpos[~valid], original[~valid])
    assert torch.equal(
        recovered.qpos[..., 7:][..., rig.moves[links[:2]].bool().any(0)],
        result.qpos[..., 7:][..., rig.moves[links[:2]].bool().any(0)],
    )
    _, final_slip, final_energy = metrics(recovered.qpos)
    assert final_slip <= now and final_energy <= energy + 1e-10
    projected = refine_contacts(mapping, before, tracks, goal, 30, None, False, persistent=True, approach=True)
    assert torch.equal(projected.object_poses["ball"], pose)
    assert torch.equal(projected.qpos[..., :7], recovered.qpos[..., :7])
    assert torch.equal(projected.qpos[1], original[1])
    assert torch.equal(projected.qpos[~valid], original[~valid])
    planted = rig.moves[links[:2]].bool().any(0)
    assert torch.equal(projected.qpos[..., 7:][..., planted], recovered.qpos[..., 7:][..., planted])
    _, projected_slip, projected_energy = metrics(projected.qpos)
    assert projected_slip <= final_slip and projected_energy <= final_energy + 1e-10

    # A faster transverse sweep embeds one fingertip by over a centimetre
    # even after the first pass. Re-evaluate the final poses independently.
    pose[..., 1] = center[1] + 0.026 * torch.sin(t * 0.21)

    def depth(x):
        p, R = rig.fk(x[0, :-4])
        pos = p[:, links[2:]] + mv(R[:, links[2:]], solver.center[2:])
        return -field.query(pos - pose[0, :-4, None, :3])[0].amin(1)

    checked = t.new_zeros(valid.shape)
    checked[0, :-4] = depth(original).clamp_min(0)
    initial = solver._evaluate(q, goal, tracks, {"ball": pose.flatten(0, 1)}, valid, failed, ~valid, checked, None)
    first = refine_contacts(mapping, initial, tracks, goal, 30, None, False)
    fixed = refine_contacts(mapping, initial, tracks, goal, 30, None, False, persistent=True)
    assert depth(first.qpos).max() > 0.010
    assert depth(fixed.qpos).max() < 0.010
    torch.testing.assert_close(depth(fixed.qpos).clamp_min(0), fixed.checked_depth_m[0, :-4])
    assert torch.equal(first.qpos[..., :7], fixed.qpos[..., :7])
    assert torch.equal(fixed.object_poses["ball"], pose)
    _, slip, jerk = metrics(first.qpos)
    _, updated_slip, updated_jerk = metrics(fixed.qpos)
    assert updated_slip < slip and updated_jerk <= jerk
    projected = refine_contacts(mapping, initial, tracks, goal, 30, None, False, persistent=True, approach=True)
    torch.testing.assert_close(depth(projected.qpos).clamp_min(0), projected.checked_depth_m[0, :-4])
    assert depth(projected.qpos).max() <= depth(fixed.qpos).max() + 1e-6
    assert torch.equal(projected.qpos[1], original[1])


def test_grip_median_rank_matches_masked_lower_median():
    from eden.extensions.retargeting.surface.whole_body import _median_improved

    # Even counts, odd counts, ties, missing samples and empty lanes.
    worst = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 2.0, torch.nan], [1.0, 3.0, 2.0, 0.0], [1.0] * 4])
    worst = worst.reshape(4, 2, 2)
    mask = torch.ones_like(worst, dtype=torch.bool)
    mask[2, 1, 1] = False
    mask[3] = False
    for threshold in (1.0, 2.0, 2.5, torch.nan):
        typical = torch.full((4,), threshold)
        reference = worst.masked_fill(~mask, torch.nan).flatten(1).nanmedian(1).values
        torch.testing.assert_close(_median_improved(worst, mask, typical), reference < typical)


def test_motion_guard_can_retry_smaller_steps_without_changing_the_reference():
    from eden.extensions.retargeting.surface.constraints import _motion_guard

    valid = torch.ones((2, 6), dtype=torch.bool)
    valid[1, 4:] = False
    old = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]).expand(2, -1).unsqueeze(-1)
    guard = _motion_guard(old, valid, check_peak=True)
    trial = old.clone()
    trial[:, -1] = 3
    assert guard(trial).tolist() == [False, True]
    assert guard(old * 0.5).all()
    assert guard(old).all()
    assert guard(trial).tolist() == [False, True]


def test_sliding_contacts_require_motion_across_a_continuous_hold():
    from eden.extensions.retargeting.surface.whole_body import _sliding_contacts

    # Five displacements at 30 Hz give four consecutive sliding frames.
    # A pickup spike across many links still counts as a single event.
    travel = torch.full((5, 5, 6), 0.002)
    travel[0] = 0.0003
    travel[1, 2:] = 0
    pairs = torch.ones_like(travel, dtype=torch.bool)
    pairs[2, 2] = False
    pairs[3, :, 1:] = False
    pairs[4, 3:] = False
    expected = torch.tensor([False, False, False, True, False])
    torch.testing.assert_close(_sliding_contacts(pairs, travel, 30), expected)
    torch.testing.assert_close(_sliding_contacts(pairs[3:4], travel[3:4], 30), expected[3:4])
    torch.testing.assert_close(
        _sliding_contacts(pairs.repeat_interleave(2, 1), travel.repeat_interleave(2, 1) / 2, 60), expected
    )


def test_projection_limits_handle_field_boundaries_and_keep_lanes_independent():
    from eden.extensions.retargeting.surface.whole_body import _step_limit

    valid = torch.ones((2, 2), dtype=torch.bool)
    room = torch.tensor([[0.001, torch.inf], [0.002, 0.001], [0.001, 0.002], [torch.inf, 0.0]])
    change = torch.tensor([[0.004, torch.inf], [-0.001, 0.0], [0.002, 0.001], [torch.nan, 0.002]])
    limit = _step_limit(valid, room, change)
    torch.testing.assert_close(limit, torch.tensor([[0.25, 1.0], [0.5, 0.0]]))
    torch.testing.assert_close(_step_limit(valid[1:], room[2:], change[2:]), limit[1:])


def test_persistent_material_witness_releases_and_resets():
    from eden.extensions.retargeting.surface.whole_body import _locks

    valid = torch.tensor([[True] * 8 + [False]])
    depth = torch.tensor([[[-0.005], [-0.012], [-0.009], [-0.005], [-0.005], [-0.003], [-0.023], [-0.012], [0.0]]])
    confidence = torch.ones_like(depth)
    confidence[:, 3] = 0
    witness = torch.zeros((1, 9, 1, 3))
    witness[..., 0] = torch.arange(9).reshape(1, 9, 1) * 0.002
    normal = torch.zeros_like(witness)
    normal[..., 2] = 1
    offset = torch.zeros_like(witness)
    offset[:, 1, :, 1] = 0.004
    rotation = torch.eye(3).expand(1, 9, 1, 3, 3)
    demo = torch.zeros_like(witness)
    demo[:, 2, :, 1] = 0.05
    locked, correction, weight = _locks(offset, rotation, witness, normal, depth, confidence, valid, demo)
    torch.testing.assert_close(locked[:, 1], witness[:, 0])
    torch.testing.assert_close(locked[:, 5], witness[:, 4])
    torch.testing.assert_close(correction[0, 1, 0], torch.tensor([0.0, -0.004, -0.005]))
    assert weight.flatten().tolist() == [1, 1, 0, 0, 1, 1, 0, 0, 0]


def test_settle_uses_same_material_vertex_and_respects_release():
    from eden.extensions.retargeting.surface.whole_body import _settle_target

    valid = torch.tensor([[True] * 6 + [False]])
    depth = torch.zeros(1, 7, 1)
    confidence = torch.ones_like(depth)
    confidence[:, 2] = 0
    offset = torch.zeros(1, 7, 1, 3)
    offset[:, 1] = torch.tensor([0.010, 0.0, 0.003])
    offset[:, 3:6] = 0.4
    normal = torch.zeros_like(offset)
    normal[..., 2] = 1
    rotation = torch.eye(3).expand(1, 7, 1, 3, 3).clone()
    rotation[:, 1, :, :2, :2] *= -1
    witness = torch.zeros_like(offset)
    witness[:, 0, :, 0] = 0.005
    witness[:, 1, :, 0] = 0.002
    demo = torch.zeros_like(offset)
    demo[:, 4, :, 0] = 0.15
    shift, weight = _settle_target(offset, rotation, witness, normal, depth, confidence, valid, 30, demo)
    # At t=0 the material point remains fixed while the closest vertex
    # changes. At t=1 the other witness has moved by 6 mm tangentially.
    torch.testing.assert_close(shift[0, 0, 0], torch.zeros(3))
    torch.testing.assert_close(shift[0, 1, 0], torch.tensor([-0.003, 0.0, 0.0]))
    torch.testing.assert_close(shift[:, 3:6], torch.zeros_like(offset[:, 3:6]))
    assert weight[0, :2].min() > 0
    assert not weight[0, [2, 4, 6]].any()


@pytest.mark.parametrize("fps", [30, 60])
def test_wrap_recovery_requires_a_missed_pickup_and_a_later_opposed_grasp(fps):
    from eden.extensions.retargeting.surface.wrap import _pickup

    t = torch.arange(2 * fps)
    valid = (t < 1.8 * fps).expand(7, -1).clone()
    held = (t >= 0.1 * fps).expand_as(valid).clone()
    lost = (t >= 0.2 * fps) & (t < 0.35 * fps)
    spread = lost.expand_as(valid).clone()
    depth = torch.zeros(*held.shape, 5)
    depth[:, lost, 0] = -0.025
    opposed = torch.ones(*held.shape, 4, dtype=torch.bool)
    opposed[:, lost] = False
    # Open fingers alone, a brief gap, and a still-opposed thumb are distinct cases.
    depth[1, :, 0] = 0
    spread[2] = False
    spread[3] = t == round(0.25 * fps)
    opposed[4, :, 0] = True
    # A single opposing digit cannot provide a wrap. Neither can a short grasp.
    opposed[5, :, 1:] = False
    held[6, fps:] = False
    peak, refs, wrap, _ = _pickup(held, spread, depth, opposed, valid, fps)
    assert lost[peak[0, 0]]
    assert refs[0, fps] and not refs[1:].any()
    assert not refs[0, : round(0.3 * fps)].any()
    assert not (refs & ~valid).any()
    assert not wrap[0, lost].any() and not wrap[5].any()


def test_wrap_recovery_never_borrows_a_reference_across_release():
    from eden.extensions.retargeting.surface.wrap import _pickup

    t = torch.arange(90)
    held = (t >= 3) & (t != 44)
    spread = (t >= 6) & (t < 14)
    depth = torch.zeros(1, 90, 5)
    depth[:, spread, 0] = -0.027
    opposed = torch.zeros(1, 90, 4, dtype=torch.bool)
    opposed[:, 45:] = True
    _, refs, _, hold = _pickup(held[None], spread[None], depth, opposed, torch.ones_like(held[None]), 30)
    assert hold[0, 43] and not hold[0, 44:].any()
    assert not refs.any()


@pytest.mark.parametrize("fps", [30, 60])
def test_grasp_approach_references_respect_hold_boundaries(fps):
    from eden.extensions.retargeting.surface.approach import _references

    valid = torch.ones(2, fps * 2, dtype=torch.bool)
    valid[0, -6:] = False
    held = torch.zeros_like(valid)
    held[:, 6:16] = True
    held[:, 17:] = True
    quality = torch.zeros_like(held, dtype=torch.float64)
    quality[0, [7, 8, 18, 19, -1]] = 1
    ref, mix = _references(held, quality, valid, fps)
    assert torch.isfinite(ref).all()
    assert not ref[0, :, -6:].any() and not ref[0, -6:].any()
    assert not ref[1].any() and not mix[1].any()
    assert ref[0, 5, 7] > 0 and mix[0, 5] > 0
    assert not ref[0, :16, 17:].any()
    assert not ref[0, 17:, :16].any()
    torch.testing.assert_close(ref[0, 10].sum(), torch.tensor(1.0, dtype=quality.dtype))
    assert not ref[0, 20 + int(0.75 * fps) :].any()


def test_grasp_approach_released_prop_has_no_tail():
    from eden.extensions.retargeting.surface.approach import _references

    held = torch.zeros(1, 40, dtype=torch.bool)
    held[:, 12:25] = True
    quality = torch.ones(1, 40)
    ref, mix = _references(held, quality, torch.ones_like(held), 30)
    assert not mix[:, :8].any() and not mix[:, 25:].any()
    assert not ref[..., :12].any() and not ref[..., 25:].any()
    assert (mix[:, 10:25] > 0).all()


@pytest.mark.parametrize("single", [False, True])
def test_grasp_approach_gathers_obstacles_and_frames_per_lane(single):
    from eden.extensions.retargeting.surface import ObjectField, ObjectTrack
    from eden.extensions.retargeting.surface.approach import _pack

    lanes = torch.tensor([2]).expand(2) if single else torch.tensor([2, 0])
    valid = torch.ones(3, 4, dtype=torch.bool)
    v = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    xyz = v[..., None].expand(-1, -1, 3)
    poses = v[..., None].expand(-1, -1, 7)
    grid = torch.arange(3.0).reshape(3, 1, 1, 1, 1).expand(-1, 4, 6, 6, 6)
    low = xyz[:, 0]
    fields = ObjectField(grid, low, low + 1)
    shared = fields.for_clip(0, 3)
    prop = ObjectTrack(poses, None, fixed=False, field=fields)
    table = ObjectTrack(poses, None, field=shared, tabletop=(xyz, -xyz, valid))
    args = {
        "valid": valid,
        "eligible": valid[:, 0],
        "q": poses,
        "checked": v,
        "demo": xyz,
        "confidence": v.flatten()[:, None],
        "filters": (torch.diag_embed(v),),
        "tracks": {0: prop, 1: table},
        "transforms": {0: poses.flatten(0, 1), 1: (poses + 1).flatten(0, 1)},
    }
    _pack(args, lanes)
    a, b = args["tracks"].values()
    assert torch.equal(args["confidence"].reshape(2, 4), v[lanes])
    assert torch.equal(args["filters"][0], torch.diag_embed(v[lanes]))
    assert torch.equal(a.poses, poses[lanes])
    assert torch.equal(a.field.grid, grid[lanes]) and torch.equal(a.field.low, low[lanes])
    assert b.field is shared and torch.equal(b.tabletop[0], xyz[lanes])
    assert torch.equal(b.poses, poses[lanes] + 1)
    assert torch.equal(prop.poses, poses) and torch.equal(table.poses, poses)


def test_grounded_reach_follows_a_walk_and_stops_at_release():
    from eden.extensions.retargeting.surface.support import scale_motion

    pose = torch.tensor([6.0, 4.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float64).expand(2, 7, 7).clone()
    pose[0, :, 0] += torch.tensor([0.0, 0.0, 0.1, 0.2, 0.3, 0.3, 0.3], dtype=pose.dtype)
    pelvis = torch.tensor([5.0, 3.0, 0.9], dtype=pose.dtype).expand(2, 7, 3).clone()
    pelvis[0, :, 0] += torch.tensor([-0.2, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=pose.dtype)
    pelvis[..., 2] += torch.arange(7) * 0.1
    pose[1, 4:, 2] = 9
    valid = torch.arange(7) < torch.tensor([[7], [4]])
    scale = pose.new_tensor([0.75, 0.85]).view(2, 1, 1)
    before = pose.clone()
    out = scale_motion(pose, pelvis, scale, 0.0, valid)
    torch.testing.assert_close(out[0, :, 0], pose[0, :, 0] - 0.25)
    torch.testing.assert_close(out[0, :, 1], pose.new_full((7,), 3.75))
    torch.testing.assert_close(out[0, :, 2], pose.new_full((7,), 0.75))
    torch.testing.assert_close(out[1, :4, :3], pose.new_tensor([5.85, 3.85, 0.85]).expand(4, -1))
    assert torch.equal(out[..., 3:], pose[..., 3:]) and torch.equal(pose, before)
    assert torch.equal(out[~valid], pose[~valid])
    # Moving the coordinate origin should only translate the answer.
    shift = pose.new_tensor([9.0, -7.0, 0.15])
    pose[..., :3] += shift
    other = scale_motion(pose, pelvis + shift, scale, 0.15, valid)
    torch.testing.assert_close(other[..., :3] - shift, out[..., :3])


def test_preserve_pickup_seats_supported_mesh_and_releases_once():
    import trimesh

    from eden.extensions.retargeting.surface.support import supported_poses
    from eden.utils.geom import quat_from_axis_angle

    # Tilt the table, offset the prop mesh from its origin, and include a
    # nearby floor pickup and an airborne start in the same batch.
    box = trimesh.creation.box([0.10, 0.10, 0.10])
    box.apply_translation([0.0, 0.0, 0.02])
    slab = trimesh.creation.box([0.8, 0.7, 0.04])
    pose = torch.zeros((3, 8, 7), dtype=torch.float64)
    pose[..., 3] = 1
    fixed = pose.clone()
    fixed[..., 2] = 0.7
    angle = pose.new_tensor([0.0, 0.1, 0.0])
    fixed[..., 3:] = quat_from_axis_angle(angle)
    up = pose.new_tensor([np.sin(0.1), 0, np.cos(0.1)])
    pose[0, :, 3:] = fixed[0, :, 3:]
    pose[0, :, :3] = fixed[0, :, :3] + 0.052 * up
    pose[1:, :, 0] = 1
    pose[1, :, 2] = 0.028
    pose[2, :, 2] = 0.4
    pose[:, :, 2] += pose.new_tensor([0, 0, 0, 0.05, 0.10, 0.65, 0.10, 0])
    fitted = pose.clone()
    fitted[..., 0] -= 0.15
    valid = torch.ones_like(pose[..., 0], dtype=torch.bool)
    valid[1, -1] = False
    tracks = {"box": (pose, None, False), "table": (fixed, None, True)}
    meshes = {"box": [box] * 3, "table": [slab] * 3}
    ordinary, _ = supported_poses("box", tracks, meshes, 0, valid, 30, fitted)
    out, gap = supported_poses("box", tracks, meshes, 0, valid, 30, fitted, preserve_pickup=True)
    torch.testing.assert_close(out[:2, :3, :2], pose[:2, :3, :2])
    torch.testing.assert_close(out[1, :3, 2], pose.new_full((3,), 0.03))
    torch.testing.assert_close(gap[0, :3], pose.new_zeros(3))
    # Below the tabletop outside its footprint, the conservative margin
    # can be negative but must never permit a bounded translation.
    assert (gap[1, :3] <= 0).all()
    torch.testing.assert_close(out[0, 0, 2], pose[0, 0, 2] - 0.002 / up[2])
    assert pose[1, 4, 0] > out[1, 4, 0] > fitted[1, 4, 0]
    torch.testing.assert_close(out[:, 5:, :2], fitted[:, 5:, :2])
    torch.testing.assert_close(out[2], ordinary[2])
    torch.testing.assert_close(out[..., 3:], pose[..., 3:])
    torch.testing.assert_close(out[1, -1], fitted[1, -1])

    # A cropped motion already departing the floor must remain airborne.
    pose[1, 1, 2] += 0.01
    moving, _ = supported_poses("box", tracks, meshes, 0, valid, 30, fitted, preserve_pickup=True)
    torch.testing.assert_close(moving[1], ordinary[1])


def test_scaled_reach_preserves_table_pickup_and_clears_floor():
    import trimesh

    from eden.extensions.retargeting.surface.support import scale_motion, supported_poses, tabletop

    box = trimesh.creation.box((0.1, 0.1, 0.2))
    slab = trimesh.creation.box((1.0, 1.0, 0.04))
    pose = torch.tensor([1.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64).expand(2, 5, 7).clone()
    pose[0, :, 2] += pose.new_tensor([0.0, 0.1, 0.2, 0.1, 0.0])
    pose[1, :, 0] = 4
    pose[1, :, 2] = 0.1
    fixed = pose.clone()
    fixed[..., 0] = 1
    fixed[..., 2] = 0.68
    meshes = {"table": [slab, slab], "box": [box, box]}
    tracks = {"table": (fixed, None, True), "box": (pose, None, False)}
    table = tabletop(fixed, meshes["table"])
    root = pose.new_zeros(2, 5, 3)
    valid = torch.ones(2, 5, dtype=torch.bool)
    scale = pose.new_full((2, 1, 1), 0.75)
    original = fixed.clone()
    path = scale_motion(pose, root, scale, 0.0, valid, meshes=meshes["box"], table=table)
    out, _ = supported_poses("box", tracks, meshes, 0.0, valid, 30.0, path, scale=scale)
    torch.testing.assert_close(out[0, :, 2], pose.new_tensor([0.8, 0.875, 0.95, 0.875, 0.8]))
    torch.testing.assert_close(out[1, :, 2], pose.new_full((5,), 0.1))
    assert torch.equal(fixed, original)
    # Pulling towards a distant base must keep the origin over the
    # finite slab until lift, then allow the prop to clear the edge.
    root[0, :, 0] = -2
    edge = scale_motion(pose, root, scale, 0.0, valid, meshes=meshes["box"], table=table)
    assert edge[0, 0, 0] > 0.5 and edge[0, -1, 0] > 0.5
    assert edge[0, 2, 0].item() == pytest.approx(0.25)
    # Floor pickups keep their original contact point despite a nonzero
    # centre height. Even the first centimetre of lift is transferred.
    pose[1, 1:4, 2] = 0.11
    floor_only = scale_motion(pose, root, scale, 0.0, valid, meshes=meshes["box"])
    assert floor_only[1, 1, 2].item() == pytest.approx(0.1075)
    root.zero_()
    # An airborne prop must not cross the slab even when its scaled
    # origin would be underneath the table.
    pose[0, :, 2] = 0.9
    path = scale_motion(pose, root, scale, 0.0, valid, meshes=meshes["box"], table=table)
    out, _ = supported_poses("box", tracks, meshes, 0.0, valid, 30.0, path, scale=scale)
    assert path[0, 0, 2].item() == pytest.approx(0.675)
    assert out[0, :, 2].amin().item() == pytest.approx(0.8)


def test_scale_search_selects_an_interior_ratio_and_ignores_padding():
    from types import SimpleNamespace

    import trimesh

    from eden.extensions.retargeting.surface.field import ObjectField
    from eden.extensions.retargeting.surface.selection import select_scale

    # A deliberately simple two-link rig. Its hand can reach the prop at any
    # of the five ratios. The corresponding fingertip patch favors 10 cm
    # less reach, with the original path preferred for the second subject.
    lengths = torch.full((2,), 0.35)
    rig = SimpleNamespace(tensor=lambda x: torch.as_tensor(x, dtype=torch.float32))
    mapping = SimpleNamespace(
        arm_span=lengths * 2,
        scale_arms=(lengths, lengths, lengths * 0, lengths * 8, torch.tensor([[0], [1]])),
        preset=SimpleNamespace(human_root="pelvis"),
        rig=rig,
    )
    names = [s + "_" + part for part in ("shoulder", "elbow", "wrist") for s in ("left", "right")] + ["pelvis"]
    joints = np.zeros((7, 7, 3), dtype=np.float32)
    joints[:, 2:4] = [0.30, 0.30, 0]
    joints[:, 4:6, 0] = 0.50
    clips = [SimpleNamespace(fps=30, joint_index=names.index, joint_pos=x) for x in (joints[:4], joints, joints)]
    field = ObjectField(torch.ones(3, 4, 4, 4, 4), -torch.ones(3, 3), torch.ones(3, 3))
    poses = torch.tensor([1.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]).repeat(3, 7, 1)
    root = torch.zeros_like(poses)
    root[..., 2] = 0.2
    pivot = (root[..., :3], None)
    obj = SimpleNamespace(poses=poses, field=field, hand_frame=(None, torch.ones(3, 7, 2)))
    valid = torch.arange(7) < torch.tensor([[4], [7], [7]])
    ratio = torch.full((3, 1, 1), 0.80)
    mesh = trimesh.creation.box([0.05, 0.05, 0.05])
    raw = torch.zeros(3, 7, 2, 1, 3)
    goal = raw.clone()
    goal[[0, 2], ..., 0] = -0.10
    goal[0, 4:, ..., 0] = 100  # ignored padded frames
    result = select_scale(mapping, clips, obj, root, valid, ratio, [mesh] * 3, None, pivot, raw, goal, 0)
    torch.testing.assert_close(result.flatten(), torch.tensor([0.90, 1.0, 0.90]))


def test_scale_search_clamps_bend_and_preserves_original_on_ties():
    from eden.extensions.retargeting.surface.selection import _arms, _choose

    v = torch.tensor([[[1.0, 0, 0], [0.0, 0, 0]], [[0.4, 0, 0], [0, 0.4, 0]]])
    length = torch.full((2,), 0.25)
    elbow, angle, shortfall = _arms(v, v, (length, length, length * 2, length * 8))
    torch.testing.assert_close(elbow.norm(dim=-1), length.expand(2, 2))
    assert torch.all((angle >= 0.5) & (angle <= 2.0))
    assert shortfall[0, 0] < 0 and shortfall[0, 1] > 0
    scales = torch.tensor([[1.0, 0.9, 0.8]]).expand(3, -1)
    scores = torch.tensor([[1.0, 0, 0], [0, 0, 0], [1.0, 1.0, 0.0]])
    chosen = _choose(scales, scores, torch.tensor([True, True, False]))
    torch.testing.assert_close(chosen.flatten(), torch.tensor([0.9, 1.0, 1.0]))
    bound = torch.tensor([0.96, 0.87, 0.89])[:, None, None]
    limited = _choose(scales, scores, torch.tensor([True, True, False]), bound=bound)
    torch.testing.assert_close(limited.flatten(), torch.tensor([0.90, 0.87, 1.0]))


def test_scale_search_respects_rotated_slab_and_motion_pivot():
    import trimesh

    from eden.extensions.retargeting.surface.selection import _paths
    from eden.extensions.retargeting.surface.support import motion_pivot, scale_motion, tabletop
    from eden.utils.geom import quat_from_axis_angle, quat_to_R

    poses = torch.zeros((2, 12, 7))
    poses[..., 3] = 1
    poses[..., 0] = torch.linspace(0.12, 0.46, 12)
    poses[..., 2] = torch.linspace(0.75, 1.2, 12)
    base = poses.clone()
    base[..., 0] = 1.2
    slab = poses.clone()
    slab[:, :, :3] = poses.new_tensor([0.0, 0.0, 0.68])
    slab[..., 3:] = quat_from_axis_angle(poses.new_tensor([0.0, 0.0, 0.35]))
    table = tabletop(slab, [trimesh.creation.box([1.0, 0.8, 0.04])] * 2)
    meshes = [trimesh.creation.box([0.15, 0.1, 0.1])] * 2
    valid = torch.ones_like(poses[..., 0], dtype=torch.bool)
    factors = poses.new_tensor([0.72, 1.0])[:, None, None]
    pivot, rest = motion_pivot(poses, base, 0, valid, meshes, table)
    scales, delta, repair = _paths(
        poses[..., :3],
        pivot,
        factors,
        table,
        rest,
        poses.new_tensor(np.stack([m.bounds for m in meshes])),
        quat_to_R(poses[..., 3:]),
        0.0,
    )
    assert scales.shape == (2, 5) and torch.all(scales[1] == 1)
    assert repair.isfinite().all()
    for i in range(5):
        actual = scale_motion(poses, base, scales[:, i, None, None], 0, valid, meshes=meshes, table=table)
        torch.testing.assert_close(poses[..., :3] + delta[:, i], actual[..., :3])


def test_reach_gain_requires_a_sustained_grasp_and_ignores_padding():
    from eden.extensions.retargeting.surface.support import _reach_gain

    shoulder = torch.zeros((4, 15, 2, 3))
    wrist = shoulder.clone()
    wrist[:, :, :, 0] = 0.25
    wrist[0, 3:12, 1, 0] = 0.75
    wrist[1, 10:, 0, 0] = 0.85
    wrist[2, :, 1, 0] = 0.79
    wrist[3, :, 0, 0] = 0.55
    valid = torch.arange(15) < torch.tensor([[15], [10], [14], [15]])
    contact = torch.ones(4, 15, 2)
    contact[2, :, 1] = 0
    span = torch.tensor([0.5, 0.51])
    gain = _reach_gain(shoulder, wrist, contact, span, valid, 30.0)
    assert gain.shape == (4, 1, 1)
    assert tuple(gain[:3].flatten()) == (1.0, 0.0, 0.0)
    assert 0 < gain[3].item() < 1
    for i in range(4):
        single = _reach_gain(shoulder[i : i + 1], wrist[i : i + 1], contact[i : i + 1], span, valid[i : i + 1], 30.0)
        torch.testing.assert_close(single[0], gain[i], rtol=0, atol=0)


def test_scaled_footprint_clears_the_edge_continuously():
    import trimesh

    from eden.extensions.retargeting.surface.support import supported_poses
    from eden.utils.geom import quat_from_axis_angle, quat_to_R

    mesh = trimesh.creation.box((0.20, 0.12, 0.10))
    mesh.apply_translation([0, 0.03, 0])
    table = trimesh.creation.box((1.0, 0.8, 0.04))
    valid = torch.arange(50) < torch.tensor([[50], [37]])
    pose = torch.zeros(2, 50, 7, dtype=torch.float64)
    pose[..., 0] = torch.linspace(0.2, 1.45, 50)
    pose[..., 2] = 0.64
    pose[..., 3:] = quat_from_axis_angle(pose.new_tensor([0, 0, np.pi / 2]))
    slab = torch.zeros_like(pose)
    slab[..., 2:4] = pose.new_tensor([0.68, 1.0])
    source = pose.clone()
    source[..., 2] = 0.81
    pose[1, 37:, 2] = -15
    tracks = {"table": (slab, None, True), "prop": (source, None, False)}
    meshes = {"prop": [mesh, mesh], "table": [table, table]}
    out, _ = supported_poses("prop", tracks, meshes, 0, valid, 30, pose, scale=pose.new_full((2, 1, 1), 0.8))
    p = pose.new_tensor(mesh.vertices) @ quat_to_R(out[0, :, 3:]).mT + out[0, :, None, :3]
    overhang = (out[0, :, 0] > 0.5) & (p[..., 0].amin(-1) <= 0.5)
    assert overhang.any()
    assert p[overhang, :, 2].amin() >= 0.7 - 1e-7
    assert out[0, -1, 2].item() == pytest.approx(0.64)
    assert out[0, :, 2].diff().abs().max() < 0.01001
    assert torch.equal(out[~valid], pose[~valid])
    torch.testing.assert_close(out[1, :30], out[0, :30])
    assert torch.equal(out[..., 3:], pose[..., 3:])

    # A reachable handoff can dip below the slab before the trailing
    # edge leaves it. Preserve the side of approach at unit scale.
    crossing = pose.clone()
    crossing[:, :8, 2] = 0.78
    tracks["prop"] = (crossing, None, False)
    result, _ = supported_poses("prop", tracks, meshes, 0, valid, 30, scale=pose.new_ones((2, 1, 1)), adaptive=True)
    assert result[0, overhang, 2].amin() >= 0.75 - 1e-7
    assert result[0, -1, 2].item() == pytest.approx(0.64)
    assert torch.equal(result[~valid], crossing[~valid])

    # Props travelling entirely under a table must remain underneath.
    below = pose.clone()
    below[..., 2] = 0.4
    tracks["prop"] = (below, None, False)
    result, _ = supported_poses("prop", tracks, meshes, 0, valid, 30, scale=pose.new_ones((2, 1, 1)), adaptive=True)
    torch.testing.assert_close(result, below)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize("frames", [97, 150, 151, 152])
def test_guide_invariant_to_mixed_row_alignment(device, frames):
    from eden.extensions.retargeting.surface.support import guide

    gen = torch.Generator().manual_seed(623)
    pose = torch.randn(1, frames, 7, generator=gen, device="cpu").to(device)
    delta = torch.randn(1, frames, 3, generator=gen, device="cpu").to(device)
    weight = torch.rand(1, frames, generator=gen, device="cpu").to(device)
    valid = (torch.arange(frames, device=device) < frames - 2)[None]

    def fit(n):
        return guide(pose.repeat(n, 1, 1), delta.repeat(n, 1, 1), weight.repeat(n, 1), valid.repeat(n, 1), 30)

    actual = fit(6)
    assert torch.equal(actual, actual[:1].expand_as(actual))


def test_wrist_branch_seed_respects_motion_padding_and_arm_independence():
    from eden.extensions.retargeting.surface.trajectory import _branch_seed

    # Leading left singularity, mirrored as a trailing right singularity
    # for the shorter clip. Both arms move together in the last lane.
    arm = torch.zeros(4, 18, 2, 7)
    arm[:, :4, 0, 5] = -1.55
    arm[:, :4, 0, 6] = 1.50
    arm[1, :12] = arm[0, :12].flip((0, 1))
    arm[1, 12:] = 10
    arm[3, :, 1] = arm[3, :, 0]
    valid = torch.ones(4, 18, dtype=torch.bool)
    valid[1, 12:] = False
    normals = torch.zeros(4, 18, 2, 3, 3)
    normals[..., 0] = 1
    # A large demonstrated turn is intentional. On the last lane only
    # the left arm is near gimbal lock.
    normals[2, :4] *= -1
    arm[3, :4, 1, 5] = -0.2
    arm[3, :4, 1, 0] = 1.6
    expected = arm.clone()
    expected[[0, 3], :4, 0] = 0
    expected[1, 8:12, 1] = 0
    out = _branch_seed(arm, normals, valid, 7.5, arm)
    torch.testing.assert_close(out, expected)
    single = _branch_seed(arm[1:2, :12], normals[1:2, :12], valid[1:2, :12], 7.5, arm[1:2, :12])
    torch.testing.assert_close(single, out[1:2, :12])
    assert torch.equal(_branch_seed(arm[:, :2], normals[:, :2], valid[:, :2], 7.5, arm[:, :2]), arm[:, :2])


def test_persistent_lift_frame_requires_slip_and_stable_hold():
    from eden.extensions.retargeting.surface.tool_grasp import _lift_frame, _single_lift

    t = torch.arange(105)
    support = torch.zeros(5, 105)
    support[:, 30:81] = 0.1
    valid = (t < 95).expand_as(support)
    held = ((t >= 12) & (t <= 85)).expand_as(support).clone()
    speed = torch.full((5, 104), 0.003)
    speed[:, 19] = 0.001
    speed[:, 29:43] = 0.02
    speed[1] = 0
    speed[2, :30] = 0.02
    held[3, 24] = False
    support[4, 97:] = 10
    first, last, single = _single_lift(support, valid, held, 30)
    assert single.all()
    active, key, blend = _lift_frame(held, first, last, speed, 30)
    assert active.tolist() == [True, False, False, False, True]
    assert (key[active] == 20).all()
    assert not blend[~held].any() and not blend[3, :25].any()
    assert (blend[active, 30:42] == 1).all()
    assert not blend[:, 80:].any()
    assert torch.equal(blend[0], blend[4])


def test_sliding_target_uses_material_motion_within_each_hold():
    from eden.extensions.retargeting.surface.whole_body import _sliding_target

    offset = torch.zeros(1, 5, 1, 3)
    offset[0, :, 0, 0] = torch.tensor([0, 0.001, 0.002, 0.8, 0.8])
    offset[0, :, 0, 2] = torch.arange(5) * 0.002
    normal = torch.zeros_like(offset)
    normal[..., 2] = 1
    rotation = torch.eye(3).expand(1, 5, 1, 3, 3).clone()
    witness = torch.zeros_like(offset)
    pairs = torch.tensor([True, True, False, False]).view(1, 4, 1)
    expected = torch.zeros_like(offset)
    expected[0, 0, 0, 0] = 0.009
    expected[0, 2, 0, 0] = -0.009
    torch.testing.assert_close(_sliding_target(offset, rotation, witness, normal, pairs, 30), expected)
    # Rotation cancels translation for the first witness. Its neighbour's
    # different choice of vertex must have no influence on that frame.
    rotation[:, 1, :, :2, :2] *= -1
    witness[:, 0, :, 0] = 0.0005
    step = _sliding_target(offset, rotation, witness, normal, pairs, 30)
    torch.testing.assert_close(step[:, 0], torch.zeros_like(step[:, 0]))


def test_severe_retry_requires_fewer_deep_frames_and_preserves_prop_path():
    from dataclasses import replace
    from types import SimpleNamespace

    from eden.extensions.retargeting.surface.offline import _prefer_severe_retry
    from eden.extensions.retargeting.surface.solver import BatchResult

    pose = torch.zeros(1, 8, 7)
    pose[..., 3] = 1
    prop = SimpleNamespace(name="prop", poses=pose[0].numpy())
    valid = torch.ones(1, 8, dtype=torch.bool)
    zero = torch.zeros(1, 8)
    old = BatchResult(torch.zeros(1, 8, 10), {"prop": pose}, valid, zero, zero, ~valid, ~valid, zero + 0.032)
    trial = replace(old, checked_depth_m=zero + 0.010)
    assert _prefer_severe_retry(old, trial, prop, 7)
    # Even a constant translation that passes the velocity test is bounded.
    moved = pose.clone()
    moved[..., 0] += 0.002
    assert not _prefer_severe_retry(old, replace(trial, object_poses={"prop": moved}), prop, 7)
    assert not _prefer_severe_retry(old, replace(trial, checked_depth_m=zero + 0.021), prop, 7)
    spike = zero.clone()
    spike[0, 3] = 0.029
    assert not _prefer_severe_retry(old, replace(trial, checked_depth_m=spike), prop, 7)


def test_retry_compares_shared_material_points_and_keeps_each_hand():
    from eden.extensions.retargeting.surface.offline import _grip_improves

    pairs = torch.ones(10, 5, dtype=torch.bool)
    hands = torch.ones(11, 2, dtype=torch.bool)
    travel = torch.full(pairs.shape, 0.003)
    before = (travel, pairs, hands)
    assert _grip_improves(before, (0.8 * travel, pairs, hands))
    assert not _grip_improves(before, (1.1 * travel, pairs, hands))
    released = hands.clone()
    released[4, 0] = False
    assert not _grip_improves(before, (0.8 * travel, pairs, released))
    assert not _grip_improves(before, (0.8 * travel, ~pairs, hands))
    fewer = pairs.clone()
    fewer[:, 2] = False
    assert not _grip_improves(before, (0.8 * travel, fewer, hands))
    # Faster motion on newly acquired contacts cannot distort the comparison.
    new = 0.8 * travel
    new[:, 2:] = 0.1
    prior = pairs.clone()
    prior[:, 2:] = False
    assert _grip_improves((travel, prior, hands), (new, pairs, hands))


@pytest.mark.parametrize("fps", [30, 60])
def test_shake_detects_fast_reversals_only_in_a_continuous_single_hand_grip(fps):
    from eden.extensions.retargeting.surface.swing import _shake_window

    time = torch.arange(2 * fps) / fps
    valid = torch.ones((6, len(time)), dtype=torch.bool)
    position = torch.zeros((*valid.shape, 3))
    position[..., 0] = 0.05 * (time * 8 * torch.pi).sin()
    mass = torch.zeros((*valid.shape, 2))
    mass[..., 1] = 90
    mass[1, :, 0] = 90
    position[2] *= 0.09
    position[3, :, 0] = time
    valid[4, fps // 3 :] = False
    mass[5, :: fps // 2, 1] = 0
    side, active = _shake_window(position, mass, valid, fps)
    assert side[0] == 1 and active[0, fps]
    assert not active[1:].any()


def test_bottle_shake_triggers_stroke_tracking_without_a_striking_head(kin):
    from eden.extensions.retargeting.surface import Anchors, ObjectField, ObjectTrack, SurfaceRetargeter
    from eden.extensions.retargeting.surface.swing import stroke_grasp

    rig = SurfaceRig(kin, device="cpu")
    if not rig.floating or not {"l_wrist", "r_wrist"}.issubset(rig.names):
        pytest.skip("Requires a floating robot with both wrists")
    links = rig.index([rig.names.index("l_wrist"), rig.names.index("r_wrist")])
    local = torch.zeros(2, 1, 3)
    normals = local.clone()
    normals[..., 2] = 1
    solver = SurfaceRetargeter(rig, links, local, normals)
    anchors = Anchors(rig.index([0, 1]), torch.zeros(2, 90, 2, 3), torch.zeros(2, 90, 2))
    anchors.weight[:, :, 0] = 90
    extent = torch.tensor([0.06, 0.06, 0.13])
    x, y, z = torch.meshgrid(*(torch.linspace(-r, r, 33) for r in extent), indexing="ij")
    sdf = torch.maximum(torch.sqrt(x.square() + y.square()) - 0.04, z.abs() - 0.11)
    bottle = ObjectField(sdf.expand(4, -1, -1, -1), -extent, extent)
    poses = torch.zeros(2, 90, 7)
    poses[..., 3] = 1
    time = torch.arange(90) / 30
    poses[0, :, 2] = 0.06 * (8 * torch.pi * time).sin()
    poses[1, :, 2] = 0.2 * (torch.pi * time).sin()
    track = ObjectTrack(
        poses, anchors, field=ObjectField.stack([bottle, bottle]), hand_frame=(anchors.target, anchors.weight)
    )
    valid = torch.ones(2, 90, dtype=torch.bool)
    _, side, gain, _ = stroke_grasp(solver, track, valid, 30)
    assert side[0] == 0 and gain[0, 45] > 0
    assert not gain[1].any()


@pytest.mark.parametrize("side", ["left", "right"])
def test_registered_hand_replay(side):
    from eden.extensions.retargeting.common import HumanSurfaceMotion
    from eden.extensions.retargeting.surface.evaluation import replay_tracking
    from eden.extensions.retargeting.surface.wrist import register_wrist
    from eden.options.entities import SphereOptions
    from eden.utils.geom import quat_from_axis_angle, quat_to_R

    cls = en.robots.WujiHand2_2_R if side == "right" else en.robots.WujiHand2_2_L
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(
                robot=cls(is_fixed_base=True, with_mount=False),
                ball=SphereOptions(radius=0.03, default_root_pos=(2.0, 0.0, 1.0)),
            ),
        )
    )
    kin = RigKinematics(env, ["robot"])
    kin.set_configuration(np.zeros(kin.n_q))
    xyz, _ = kin.link_poses()
    names = [
        "wrist",
        "index_finger_proximal_abd",
        "middle_finger_proximal_abd",
        "ring_finger_proximal_abd",
        "pinky_proximal_abd",
    ]
    rest = xyz[[kin.link_index(side[0] + "_" + n) for n in names]]
    rot = quat_to_R(quat_from_axis_angle(np.array([[0.0, 0.0, 0.0], [1.0, -0.3, 0.6]])))
    points = rest @ rot.transpose(0, 2, 1) + np.array([[[1.0, 2.0, 3.0]], [[2.0, 3.0, 4.0]]])
    joints = [side + "_" + n for n in ("wrist", "index1", "middle1", "ring1", "pinky1")]
    human = HumanSurfaceMotion(
        points,
        np.array([[0, 1, 2]]),
        np.eye(5),
        joints,
        points,
        np.repeat(rot[:, None], 5, axis=1),
        rest,
        rest,
        np.tile(np.eye(3), (5, 1, 1)),
        30.0,
    )
    registered = register_wrist(human, kin, side)
    np.testing.assert_allclose(registered.vertices, np.stack([rest, rest]), atol=1e-7)
    np.testing.assert_allclose(registered.joint_rot, np.tile(np.eye(3), (2, 5, 1, 1)), atol=1e-7)
    q = np.zeros((4, kin.n_q))
    q[:, kin.var_names.index(side[0] + "_index_finger_pip")] = np.linspace(0.0, 0.12, 4)
    stats = replay_tracking(env, kin, q, 30.0)
    assert stats["steps"] > 0 and 0 < stats["joint_rmse_deg"] < 15
    # An unsupported prop must fall even when the reference center stays fixed.
    free = replay_tracking(
        env,
        kin,
        q,
        30.0,
        prop=env.entities["ball"],
        centers=np.tile([2.0, 0.0, 1.0], (4, 1)),
        initial_quat=[1.0, 0.0, 0.0, 0.0],
    )
    assert free["prop_max_m"] > 0.02 and free["peak_lift_m"] == 0
    assert free["robot_prop_contact_fraction"] == 0
    with pytest.raises(ValueError, match="finite frames"):
        replay_tracking(env, kin, q[:1], 30.0)


def test_tracking_preserves_stance_wrists_and_failed_clips(kin):
    from types import SimpleNamespace

    from eden.extensions.retargeting.surface import ObjectField, ObjectTrack
    from eden.extensions.retargeting.surface.balance import balance
    from eden.extensions.retargeting.surface.temporal import TemporalFilter

    if len(kin.entities) != 3:
        return
    rig = SurfaceRig(kin, dtype=torch.float64)
    locks = ["left_ankle_roll_link", "right_ankle_roll_link", "l_wrist", "r_wrist"]
    names = [
        s + f + "_distal"
        for s in ("l_", "r_")
        for f in ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
    ]
    links = rig.index([rig.names.index(n) for n in names])
    solver = SimpleNamespace(rig=rig, links=links, center=rig.tensor(np.zeros((10, 3))))
    preset = SimpleNamespace(style_links={"torso_link": "spine"})
    mapping = SimpleNamespace(rig=rig, link_names=names, solver=solver, preset=preset)
    q = rig.tensor(poses(kin, 1)).expand(2, 40, -1).clone()
    t = torch.arange(40, device=q.device)
    waist = 7 + rig.joints.index("waist_yaw_joint")
    q[..., waist] += 0.04 * torch.sin(0.1 * t) + 0.01 * (t % 2)
    h = SimpleNamespace(joint_rot=np.tile(np.eye(3), (40, 1, 1, 1)), num_frames=40, joint_index=lambda name: 0)
    valid = torch.ones_like(q[..., 0], dtype=torch.bool)
    valid[0, -4:] = False
    eligible = valid[:, 0].clone()
    eligible[1] = False
    pose = q[..., :7].clone()
    pose[..., 0] += 10
    high = rig.tensor([0.1] * 3)
    field = ObjectField(q.new_ones(4, 4, 4, 4), -high, high)
    state = {
        "fps": 30,
        "solver": solver,
        "guards": q.new_zeros(10, 1, 3),
        "confidence": q.new_zeros(80, 10),
        "checked": q.new_zeros(2, 40),
        "valid": valid,
        "eligible": eligible,
        "tracks": {0: ObjectTrack(pose, None, fixed=False, prescribed=True, field=field)},
        "transforms": {0: pose.flatten(0, 1)},
        "floor": None,
        "self_collision": False,
        "filters": tuple(
            TemporalFilter(valid, q.dtype, 30, a, jerk=j).matrix.mT for a, j in ((2, 40), (0, 0.5), (0, 0))
        ),
    }
    result, depth = balance(mapping, [h, h], state, q.clone(), False)
    assert torch.equal(result[1], q[1]) and torch.equal(result[~valid], q[~valid])
    assert not depth.any()
    assert (result[0, :36, waist] - q[0, :36, waist]).abs().max() > 1e-4
    ids = [rig.names.index(k) for k in locks]
    p, R = rig.fk(q[0])
    new_p, new_R = rig.fk(result[0])
    assert (new_p[:, ids] - p[:, ids]).norm(dim=-1).max() < 0.0001
    assert (new_R[:, ids] - R[:, ids]).abs().max() < 0.0004


def test_antipodal_contacts_require_alignment_with_the_grasp_axis():
    from eden.extensions.retargeting.surface.balance import _opposition

    points = torch.tensor([[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]])
    normals = torch.tensor([[[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]]])
    opposing, alignment = _opposition(points, normals)
    assert opposing.tolist() == [[[True, True, True, False]]]
    # Tangential or coincident contacts cannot form an antipodal pair.
    assert (alignment >= 2**-0.5).tolist() == [[[True, False, False, False]]]
    # Relative contact geometry is independent of the prop's world frame.
    rotation = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    transformed = _opposition(points @ rotation + 3, normals @ rotation)
    torch.testing.assert_close(transformed, (opposing, alignment))


def test_digit_normal_rows_match_full_jacobian(kin):
    from eden.extensions.retargeting.surface.balance import _digit_rows

    rig = SurfaceRig(kin, dtype=torch.float64)
    q = rig.tensor(poses(kin))
    p, R = rig.fk(q)
    links = rig.links[-10:]
    points = p[:, links] + 0.024
    normals = torch.nn.functional.normalize(points, dim=-1)
    full = rig.jacobian(q, p, R, links, points)[0]
    projected = (normals.unsqueeze(-2) @ full[..., kin.n_base_v :]).squeeze(-2)
    order = torch.arange(10, device=q.device)[None, :].expand(len(q), -1).clone()
    order[1::2] = order[1::2].flip(1)
    rows = torch.arange(len(q), device=q.device)[:, None]
    fast = _digit_rows(rig, p, R, links[order], points[rows, order], normals[rows, order])
    torch.testing.assert_close(fast, projected[rows, order])


@pytest.mark.parametrize("accept", [False, True])
def test_grip_retry_ranks_before_posture_but_returns_refined_motion(monkeypatch, accept):
    from types import SimpleNamespace

    from eden.extensions.retargeting.surface import offline

    source, candidate, refined, alternative = object(), object(), object(), object()
    prop = SimpleNamespace(name="prop", fixed=False)
    human = SimpleNamespace(num_frames=10, fps=30)
    record = (0, human, [prop], "template", [("prop", False, "mesh")])
    risks = [(record, torch.tensor([0.025, 0.0, 0.0, 0.015]))]

    def solve(batch, mode, interactions, *, rankings, **kwargs):
        rankings[0] = candidate
        yield 0, alternative

    def compare(old, new, *args):
        assert old is source and new is candidate
        return torch.tensor(accept)

    monkeypatch.setattr(offline, "_prefer_grip_retry", compare)
    pipeline = SimpleNamespace(
        _solve_batch=solve,
        _tiles=offline.SurfacePipeline._tiles,
        _mapping=lambda *args: SimpleNamespace(rig=None),
        _field=lambda *args: None,
    )
    results = {0: refined}
    offline.SurfacePipeline._retry_collisions(
        pipeline,
        risks,
        results,
        1,
        "stable",
        "v4",
        {"grasp_approach": True, "object_motion": "bounded"},
        rankings={0: source},
    )
    assert results[0] is (alternative if accept else refined)

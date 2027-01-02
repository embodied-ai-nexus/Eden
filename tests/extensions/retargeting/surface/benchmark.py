"""Same-machine G1 benchmark. Run as a module, optionally with --legacy on the surface OT branch."""

import argparse
import time

import numpy as np
import torch
import trimesh

import eden as en
from eden.extensions.retargeting.otretarget import InteractionObject, OTRetargeter, RigPreset
from eden.extensions.retargeting.otretarget.kinematics import RigKinematics
from eden.options import BoxOptions, EnvOptions, SceneOptions
from eden.utils.configs import EdenConfig
from tests.extensions.retargeting.otretarget.conftest import identity_options, robot_demonstration, squat
from tests.support.envs import build_env


def measure(kin, q, human, center):
    replay = robot_demonstration(kin, q)
    error = np.linalg.norm(replay.joint_pos - human.joint_pos, axis=-1).mean()
    d = abs(replay.vertices - center[:, None]) - 0.06
    gap = np.linalg.norm(np.maximum(d, 0), axis=-1).min(axis=1).mean()
    depth = np.maximum(-d.max(axis=-1), 0).max()
    return np.array([error, gap, depth]) * 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", action="store_true", help="Requires PR 1436 surface_tracking and OT extras")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    en.init(debug=True)
    torch.set_num_threads(1)
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(
                robot=en.robots.G1Dofs29(), box=BoxOptions(size=(0.12,) * 3, default_root_pos=(3.0, 0.0, 0.1))
            ),
        ),
        reset=True,
    )
    kin = RigKinematics(env, ["robot"])
    q = squat(kin, n_frames=24)
    human = robot_demonstration(kin, q)
    opts = identity_options(kin)
    wrist = human.joint_pos[:, kin.link_index("left_wrist_yaw_link")]
    delta = human.vertices - wrist[:, None]
    center = wrist.copy()
    center[:, 0] += 0.06 + np.where(abs(delta[..., 1:]).max(-1) <= 0.06, delta[..., 0], -np.inf).max(1)
    demo = np.column_stack((center, np.tile([1.0, 0.0, 0.0, 0.0], (len(q), 1))))
    B = args.batch
    if args.legacy:
        if B != 1:
            parser.error("--legacy is single-clip only")
        opts["addons"]["surface_tracking"] = {"links": ["left_wrist_yaw_link", "right_wrist_yaw_link"]}
        legacy = OTRetargeter(env, OTRetargeter.configure(**opts))
        box = InteractionObject("box", trimesh.creation.box((0.12,) * 3), demo, fixed=True)
    else:
        from eden.extensions.retargeting.surface import SurfaceMap, box_track

        preset = RigPreset(("robot",), {}, tuple(opts["correspondences"]), opts["style_links"])
        start = time.perf_counter()
        mapping = SurfaceMap(kin, preset, human, samples=32, device=args.device)
        rig = mapping.rig
        print(f"calibration {time.perf_counter() - start:.4f}s {len(mapping.link_names) * 32} points")
    for with_box in (False, True):
        rows = []
        for repeat in range(4):
            np.random.seed(123)
            start = time.perf_counter()
            if args.legacy:
                result = legacy.retarget_motion(human, [box] if with_box else [], q_init=q[0], progress=False)
                output = result.qpos
                prep = 0.0
            else:
                goal, raw, _, valid = mapping.encode_batch([human] * B)
                initial = rig.tensor(q[0]).expand(B, len(q), -1)
                objects = {}
                if with_box:
                    objects["box"] = box_track(raw, rig.tensor(demo).expand(B, -1, -1), rig.tensor([0.06] * 3))
                prep = time.perf_counter() - start
                result = mapping.solver.retarget_motion(goal, initial, objects=objects, floor=0.0, valid=valid)
                output = result.qpos.cpu().numpy()[0]
                assert not result.failed.any()
                if with_box:
                    assert torch.equal(result.object_poses["box"], objects["box"].poses)
            elapsed = time.perf_counter() - start
            if repeat:
                rows.append((elapsed, prep, *measure(kin, output, human, center)))
        seconds, prep, mean, gap, depth = np.median(rows, axis=0)
        print(
            f"BENCH legacy={args.legacy} device={args.device} B={B} box={with_box} median_s={seconds:.5f} prep_s={prep:.5f} fps={B * len(q) / seconds:.1f} link_mm={mean:.4f} gap_mm={gap if with_box else 0:.4f} peak_depth_mm={depth if with_box else 0:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

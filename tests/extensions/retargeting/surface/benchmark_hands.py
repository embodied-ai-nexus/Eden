"""Throughput from pre-corresponded robot surface samples, with a moving fingertip anchor.

The prop has a pose prior, six optimization variables and a single contact. No collision
geometry is attached to it. This isolates the coupled solve, and cannot validate a grasp.
"""

import time

import numpy as np

import eden as en
from eden.extensions.retargeting.otretarget.kinematics import RigKinematics
from eden.extensions.retargeting.otretarget.probes import sample_rig_probes
from eden.extensions.retargeting.surface import Anchors, ObjectTrack, SurfaceRetargeter, SurfaceRig, Targets
from eden.options import EnvOptions, SceneOptions
from eden.options.robots.composite import G1Wuji
from eden.utils.configs import EdenConfig
from tests.support.envs import build_env
from tests.support.wuji import WUJI_SIM_FIST


def benchmark(composite, devices):
    import torch

    B, T, K = 4, 24, 16
    robot = G1Wuji() if composite else en.robots.WujiHand2_2_R(is_fixed_base=True, with_mount=False)
    env = build_env(EdenConfig(env_options=EnvOptions(num_envs=1), scene_options=SceneOptions(robot=robot)))
    kin = RigKinematics(env, ["robot", "left_hand", "right_hand"] if composite else ["robot"])
    rp = sample_rig_probes(kin, {".*": 0.0}, K)
    links = np.unique(rp.carrier)
    tip = list(links).index(kin.link_index("r_index_finger_distal"))
    local = rp.local.reshape(-1, K, 3)
    normal = rp.normals.reshape(-1, K, 3)
    trajectory = np.zeros((B, T, kin.n_q))
    if composite:
        trajectory[:, :, 2] = 0.8
        trajectory[:, :, 3] = 1.0
    flex = np.linspace(0.30, 0.55, B)[:, None] * np.linspace(0, 1, T)
    for i, name in enumerate(kin.var_names[kin.n_base_v :]):
        weight = WUJI_SIM_FIST.get(name[2:], 0.0)
        if name.endswith("shoulder_pitch_joint"):
            weight = -0.6
        trajectory[:, :, kin.n_base_q + i] = weight * flex
    pts, ns = [], []
    for q in trajectory.reshape(-1, kin.n_q):
        kin.set_configuration(q)
        p, R = kin.link_poses()
        pts.append(p[links, None] + local @ R[links].swapaxes(1, 2))
        ns.append(normal @ R[links].swapaxes(1, 2))
    for device in devices:
        rig = SurfaceRig(kin, device=device)
        solver = SurfaceRetargeter(rig, rig.index(links), rig.tensor(local), rig.tensor(normal))
        goal = Targets(
            rig.tensor(np.stack(pts)).reshape(B, T, -1, K, 3), rig.tensor(np.stack(ns)).reshape(B, T, -1, K, 3)
        )
        x = goal.points[:, :, tip, 0]
        initial = rig.tensor(trajectory[:, :1]).expand(-1, T, -1)
        pose = rig.tensor([0, 0, 0, 1, 0, 0, 0]).expand(B, T, 7).clone()
        pose[..., :3] = x + rig.tensor([0.02, 0, 0])
        contact = Anchors(
            rig.index([tip * K]), rig.tensor([-0.02, 0, 0]).expand(B, T, 1, 3), torch.ones_like(x[..., :1])
        )
        obj = ObjectTrack(pose, contact, fixed=False)
        times = []
        for repeat in range(4):
            start = time.perf_counter()
            out = solver.retarget_motion(goal, initial, objects={"prop": obj})
            error = out.position_rmse_m.cpu().numpy()
            seconds = time.perf_counter() - start
            assert not out.failed.any()
            if repeat:
                times.append(seconds)
        seconds = np.median(times)
        print(
            f"HANDS composite={composite} device={device} B={B} T={T} points={len(rp)} median_s={seconds:.5f} fps={B * T / seconds:.1f} mean_frame_rmse_mm={1000 * error.mean():.4f}",
            flush=True,
        )


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    en.init(debug=True)
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    for composite in (False, True):
        benchmark(composite, devices)

"""Register an SMPL-X sequence to a stationary, unmounted Wuji hand."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from eden.extensions.retargeting.common.human import HumanSurfaceMotion
from eden.extensions.retargeting.common.kinematics import RigKinematics


def register_wrist(human: HumanSurfaceMotion, kin: RigKinematics, side: str) -> HumanSurfaceMotion:
    """Remove wrist motion and align the rest palm to the robot's neutral knuckle fan."""
    if kin.floating or side not in ("left", "right"):
        raise ValueError("Use a fixed left or right Wuji wrist without a mount.")
    prefix = side[0] + "_"
    wrist = human.joint_index(side + "_wrist")
    fingers = ("index", "middle", "ring", "pinky")
    roots = [human.joint_index(f"{side}_{finger}1") for finger in fingers]
    links = [
        kin.link_index(prefix + f + "_proximal_abd") for f in ("index_finger", "middle_finger", "ring_finger", "pinky")
    ]
    kin.set_configuration(np.zeros(kin.n_q))
    xyz, _ = kin.link_poses()
    origin = xyz[kin.link_index(prefix + "wrist")]
    src = human.rest_joint_pos[roots] - human.rest_joint_pos[wrist]
    dst = xyz[links] - origin
    if min(np.linalg.matrix_rank(src), np.linalg.matrix_rank(dst)) < 2:
        raise ValueError("Wrist registration needs non-collinear knuckles.")
    align = Rotation.align_vectors(dst, src)[0].as_matrix()
    transform = align @ human.rest_joint_rot[wrist] @ human.joint_rot[:, wrist].swapaxes(-1, -2)
    pivot = human.joint_pos[:, wrist : wrist + 1]
    rest = human.rest_joint_pos[wrist]
    return replace(
        human,
        vertices=(human.vertices - pivot) @ transform.swapaxes(-1, -2) + origin,
        joint_pos=(human.joint_pos - pivot) @ transform.swapaxes(-1, -2) + origin,
        joint_rot=transform[:, None] @ human.joint_rot,
        rest_vertices=(human.rest_vertices - rest) @ align.T + origin,
        rest_joint_pos=(human.rest_joint_pos - rest) @ align.T + origin,
        rest_joint_rot=align @ human.rest_joint_rot,
    )

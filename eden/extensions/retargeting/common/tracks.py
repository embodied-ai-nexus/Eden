"""Object demonstrations and portable robot trajectory archives."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh


@dataclass
class InteractionObject:
    """A manipulated (or static) object of the demonstration.

    Attributes
    ----------
    name : str
        Channel name (used for the output poses).
    mesh : trimesh.Trimesh
        The object geometry in the retargeted scene, in the object frame.
    poses : np.ndarray
        ``(T, 7)`` demonstrated poses ``[pos, quat_wxyz]`` of the object frame.
    demo_mesh : trimesh.Trimesh, optional
        The geometry the human actually interacted with, when ``mesh`` is a substitute (Sec. III-E).
        Demonstrated witnesses are mapped onto ``mesh`` by an object-to-object transport plan; distances
        keep their metric value.
    fixed : bool
        Hold the object on its demonstrated trajectory instead of making its pose a decision variable.
    weight : float
        The object's ``f_l`` (default 1): multiplies the interaction weights of its probes, as ``link_weights`` does
        for a robot link. It belongs to the object, so a retargeter reused over clips needs no per-clip option.
    """

    name: str
    mesh: trimesh.Trimesh
    poses: np.ndarray
    demo_mesh: trimesh.Trimesh | None = None
    fixed: bool = False
    weight: float = 1.0

    def __post_init__(self) -> None:
        # float64 whatever the source (an npz track is often float32): the rotation converters keep the input dtype.
        self.poses = np.asarray(self.poses, dtype=np.float64)
        if not np.isfinite(self.weight) or self.weight < 0:
            raise ValueError(f"InteractionObject {self.name!r}: weight={self.weight!r} must be finite and >= 0.")


@dataclass
class RetargetResult:
    """Retargeted trajectories.

    Attributes
    ----------
    qpos : np.ndarray
        ``(T, n_q)`` rig configuration (root qpos ``[pos, quat_wxyz, joints]``, then each welded entity's joints).
    entity_qpos : dict[str, np.ndarray]
        The same split per entity, ready for ``entity.set_qpos``.
    object_poses : dict[str, np.ndarray]
        ``(T, 7)`` solved ``[pos, quat_wxyz]`` per object.
    fps : float
        Frame rate.
    info : dict[str, np.ndarray]
        Per-frame solver diagnostics (``iterations``, ``cost`` and its terms ``cost/<term>`` at the last
        linearisation, ``active_pairs``, ``solve_ms``, the number of iterates whose QP needed the
        elastic relaxation, ``qp_relaxed``, or found no step at all, ``qp_failed``, the trust-region steps
        rejected for deepening a penetration, ``steps_rejected``, and the worst probe penetration at the
        solution, ``penetration_mm``), plus what the add-ons report.
    stats : dict[str, float]
        Whole-run figures: ``setup_s`` (probing, transport plans, channel grids), ``solve_s`` (the frame
        loop), ``total_s``, the problem size (``robot_probes``, ``human_probes``, ``object_probes``,
        ``channels``, ``capsule_pairs``, ``n_dof``, ``n_decision``) and ``frames``.
    """

    qpos: np.ndarray
    entity_qpos: dict[str, np.ndarray]
    object_poses: dict[str, np.ndarray]
    fps: float
    info: dict[str, np.ndarray] = field(default_factory=dict)
    stats: dict[str, float] = field(default_factory=dict)

    def save(self, path: str) -> None:
        """Write everything to one ``.npz``."""
        arrays = {"qpos": self.qpos, "fps": np.float64(self.fps)}
        arrays |= {f"entity_qpos/{k}": v for k, v in self.entity_qpos.items()}
        arrays |= {f"object_poses/{k}": v for k, v in self.object_poses.items()}
        arrays |= {f"info/{k}": v for k, v in self.info.items()}
        arrays |= {f"stats/{k}": np.float64(v) for k, v in self.stats.items()}
        np.savez_compressed(path, **arrays)

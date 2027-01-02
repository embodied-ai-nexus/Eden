"""Sparse body–object interactions from material points on semantic patches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import trimesh
from torch.nn import functional as F

from eden.extensions.retargeting.surface.field import field_bounds
from eden.extensions.retargeting.surface.temporal import contact_mask
from eden.utils.geom import quat_to_R


@dataclass
class InteractionGraph:
    patches: torch.Tensor
    offsets: torch.Tensor
    target: torch.Tensor
    direct: torch.Tensor
    context: torch.Tensor
    strength: torch.Tensor
    guards: tuple[int, torch.Tensor]
    active: torch.Tensor
    enabled: torch.Tensor
    style: np.ndarray


def face_gain(residual, forward, strength):
    """Boost the lower-face graph row only for a positive forward gap."""
    gap = -(residual * forward).sum(-1, keepdim=True)
    return 1 + 20 * ((gap - 0.006) / 0.021).clamp(0, 1) * strength.pow(3)


def atlas(mapping, h):
    """Return fixed material samples in aligned rest frames. +x forward and +z up."""
    names = mapping.link_names
    head = "head_pitch_link" if "head_pitch_link" in names else "torso_link"
    chest = "waist_pitch_link" if head == "head_pitch_link" else "torso_link"
    if head not in mapping.head_mesh or head not in names or "jaw" not in h.joint_names or "head" not in h.joint_names:
        return None
    labels = np.asarray(h.joint_names)[h.skin_weights.argmax(-1)]
    face = np.isin(labels, ("jaw", "head", "left_eye", "right_eye"))
    if not face.any():
        return None
    solver = mapping.solver
    cloud = (solver.center[:, None] + solver.collision_offsets).cpu().numpy()
    hp = h.rest_vertices
    carriers = []
    src = []
    dest = []
    regions = []

    def add(name, part, mask, source, robot):
        if not mask.any() or part not in names:
            return
        idx = names.index(part)
        # Project atlas sites onto human and robot material, retaining rigid
        # ownership even when two distinct regions share one torso link.
        ids = np.flatnonzero(mask)
        sel = np.linalg.norm(hp[ids, None] - source, axis=-1).argmin(0)
        j = np.linalg.norm(cloud[idx, :, None] - robot, axis=-1).argmin(0)
        carriers.append(idx)
        src.append(ids[sel])
        # Bridge the opening in a faceplate with a virtual contact patch.
        # Collision still uses the physical triangles.
        dest.append(robot if name == "lower_face" else cloud[idx, j])
        regions.append(name)

    skull = cloud[names.index(head)]
    vertices, faces = mapping.head_mesh[head]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    pts = trimesh.sample.sample_surface(mesh, 30000, seed=31)[0]
    pts = pts[(pts[:, 2] > vertices[:, 2].max() - 0.165) & (pts[:, 0] > 0)]
    if not len(pts):
        return None
    k = names.index(head)
    size = solver.collision_offsets.shape[1]
    guards = (k, mapping.rig.tensor(np.resize(pts, (8, size, 3))) - solver.center[k])
    top = skull[:, 2].max()
    upper = skull[skull[:, 2] > top - 0.135]
    front = upper[:, 0].max()
    crown = hp[face, 2].max()
    nose = hp[face, 0].max()
    grid = np.array([[0, 0, 0], [0, -0.024, 0], [0, 0.024, 0], [0, 0, 0.018], [0, 0, -0.018]])
    add(
        "lower_face",
        head,
        face,
        grid + [nose, 0, crown - 0.174],
        grid + ([0.05, 0, top - 0.093] if head == "torso_link" else [0.094, 0, top - 0.084]),
    )
    add("forehead", head, face, grid + [nose, 0, crown - 0.073], grid + [front, 0, top - 0.041])
    for side, label in ((1, "left"), (-1, "right")):
        ear = grid[:, [1, 0, 2]]
        add(
            label + "_ear",
            head,
            face,
            ear + [nose - 0.105, side * 0.095, crown - 0.12],
            ear + [front - 0.075, side * 0.09, top - 0.068],
        )
    if chest in names and "spine3" in h.joint_names:
        body = np.isin(labels, ("spine2", "spine3", "left_collar", "right_collar"))
        c = h.rest_joint_pos[h.joint_index("spine3")]
        add("chest", chest, body, grid * 3 + c + [0.18, 0, 0], grid * 3 + [0.15, 0, 0.245])
    return (
        tuple(regions),
        mapping.rig.index(carriers),
        np.stack(src),
        mapping.rig.tensor(np.stack(dest)),
        guards,
        mapping.anchor[carriers],
    )


def build(mapping, clips, poses, field, valid, clearance, *, maps=None):
    """Build a directed star per region, centered on the moving object.

    The same local object points persist through the fit. A direct edge
    preserves the gap between its two endpoints. The normalized graph row
    preserves their mean displacement across a larger neighborhood.
    """
    # Robot sites are shared, human mesh indices belong to the individual template.
    atlases = []
    for m, h in zip(maps if maps is not None else [mapping] * len(clips), clips, strict=True):
        if not hasattr(m, "_atlas"):
            m._atlas = atlas(m, h)
        atlases.append(m._atlas)
    ref = next((a for a in atlases if a is not None), None)
    if ref is None:
        return None
    regions, patches, _, sites, guards, style = ref
    if any(a is not None and a[0] != regions for a in atlases):
        raise ValueError("Semantic regions must match across a mixed batch.")
    B, T = valid.shape
    points = [
        mapping.rig.tensor(h.vertices[:, a[2]]) if a is not None else poses.new_zeros(h.num_frames, *sites.shape)
        for h, a in zip(clips, atlases, strict=True)
    ]
    if any(a is None for a in atlases):
        valid = valid & mapping.rig.index([a is not None for a in atlases]).bool()[:, None]
    x = torch.stack([torch.cat((p, p[-1:].expand(T - len(p), -1, -1, -1))) for p in points])
    R = quat_to_R(poses[..., 3:])
    local = (x - poses[:, :, None, None, :3]) @ R[:, :, None]
    low, high = field_bounds(field, local)
    bounded = local.clamp(low, high)
    # Keep the proximity estimate continuous outside the sampled grid.
    interior = torch.lerp(bounded, (low + high) * 0.5, 1e-5)
    d, normal = field.query(interior)
    gap = d + (local - bounded).norm(dim=-1)
    nearest = gap.amin(-1)
    close = (nearest < 0.044) & valid[..., None]
    enter = close & F.pad(close[:, :-1], (0, 0, 1, 0))
    on = contact_mask(enter, nearest < 0.090, valid)
    # Mixed batches keep the same collision rows and temporal program even
    # if the only clip with an active head or chest contact is replaced.
    # Inactive rows receive zero strength and no extra collision guards.
    if maps is None and not on.any():
        return None
    # A bounded anticipatory window lets the arms approach without a jump.
    radius = max(1, round(0.45 * clips[0].fps))
    reach = F.max_pool1d(on.transpose(1, 2).to(x), 2 * radius + 1, 1, radius).transpose(1, 2)
    strength = ((0.26 - nearest) / 0.23).clamp(0, 1)
    strength = strength.square() * (3 - 2 * strength) * reach * valid[..., None]
    context = torch.softmax(-gap / 0.035, -1)
    direct = torch.softmax(-gap / 0.010, -1)
    # Preserve measured standoff. Remove source penetration before transfer.
    target = local + normal * (clearance - gap).clamp_min(0)[..., None]
    offsets = sites - mapping.solver.center[patches, None]
    active = on.any((1, 2))
    enabled = active[:, None].expand(B, T).reshape(-1, 1)
    return InteractionGraph(patches, offsets, target, direct, context, strength, guards, active, enabled, style)


def adapt(mapping, graph, goal, obj, smoother, clips, *, valid=None):
    """Adapt the prop before seeding arms and flag reach-limited frames on prescribed paths."""
    poses = obj.poses.clone()
    R = quat_to_R(poses[..., 3:])
    center = goal.points.index_select(2, graph.patches).mean(-2)
    # Rotate the material offsets with the requested patch orientation.
    ids = graph.style
    joints = mapping.joints[ids]
    transforms = []
    for h in clips:
        D = h.joint_rot[:, joints] @ h.rest_joint_rot[joints].swapaxes(-1, -2)
        t = mapping.rig.tensor(D @ mapping.rest_R[ids])
        transforms.append(torch.cat((t, t[-1:].expand(poses.shape[1] - len(t), -1, -1, -1))))
    rot = torch.stack(transforms).mT
    y = center[..., None, :] + graph.offsets @ rot
    demo = poses[:, :, None, None, :3] + graph.target @ R[:, :, None]
    w = graph.strength[..., None] * graph.direct
    delta = ((y - demo) * w[..., None]).sum((2, 3)) / w.sum((2, 3)).clamp_min(1)[..., None]
    if smoother is not None:
        delta = smoother.apply(delta)
    if obj.prescribed:
        from eden.extensions.retargeting.surface.support import guide

        obj.poses, limited = guide(poses, delta, graph.strength[..., 0], valid, clips[0].fps, return_limited=True)
        return limited
    poses[..., :3] += delta * 0.72
    obj.poses = poses
    return None

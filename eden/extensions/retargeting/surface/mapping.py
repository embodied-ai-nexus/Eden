"""Template calibration and transfer of skinned human surface motion to an Eden rig."""

from __future__ import annotations

import math
import re
from dataclasses import replace

import numpy as np
import torch
import trimesh

from eden.extensions.retargeting.common.human import HumanSurfaceMotion
from eden.extensions.retargeting.common.kinematics import RigKinematics
from eden.extensions.retargeting.common.presets import RigPreset
from eden.extensions.retargeting.common.probes import sample_human_probes, sample_rig_probes
from eden.extensions.retargeting.common.transport import normalize_cloud, transport_correspondence
from eden.extensions.retargeting.surface.contact import SelfCollision
from eden.extensions.retargeting.surface.field import field_bounds
from eden.extensions.retargeting.surface.rig import SurfaceRig
from eden.extensions.retargeting.surface.solver import Anchors, BatchResult, ObjectTrack, SurfaceRetargeter, Targets
from eden.utils.geom import R_to_quat, quat_to_R
from eden.utils.mesh import get_link_mesh


def _object_policy(interactions, priority, object_motion, *, whole_body, scale_object_motion=False):
    """Resolve implicit defaults before building support meshes or scheduling retries."""
    if interactions is None:
        interactions = "v4" if whole_body else "v2"
    if priority is None:
        ordered = whole_body and interactions == "v4" and object_motion != "adaptive"
        priority = "object_hand_body" if ordered else "balanced"
    if object_motion is None:
        if priority == "object_hand_body":
            object_motion = "bounded"
        else:
            object_motion = "source" if scale_object_motion else "adaptive"
    return interactions, priority, object_motion


def _default_grasp_approach(priority, motion, moving_count, acceleration, contact_stability):
    """Automatic refinement is limited to ordered, bounded single-prop fits."""
    return (
        priority == "object_hand_body"
        and motion == "bounded"
        and moving_count == 1
        and acceleration > 0
        and contact_stability > 0
    )


def _default_passes(priority, fps, stride, acceleration):
    """Use the full grasp recovery schedule only when the solver has knots."""
    if priority != "object_hand_body":
        return 1
    if stride is None:
        stride = round(fps / 7.5) if acceleration and math.isfinite(fps) else 1
    return 2 if type(stride) is int and stride > 1 else 1


def _has_hands(floating, names):
    return floating and all(w in names for w in ("l_wrist", "r_wrist"))


def _stack_results(results, width):
    def pad(x, repeat=False):
        shape = (1, width - x.shape[1], *x.shape[2:])
        suffix = x[:, -1:].expand(shape) if repeat else x.new_zeros(shape)
        return torch.cat((x, suffix), dim=1)

    first = results[0]
    return BatchResult(
        qpos=torch.cat([pad(r.qpos, True) for r in results]),
        object_poses={k: torch.cat([pad(r.object_poses[k], True) for r in results]) for k in first.object_poses},
        valid=torch.cat([pad(r.valid) for r in results]),
        position_rmse_m=torch.cat([pad(r.position_rmse_m) for r in results]),
        normal_error_deg=torch.cat([pad(r.normal_error_deg) for r in results]),
        failed=torch.cat([pad(r.failed) for r in results]),
        pair_overflow=torch.cat([pad(r.pair_overflow) for r in results]),
        checked_depth_m=None if first.checked_depth_m is None else torch.cat([pad(r.checked_depth_m) for r in results]),
        repaired=None if first.repaired is None else torch.cat([r.repaired for r in results]),
    )


def _hand_blocks(vertices, rig, prefix):
    """Group all finger and wrist vertices in equal-sized blocks for distance reduction."""
    blocks, links = [], []
    for i, points in vertices.items():
        if not rig.names[i].startswith(prefix) or not len(points):
            continue
        padded = np.pad(points, ((0, -len(points) % 256), (0, 0)), mode="edge")
        blocks.append(padded.reshape(-1, 256, 3))
        links.extend([i] * len(blocks[-1]))
    if not links:
        return None
    return rig.index(links), rig.tensor(np.concatenate(blocks))


def _guard_points(kin, links, carrier, p, R, head_mesh, hands):
    """Extreme visual vertices in fixed support directions, including welded pads."""
    directions = trimesh.creation.icosphere(subdivisions=1).vertices
    source = {link.name: link for ent in kin.entities for link in ent.links}
    guards = []
    check = []
    for li in links:
        vertices = []
        for child in np.flatnonzero(carrier == li):
            link = source[kin.link_names[child]]
            if link.vgeoms:
                mesh = get_link_mesh(link, use_visual_mesh=True)
                v = np.asarray(mesh.vertices)
                if link.name.startswith(("l_", "r_")):
                    hands[child] = v
                if child == li and link.name in ("torso_link", "head_pitch_link"):
                    head_mesh[link.name] = (v.astype(np.float32), np.asarray(mesh.faces, dtype=np.int32))
                vertices.append((v @ R[child].T + p[child] - p[li]) @ R[li])
        cloud = np.concatenate(vertices)
        extreme = cloud[(cloud @ directions.T).argmax(0)]
        interior = cloud[np.random.default_rng(int(li)).integers(len(cloud), size=112)]
        guards.append(np.concatenate([extreme, interior]))
        axes = np.indices((3, 3, 3)).reshape(3, -1).T - 1
        rng = np.random.default_rng(933 + int(li))
        check.append(np.concatenate((cloud[(cloud @ axes.T).argmax(0)], cloud[rng.integers(len(cloud), size=293)])))
    return np.stack(guards), np.stack(check)


def _assign(source, target, ns, nt, a, b):
    """Small normalized rest-pose OT, solved once per group. Fall back on ill-conditioned kernels."""
    x, y = normalize_cloud(source), normalize_cloud(target)
    C = np.sum((x[:, None] - y) ** 2, axis=-1) + 0.5 * np.sum((ns[:, None] - nt) ** 2, axis=-1)
    K = np.exp(-C / 0.1)
    a, b = a / a.sum(), b / b.sum()
    if K.min() > 1e-150:
        v = np.ones_like(b)
        for i in range(500):
            u = a / (K @ v)
            v = b / (K.T @ u)
            if i % 10 == 9 and np.abs(u * (K @ v) - a).sum() < 1e-4:
                return (u[:, None] * K).argmax(0)
    return transport_correspondence(source, target, 0.1, ns, nt, 0.5, a, b)


# Equivalent length in metres of each of the three orientation axes.
_BODY_RADIUS = 0.9


class SurfaceMap:
    """Reusable map for one rest mesh, skeleton, target rig and aligned canonical pose.

    Correspondences are fixed for a whole sequence. Normals are transported as changes
    from rest, so even dissimilar source and target rest normals agree at rest.
    """

    def __init__(
        self,
        kin: RigKinematics,
        preset: RigPreset,
        human: HumanSurfaceMotion,
        *,
        samples=16,
        device=None,
        dtype=torch.float32,
    ):
        if tuple(kin.entity_names) != tuple(preset.entities) or samples < 3:
            raise ValueError("Match the rig to preset.entities and use at least three samples per patch.")
        rig = self.rig = SurfaceRig(kin, device=device, dtype=dtype)
        self.preset = preset
        self.template = {
            key: np.array(getattr(human, key), copy=True)
            for key in ("joint_names", "faces", "rest_vertices", "rest_joint_pos", "rest_joint_rot", "skin_weights")
        }
        names = rig.names
        q = np.zeros(rig.nq)
        if rig.floating:
            q[3] = 1.0
        for name, val in preset.tpose.items():
            q[rig.offset + rig.joints.index(name)] = val
        for pattern, (lo, hi) in preset.joint_limits.items():
            indices = [i for i, n in enumerate(rig.joints) if re.fullmatch(pattern, n)]
            if not indices:
                raise ValueError(f"Preset joint limit {pattern!r} matches none of {rig.joints}")
            rig.lower[indices] = rig.lower[indices].clamp_min(lo)
            rig.upper[indices] = rig.upper[indices].clamp_max(hi)
        if (rig.lower > rig.upper).any():
            raise ValueError("Preset limits have empty intersection with rig joint limits.")
        p, R = (x[0].cpu().numpy().astype(np.float64) for x in rig.fk(rig.tensor(q[None])))
        named = {n for _, group in preset.correspondences for n in group}
        carrier = np.arange(len(names))
        root = kin.link_rigid_root
        for i in range(len(names)):
            j = i
            while j != root[i] and names[j] not in named:
                j = kin.link_parent[j]
            carrier[i] = j
        rp = sample_rig_probes(kin, {".*": 0.0}, samples, use_visual_mesh=True).moved_to(carrier, p, R)
        hp = sample_human_probes(human, {".*": 0.0}, samples * 2)
        points = hp.positions(human.rest_vertices)
        normals = hp.normals(human.rest_vertices)
        # Keep a fixed-width patch per carrier. Cover geoms share the same material budget.
        links = np.array([i for i in np.unique(rp.carrier) if names[i] in named], dtype=int)
        if not len(links) or named - set(names):
            raise ValueError(f"Check rig links {sorted(named - set(names))} and surface geometry. Available {names}.")
        rng = np.random.default_rng(0)
        chosen = []
        for i in links:
            ids = np.flatnonzero(rp.carrier == i)
            chosen.append(rng.choice(ids, samples, replace=False, p=rp.area[ids] / rp.area[ids].sum()))
        chosen = np.stack(chosen)
        local = rp.local[chosen]
        world = local @ R[links].swapaxes(-1, -2) + p[links, None]
        directions = rp.normals[chosen] @ R[links].swapaxes(-1, -2)
        src = np.full(chosen.shape, -1)
        for group, parts in preset.correspondences:
            hidx = np.flatnonzero(np.isin(hp.part, [human.joint_index(n) for n in group]))
            idx = np.flatnonzero(np.isin(np.array(names)[links], parts))
            if not len(hidx) or not len(idx) or (src[idx] >= 0).any():
                raise ValueError(f"Check coverage and uniqueness for {group} -> {parts}.")
            area = np.repeat([rp.area[rp.carrier == links[i]].sum() / samples for i in idx], samples)
            match = _assign(
                points[hidx],
                world[idx].reshape(-1, 3),
                normals[hidx],
                directions[idx].reshape(-1, 3),
                hp.area[hidx],
                area,
            )
            src[idx] = hidx[match].reshape(-1, samples)
        self.corners, self.bary = hp.corners[src], hp.bary[src]
        self.head_mesh = {}
        hands = {}
        guards, check = _guard_points(kin, links, carrier, p, R, self.head_mesh, hands)
        self.hand_mesh = {side: _hand_blocks(hands, rig, side) for side in ("l_", "r_")}
        self.solver = SurfaceRetargeter(
            rig, rig.index(links), rig.tensor(local), rig.tensor(rp.normals[chosen]), guards=rig.tensor(guards)
        )
        self.link_names = [names[i] for i in links]
        from eden.extensions.retargeting.surface.constraints import region_budget

        self.contact_budget = region_budget(self.link_names, rig)
        self.check_offsets = rig.tensor(check) - self.solver.center[:, None]
        self.rest_world = rig.tensor(world)
        height = (guards @ R[links].swapaxes(-1, -2) + p[links, None])[..., 2]
        self.sole_height = rig.tensor(height.min(1))
        self.standing_height = float(np.ptp(height))
        # A T-pose gives an arm-specific, grounded wrist height. Keep the
        # hand length as reserve for wrapping the fingers around the shaft.
        self.wrist_branches = None
        self.tool_reach = None
        self.arm_span = None
        self.scale_arms = None
        shoulders = ("left_shoulder_pitch_link", "right_shoulder_pitch_link")
        wrists = ("l_wrist", "r_wrist")
        if rig.floating and all(n in names for n in shoulders + wrists):
            parts = (
                "shoulder_pitch",
                "shoulder_roll",
                "shoulder_yaw",
                "elbow",
                "wrist_roll",
                "wrist_pitch",
                "wrist_yaw",
            )
            arms = [[f"{side}_{part}_joint" for part in parts] for side in ("left", "right")]
            if all(w in self.link_names for w in wrists) and all(j in rig.joints for arm in arms for j in arm):
                cols = [[rig.offset + rig.joints.index(j) for j in arm] for arm in arms]
                self.wrist_branches = rig.index(cols), rig.index([self.link_names.index(w) for w in wrists])
            reach = []
            lengths = []
            for shoulder, wrist in zip(shoulders, wrists, strict=True):
                origin = p[names.index(shoulder)]
                lengths.append(np.linalg.norm(p[names.index(wrist)] - origin))
                reach.append(origin[2] - height.min() + lengths[-1])
            self.arm_span = rig.tensor(lengths)
            self.tool_reach = rig.tensor(reach)
            elbows = ("left_elbow_link", "right_elbow_link")
            joints = ("left_elbow_joint", "right_elbow_joint")
            if all(n in names for n in elbows) and all(n in rig.joints for n in joints):
                from eden.extensions.retargeting.surface.selection import calibrate

                self.scale_arms = calibrate(rig, p, q, shoulders, elbows, wrists, joints, self.link_names)
        self.solver.self_collision = SelfCollision(
            rig, kin, np.concatenate((local, guards[:, :42]), axis=1), links, (p, R), preset.self_collision_exclude
        )
        # A tracked ancestor supplies each patch's rest-frame correction. Traverse
        # only this small static tree, never the batch or time axes.
        style = [kin.link_index(n) for n in preset.style_links]

        def nearest(i):
            while i >= 0 and i not in style:
                i = kin.link_parent[i]
            return style.index(i) if i >= 0 else -1

        self.anchor = np.array([nearest(i) for i in links])
        self.parent = np.array([nearest(kin.link_parent[i]) for i in style])
        self.joints = np.array([human.joint_index(n) for n in preset.style_links.values()])
        if (
            (self.anchor < 0).any()
            or not np.array_equal(np.flatnonzero(self.parent < 0), [0])
            or self.joints[0] != human.joint_index(preset.human_root)
        ):
            raise ValueError("The first style link must map the rig root to human_root and cover every patch.")
        self.order = []
        while len(self.order) < len(style):
            layer = [i for i, par in enumerate(self.parent) if i not in self.order and (par < 0 or par in self.order)]
            if not layer:
                raise ValueError("Invalid style tree.")
            self.order.extend(layer)
        # A style link can be halfway down a bone. Rotate each anatomical
        # segment about the shoulder/elbow, keeping the same rest targets.
        pivots = []
        for i, (name, joint) in enumerate(preset.style_links.items()):
            side, _, part = joint.partition("_")
            pivot = {"shoulder": f"{side}_shoulder_roll_link", "elbow": f"{side}_elbow_link"}.get(part)
            pivots.append(kin.link_index(pivot) if pivot in names else style[i])
        self.rest_p = p[pivots]
        self.rest_R = R[style]
        self.delta = (
            world
            - self.rest_p[self.anchor, None]
            - (points[src] - human.rest_joint_pos[self.joints[self.anchor], None])
        )
        self.normal_delta = directions - normals[src]
        self.path = rig.tensor(self._paths())
        self.triangles = rig.index(self.corners)
        self.barycentric = rig.tensor(self.bary)
        # These are immutable for the lifetime of this template.
        self._parents = rig.index(np.maximum(self.parent, 0))
        self._anchors = rig.index(self.anchor)
        rest = rig.tensor(self.rest_p)
        self._bones = rest - rest[self._parents]
        self._offset = rig.tensor(self.delta)
        self._normal_offset = rig.tensor(self.normal_delta)
        self._root_rotation = rig.tensor(self.rest_R[0])
        # Track only the final link of each anatomical segment. Intermediate
        # single-axis joints and fingers retain their surface objectives.
        self._body_links = np.array(
            [name in preset.style_links and not name.startswith(("l_", "r_")) for name in self.link_names]
        )

    def _body_frame(self, clips, maps, width):
        if not self.rig.floating or _has_hands(self.rig.floating, self.rig.names) or not self._body_links.any():
            return None
        active = np.flatnonzero(self._body_links)
        weight = self.rig.tensor(self._body_links[:, None, None] * _BODY_RADIUS**2)
        frames = np.zeros((len(clips), width, len(self.link_names), 3, 3), dtype=self.rest_R.dtype)
        for row, (clip, m) in enumerate(zip(clips, maps, strict=True)):
            style = m.anchor[active]
            joints = m.joints[style]
            offset = clip.rest_joint_rot[joints].swapaxes(-1, -2) @ m.rest_R[style]
            frames[row, : clip.num_frames][:, active] = clip.joint_rot[:, joints] @ offset
            frames[row, clip.num_frames :] = frames[row, clip.num_frames - 1]
        return weight, self.rig.tensor(frames)

    @torch.no_grad()
    def retarget(
        self,
        clips,
        objects=None,
        *,
        floor=0.0,
        acceleration=64.0,
        iterations=None,
        refinement=None,
        self_collision=True,
        adapt_lift=True,
        fit_tool_height=False,
        scale_object_motion=False,
        preserve_pickup=False,
        object_motion=None,
        priority=None,
        smooth_grasps=True,
        whole_body_refinement=None,
        persistent_grasps=None,
        grasp_approach=None,
        max_object_shift=0.020,
        object_meshes=None,
        clearance=0.002,
        contact_stability=20.0,
        steady_grip=False,
        interactions=None,
        cuda_graphs=None,
        batch_mode=None,
        keyframe_stride=None,
        _maps=None,
        _width=None,
        _standoff=0.0,
        _seed_clearance=None,
        _face_lock=True,
        _before_adjust=None,
        _before_balance=None,
        repair_passes=None,
    ):
        """Retarget a same-template bucket. Objects map names to (poses, field, fixed).

        Supply [B,T,7] object tensors padded like encode_batch, using metres and
        wxyz. The first fit resolves joint branches without contact forces. The
        second pass fits persistent contacts, warm-started from that motion.
        Fixed tracks are collision geometry, such as a table. For a prescribed
        grasp use object_motion="source" and supply object_meshes as a dict
        from name to one local mesh per clip for floor and tabletop clearance.
        SurfacePipeline supplies these meshes automatically. The source mode
        keeps native rotations and retargets the hands to the moving mesh.
        With adapt_lift, a demonstrated lower-face interaction can shift a lift
        to reach the robot's face. Independently, fit_tool_height can lower
        unreachable overhead strikes. Both precede the translation budget.
        Set scale_object_motion=True to shorten the source path around
        the grounded pelvis by the robot to human standing height ratio
        before adaptation. Set scale_object_motion="reach" to use the ratio
        only as a lower bound when a demonstrated grasp strains the arm.
        Set scale_object_motion="optimize" to score five clip-wide factors
        with coarse arm IK, grip placement, clearance and motion costs.
        Scaling never enlarges motion or resizes meshes.
        Use preserve_pickup=True to keep a supported prop at its demonstrated
        starting location while the robot approaches the grasp.
        Disable all three to allow only support correction in source mode.
        With movable props, floating rigs with two Wuji wrists default to
        v4 and priority="object_hand_body". Explicit adaptive motion selects
        balanced priority. Other direct calls default to v2. Ordered priority
        defaults to bounded motion. It fixes the selected prop path before
        restoring lost grips. Arm tracking may yield to hand contact
        during a demonstrated grasp.
        V4 object_motion="bounded" permits additional translations during
        grasps up to max_object_shift metres from this supported, lift-adapted
        path. Zero gives the source fit. Object orientations are unchanged.
        In adaptive mode, adapt_lift scales the free prop prior to the robot's leg length
        relative to the lowest demonstrated prop height in the valid prefix.
        Clearance is in metres. Set contact_stability to zero for intentional
        sliding contacts. It controls the local object-relative grip penalty.
        For sustained grasps, steady_grip=True smooths the target over a longer
        interval and raises the grip weight by 50%. Check rapid regrasp motion.
        Opt into interactions="graph" for SMPL-X head and chest relations to
        movable props. Unmapped rigs and clips without these contacts retain v2
        in graph mode. With interactions="v4", movable props also enable digit
        budgets, temporal grip smoothing and a separate joint-only repair.
        Inspect checked_depth_m even when failed is false.

        V4 defaults to stable batches (solve frames in parallel for each
        clip independently) and CUDA replay on CUDA float32. Set
        batch_mode="packed" to also parallelize over clips. In packed mode
        changes in batch shape can affect near-tied contact witnesses.
        Set cuda_graphs=False for eager execution on CUDA.
        Smoothed v4 clips use roughly 7.5 knots per second (stride 4 at
        30 Hz), then fit contacts at every frame. Set keyframe_stride=1 to
        run the full-rate phase 2 schedule for fast events. Explicit iteration
        counts override the initialization and contact-fit budgets.
        Ordered grasps use two repair passes on the v4 knot solver by default.
        Full-rate solves and other policies default to one. Set repair_passes=1
        to skip the extra clearance and grasp recovery work. With temporal
        filtering enabled, smooth_grasps also penalizes jerk in recovered
        grasps while checking slip against the accepted trajectory.
        Ordered bounded fits with one moving prop, a floating two-hand rig
        and positive acceleration and contact stability use all three passes
        by default. Set grasp_approach=False to skip final refinement.
        Set whole_body_refinement=True alone to redistribute contact errors
        across the body, or persistent_grasps=True to also lock material
        witnesses during holds and carry the wrist and fingers with tools.
        Set grasp_approach=True for both passes plus finger placement on
        compact props. On the two-pass Wuji path this also tracks arm motion
        outside contact intervals. The last correction must improve rotation
        tracking while preserving wrist reach, clearance and jerk bounds.
        Explicit refinement requires ordered grasps and temporal filtering.

        On standalone floating bodies without objects or paired dexterous
        hands, mapped segment frames and pelvis-relative limb positions supplement surface tracking. Positive
        acceleration also damps the extra angular tracking stiffness.
        """
        from eden.extensions.retargeting.surface.contact import grasp, opposition, stance
        from eden.extensions.retargeting.surface.temporal import TemporalFilter

        moving_count = sum(not fixed for _, _, fixed in (objects or {}).values())
        moving_prop = moving_count > 0
        interactions, priority, object_motion = _object_policy(
            interactions,
            priority,
            object_motion,
            whole_body=moving_prop and _has_hands(self.rig.floating, self.rig.names),
            scale_object_motion=scale_object_motion and moving_prop,
        )
        if priority not in ("balanced", "object_hand_body"):
            raise ValueError("Use priority='balanced' or 'object_hand_body'.")
        ordered = priority == "object_hand_body"
        if ordered and (interactions != "v4" or object_motion == "adaptive"):
            raise ValueError(
                "Use priority='object_hand_body' with interactions='v4' and source or bounded object motion."
            )
        if object_motion not in ("adaptive", "source", "bounded"):
            raise ValueError("Use object_motion='adaptive', 'source' or 'bounded'.")
        if not math.isfinite(max_object_shift) or max_object_shift < 0:
            raise ValueError("Use a finite, nonnegative max_object_shift in metres.")
        if object_motion == "bounded" and interactions != "v4":
            raise ValueError("Use interactions='v4' for bounded object motion.")
        if grasp_approach is None:
            # Explicit lower tiers retain their original scope.
            grasp_approach = (
                whole_body_refinement is None
                and persistent_grasps is None
                and _has_hands(self.rig.floating, self.rig.names)
                and _default_grasp_approach(priority, object_motion, moving_count, acceleration, contact_stability)
            )
        persistent_grasps = persistent_grasps or grasp_approach
        whole_body_refinement = whole_body_refinement or persistent_grasps
        if whole_body_refinement and moving_prop and (not ordered or acceleration <= 0 or contact_stability <= 0):
            raise ValueError(
                "whole_body_refinement requires ordered grasps and positive acceleration and contact_stability."
            )
        prescribed = object_motion in ("source", "bounded")
        if repair_passes is None:
            repair_passes = (
                _default_passes(priority, clips[0].fps, keyframe_stride, acceleration) if moving_prop and clips else 1
            )
        if type(scale_object_motion) is not bool and scale_object_motion not in ("reach", "optimize"):
            raise ValueError("scale_object_motion must be True, False, 'reach' or 'optimize'.")
        if scale_object_motion in ("reach", "optimize") and moving_prop:
            joints = ("left_shoulder", "right_shoulder", "left_wrist", "right_wrist")
            if (
                self.arm_span is None
                or any(n not in h.joint_names for h in clips for n in joints)
                or any(not any(n.startswith(s) for n in self.link_names) for s in ("l_", "r_"))
            ):
                raise ValueError("Reach scaling needs a floating rig and left and right shoulder and wrist landmarks.")
            if scale_object_motion == "optimize" and (
                self.scale_arms is None
                or any(s + "_elbow" not in h.joint_names for h in clips for s in ("left", "right"))
            ):
                raise ValueError("Optimized scaling requires two calibrated arms, elbows and hand surface patches.")
        if (
            scale_object_motion
            and moving_prop
            and (not prescribed or not self.rig.floating or floor is None or not math.isfinite(floor))
        ):
            raise ValueError(
                "scale_object_motion requires a floating rig, a finite floor and source or bounded motion."
            )
        if preserve_pickup and moving_prop and not prescribed:
            raise ValueError("Use preserve_pickup with source or bounded object motion.")
        if fit_tool_height and (not prescribed or floor is None or repair_passes != 2):
            raise ValueError("Use fit_tool_height with source or bounded motion, a floor and repair_passes=2.")
        if prescribed and objects:
            table = objects.get("table")
            on_table = table is not None and table[2]
            for name, (_, _, fixed) in objects.items():
                needed = (not fixed and (floor is not None or on_table)) or (name == "table" and on_table)
                if needed and (not object_meshes or len(object_meshes.get(name, ())) != len(clips)):
                    raise ValueError(f"Provide one local mesh per clip in object_meshes for {name!r}.")
        if type(repair_passes) is not int or repair_passes not in (1, 2):
            raise ValueError("repair_passes must be 1 or 2.")
        if repair_passes == 2 and interactions != "v4":
            raise ValueError("Use interactions='v4' for two repair passes.")
        if batch_mode is None:
            batch_mode = "stable" if interactions == "v4" else "packed"
        if batch_mode not in ("stable", "packed"):
            raise ValueError("Use batch_mode='stable' or 'packed'.")
        if cuda_graphs is None:
            cuda_graphs = interactions == "v4" and self.rig.dtype == torch.float32
        if batch_mode == "stable" and len(clips) > 1:
            if any(not h.num_frames or h.fps != clips[0].fps for h in clips):
                raise ValueError("Supply nonempty clips with a common fps.")
            width = max(h.num_frames for h in clips)
            for name, (poses, _, _) in (objects or {}).items():
                self.solver._check(poses, (len(clips), width, 7), name)
            results = []
            for i, h in enumerate(clips):
                tracks = {
                    k: (
                        poses[i : i + 1, : h.num_frames].contiguous(),
                        field.for_clip(i, len(clips)) if field is not None else None,
                        fixed,
                    )
                    for k, (poses, field, fixed) in (objects or {}).items()
                }
                results.append(
                    self.retarget(
                        [h],
                        tracks,
                        floor=floor,
                        acceleration=acceleration,
                        iterations=iterations,
                        refinement=refinement,
                        self_collision=self_collision,
                        adapt_lift=adapt_lift,
                        fit_tool_height=fit_tool_height,
                        scale_object_motion=scale_object_motion,
                        preserve_pickup=preserve_pickup,
                        object_motion=object_motion,
                        priority=priority,
                        smooth_grasps=smooth_grasps,
                        whole_body_refinement=whole_body_refinement,
                        persistent_grasps=persistent_grasps,
                        grasp_approach=grasp_approach,
                        max_object_shift=max_object_shift,
                        object_meshes={k: [v[i]] for k, v in object_meshes.items()} if object_meshes else None,
                        clearance=clearance,
                        contact_stability=contact_stability,
                        steady_grip=steady_grip,
                        interactions=interactions,
                        cuda_graphs=cuda_graphs,
                        batch_mode="packed",
                        keyframe_stride=keyframe_stride,
                        repair_passes=repair_passes,
                    )
                )
            return _stack_results(results, width)
        maps = [self] * len(clips) if _maps is None else _maps
        goal, raw, q, valid = self.encode_batch(clips, _maps=_maps, _width=_width)
        fps = clips[0].fps
        if interactions not in ("v2", "graph", "v4"):
            raise ValueError("Expected interactions='v2', 'graph' or 'v4'.")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Use a positive finite fps.")
        if keyframe_stride is None:
            keyframe_stride = max(1, round(fps / 7.5)) if interactions == "v4" and acceleration else 1
        if type(keyframe_stride) is not int or keyframe_stride < 1:
            raise ValueError("Use a positive integer keyframe_stride.")
        if keyframe_stride > 1 and interactions != "v4":
            raise ValueError("Use interactions='v4' to enable keyframe_stride > 1.")
        if valid.shape[1] <= 2:
            keyframe_stride = 1
        if keyframe_stride == 1 and repair_passes == 2 and valid.shape[1] > 2:
            raise ValueError("Two repair passes require the v4 knot solver. Use keyframe_stride > 1.")
        if iterations is None:
            iterations = 14 if keyframe_stride > 1 else 24
        if refinement is None:
            refinement = 20 if keyframe_stride > 1 else 26
        # Validate each track once, before graph and support queries.
        for name, (poses, _, _) in (objects or {}).items():
            self.solver._check(poses, (*valid.shape, 7), name)
        graphs = {}
        boost = None
        if interactions in ("graph", "v4"):
            from eden.extensions.retargeting.surface.graph import adapt, build

            for name, (poses, field, fixed) in (objects or {}).items():
                if fixed or field is None:
                    continue
                graph = build(self, clips, poses, field, valid, clearance, maps=_maps)
                if graph is not None:
                    graphs[name] = graph
            if graphs:
                boost = torch.stack([g.active for g in graphs.values()]).any(0)
        panels = {}
        if interactions == "v4" and keyframe_stride > 1:
            for name, (_, field, fixed) in (objects or {}).items():
                if not fixed and field is not None:
                    panels[name] = field.broad_surface().expand(len(clips))
            if panels:
                wide = torch.stack(list(panels.values())).any(0).to(q)
                boost = 0.5 * wide if boost is None else boost.to(q) + 0.5 * wide * (1 + boost.to(q))
        # Standalone body tracking has no prop or finger anchors. Match
        # segment rotations explicitly, with stronger damping to compensate
        # for the added angular stiffness. Knot interpolation already filters
        # high frequencies. Preserve the caller's unregularized mode.
        body_frame = None if objects else self._body_frame(clips, maps, valid.shape[1])
        if body_frame is not None:
            acceleration *= 7 if keyframe_stride > 1 else 14
        smoother = TemporalFilter(valid, q.dtype, fps, acceleration, boost=boost) if acceleration else None
        # Start away from the straight-knee singularity on the two humanoid rigs.
        for name, val in [("knee", 0.5), ("hip_pitch", -0.25), ("ankle_pitch", -0.25), ("shoulder_pitch", -0.35)]:
            for side in ("left", "right"):
                joint = f"{side}_{name}_joint"
                if joint in self.rig.joints:
                    q[..., self.rig.offset + self.rig.joints.index(joint)] = val
        for side in ("left", "right"):
            name = side + "_elbow_joint"
            if name not in self.rig.joints or any(
                side + "_" + part not in clips[0].joint_names for part in ("shoulder", "elbow", "wrist")
            ):
                continue
            ids = [clips[0].joint_index(side + "_" + n) for n in ("shoulder", "elbow", "wrist")]
            pts = [self.rig.tensor(h.joint_pos[:, ids]) for h in clips]
            arm = torch.stack([torch.cat((x, x[-1:].expand(valid.shape[1] - len(x), -1, -1))) for x in pts])
            bones = torch.nn.functional.normalize(arm.diff(dim=2), dim=-1)
            angle = (bones[:, :, 0] * bones[:, :, 1]).sum(-1).clamp(-1.0, 1.0).acos()
            q[..., self.rig.offset + self.rig.joints.index(name)] = self.preset.tpose.get(name, 0.0) - angle
        # Wuji's proximal interphalangeal joints follow the angle between
        # adjacent phalanges. Other DOFs still use the full surface fit.
        bends = []
        cols = []
        for side in ("left", "right"):
            for digit in ("index", "middle", "ring", "pinky"):
                joint = side[0] + "_" + digit + ("_finger" if digit != "pinky" else "") + "_pip"
                parts = [side + "_" + digit + str(i) for i in (1, 2, 3)]
                if joint in self.rig.joints and all(n in clips[0].joint_names for n in parts):
                    cols.append(self.rig.joints.index(joint))
                    bends.append([clips[0].joint_index(n) for n in parts])
        finger_pose = None
        if cols:
            hands = [self.rig.tensor(h.joint_pos[:, bends]) for h in clips]
            joints = torch.stack([torch.cat((x, x[-1:].expand(valid.shape[1] - len(x), -1, -1, -1))) for x in hands])
            axes = torch.nn.functional.normalize(joints.diff(dim=-2), dim=-1)
            angle = (axes[..., 0, :] * axes[..., 1, :]).sum(-1).clamp(-1.0, 1.0).acos()
            # Missing segments may be encoded as coincident joints. Do not infer
            # a right angle from a zero-length phalanx.
            angle = torch.where(axes.square().sum(-1).amin(-1) > 0.5, angle, 0.0)
            if smoother is not None:
                angle = smoother.apply(angle)
            cols = self.rig.index(cols)
            q[..., self.rig.offset + cols] = angle
            finger_pose = (cols, angle)
        support = None
        if floor is not None:
            feet = [i for i, n in enumerate(self.link_names) if n.endswith("_ankle_roll_link")]
            if feet and self.rig.floating:
                # Match the feet to the ground independently of the difference in leg lengths.
                delta = raw[:, :, feet, ..., 2].amin((-1, -2)) - goal.points[:, :, feet, ..., 2].amin((-1, -2))
                if smoother is not None:
                    delta = smoother.apply(delta).squeeze(-1)
                q[..., 2] += delta
                goal.points[..., 2] += delta[..., None, None]
            support = stance(self, goal, raw, valid, fps, floor, weight=40.0)
        pairs = opposition(self, raw, valid, compact=_maps is not None)
        wrists = None
        if body_frame is not None or (repair_passes == 2 and self.rig.floating):
            from eden.extensions.retargeting.surface.contact import body_landmarks

            if objects:
                wrists = body_landmarks(self, clips, valid, None, wrists_only=True)
            else:
                tracked = body_landmarks(self, clips, valid, pairs)
                if tracked is not pairs and body_frame is None:
                    acceleration *= 2.5
                pairs = tracked
        limits = {}
        support_gaps = {}
        height_scale = table_support = None
        motion_scales = {}
        if scale_object_motion and moving_prop:
            from eden.extensions.retargeting.surface.support import reach_scale, tabletop

            height_scale = reach_scale(self, clips)
            if on_table:
                table_support = tabletop(table[0], object_meshes["table"])
        tracks = {}
        for name, (poses, field, fixed) in (objects or {}).items():
            if field is None:
                raise ValueError("SurfaceMap.retarget needs a distance field for each object.")
            if fixed:
                empty = Anchors(
                    self.rig.index([]), raw.new_empty((*valid.shape, 0, 3)), raw.new_empty((*valid.shape, 0))
                )
                tracks[name] = ObjectTrack(poses, empty, field=field)
                if prescribed and name == "table" and object_meshes:
                    from eden.extensions.retargeting.surface.support import above_table

                    tracks[name].tabletop = above_table(poses, object_meshes[name], raw, valid, fps)
            else:
                obj = tracks[name] = grasp(
                    self,
                    raw,
                    poses,
                    field,
                    valid,
                    weight=10.0,
                    reduce=keyframe_stride > 1,
                    prior=18.0,
                    budget=self.contact_budget if interactions == "v4" else None,
                )
                if name in panels:
                    # Seed on the demonstrated side of a broad, thin object.
                    # Dense polish uses measured distances, never this offset.
                    _, axis = field.query(obj.anchors.target)
                    bias = 0.008 + _standoff
                    if repair_passes == 2:
                        # A panel spanning the wrist or a knuckle can trap the
                        # whole hand. Keep the original distal grip targets.
                        palm = self.rig.tensor(
                            [float("wrist" in n or ("proximal" in n and "abd" in n)) for n in self.link_names]
                        )
                        bias = bias + 0.016 * palm[obj.anchors.sample // self.solver.k][None, None, :, None]
                    obj.anchors.target += axis * (bias * panels[name][:, None, None, None].to(q))
                if prescribed:
                    from eden.extensions.retargeting.surface.contact import hand_frame
                    from eden.extensions.retargeting.surface.support import supported_poses

                    obj.prescribed = True
                    obj.hand_frame = hand_frame(self, raw, poses, obj.anchors)

                    motion_scale = height_scale
                    if motion_scale is not None:
                        from eden.extensions.retargeting.surface.support import adaptive_scale, scale_motion

                        prepared = None
                        if scale_object_motion == "optimize":
                            from eden.extensions.retargeting.surface.selection import select_scale
                            from eden.extensions.retargeting.surface.support import motion_pivot

                            prepared = motion_pivot(poses, q, floor, valid, object_meshes[name], table_support)
                            motion_scale = select_scale(
                                self,
                                clips,
                                obj,
                                q,
                                valid,
                                height_scale,
                                object_meshes[name],
                                table_support,
                                prepared,
                                raw,
                                goal.points,
                                floor,
                                fit_tool_height=fit_tool_height and sum(not v[2] for v in objects.values()) == 1,
                            )
                        elif scale_object_motion == "reach":
                            motion_scale = adaptive_scale(
                                self, clips, obj, q, valid, height_scale, object_meshes[name], table_support
                            )
                        motion_scales[name] = motion_scale
                        # All grasp and semantic correspondences above are measured
                        # in the original demonstration, before changing the path.
                        obj.poses = scale_motion(
                            poses,
                            q,
                            motion_scale,
                            floor,
                            valid,
                            meshes=object_meshes[name],
                            table=table_support,
                            prepared=prepared,
                        )
                    limited_lift = None
                    if adapt_lift and name in graphs:
                        limited_lift = adapt(self, graphs[name], goal, obj, smoother, clips, valid=valid)
                    if fit_tool_height and self.tool_reach is not None and sum(not v[2] for v in objects.values()) == 1:
                        from eden.extensions.retargeting.surface.swing import fit_height

                        obj.poses = fit_height(self.solver, obj, valid, fps, floor, self.tool_reach)
                    obj.poses, gap = supported_poses(
                        name,
                        objects,
                        object_meshes,
                        floor,
                        valid,
                        fps,
                        obj.poses,
                        scale=motion_scale,
                        adaptive=motion_scale is not None,
                        preserve_pickup=preserve_pickup,
                        limited_lift=limited_lift,
                    )
                    support_gaps[name] = gap
                    if object_motion == "bounded" and max_object_shift > 0:
                        from eden.extensions.retargeting.surface.adjust import shift_limit

                        limits[name] = shift_limit(gap, obj.anchors.weight, valid, fps, max_object_shift)
                    continue
                if adapt_lift and floor is not None and feet and self.rig.floating:
                    heights = [
                        float(m.template["rest_joint_pos"][m.joints[0], 2] - m.template["rest_vertices"][:, 2].min())
                        for m in maps
                    ]
                    height = heights[0] if _maps is None else self.rig.tensor(heights)[:, None]
                    scale = -self.rest_world[feet, :, 2].amin() / height
                    lift = poses[..., 2] - poses[..., 2].masked_fill(~valid, torch.inf).amin(1, keepdim=True)
                    obj.poses = poses.clone()
                    obj.poses[..., 2] += lift * (scale - 1.0).clamp(-0.28, 0.08)
                    # Reduce horizontal reach as the prop leaves its support.
                    # The nearest support pose is preserved at lift-off and release.
                    airborne = (lift / 0.25).clamp(0.0, 1.0)
                    airborne = airborne.square() * (3.0 - 2.0 * airborne)
                    reach = poses[..., :2] - q[..., :2]
                    extension = ((reach.norm(dim=-1) - 0.50) / 0.20).clamp(0.0, 1.0)
                    obj.poses[..., :2] += (
                        reach * (airborne * extension)[..., None] * (scale - 1.0).clamp(-0.2, 0.0)[..., None]
                    )
                if name in graphs:
                    adapt(self, graphs[name], goal, obj, smoother, clips)
        # Shift hand patches as a group toward the demonstration before enabling
        # collisions. A shorter forearm otherwise puts the hand on the wrong face.
        for side in ("l", "r"):
            ids = [i for i, n in enumerate(self.link_names) if n.startswith(side + "_") and "mount" not in n]
            if not ids or not tracks:
                continue
            palm = raw[:, :, ids].mean((-3, -2))
            proximity = torch.zeros_like(palm[..., :1])
            for name, obj in tracks.items():
                if obj.fixed:
                    continue
                # A scaled target can be far outside the original palm's
                # narrow band. Detect proximity on the demonstrated path.
                path = obj.poses
                if name in motion_scales:
                    path = torch.where(motion_scales[name] < 1, objects[name][0], path)
                local = ((palm - path[..., :3]).unsqueeze(-2) @ quat_to_R(path[..., 3:])).squeeze(-2)
                d = (local - local.clamp(*field_bounds(obj.field, local))).norm(dim=-1, keepdim=True)
                proximity = torch.maximum(proximity, (1.0 - d / 0.23).clamp(0.0, 1.0))
            height = torch.zeros_like(palm)
            reach = torch.zeros_like(palm[..., :1])
            for name, obj in tracks.items():
                if not obj.fixed:
                    change = obj.poses[..., :3] - objects[name][0][..., :3]
                    distance = (palm - objects[name][0][..., :3]).norm(dim=-1, keepdim=True)
                    height = torch.where(1 / (0.05 + distance) > reach, change, height)
                    reach = torch.maximum(reach, 1 / (0.05 + distance))
            shift = ((raw[:, :, ids] - goal.points[:, :, ids]).mean((-3, -2)) + height) * proximity
            if smoother is not None:
                shift = smoother.apply(shift)
            goal.points[:, :, ids] += shift[..., None, None, :] * 0.95
        config = {
            "_body_frame": body_frame,
            "valid": valid,
            "acceleration": acceleration,
            "fps": fps,
            "landmarks": support,
            "resolve_limits": True,
            "cuda_graphs": cuda_graphs,
            "repair_passes": repair_passes,
            "floor": floor,
            "finger_pose": finger_pose,
            "boost": boost,
            "_wrists": wrists,
            # Prescribed motion already couples the whole hand to the
            # demonstrated grip. Keep the semantic graph, without the
            # extra free-prop lock between the face and the wrist.
            "_face_lock": _face_lock and not prescribed,
        }
        fit = {"iterations": iterations, "damping": 0.044, "posture": 0.005, "base_weight": 1.5, "relaxation": 0.85}
        refine = {
            "constraints": (self.contact_budget, self.check_offsets)
            if interactions == "v4" and any(not o.fixed for o in tracks.values())
            else None,
            "iterations": refinement,
            "polish": 11,
            "clearance": clearance,
            "contact_stability": contact_stability,
            "steady_grip": steady_grip,
            "damping": 0.035,
            "posture": 0.007,
            "base_weight": 0.8,
            "relaxation": 0.7,
            "self_collision": self_collision,
        }
        if keyframe_stride > 1:
            from eden.extensions.retargeting.surface.trajectory import TrajectoryGrid

            grid = TrajectoryGrid(self.rig, [h.num_frames for h in clips], keyframe_stride, width=valid.shape[1])
            result = grid.solve(
                self.solver,
                goal,
                q,
                tracks,
                graphs,
                pairs,
                config,
                fit,
                refine,
                seed_clearance=_seed_clearance,
                wrists=self.wrist_branches if acceleration and moving_prop else None,
            )
        else:
            first = self.solver.retarget_motion(goal, q, **fit, **config)
            result = self.solver.retarget_motion(
                goal, first.qpos, objects=tracks, graphs=graphs, pairs=pairs, **refine, **config
            )
            result.failed |= first.failed
        if limits:
            from eden.extensions.retargeting.surface.adjust import adjust

            if _before_adjust is not None:
                _before_adjust(result)
                result = replace(result, object_poses=result.object_poses.copy())
            adjust(self, result, tracks, graphs, limits, fps)
        stroke = None
        if prescribed and repair_passes == 2:
            moving = [name for name, obj in tracks.items() if not obj.fixed]
            if len(moving) == 1:
                from eden.extensions.retargeting.surface.swing import follow_tool, stroke_grasp

                name = moving[0]
                stroke = stroke_grasp(self.solver, tracks[name], valid, fps)
            if stroke is not None:
                guards = torch.cat((self.solver.collision_offsets, self.check_offsets), 1)
                poses = {k: pose.flatten(0, 1) for k, pose in result.object_poses.items()}
                before = result.qpos.flatten(0, 1)
                limit = limits.get(name)
                if limit is not None and name in graphs:
                    limit = limit * (1 - 0.7 * graphs[name].strength[..., 0])
                fitted, checked = follow_tool(
                    self.solver,
                    before,
                    poses[name],
                    tracks[name],
                    valid,
                    fps,
                    guards,
                    result.checked_depth_m,
                    support_gaps[name],
                    stroke=stroke,
                    limit=limit,
                    cuda_graphs=cuda_graphs and persistent_grasps,
                )
                if fitted is not before:
                    result = self.solver._evaluate(
                        fitted,
                        goal,
                        tracks,
                        poses,
                        valid,
                        result.failed,
                        result.pair_overflow,
                        checked,
                        result.repaired,
                    )
        if ordered and result.checked_depth_m is not None:
            from eden.extensions.retargeting.surface.priority import prioritize_grasps

            result = prioritize_grasps(
                self,
                result,
                tracks,
                goal,
                fps,
                floor,
                self_collision,
                cuda_graphs=cuda_graphs,
                smooth=smooth_grasps and acceleration > 0,
            )
            if whole_body_refinement:
                from eden.extensions.retargeting.surface.whole_body import refine_contacts

                # Rank retry branches on their original source trajectories.
                if not limits and _before_adjust is not None:
                    _before_adjust(result)
                result = refine_contacts(
                    self,
                    result,
                    tracks,
                    goal,
                    fps,
                    floor,
                    self_collision,
                    persistent=persistent_grasps,
                    approach=grasp_approach,
                    before_balance=_before_balance,
                    arm_targets=(clips, wrists) if grasp_approach and wrists is not None else None,
                    cuda_graphs=cuda_graphs and persistent_grasps,
                    support=next(iter(support_gaps.values())) if len(support_gaps) == 1 else None,
                    tool=(stroke, support_gaps[moving[0]]) if persistent_grasps and stroke is not None else None,
                )
        return result

    def _paths(self):
        # Each column contributes the bone offset rotated by its parent.
        paths = np.zeros((len(self.parent), len(self.parent)))
        for i in self.order[1:]:
            paths[i] = paths[self.parent[i]]
            paths[i, i] = 1
        return paths

    def _encode_device(self, human):
        from eden.extensions.retargeting.surface.rig import mv

        tx = self.rig.tensor
        h = tx(human.joint_pos[:, self.joints])
        D = tx(human.joint_rot[:, self.joints]) @ tx(human.rest_joint_rot[self.joints]).mT
        bones = mv(D.index_select(1, self._parents), self._bones)
        p = (h[:, :1] if self.rig.floating else tx(self.rest_p[0])) + self.path @ bones
        tri = tx(human.vertices)[:, self.triangles]
        raw = (tri * self.barycentric[..., None]).sum(-2)
        n = torch.nn.functional.normalize(
            torch.linalg.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :]), dim=-1
        )
        idx = self._anchors
        rot = D.index_select(1, idx).mT
        y = (p - h).index_select(1, idx).unsqueeze(2) + raw + self._offset @ rot
        n = torch.nn.functional.normalize(n + self._normal_offset @ rot, dim=-1)
        seed = h.new_zeros(len(h), self.rig.nq)
        if self.rig.floating:
            seed[:, :3] = p[:, 0]
            seed[:, 3:7] = R_to_quat(D[:, 0] @ self._root_rotation)
        return Targets(y[None], n[None]), raw[None], seed[None]

    def encode(self, human: HumanSurfaceMotion):
        """Return (targets, raw matched source samples, root seed). Each has a clip axis of size one."""
        for key, value in self.template.items():
            if not np.array_equal(getattr(human, key), value):
                raise ValueError(f"Source {key} changed. Recalibrate SurfaceMap for this template.")
        if self.rig.device.type == "cuda":
            return self._encode_device(human)
        h = human.joint_pos[:, self.joints]
        D = human.joint_rot[:, self.joints] @ human.rest_joint_rot[self.joints].swapaxes(-1, -2)
        p = np.empty_like(h, dtype=np.float64)
        p[:, 0] = h[:, 0] if self.rig.floating else self.rest_p[0]
        for i in self.order[1:]:
            parent = self.parent[i]
            p[:, i] = p[:, parent] + D[:, parent] @ (self.rest_p[i] - self.rest_p[parent])
        tri = human.vertices[:, self.corners].astype(np.float64)
        raw = np.einsum("tlknc,lkn->tlkc", tri, self.bary)
        n = np.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :])
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        rot = D[:, self.anchor].swapaxes(-1, -2)
        y = p[:, self.anchor, None] + raw - h[:, self.anchor, None] + self.delta @ rot
        n += self.normal_delta @ rot
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        seed = np.zeros((len(h), self.rig.nq))
        if self.rig.floating:
            seed[:, :3] = p[:, 0]
            seed[:, 3:7] = R_to_quat(D[:, 0] @ self.rest_R[0])
        tx = self.rig.tensor
        return Targets(tx(y[None]), tx(n[None])), tx(raw[None]), tx(seed[None])

    def encode_batch(self, clips, *, _maps=None, _width=None):
        """Pack human clips with a shared template and fps. Repeat the last sample for finite padding."""
        if not clips or any(not c.num_frames or c.fps != clips[0].fps for c in clips):
            raise ValueError("Supply nonempty clips with a common fps.")
        lengths = [c.num_frames for c in clips]
        width = _width or max(lengths)
        maps = [self] * len(clips) if _maps is None else _maps
        items = []
        for i, (m, c) in enumerate(zip(maps, clips, strict=True)):
            # Empty tile lanes repeat the previous clip. Reuse its encoded
            # tensors until pack() copies each lane into independent storage.
            repeat = i > 0 and c is clips[i - 1] and m is maps[i - 1]
            if repeat:
                items.append(items[-1])
            elif _maps is not None and m.rig.device.type == "cuda":
                # Mixed scheduling already matched each map by a digest of
                # every template buffer. Avoid scanning the full skin matrix
                # again on the solver thread before submitting the GPU work.
                items.append(m._encode_device(c))
            else:
                items.append(m.encode(c))

        def pack(tensors):
            return torch.cat(
                [
                    x
                    if x.shape[1] == width
                    else torch.cat((x, x[:, -1:].expand(-1, width - x.shape[1], *x.shape[2:])), 1)
                    for x in tensors
                ],
                0,
            )

        goal = Targets(pack(t.points for t, _, _ in items), pack(t.normals for t, _, _ in items))
        from eden.extensions.retargeting.surface.temporal import _register_prefix

        valid = torch.arange(width, device=self.rig.device)[None, :] < self.rig.index(lengths)[:, None]
        _register_prefix(valid, lengths)
        return goal, pack(r for _, r, _ in items), pack(q for _, _, q in items), valid


def box_track(raw, poses, half_extents, *, fixed=True, threshold=0.008, weight=0.5):
    """Infer nearest-face anchors from a demonstrated box and matched *source* positions.

    Keep the same material sample through time. A rolling or sliding contact follows the
    demonstrated local witness. For hand-labelled sticks, supply constant Anchors instead.
    """
    if threshold <= 0 or weight < 0 or (half_extents <= 0).any():
        raise ValueError("Provide positive box dimensions and threshold, and nonnegative weight.")
    local = (raw.flatten(2, 3) - poses[:, :, None, :3]) @ quat_to_R(poses[..., 3:])
    delta = local.abs() - half_extents
    outside = delta.clamp_min(0).norm(dim=-1)
    inside, axis = delta.max(dim=-1, keepdim=True)
    signed = outside + inside.squeeze(-1).clamp_max(0)
    nearest = local.clamp(-half_extents, half_extents)
    face = nearest.gather(-1, axis)
    face = torch.where(face < 0, -1.0, 1.0).to(local) * half_extents[axis]
    nearest = torch.where(inside < 0, nearest.scatter(-1, axis, face), nearest)
    w = weight * (1 - signed.abs() / threshold).clamp_min(0).square()
    keep = torch.nonzero((w > 0).any(dim=(0, 1))).flatten()
    return ObjectTrack(
        poses, Anchors(keep, nearest.index_select(2, keep), w.index_select(2, keep)), fixed, half_extents=half_extents
    )


def mesh_track(raw, poses, field, *, fixed=True, threshold=0.008, weight=0.5):
    """Object-local anchors from the source surfaces and an ObjectField of the demonstrated mesh."""
    if threshold <= 0 or weight < 0:
        raise ValueError("Use a positive contact threshold and nonnegative weight.")
    local = (raw.flatten(2, 3) - poses[:, :, None, :3]) @ quat_to_R(poses[..., 3:])
    d, normal = field.query(local)
    w = weight * (1 - d.abs() / threshold).clamp_min(0).square()
    nearest = local - torch.where(d.isfinite(), d, 0.0)[..., None] * normal
    keep = torch.nonzero((w > 0).any(dim=(0, 1))).flatten()
    return ObjectTrack(poses, Anchors(keep, nearest.index_select(2, keep), w.index_select(2, keep)), fixed, field=field)


def wuji_hand_preset(side: str, entity_name="robot"):
    """A wrist-rooted Wuji hand for a registered SMPL-X or equivalently named hand surface."""
    from eden.extensions.retargeting.common.presets import G1_WUJI

    if side not in ("left", "right"):
        raise ValueError(f"Expected side 'left' or 'right', got {side!r}.")
    prefix = side[0] + "_"
    groups = tuple((h, r) for h, r in G1_WUJI.correspondences if all(n.startswith(prefix) for n in r))
    root = side + "_wrist"
    style = {prefix + "wrist": root}
    style.update({link_name: j for link_name, j in G1_WUJI.style_links.items() if link_name.startswith(prefix)})
    return RigPreset((entity_name,), {}, groups, style, root, joint_limits=G1_WUJI.joint_limits)

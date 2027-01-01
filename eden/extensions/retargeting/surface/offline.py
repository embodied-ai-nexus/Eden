"""Bounded offline scheduling for source clips and their object tracks."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import fields

import numpy as np
import torch

from eden.extensions.retargeting.surface.field import ObjectField
from eden.extensions.retargeting.surface.mapping import SurfaceMap, _default_passes, _has_hands, _object_policy
from eden.extensions.retargeting.surface.solver import BatchResult
from eden.extensions.retargeting.surface.temporal import _reuse_filters


def _template_key(human):
    key = hashlib.sha256()
    for k in ("joint_names", "faces", "rest_vertices", "rest_joint_pos", "rest_joint_rot", "skin_weights"):
        data = np.ascontiguousarray(getattr(human, k))
        key.update(repr((data.shape, data.dtype.str)).encode())
        key.update(data)
    return key.digest()


def _time_bucket(frames):
    """Keep temporal systems independent of neighbors, including singleton tails."""
    # Short snippets need small buckets. Longer motion can afford up to
    # 29 padding frames without fragmenting the CUDA replay cache.
    if frames <= 10:
        return frames
    step = 5 if frames <= 30 else 15 if frames <= 60 else 30
    return (frames + step - 1) // step * step


def _tile_size(frames):
    """One solver shape per duration, with a smaller clip axis for long motions."""
    return min(6, max(1, 1024 // _time_bucket(frames)))


def _trim(batch, row, length):
    def take(x):
        if isinstance(x, dict):
            return {k: take(v) for k, v in x.items()}
        if x is None:
            return None
        return (x[row : row + 1] if x.ndim == 1 else x[row : row + 1, :length]).clone()

    return BatchResult(**{f.name: take(getattr(batch, f.name)) for f in fields(BatchResult)})


def _prefer_retry(old, trial, prop, offset):
    """Select one complete clip. No cut between IK branches inside a gesture."""
    from eden.extensions.retargeting.surface.constraints import _motion_safe
    from eden.utils.geom import quat_to_R

    before, after = old.checked_depth_m, trial.checked_depth_m

    # A thin shell can saturate both peaks near the medial axis. Allow
    # sub-voxel noise only when the integrated violation clearly decreases.
    def loss(depth):
        return (depth - 0.003).clamp_min(0).square().sum()

    better = (loss(after) < 0.9 * loss(before)) & (after.amax() <= before.amax() + 0.0004)
    for threshold in (0.005, 0.010):
        better &= (after > threshold).sum() <= (before > threshold).sum()
    better &= ~(trial.failed | trial.pair_overflow).any()
    better &= trial.position_rmse_m.mean() <= old.position_rmse_m.mean() + 0.004
    better &= _motion_safe(old.qpos[..., offset:], trial.qpos[..., offset:], old.valid, step_slack=0.012).all()

    # Check both translation and rotation against the demonstrated motion.
    # Tracking three off-axis points also detects a stationary tool whose
    # handle was supposed to pivot about the wrist.
    def velocity(pose):
        points = pose[..., None, :3] + 0.10 * quat_to_R(pose[..., 3:]).mT
        return points.diff(dim=1)

    source = velocity(before.new_tensor(prop.poses)[None])

    def drift(result):
        return (velocity(result.object_poses[prop.name]) - source).square().mean().sqrt()

    return better & (drift(trial) <= drift(old) + 0.001)


def _prefer_severe_retry(old, trial, prop, offset):
    """A different arm path must also improve the final, adjusted motion."""
    before, after = old.checked_depth_m, trial.checked_depth_m
    better = (after > 0.020).sum() < (before > 0.020).sum()
    better &= after.amax() < before.amax() - 0.005
    displacement = trial.object_poses[prop.name][..., :3] - old.object_poses[prop.name][..., :3]
    better &= displacement.norm(dim=-1).amax() <= 0.001
    return better & _prefer_retry(old, trial, prop, offset)


def _retry_contacts(mapping, field, prop, result, fingers):
    """Measure travel of the same finger vertex between adjacent prop poses."""
    from eden.extensions.retargeting.surface.priority import _travel, _witnesses
    from eden.extensions.retargeting.surface.rig import mv
    from eden.utils.geom import quat_to_R

    q = result.qpos[0]
    solver = mapping.solver
    pose = result.object_poses[prop.name][0]
    p, rotation = solver.rig.fk(q, fused=True)
    rot = rotation.index_select(1, solver.links)
    centers = p.index_select(1, solver.links) + mv(rot, solver.center)
    guards = torch.cat((solver.collision_offsets, mapping.check_offsets), 1)
    depth, index, _ = _witnesses(centers, rot, guards, pose, field)
    witness = guards[torch.arange(len(solver.links), device=q.device), index]
    frame = quat_to_R(pose[:, 3:])
    local = (centers - pose[:, None, :3]) @ frame
    orientation = frame.mT[:, None] @ rot
    travel = _travel(local[None], orientation[None], witness[None])[0].norm(dim=-1)
    contact = (depth >= -0.020) & result.valid[0, :, None]
    hands = (contact[:, None] & fingers).any(-1)
    return travel, contact[1:] & contact[:-1] & fingers.any(0), hands


def _grip_improves(before, after):
    """Compare a shared contact sample and disallow dropping a whole hand."""
    travel, pairs, hands = before
    updated, other, held = after
    common = pairs & other
    typical = travel.masked_fill(~common, torch.nan).nanmedian()
    candidate = updated.masked_fill(~common, torch.nan).nanmedian()
    keep = (common.sum() >= 8) & (candidate < 0.97 * typical)
    return keep & ~(hands & ~held).any() & (other.sum() >= 0.98 * pairs.sum())


def _prefer_grip_retry(old, trial, prop, mapping, field):
    from eden.extensions.retargeting.surface.constraints import _motion_safe

    before, after = old.checked_depth_m, trial.checked_depth_m
    # For a wall crossing, the peak can saturate at half the thickness.
    # Require a shorter crossing or a shallower peak with no severe events.
    better = (after > 0.020).sum() < (before > 0.020).sum()
    better |= (after.amax() < 0.020) & (after.amax() < before.amax() - 0.002)
    displacement = trial.object_poses[prop.name][..., :3] - old.object_poses[prop.name][..., :3]
    better &= displacement.norm(dim=-1).amax() <= 0.001
    better &= _motion_safe(old.qpos[..., 7:], trial.qpos[..., 7:], old.valid, step_slack=0.0008, check_peak=True).all()
    fingers = mapping.rig.tensor(
        [
            [
                name.startswith(tuple(side + f for f in ("thumb", "index", "middle", "ring", "pinky")))
                for name in mapping.link_names
            ]
            for side in ("l_", "r_")
        ]
    ).bool()
    contacts = [_retry_contacts(mapping, field, prop, result, fingers) for result in (old, trial)]
    return better & _grip_improves(*contacts) & _prefer_retry(old, trial, prop, 7)


class SurfacePipeline:
    """Reuse maps and distance fields across an offline workload on one rig.

    Input items are (HumanSurfaceMotion, sequence of InteractionObject).
    Each result retains its singleton batch dimension. Stream large datasets
    through in bounded lists to cap source and output storage.
    """

    def __init__(
        self,
        kin,
        preset,
        *,
        device=None,
        dtype=torch.float32,
        samples=24,
        cache_dir=None,
        max_templates=4,
        max_fields=16,
    ):
        if any(type(n) is not int or n < 1 for n in (max_templates, max_fields)):
            raise ValueError("Use positive integer cache capacities.")
        self.kin, self.preset = kin, preset
        self.options = {"samples": samples, "device": device, "dtype": dtype}
        self.cache_dir = cache_dir
        self.max_templates, self.max_fields = max_templates, max_fields
        self._maps = OrderedDict()
        self._fields = OrderedDict()

    def clear(self):
        """Release the cached calibrations and object tensors."""
        self._maps.clear()
        self._fields.clear()

    def _mapping(self, template, h):
        if template not in self._maps:
            self._maps[template] = SurfaceMap(self.kin, self.preset, h, **self.options)
            if len(self._maps) > self.max_templates:
                self._maps.popitem(last=False)
        self._maps.move_to_end(template)
        return self._maps[template]

    def _field(self, obj, key, rig):
        resolution = 40 if obj.name == "table" else 80
        ident = (key, resolution)
        if ident not in self._fields:
            self._fields[ident] = ObjectField.from_mesh(obj.mesh, rig, resolution=resolution, cache_dir=self.cache_dir)
            if len(self._fields) > self.max_fields:
                self._fields.popitem(last=False)
        self._fields.move_to_end(ident)
        return self._fields[ident]

    @staticmethod
    def _schedule(items, mode, batch_size):
        def validate(item):
            i, (h, objects) = item
            objects = tuple(objects)
            if not h.num_frames or len({obj.name for obj in objects}) != len(objects):
                raise ValueError(f"Clip {i} needs frames and distinct object names.")
            for obj in objects:
                if obj.demo_mesh is not None or obj.weight != 1.0:
                    raise ValueError(f"Clip {i} object {obj.name!r} requires direct geometry and unit weight.")
                if obj.poses.shape != (h.num_frames, 7):
                    raise ValueError(f"Clip {i} object {obj.name!r} needs {h.num_frames} xyz+wxyz frames.")
            return i, h, objects, None, None

        def describe(record):
            i, h, objects, _, _ = record
            signature = [(obj.name, obj.fixed, ObjectField.mesh_key(obj.mesh)) for obj in objects]
            return i, h, objects, _template_key(h), signature

        records = map(validate, enumerate(items))
        if mode == "mixed" and hasattr(items, "__len__") and len(items) >= 12:
            # Mixed tiles depend only on layout and timing. Hash in tile
            # order so the GPU can start while later inputs are prepared.
            tiles = list(SurfacePipeline._tiles(records, mode, batch_size))
            with ThreadPoolExecutor(max_workers=4) as pool:
                ready = pool.map(describe, (record for tile in tiles for record in tile))
                for tile in tiles:
                    yield [next(ready) for _ in tile]
        else:
            yield from SurfacePipeline._tiles(map(describe, records), mode, batch_size)

    @staticmethod
    def _tiles(records, mode, batch_size):
        """Tile validated inputs, including collision retries from this same call."""
        groups = {}
        for i, h, objects, template, signature in records:
            if mode == "mixed":
                # Same kinematic layout and grid dimensions, different material
                # correspondences, object names, geometry and world trajectories.
                layout = tuple((o.fixed, o.name == "table") for o in objects)
                group = (tuple(h.joint_names), h.fps, layout, _time_bucket(h.num_frames))
            else:
                group = (template, h.fps, tuple(signature))
            groups.setdefault(group, []).append((i, h, objects, template, signature))
        for jobs in groups.values():
            stride = 1 if mode == "stable" else batch_size
            if mode == "mixed":
                stride = min(stride, _tile_size(jobs[0][1].num_frames))
            jobs.sort(key=lambda x: -x[1].num_frames)
            for start in range(0, len(jobs), stride):
                yield jobs[start : start + stride]

    def _solve_batch(self, batch, mode, interactions, *, risks=None, sources=None, rankings=None, **kwargs):
        maps = [self._mapping(template, h) for _, h, _, template, _ in batch]
        mapping = maps[0]
        mixed = mode == "mixed"
        length = batch[0][1].num_frames
        width = _time_bucket(length) if mixed else length
        jobs = batch
        if mixed:
            # Changing matrix shapes changes the CUDA reduction order. Near
            # competing contacts even a sub-micron shift can select another
            # nonlinear branch. Fill unused lanes without extra calibrations.
            pad = _tile_size(length) - len(batch)
            batch = batch + [batch[-1]] * pad
            maps.extend([maps[-1]] * pad)
        tracks = {}
        for j, (name, fixed, _) in enumerate(batch[0][4]):
            poses = np.empty((len(batch), width, 7))
            grids = []
            for row, (_, h, objects, _, signature) in enumerate(batch):
                poses[row, : h.num_frames] = objects[j].poses
                poses[row, h.num_frames :] = objects[j].poses[-1]
                grids.append(self._field(objects[j], signature[j][2], mapping.rig))
            grid = ObjectField.stack(grids) if mixed else grids[0]
            tracks[name] = mapping.rig.tensor(poses), grid, fixed
        if kwargs.get("object_motion") in ("source", "bounded"):
            kwargs["object_meshes"] = {
                name: [objects[j].mesh for _, _, objects, *_ in batch] for j, name in enumerate(tracks)
            }
        # A small prop translation must not select a different arm or hand
        # trajectory. Score retry eligibility and both IK branches on the
        # same supported path used in source mode.
        original = []
        ranked = []
        # Mixed CUDA tiles are offline fits. Suppress autograd view tracking
        # during the solve, then trim outside the scope for mutable results.
        inference = mixed and mapping.rig.device.type == "cuda"
        with torch.inference_mode() if inference else nullcontext():
            out = mapping.retarget(
                [h for _, h, *_ in batch],
                tracks,
                batch_mode="packed" if mixed or mode == "packed" else "stable",
                interactions=interactions,
                _maps=maps if mixed else None,
                _width=width,
                _before_balance=ranked.append if rankings is not None else None,
                _before_adjust=original.append if sources is not None else None,
                **kwargs,
            )
        ranking = ranked[0] if ranked else out
        reference = original[0] if original else ranking
        if risks is not None and reference.checked_depth_m is not None:
            free = [field for _, field, fixed in tracks.values() if not fixed]
            if len(free) == 1:
                # Carry eligibility with its original lane. The field may
                # already have fallen out of the LRU by the time we retry.
                field = free[0]
                broad = field.broad_surface().expand(len(batch))
                thin = (field.thin_surface_boost() > 0).expand(len(batch))
                flags = torch.stack(
                    (reference.checked_depth_m.amax(1), broad, thin, ranking.checked_depth_m.amax(1)), -1
                )
                risks.extend(zip(jobs, flags[: len(jobs)]))

        def unpack(result, row, h, objects):
            item = (
                result
                if not inference and len(batch) == 1 and h.num_frames == width
                else _trim(result, row, h.num_frames)
            )
            if mixed:
                item.object_poses = {o.name: item.object_poses[key] for o, key in zip(objects, tracks, strict=True)}
            return item

        for row, (i, h, objects, _, _) in enumerate(jobs):
            item = unpack(out, row, h, objects)
            if rankings is not None:
                rankings[i] = unpack(ranking, row, h, objects) if ranked else item
            if sources is not None:
                sources[i] = unpack(reference, row, h, objects) if original else item
            yield i, item

    def _retry_collisions(self, risks, results, size, mode, interactions, kwargs, sources=None, rankings=None):
        """Compact trapped grasps into new tiles, preserving each lane's original timing."""
        if not risks:
            return
        # One readback for the full workload. Do not let a neighboring
        # lane's collision trigger a change to a successful clip.
        flags = torch.stack([f for _, f in risks]).tolist()
        if rankings is None:
            rankings = results
        groups = {}
        full_grasp = kwargs.get("grasp_approach")
        if full_grasp is None:
            full_grasp = (
                kwargs.get("persistent_grasps") is None
                and kwargs.get("whole_body_refinement") is None
                and _has_hands(self.kin.floating, self.kin.link_names)
            )
        for (record, _), (peak, broad, thin, residual) in zip(risks, flags, strict=True):
            _, h, objects, _, _ = record
            if h.num_frames < 4 or peak < 0.005:
                continue
            prop = next(o for o in objects if not o.fixed)
            if broad:
                # Large corrections on an already embedded wrist can send
                # the entire palm through to the opposite side of a panel.
                approach = "embedded" if peak >= 0.020 else "panel"
            elif thin and peak >= 0.008:
                approach = "thin"
            elif full_grasp and peak >= 0.030 and kwargs.get("object_motion") == "bounded":
                # A finger that crosses a solid prop may need a different
                # approach before the first impact. Retry the entire clip.
                approach = "severe"
            elif full_grasp and len(objects) == 1 and peak > 0.020 and kwargs.get("object_motion") == "bounded":
                # For an isolated prop, distinguish a remaining crossing
                # from slip after recovery. Keep the original approach and
                # try a modest increase in acceleration regularization.
                approach = "crossing" if residual > 0.020 else "grip"
            elif (
                kwargs.get("object_motion") not in ("source", "bounded")
                and "jaw" in h.joint_names
                and np.linalg.norm(h.joint_pos[:, h.joint_index("jaw")] - prop.poses[:, :3], axis=-1).min() < 0.20
            ):
                approach = "release"
            else:
                continue
            groups.setdefault(approach, []).append(record)
        for approach, selected in groups.items():
            opts = dict(kwargs)
            if approach != "release":
                # Change the approach for the seed only. Return to the
                # requested clearance for dense fitting.
                margin, palm, damping = {
                    "grip": (0.0, 0.0, 1.125),
                    "crossing": (0.0, 0.0, 74 / 64),
                    "severe": (0.004, 0.012, 2.25),
                    "embedded": (0.002, 0.012, 1.125),
                    "panel": (0.006, 0.024, 1.125),
                    "thin": (0.010, 0.0, 1.25),
                }[approach]
                opts.update(
                    _seed_clearance=kwargs.get("clearance", 0.002) + margin,
                    _standoff=palm,
                    acceleration=kwargs.get("acceleration", 64.0) * damping,
                )
            else:
                # Release only the extra face lock used by adaptive fits.
                # Source mode already uses the demonstrated hand frame.
                opts.update(_face_lock=False)
            # Keep the original input index, template digest and mesh keys.
            # No source buffer changed while selecting the retry branch.
            props = {i: next(o for o in obs if not o.fixed) for i, _, obs, _, _ in selected}
            choices = []
            candidates = {} if approach in ("grip", "crossing", "severe") else None
            trials = {} if sources is not None and approach not in ("grip", "crossing") else None
            for batch in self._tiles(selected, mode, size):
                for record, (i, trial) in zip(
                    batch,
                    self._solve_batch(batch, mode, interactions, sources=trials, rankings=candidates, **opts),
                    strict=True,
                ):
                    if approach in ("grip", "crossing"):
                        _, h, _, template, signature = record
                        mapping = self._mapping(template, h)
                        key = next(key for _, fixed, key in signature if not fixed)
                        field = self._field(props[i], key, mapping.rig)
                        keep = _prefer_grip_retry(rankings[i], candidates[i], props[i], mapping, field)
                        choices.append((i, trial, keep))
                        continue
                    old, new = (sources[i], trials[i]) if sources is not None else (results[i], trial)
                    keep = _prefer_retry(old, new, props[i], self.kin.n_base_q)
                    if approach == "severe":
                        keep &= _prefer_severe_retry(rankings[i], candidates[i], props[i], self.kin.n_base_q)
                    choices.append((i, trial, keep))
            for (i, trial, _), keep in zip(choices, torch.stack([x[2] for x in choices]).tolist(), strict=True):
                if keep:
                    results[i] = trial

    @torch.no_grad()
    @_reuse_filters()
    def retarget_many(self, items, *, batch_size=4, batch_mode="stable", interactions="v4", **kwargs):
        """Retarget a bounded list of loaded clips and return results in input order.

        With movable props, floating rigs with two Wuji hands default to
        object_hand_body priority, bounded motion and two passes for knot fits.
        Set scale_object_motion=True to scale a prescribed reach per source
        template, "reach" to limit the change to demanding grasps, or
        "optimize" to select one factor per object with subsampled arm IK.
        Only moving objects on smaller robots are adjusted.
        Use priority="balanced" for the previous v4 fit, or
        object_motion="adaptive" to fit jointly.

        Stable solves each clip at native length. Packed groups identical templates
        and objects. Mixed also batches different subjects and meshes with matching
        joint order, fps and object roles, retaining each row's own calibration.
        Mixed uses a fixed tile per duration. batch_size caps the number of
        real jobs in one tile, up to six. Smaller requests still allocate
        the full tile. Packed uses variable shapes, which can change contacts.
        """
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if batch_mode not in ("stable", "packed", "mixed"):
            raise ValueError("Use batch_mode='stable', 'packed' or 'mixed'.")
        if batch_mode == "mixed" and interactions != "v4":
            raise ValueError("Use interactions='v4' for mixed-geometry batching.")
        # A mixed workload may include fixed-only or empty scenes. Only the
        # groups with a moving prop need the grasp policy and support meshes.
        _, priority, motion = _object_policy(
            interactions,
            kwargs.get("priority"),
            kwargs.get("object_motion"),
            whole_body=_has_hands(self.kin.floating, self.kin.link_names),
            scale_object_motion=kwargs.get("scale_object_motion", False),
        )
        moving = {**kwargs, "priority": priority, "object_motion": motion}
        results = {}
        risks = []
        rankings = {} if motion == "bounded" else None
        # Keep collision retry selection independent of optional final refinement.
        refine = kwargs.get("whole_body_refinement") or kwargs.get("persistent_grasps") or kwargs.get("grasp_approach")
        sources = {} if motion == "bounded" or refine else None
        for batch in self._schedule(items, batch_mode, batch_size):
            has_prop = any(not obj.fixed for obj in batch[0][2])
            options = moving if has_prop else kwargs
            passes = options.get("repair_passes")
            if passes is None and has_prop:
                passes = _default_passes(
                    priority, batch[0][1].fps, options.get("keyframe_stride"), options.get("acceleration", 64.0)
                )
            retry = has_prop and passes == 2
            results.update(
                self._solve_batch(
                    batch,
                    batch_mode,
                    interactions,
                    risks=risks if retry else None,
                    sources=sources if retry else None,
                    rankings=rankings if retry else None,
                    **options,
                )
            )
        self._retry_collisions(risks, results, batch_size, batch_mode, interactions, moving, sources, rankings)
        return [results[i] for i in range(len(results))]

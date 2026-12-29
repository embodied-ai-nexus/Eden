"""Bounded offline scheduling for source clips and their object tracks."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields

import numpy as np
import torch

from eden.extensions.retargeting.surface.field import ObjectField
from eden.extensions.retargeting.surface.mapping import SurfaceMap
from eden.extensions.retargeting.surface.solver import BatchResult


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
        groups = {}

        def describe(item):
            i, (h, objects) = item
            objects = tuple(objects)
            if not h.num_frames or len({obj.name for obj in objects}) != len(objects):
                raise ValueError(f"Clip {i} needs frames and distinct object names.")
            signature = []
            for obj in objects:
                if obj.demo_mesh is not None or obj.weight != 1.0:
                    raise ValueError(f"Clip {i} object {obj.name!r} requires direct geometry and unit weight.")
                if obj.poses.shape != (h.num_frames, 7):
                    raise ValueError(f"Clip {i} object {obj.name!r} needs {h.num_frames} xyz+wxyz frames.")
                signature.append((obj.name, obj.fixed, ObjectField.mesh_key(obj.mesh)))
            template = _template_key(h)
            return i, h, objects, template, signature

        # Hash independent host buffers in parallel. Keep cache updates and
        # calibration in submission order on the caller's CUDA stream.
        if mode == "mixed" and hasattr(items, "__len__") and len(items) >= 12:
            with ThreadPoolExecutor(max_workers=4) as pool:
                records = list(pool.map(describe, enumerate(items)))
        else:
            records = map(describe, enumerate(items))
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

    def _solve_batch(self, batch, mode, interactions, **kwargs):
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
        out = mapping.retarget(
            [h for _, h, *_ in batch],
            tracks,
            batch_mode="packed" if mixed or mode == "packed" else "stable",
            interactions=interactions,
            _maps=maps if mixed else None,
            _width=width,
            **kwargs,
        )
        for row, (i, h, objects, _, _) in enumerate(jobs):
            item = out if len(batch) == 1 and h.num_frames == width else _trim(out, row, h.num_frames)
            if mixed:
                item.object_poses = {o.name: item.object_poses[key] for o, key in zip(objects, tracks, strict=True)}
            yield i, item

    @torch.no_grad()
    def retarget_many(self, items, *, batch_size=4, batch_mode="stable", interactions="v4", **kwargs):
        """Retarget a bounded list of loaded clips and return results in input order.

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
        results = {}
        for batch in self._schedule(items, batch_mode, batch_size):
            results.update(self._solve_batch(batch, batch_mode, interactions, **kwargs))
        return [results[i] for i in range(len(results))]

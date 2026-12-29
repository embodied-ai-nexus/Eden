"""Bounded offline scheduling for source clips and their object tracks."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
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
        key.update(data.tobytes())
    return key.digest()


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

    @torch.no_grad()
    def retarget_many(self, items, *, batch_size=4, batch_mode="stable", interactions="v4", **kwargs):
        """Group compatible inputs by template, fps and geometry, then by length.

        Stable mode evaluates each clip at its native length. Packed mode
        processes up to batch_size clips simultaneously with last-frame padding.
        Return results in the original input order.
        """
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if batch_mode not in ("stable", "packed"):
            raise ValueError("Use batch_mode='stable' or 'packed'.")
        groups = {}
        for i, (h, objects) in enumerate(items):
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
            group = (_template_key(h), h.fps, tuple(signature))
            groups.setdefault(group, []).append((i, h, objects))
        results = [None] * sum(map(len, groups.values()))
        for (template, _, signature), jobs in groups.items():
            jobs.sort(key=lambda x: -x[1].num_frames)
            if template not in self._maps:
                self._maps[template] = SurfaceMap(self.kin, self.preset, jobs[0][1], **self.options)
                if len(self._maps) > self.max_templates:
                    self._maps.popitem(last=False)
            self._maps.move_to_end(template)
            mapping = self._maps[template]
            grids = []
            for obj, (name, _, key) in zip(jobs[0][2], signature):
                resolution = 40 if name == "table" else 80
                ident = (key, resolution)
                if ident not in self._fields:
                    self._fields[ident] = ObjectField.from_mesh(
                        obj.mesh, mapping.rig, resolution=resolution, cache_dir=self.cache_dir
                    )
                    if len(self._fields) > self.max_fields:
                        self._fields.popitem(last=False)
                self._fields.move_to_end(ident)
                grids.append(self._fields[ident])
            stride = batch_size if batch_mode == "packed" else 1
            for start in range(0, len(jobs), stride):
                batch = jobs[start : start + stride]
                width = batch[0][1].num_frames
                tracks = {}
                for j, (name, fixed, _) in enumerate(signature):
                    poses = np.empty((len(batch), width, 7))
                    for row, (_, h, objects) in enumerate(batch):
                        poses[row, : h.num_frames] = objects[j].poses
                        poses[row, h.num_frames :] = objects[j].poses[-1]
                    tracks[name] = mapping.rig.tensor(poses), grids[j], fixed
                out = mapping.retarget(
                    [h for _, h, _ in batch], tracks, batch_mode=batch_mode, interactions=interactions, **kwargs
                )
                for row, (i, h, _) in enumerate(batch):
                    results[i] = out if len(batch) == 1 else _trim(out, row, h.num_frames)
        return results

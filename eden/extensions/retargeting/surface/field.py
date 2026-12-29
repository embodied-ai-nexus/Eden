"""Object-local signed distance grids, reusable across clips and free-object iterates."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


def field_bounds(field, points):
    """Broadcast shared or per-clip bounds over dense [clip,...,xyz] points."""
    shape = (-1,) + (1,) * (points.ndim - 2) + (3,)
    return field.low.reshape(shape), field.high.reshape(shape)


@dataclass
class ObjectField:
    """Distance and gradient in [4,X,Y,Z], optionally prefixed by the clip axis."""

    grid: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor

    @staticmethod
    def mesh_key(mesh):
        """Identify object-local geometry independently of capture and object name."""
        key = hashlib.sha256()
        for array, dtype in ((mesh.vertices, "<f8"), (mesh.faces, "<i8")):
            data = np.ascontiguousarray(array, dtype=dtype)
            key.update(str(data.shape).encode())
            key.update(data)
        return key.hexdigest()

    @classmethod
    def from_mesh(cls, mesh, rig, *, resolution=80, margin=0.038, voxel=0.004, cache_dir=None):
        """Close open scans and optionally reuse the baked grid across runs and robots."""
        from eden.extensions.retargeting.otretarget.channels import watertight_solid

        if not np.isfinite(voxel) or voxel <= 0:
            raise ValueError("Use a positive finite voxel size for object shells.")
        if cache_dir is not None:
            spec = ("winding-1", cls.mesh_key(mesh), resolution, float(margin), float(voxel), str(rig.dtype))
            folder = Path(cache_dir)
            path = folder / (hashlib.sha256(repr(spec).encode()).hexdigest() + ".npz")
            if path.is_file():
                with np.load(path, allow_pickle=False) as data:
                    return cls(*(rig.tensor(data[k]) for k in ("grid", "low", "high")))
        solid = mesh if mesh.is_volume else watertight_solid(mesh, voxel, cache=False)
        field = cls.bake(solid, rig, resolution=resolution, margin=margin)
        if cache_dir is not None:
            folder.mkdir(parents=True, exist_ok=True)
            # A reader must never see a partial write, even with concurrent workers.
            with TemporaryDirectory(dir=folder) as tmp:
                staging = Path(tmp) / path.name
                np.savez(
                    staging, grid=field.grid.cpu().numpy(), low=field.low.cpu().numpy(), high=field.high.cpu().numpy()
                )
                staging.replace(path)
        return field

    @classmethod
    def bake(cls, mesh, rig, *, resolution=64, margin=0.015):
        """Sample a closed outward-facing mesh once. Use more cells for thin geometry."""
        import igl

        # Marching cubes can leave zero-area triangles where a level set
        # passes through a grid vertex. Discard only those numerical remnants
        # and recheck closure before accepting the signed field.
        if not mesh.is_volume:
            keep = mesh.nondegenerate_faces(height=1e-10)
            if not keep.all():
                mesh = mesh.copy()
                mesh.update_faces(keep)
                mesh.remove_unreferenced_vertices()
        if not mesh.is_volume or resolution < 4 or not np.isfinite(margin) or margin <= 0:
            raise ValueError("Use a closed oriented object volume, resolution >= 4 and a positive margin.")
        lo, hi = mesh.bounds + np.array([[-margin], [margin]])
        axes = [np.linspace(a, b, resolution) for a, b in zip(lo, hi)]
        nodes = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        # A nearest triangle's pseudonormal can point inward on otherwise
        # watertight scans. Keep distance magnitude independent of orientation.
        vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
        faces = np.ascontiguousarray(mesh.faces, dtype=np.int64)
        phi = np.sqrt(igl.point_mesh_squared_distance(nodes, vertices, faces)[0])
        # Outside the mesh bounds the winding number is necessarily zero.
        inside_box = ((nodes >= mesh.bounds[0]) & (nodes <= mesh.bounds[1])).all(1)
        probe = nodes[inside_box]
        if len(probe):
            winding = igl.fast_winding_number(vertices, faces, probe)
            ambiguous = ~np.isfinite(winding) | (np.abs(winding - 0.5) < 0.2)
            if ambiguous.any():
                winding[ambiguous] = np.asarray(igl.winding_number(vertices, faces, probe[ambiguous])).reshape(-1)
            if not np.isfinite(winding).all() or not np.isfinite(phi).all():
                raise ValueError("Nonfinite object distance or winding number. Check mesh scale and degenerate faces.")
            phi[inside_box] *= np.where(winding > 0.5, -1.0, 1.0)
        volume = phi.reshape((resolution,) * 3)
        grid = np.stack([volume, *np.gradient(volume, *axes)])
        return cls(rig.tensor(grid), rig.tensor(lo), rig.tensor(hi))

    @classmethod
    def stack(cls, fields):
        """One grid per clip. Keep the voxel coordinates and bounds independent."""
        if not fields or any(f.grid.ndim != 4 or f.grid.shape != fields[0].grid.shape for f in fields):
            raise ValueError("Stack nonempty, equally sized [4,X,Y,Z] object grids.")
        if any(f.low.shape != (3,) or f.high.shape != (3,) for f in fields):
            raise ValueError("Each field must have a single pair of xyz bounds.")
        return cls(*(torch.stack([getattr(f, key) for f in fields]) for key in ("grid", "low", "high")))

    def broad_surface(self):
        """Detect two large axes and one short axis in the object-local field.

        The bounds include the field margin. This is a conservative shape
        heuristic for panels, not a thickness estimate at the contact site.
        """
        short, middle, _ = (self.high - self.low).sort(dim=-1).values.unbind(-1)
        return (middle > 0.30) & (middle > 1.6 * short)

    def surface_spans(self):
        """Approximate object-local spans without counting padding around the mesh.

        On a baked grid the nearest distance on each boundary plane
        approximates the space from that plane to the surface. Subtract
        the two margins independently along each object-local axis.
        """
        distance = self.grid.select(-4, 0)
        margins = []
        for axis in (-3, -2, -1):
            lo = distance.select(axis, 0).amin((-2, -1))
            hi = distance.select(axis, -1).amin((-2, -1))
            margins.append(lo + hi)
        return self.high - self.low - torch.stack(margins, -1)

    def thin_surface_boost(self):
        """Detect finger-scale thickness."""
        short = self.surface_spans().amin(dim=-1)
        return ((0.030 - short) / 0.006).clamp(0, 1)

    def for_clip(self, row, count):
        """Select one field when a stable batch is split into independent solves."""
        if self.grid.ndim == 4:
            return self
        if self.grid.ndim != 5 or len(self.grid) != count:
            raise ValueError(f"Expected a shared field or {count} grids, one per clip.")
        return ObjectField(self.grid[row], self.low[row], self.high[row])

    def query(self, points, *, clips=None):
        """Query dense clip-major points or explicitly indexed sparse frame rows."""
        if clips is not None and self.grid.ndim == 5:
            # Sparse repair need not have the same number of frames per clip.
            # Do not materialize a full copy of a voxel grid for every frame.
            if (
                clips.shape != points.shape[:1]
                or clips.device != points.device
                or clips.dtype != torch.long
                or (clips < 0).any()
                or (clips >= len(self.grid)).any()
            ):
                raise ValueError("Supply one valid integer grid index per sparse frame.")
            distance = points.new_empty(points.shape[:-1])
            normal = torch.empty_like(points)
            for i, (grid, low, high) in enumerate(zip(self.grid, self.low, self.high, strict=True)):
                rows = clips == i
                if rows.any():
                    distance[rows], normal[rows] = ObjectField(grid, low, high).query(points[rows])
            return distance, normal
        grid = self.grid[None] if self.grid.ndim == 4 else self.grid
        b = len(grid)
        if self.grid.ndim == 5 and points.shape[0] % b:
            raise ValueError("Supply clip-major points with an equal number of frames per grid.")
        x = points.reshape(b, -1, 3)
        lo, hi = self.low.reshape(b, 1, 3), self.high.reshape(b, 1, 3)
        uvw = (x - lo) * 2 / (hi - lo) - 1
        samples = (
            torch.nn.functional.grid_sample(
                grid,
                uvw.flip(-1).view(b, 1, 1, -1, 3),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            .reshape(b, 4, -1)
            .transpose(1, 2)
        )
        d = samples[..., 0].masked_fill(uvw.abs().amax(-1) > 1, torch.inf)
        return d.view(points.shape[:-1]), torch.nn.functional.normalize(samples[..., 1:], dim=-1).reshape_as(points)

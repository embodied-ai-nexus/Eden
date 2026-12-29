"""Object-local signed distance grids, reusable across clips and free-object iterates."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


@dataclass
class ObjectField:
    """Distance then outward gradient in [4,X,Y,Z], with metric bounds in object coordinates."""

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
            key.update(data.tobytes())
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

    def query(self, points):
        """Trilinear distance and gradient. Out-of-grid points cannot be contacts."""
        uvw = (points - self.low) * 2 / (self.high - self.low) - 1
        samples = (
            torch.nn.functional.grid_sample(
                self.grid[None],
                uvw.flip(-1).reshape(1, 1, 1, -1, 3),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            .reshape(4, -1)
            .T.reshape(*points.shape[:-1], 4)
        )
        d = samples[..., 0].masked_fill(uvw.abs().amax(-1) > 1, torch.inf)
        return d, torch.nn.functional.normalize(samples[..., 1:], dim=-1)

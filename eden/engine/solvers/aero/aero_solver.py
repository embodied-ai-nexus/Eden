"""Two-way air projection with the Mochi elastic/contact solve.

An independent immersed-boundary implementation inspired by STRING AERO. The uniform
MAC grid imposes free slip on shells and sampled native links. Split mode corrects
velocities after the predictor. Strong mode iterates on the same backward Euler stage.
"""

from collections import deque

import numpy as np
import torch

from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import exchange


def _mix_load(history, load, delta):
    """Damped Anderson mixing of interface impulses, independently per environment."""
    trial = load + 0.7 * delta
    if history:
        # Minimize the norm of the affine combination of residuals relative
        # to the current iterate. Regularize nearly dependent histories.
        diffs = torch.stack([(d - delta).flatten(1) for d, _ in history], dim=1)
        gram = diffs @ diffs.mT
        scale = gram.diagonal(dim1=1, dim2=2).amax(1).clamp_min(torch.finfo(load.dtype).eps ** 2)
        gram.diagonal(dim1=1, dim2=2).add_(1e-5 * scale[:, None])
        coeff = torch.linalg.solve(gram, diffs @ delta.flatten(1).unsqueeze(2))
        past = torch.stack([(t - trial).flatten(1) for _, t in history], dim=1)
        mixed = trial - (past.mT @ coeff).view_as(trial)
    else:
        mixed = trial
    history.append((delta, trial))
    return mixed


class AeroSolver:
    def __init__(self, options, shells, batch, *, device, dtype):
        if not shells:
            raise ValueError("AERO requires at least one Mochi shell.")
        self.rigid = None
        self.shells = shells
        self.grid = MACGrid(options, batch, device=device, dtype=dtype)
        triangles = []
        masses = []
        offset = 0
        for shell in shells:
            if shell.attachments:
                raise ValueError("AERO does not support rigid attachments. Use set_vertices_fixed for pins.")
            vertices = shell.init_positions
            faces = shell.elems
            a, b, c = vertices[faces].transpose(1, 0, 2)
            areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
            mass = np.zeros(len(vertices))
            triangle_mass = areas * shell.shell_density
            for corner in faces.T:
                np.add.at(mass, corner, triangle_mass / 3)
            if not np.all(mass > 0):
                raise ValueError("AERO needs nondegenerate shells with positive vertex masses.")
            masses.append(mass)
            triangles.append(faces + offset)
            offset += len(vertices)
        self.faces = torch.as_tensor(np.concatenate(triangles), device=device, dtype=torch.long)
        self.mass = torch.as_tensor(np.concatenate(masses), device=device, dtype=dtype)
        self.impulse = self.mass.new_zeros((batch, offset, 3))
        self.sample_faces = self.faces if options.shell_sampling == "centroid" else None
        self.slip = self.mass.new_zeros((batch, offset if self.sample_faces is None else len(self.faces)))

        self.strong = options.coupling == "strong"
        self.sweeps = torch.zeros(batch, dtype=torch.int32, device=device)
        self.residual = self.mass.new_zeros(batch)

    def _normals(self, position):
        a, b, c = position[:, self.faces].unbind(2)
        area = torch.linalg.cross(b - a, c - a)
        normals = area
        if self.sample_faces is None:
            normals = torch.zeros_like(position)
            for idx in self.faces.T:
                normals.index_add_(1, idx, area)
        length = normals.norm(dim=-1, keepdim=True)
        if not (length > 0).all():
            raise ValueError("AERO encountered a collapsed or inconsistently wound shell.")
        return normals / length

    def _project(self, predicted, position, velocity, normals, inv_mass, rigid):
        velocities = None
        if self.sample_faces is not None:
            position = position[:, self.sample_faces].mean(2)
        if rigid is None:
            air, projected, impulse, slip = exchange(
                self.grid, predicted, position, velocity, normals, inv_mass, self.sample_faces
            )
        else:
            from eden.engine.solvers.aero.rigid import project_bodies

            points, directions, blocks = rigid
            air, velocities, impulse, slip = project_bodies(
                self.grid,
                predicted,
                torch.cat((points, position), dim=1),
                torch.cat((directions, normals), dim=1),
                blocks,
                shell=(velocity, inv_mass),
                faces=self.sample_faces,
            )
            projected = velocities.pop()
        if not torch.isfinite(slip).all() or slip.abs().max() > self.grid.options.tolerance:
            raise RuntimeError(
                f"AERO projection residual {slip.abs().max().item():.3g} m/s. Increase iterations or refine the air grid."
            )
        return air, projected, impulse, slip, velocities

    def _commit(self, air, impulse, slip, velocities):
        if self.rigid is not None:
            count = self.rigid.impulse.size(1)
            self.rigid.apply(velocities, impulse[:, :count], slip[:, :count])
            # Genesis commits derived arrays after this hook. Rebuild the link
            # velocities now so sensors and the next substep see the correction.
            self.rigid.scene.rigid_solver.refresh_forward_kinematics(None)
            impulse, slip = impulse[:, count:], slip[:, count:]
        self.grid.commit(air)
        self.impulse.copy_(impulse)
        self.slip.copy_(slip)

    @torch.no_grad()
    def step(self, dt, position, velocity, fixed):
        inv_mass = (~fixed).to(velocity.dtype) / self.mass
        rigid = self.rigid.gather() if self.rigid is not None else None
        surfaces = (position,) if rigid is None else (position, rigid[0])
        predicted = self.grid.advance(dt, surfaces)
        air, projected, impulse, slip, velocities = self._project(
            predicted, position, velocity, self._normals(position), inv_mass, rigid
        )
        self._commit(air, impulse, slip, velocities)
        return projected

    @torch.no_grad()
    def solve_strong(self, dt, fixed, solve_shell, surfaces=()):
        """Partitioned implicit solve with per-environment Aitken or Anderson mixing.

        At trial load L, Mochi returns v(L). Approximate its response to the
        next load J by v(L) + W (J - L). This gives the same interface system
        as split mode with predictor v(L) - W L. At convergence W cancels.
        The Newton solve itself always uses Mochi's consistent mass.
        """
        options = self.grid.options
        rigid = self.rigid.gather() if self.rigid is not None else None
        predicted = self.grid.advance(dt, surfaces if rigid is None else (*surfaces, rigid[0]))
        mobility = (~fixed).to(predicted.dtype) / self.mass
        weight = mobility.unsqueeze(-1)
        load = self.impulse.clone()
        sweeps = torch.zeros_like(self.sweeps)
        omega = torch.full_like(self.residual, 0.7)
        history = deque(maxlen=options.anderson_depth)
        previous = None
        n = load.size(1)
        for k in range(options.coupling_iterations):
            active = sweeps == 0
            position, velocity = solve_shell(load, active)
            normals = self._normals(position)
            air, projected, impulse, slip, velocities = self._project(
                predicted, position, velocity - weight * load, normals, mobility, rigid
            )
            # Measure slip against the actual finite-difference velocity, not
            # the inner PCG solution. Also bound the full free-vertex mismatch.
            delta = impulse[:, -n:] - load
            mismatch = projected - velocity
            sample_error = mismatch if self.sample_faces is None else mismatch[:, self.sample_faces].mean(2)
            slip[:, -normals.size(1) :] += (sample_error * normals).sum(-1)
            error = torch.maximum(slip.abs().amax(1), mismatch.norm(dim=-1).amax(1))
            if not torch.isfinite(error).all():
                raise RuntimeError("Nonfinite strong AERO coupling residual.")
            sweeps[active & (error <= options.coupling_tolerance)] = k + 1
            if sweeps.all():
                self._commit(air, impulse, slip, velocities)
                self.sweeps.copy_(sweeps)
                self.residual.copy_(error)
                return
            if options.anderson_depth:
                mixed = _mix_load(history, load, delta)
                load = torch.where((sweeps == 0)[:, None, None], mixed, load)
                continue
            if previous is not None:
                change = delta - previous
                denom = change.square().sum((1, 2))
                ratio = -(previous * change).sum((1, 2)) / denom.clamp_min(torch.finfo(load.dtype).tiny)
                omega = (omega * ratio).clamp(0.1, 1.5)
            load = load + (omega * (sweeps == 0))[:, None, None] * delta
            previous = delta
        raise RuntimeError(
            f"Strong AERO did not converge in {options.coupling_iterations} sweeps "
            f"(residual {error.max().item():.3g} m/s). Reduce dt or increase coupling_iterations."
        )

"""Two-way air projection with the Mochi elastic/contact solve.

An independent immersed-boundary implementation inspired by STRING AERO. The uniform
MAC grid imposes free slip on shells and sampled native links. Split mode corrects
velocities after the predictor. Strong mode iterates on the same backward Euler stage.
"""

import numpy as np
import torch
from genesis.engine.solvers.rigid.rigid_solver import RigidSolver

from eden.engine._surface import require_members
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import _exchange, _raise_out_of_bounds
from eden.engine.solvers.aero.options import AeroOptions

require_members(__name__, {RigidSolver: ("refresh_forward_kinematics",)})


class AeroSolver:
    def __init__(
        self, options: AeroOptions, shells, batch: int, *, device: torch.device | str | None, dtype: torch.dtype
    ) -> None:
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
            for corner in faces.T:
                np.add.at(mass, corner, areas * shell.material.areal_density / 3)
            if not np.all(mass > 0):
                raise ValueError("AERO needs nondegenerate shells with positive vertex masses.")
            masses.append(mass)
            triangles.append(faces + offset)
            offset += len(vertices)
        self.faces = torch.as_tensor(np.concatenate(triangles), device=device, dtype=torch.long)
        self.mass = torch.as_tensor(np.concatenate(masses), device=device, dtype=dtype)
        self.impulse = self.mass.new_zeros((batch, offset, 3))
        self.slip = self.mass.new_zeros((batch, offset))

        self.strong = options.coupling == "strong"
        self.sweeps = torch.zeros(batch, dtype=torch.int32, device=device)
        self.residual = self.mass.new_zeros(batch)

    def _compute_normals(self, position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, b, c = position[:, self.faces].unbind(2)
        area = torch.linalg.cross(b - a, c - a)
        normals = torch.zeros_like(position)
        for idx in self.faces.T:
            normals.index_add_(1, idx, area)
        length = normals.norm(dim=-1, keepdim=True)
        normals_ok = (length > 0).all()
        normals = torch.where(length > 0, normals / length.clamp_min(torch.finfo(position.dtype).tiny), 0)
        return normals, normals_ok

    def _normals(self, position: torch.Tensor) -> torch.Tensor:
        normals, normals_ok = self._compute_normals(position)
        if not normals_ok:
            raise ValueError("AERO encountered a collapsed or inconsistently wound shell.")
        return normals

    def _project(
        self,
        predicted: torch.Tensor,
        position: torch.Tensor,
        velocity: torch.Tensor,
        normals: torch.Tensor,
        inv_mass: torch.Tensor,
        rigid,
        *,
        normals_ok: torch.Tensor,
        finite: torch.Tensor | None = None,
        cfl_ok: torch.Tensor | None = None,
    ):
        velocities = []
        if rigid is None:
            sample_points = position
            air, projected, impulse, slip, in_bounds = _exchange(
                self.grid, predicted, position, velocity, normals, inv_mass, check_bounds=False
            )
        else:
            from eden.engine.solvers.aero.rigid import _project_bodies

            points, directions, blocks = rigid
            sample_points = torch.cat((points, position), dim=1)
            air, velocities, impulse, slip, in_bounds = _project_bodies(
                self.grid,
                predicted,
                sample_points,
                torch.cat((directions, normals), dim=1),
                blocks,
                shell=(velocity, inv_mass),
                check_bounds=False,
            )
            projected = velocities.pop()
        max_slip = slip.abs().max()
        ok = normals_ok & torch.isfinite(slip).all() & (max_slip <= self.grid.options.tolerance)
        if finite is not None and cfl_ok is not None:
            ok = ok & finite & cfl_ok
        if in_bounds is not None:
            ok = ok & in_bounds
        if not ok:
            if finite is not None and not finite:
                raise FloatingPointError("Nonfinite AERO velocity")
            if cfl_ok is not None and not cfl_ok:
                raise RuntimeError(
                    "AERO CFL subcycle budget exceeded. Reduce the scene timestep or increase max_subcycles."
                )
            if in_bounds is not None and not in_bounds:
                _raise_out_of_bounds(self.grid, sample_points)
            if not normals_ok:
                raise ValueError("AERO encountered a collapsed or inconsistently wound shell.")
            raise RuntimeError(
                f"AERO projection residual {max_slip.item():.3g} m/s. Increase iterations or refine the air grid."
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
        self.grid.velocity.copy_(air)
        self.impulse.copy_(impulse)
        self.slip.copy_(slip)

    @torch.no_grad()
    def step(self, dt: float, position: torch.Tensor, velocity: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
        normals, normals_ok = self._compute_normals(position)
        inv_mass = (~fixed).to(velocity.dtype) / self.mass
        predicted, finite, cfl_ok = self.grid._advance(dt)
        rigid = self.rigid.gather() if self.rigid is not None else None
        air, projected, impulse, slip, velocities = self._project(
            predicted, position, velocity, normals, inv_mass, rigid, normals_ok=normals_ok, finite=finite, cfl_ok=cfl_ok
        )
        self._commit(air, impulse, slip, velocities)
        return projected

    @torch.no_grad()
    def solve_strong(self, dt, fixed, solve_shell):
        """Partitioned implicit solve with per-environment Aitken relaxation.

        At trial load L, Mochi returns v(L). Approximate its response to the
        next load J by v(L) + W (J - L). This gives the same interface system
        as split mode with predictor v(L) - W L. At convergence W cancels.
        The Newton solve itself always uses Mochi's consistent mass.
        """
        options = self.grid.options
        predicted = self.grid.advance(dt)
        rigid = self.rigid.gather() if self.rigid is not None else None
        mobility = (~fixed).to(predicted.dtype) / self.mass
        weight = mobility.unsqueeze(-1)
        load = self.impulse.clone()
        sweeps = torch.zeros_like(self.sweeps)
        omega = torch.full_like(self.residual, 0.7)
        previous = None
        n = load.size(1)
        for k in range(options.coupling_iterations):
            active = sweeps == 0
            position, velocity = solve_shell(load, active)
            normals, normals_ok = self._compute_normals(position)
            air, projected, impulse, slip, velocities = self._project(
                predicted, position, velocity - weight * load, normals, mobility, rigid, normals_ok=normals_ok
            )
            # Measure slip against the actual finite-difference velocity, not
            # the inner PCG solution. Also bound the full free-vertex mismatch.
            delta = impulse[:, -n:] - load
            mismatch = projected - velocity
            slip[:, -n:] += (mismatch * normals).sum(-1)
            error = torch.maximum(slip.abs().amax(1), mismatch.norm(dim=-1).amax(1))
            if not torch.isfinite(error).all():
                raise RuntimeError("Nonfinite strong AERO coupling residual.")
            sweeps[active & (error <= options.coupling_tolerance)] = k + 1
            if sweeps.all():
                self._commit(air, impulse, slip, velocities)
                self.sweeps.copy_(sweeps)
                self.residual.copy_(error)
                return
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

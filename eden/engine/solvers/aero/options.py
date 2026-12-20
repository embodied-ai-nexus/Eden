"""Scene-local MAC grid in SI units."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

Face = Literal["wall", "inlet", "open"]
Vector = tuple[float, float, float]


class AirSource(BaseModel):
    """Circular actuator in world coordinates. Speed is positive in m/s."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    kind: Literal["fan", "jet", "suction"]
    center: Vector
    direction: Vector = (1, 0, 0)
    radius: PositiveFloat
    speed: PositiveFloat

    @model_validator(mode="after")
    def check_direction(self):
        if not math.hypot(*self.direction):
            raise ValueError("Air source direction must be nonzero.")
        return self


class AeroOptions(BaseModel):
    """Air box with face-centered velocities. The origin is the lower cell corner.

    All shells in an environment share the air, periodic by default. Air in different environments
    is independent. The wind is an initial condition, not an externally maintained velocity.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    resolution: tuple[PositiveInt, PositiveInt, PositiveInt] = (24, 24, 32)
    spacing: PositiveFloat = 0.0125
    origin: tuple[float, float, float] = (-0.15, -0.15, 0.2)
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0)
    density: PositiveFloat = 1.2
    viscosity: float = Field(default=1.5e-5, ge=0.0, description="Kinematic viscosity in m²/s")
    transport: Literal["donor", "muscl", "particles", "flowmap"] = "donor"
    """Donor-cell Euler, MUSCL RK2, remeshed particles or persistent forward flow maps."""
    map_steps: int = Field(default=3, ge=2, le=4)
    """Rebase the map after this many CFL steps to stay inside the periodic halo."""
    octree_depth: int = Field(default=0, ge=0, le=6)
    """Maximum dyadic subdivision depth for adaptive finite-volume pressure. Zero disables it."""
    octree_threshold: PositiveFloat = 0.03
    """Refine where the local velocity range exceeds this value in m/s."""
    shell_sampling: Literal["vertex", "centroid"] = "vertex"
    """Enforce free slip at shell vertices or at each triangle centroid."""
    interface_kernel: Literal["linear", "peskin3"] = "linear"
    """Interpolation and spreading kernel for immersed surfaces, in grid cells."""
    coupling: Literal["split", "strong"] = "split"
    anderson_depth: int = Field(
        default=0, ge=0, le=16, description="Strong coupling load history. Zero selects Aitken relaxation."
    )
    coupling_iterations: PositiveInt = 32
    coupling_tolerance: PositiveFloat = 1e-4
    iterations: PositiveInt = 24
    tolerance: PositiveFloat = 1e-6
    max_subcycles: PositiveInt = 32
    boundaries: tuple[Face, Face, Face, Face, Face, Face] | None = None
    """Face order x-, x+, y-, y+, z-, z+. None selects the periodic FFT solver."""
    inlet_velocity: Vector = (0, 0, 0)
    sources: tuple[AirSource, ...] = ()

    @model_validator(mode="after")
    def check_boundaries(self):
        if self.anderson_depth and self.coupling != "strong":
            raise ValueError("Anderson mixing requires strong coupling.")
        if self.boundaries is None:
            if any(self.inlet_velocity) or any(s.kind != "fan" for s in self.sources):
                raise ValueError("Inlets, jets and suction require an open face.")
        else:
            if "open" not in self.boundaries:
                raise ValueError("A bounded grid needs an open pressure reference face.")
            for i, face in enumerate(self.boundaries):
                if face == "inlet" and (-1) ** (i % 2) * self.inlet_velocity[i // 2] <= 0:
                    raise ValueError("Inlet velocity must point into the domain.")
        return self

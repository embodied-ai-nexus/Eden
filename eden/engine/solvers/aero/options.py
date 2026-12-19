"""Scene-local MAC grid in SI units."""

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, PositiveInt, model_validator

GridAxis = Annotated[int, Field(ge=4)]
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
    resolution: tuple[GridAxis, GridAxis, GridAxis] = (24, 24, 32)
    spacing: PositiveFloat = 0.0125
    origin: Vector = (-0.15, -0.15, 0.2)
    wind: Vector = (0.0, 0.0, 0.0)
    density: PositiveFloat = 1.2
    viscosity: float = Field(default=1.5e-5, ge=0.0, description="Kinematic viscosity in m²/s")
    iterations: PositiveInt = 24
    tolerance: PositiveFloat = 1e-6
    max_subcycles: PositiveInt = 32
    check_interval: NonNegativeInt = Field(
        default=4,
        description="PCG iterations between early-exit convergence checks; 0 runs all iterations without host syncs.",
    )
    boundaries: tuple[Face, Face, Face, Face, Face, Face] | None = None
    """Face order x-, x+, y-, y+, z-, z+. None selects the periodic FFT solver."""
    inlet_velocity: Vector = (0, 0, 0)
    sources: tuple[AirSource, ...] = ()

    @model_validator(mode="after")
    def check_boundaries(self):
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

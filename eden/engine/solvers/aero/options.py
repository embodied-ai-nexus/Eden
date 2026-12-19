"""Scene-local MAC grid in SI units."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, PositiveInt

GridAxis = Annotated[int, Field(ge=4)]


class AeroOptions(BaseModel):
    """Periodic box with face-centered velocities. The origin is the lower cell corner.

    All shells in an environment share the air, with periodic images. Air in different environments
    is independent. The wind is an initial condition, not an externally maintained velocity.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    resolution: tuple[GridAxis, GridAxis, GridAxis] = (24, 24, 32)
    spacing: PositiveFloat = 0.0125
    origin: tuple[float, float, float] = (-0.15, -0.15, 0.2)
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0)
    density: PositiveFloat = 1.2
    viscosity: float = Field(default=1.5e-5, ge=0.0, description="Kinematic viscosity in m²/s")
    iterations: PositiveInt = 24
    tolerance: PositiveFloat = 1e-6
    max_subcycles: PositiveInt = 32
    check_interval: NonNegativeInt = Field(
        default=4,
        description="PCG iterations between early-exit convergence checks; 0 runs all iterations without host syncs.",
    )

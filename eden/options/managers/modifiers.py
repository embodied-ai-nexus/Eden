"""Configuration options for action/observation modifiers (including noise)."""

import math

from pydantic import model_validator

from eden.constants import NoiseOperation
from eden.options.managers.base import ManagerTermOptions
from eden.options.options import ConfigurableOptions


class NoiseOptions(ManagerTermOptions):
    """
    Noise options.

    Parameters
    ----------
    operation: NoiseOperation, optional
        The operation to apply to the noise. Default is NoiseOperation.ADD.
    """

    operation: NoiseOperation = NoiseOperation.ADD


class ActionModifierOptions(ManagerTermOptions):
    """Options for action modifiers."""

    ...


class CoupledPosLimit(ConfigurableOptions):
    """One DOF's position range as a table over another DOF's measured position: a ``PosLimitClip`` entry.

    Entry ``i`` is the range ``[lower[i], upper[i]]`` at partner position ``start + i * step``. Between entries
    the range is interpolated linearly; a partner position before the first entry or past the last takes that
    end entry's range.

    Attributes
    ----------
    partner : str
        The DOF whose measured position indexes the table, by name.
    start : float
        Partner position of the first entry, in rad.
    step : float
        Partner-position spacing between entries, in rad. Positive.
    lower : tuple[float, ...]
        Lower bound at each entry, in rad.
    upper : tuple[float, ...]
        Upper bound at each entry, in rad. As many entries as ``lower`` (at least two), each at least the
        matching ``lower``.
    """

    partner: str
    start: float
    step: float
    lower: tuple[float, ...]
    upper: tuple[float, ...]

    @model_validator(mode="after")
    def _check_table(self) -> "CoupledPosLimit":
        if not (math.isfinite(self.start) and math.isfinite(self.step) and self.step > 0):
            raise ValueError(
                f"CoupledPosLimit: start must be finite and step positive; got start={self.start!r}, "
                f"step={self.step!r}."
            )
        if len(self.lower) != len(self.upper) or len(self.lower) < 2:
            raise ValueError(
                f"CoupledPosLimit: lower and upper need the same number of entries, at least 2; got "
                f"{len(self.lower)} and {len(self.upper)}."
            )
        bad = [
            i
            for i, (lo, hi) in enumerate(zip(self.lower, self.upper))
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi)
        ]
        if bad:
            i = bad[0]
            raise ValueError(
                f"CoupledPosLimit: entry {i} has lower={self.lower[i]!r}, upper={self.upper[i]!r}; every "
                f"entry needs finite bounds with lower <= upper ({len(bad)} entries fail)."
            )
        return self


class ObservationModifierOptions(ManagerTermOptions):
    """Options for an observation modifier — one entry of an observation term's ``modifiers`` list.

    Built by ``<ModifierClass>.configure(...)``; the modifier's own parameters ride as extras, validated
    against the registered class like any term's.
    """

    ...

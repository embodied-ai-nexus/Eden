"""An MLP actor with observation statistics fitted before PPO training."""

from typing import Literal

from eden.options.learning.rsl_rl import RslRlModelWithDistributionOptions


class RslRlFixedNormalizationActorOptions(RslRlModelWithDistributionOptions):
    """Fit the input scale once from demonstrations or load it from a checkpoint."""

    class_name: str = "eden.learning.wrappers.rsl_rl.fixed_normalization.model:FixedNormalizationActor"
    obs_normalization: Literal[True] = True

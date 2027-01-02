"""Vectorized environments and the shared learner interface."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from eden.envs.grouped import BatchEnvOptions, GroupedRLConfig, GroupingOptions
    from eden.envs.learner import LearnerConfig, LearnerEnv, load_learner_config, make_learner_env
    from eden.types import LearnerAction, LearnerStep, VecEnvObs

__all__ = [
    "BatchEnvOptions",
    "GroupedRLConfig",
    "GroupingOptions",
    "LearnerAction",
    "LearnerConfig",
    "LearnerEnv",
    "LearnerStep",
    "VecEnvObs",
    "load_learner_config",
    "make_learner_env",
]


def __getattr__(name: str):
    # Importing the package for gym registration must leave Genesis unloaded.
    if name in {"BatchEnvOptions", "GroupedRLConfig", "GroupingOptions"}:
        from eden.envs import grouped

        return getattr(grouped, name)
    if name in __all__:
        from eden.envs import learner

        return getattr(learner, name)
    raise AttributeError(name)

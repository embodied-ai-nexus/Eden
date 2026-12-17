"""Algorithm options for :class:`~eden.learning.wrappers.rsl_rl.fast_ppo.ppo.FastPPO`.

Declarative only — importing this module pulls in no rsl_rl algorithm code.
"""

from __future__ import annotations

from eden.options.learning.rsl_rl.rl import RslRlPpoAlgorithmOptions

_FAST_PPO_CLASS_NAME = "eden.learning.wrappers.rsl_rl.fast_ppo.ppo:FastPPO"


class RslRlFastPpoAlgorithmOptions(RslRlPpoAlgorithmOptions):
    """PPO with CUDA-graphed rollout inference and minibatch updates, fused capturable Adam,
    and device-side adaptive KL / loss accumulation (eliminating ~80 GPU->CPU syncs per iteration).

    Checkpoints use the exact stock ``rsl_rl`` PPO layout and replay under stock ``PPO`` via
    :meth:`for_inference`.
    """

    class_name: str = _FAST_PPO_CLASS_NAME
    use_cuda_graph: bool = True

    def for_inference(self) -> RslRlPpoAlgorithmOptions:
        """Return stock PPO options for checkpoint replay."""
        fields = {name: getattr(self, name) for name in RslRlPpoAlgorithmOptions.model_fields if name != "class_name"}
        return RslRlPpoAlgorithmOptions(**fields)

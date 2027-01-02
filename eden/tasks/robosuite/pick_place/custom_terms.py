"""PickPlace shaping. Successful placement and pad contact remain geometric metrics."""

from __future__ import annotations

import torch
from genesis.utils.geom import inv_transform_by_quat

from eden.managers.reward_manager import REWARD_TERM_REGISTRY
from eden.managers.terms.rewards.common import MetricReward
from eden.managers.terms.utils import resolve_link_idx, resolve_metric_manager
from eden.tasks.robosuite.custom_terms.common import RigMixin
from eden.tasks.robosuite.custom_terms.rewards import ReachTanh


@REWARD_TERM_REGISTRY.register()
class ReachUnplaced(ReachTanh):
    """Stop paying for keeping the fingers near a placed object."""

    placed_key: str = ""

    def build(self) -> None:
        super().build()
        resolve_metric_manager(self._env, term="reach_unplaced", metric_name=self.placed_key)

    def compute(self) -> torch.Tensor:
        placed = self._env.metric_manager.get_value(self.placed_key)
        return super().compute().masked_fill(placed.bool(), 0.0)


@REWARD_TERM_REGISTRY.register()
class CanSideGrasp(RigMixin, MetricReward):
    """Pay the grasp bonus for holding the can across its diameter.

    The 80 mm end-to-end grasp can stay wedged even at full Panda opening. The diameter is
    only 50 mm. Express the jaw direction in the can frame so the test also works for a
    tipped can. A projection of 0.35 along its long axis already spans about 75 mm. Keep
    physical pad contact as the release test even when this bonus is zero.
    """

    rig: str = "robot"
    object_name: str = "can"

    def build(self) -> None:
        super().build()
        self.resolve_entity(self.object_name)
        rig = self._rig_options()
        self._hand = rig.gripper_name
        self._pads = resolve_link_idx(self.resolve_entity(self._hand), list(rig.grasp_links), self.device)
        if len(self._pads) != 2:
            raise ValueError(f"CanSideGrasp needs two finger pads on {self._hand!r}, got {rig.grasp_links}.")

    def compute(self) -> torch.Tensor:
        pads = self.resolve_entity(self._hand).get_links_pos(ls_idx_local=self._pads)
        axis = torch.nn.functional.normalize(pads[:, 1] - pads[:, 0], dim=-1, eps=1e-8)
        quat = self.resolve_entity(self.object_name).get_quat(relative=True)
        axial = inv_transform_by_quat(axis, quat)[:, 2]
        return super().compute() * (1.0 - (axial / 0.35).square()).clamp_min(0.0)

"""Build and run a planned batch of heterogeneous Eden scenes."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Self

import torch

from eden.entities.rigid import RigidEntity
from eden.envs.base import EnvBase, env_class_for_config
from eden.envs.scene_plan import ScenePlan
from eden.options import EnvOptions, GroupedSceneOptions
from eden.types import VecEnvReset, VecEnvStep
from eden.utils.configs import EdenConfig, EdenRLConfig, serialize_obj_with_metadata
from eden.utils.misc import sanitize_envs_idx


@dataclass(frozen=True, eq=False)
class SceneGroup:
    """One physical child. Several children can refer to the same declared layout."""

    variant_idx: int
    env: EnvBase
    _rows: torch.Tensor = field(repr=False)

    @property
    def envs_idx(self) -> torch.Tensor:
        """Global row IDs in this child's native order."""
        return self._rows.clone()


def _task_contract(cfg: EdenConfig) -> str:
    """Match authored term names, order and parameters, including targets, scales and frames."""
    fields = [cfg.action_options, cfg.observation_options]
    if isinstance(cfg, EdenRLConfig):
        fields.extend([cfg.command_options, cfg.reward_options, cfg.termination_options])
    return json.dumps(serialize_obj_with_metadata(fields))


def _built_contract(env: EnvBase) -> tuple:
    actions = env.action_manager
    observations = env.observation_manager
    joints = {
        name: tuple(entity.dofs_name)
        for name, entity in env.entities.items()
        if isinstance(entity, RigidEntity) and entity.dofs_name
    }
    return (
        actions.active_terms,
        actions.action_term_dim,
        observations.group_term_names,
        observations.group_obs_term_dim,
        observations.group_obs_dim,
        joints,
    )


class GroupedEnv:
    """Route global rows to native children, keeping entity handles, managers and sensors local.

    Pass a saved plan for replay, or call from_configs to include each task's managers. The
    topology and row assignment stay fixed until the batch is destroyed.
    """

    def __init__(
        self,
        *,
        env_options: EnvOptions,
        scene_options: GroupedSceneOptions,
        plan: ScenePlan | None = None,
        max_groups: int | None = None,
    ):
        if not isinstance(scene_options, GroupedSceneOptions):
            raise TypeError("Pass GroupedSceneOptions to GroupedEnv. Use EnvBase for a single SceneOptions.")
        self.num_envs = env_options.num_envs
        self._env_options = env_options.updated()
        self._scene_options = scene_options._validated().updated()
        self._configs: tuple[EdenConfig, ...] = ()
        self.plan = plan if plan is not None else self._scene_options.plan(self.num_envs)
        if plan is not None:
            plan.validate_for(self._scene_options, self.num_envs)
        if max_groups is not None:
            if type(max_groups) is not int or max_groups <= 0:
                raise ValueError(f"max_groups must be a positive integer, got {max_groups!r}.")
            required = len(self.plan.groups)
            if required > max_groups:
                raise ValueError(
                    f"ScenePlan requires {required} native scenes, exceeding max_groups={max_groups}. "
                    "Inspect plan.groups and adjust the assignment or increase max_groups."
                )
        self._groups: tuple[SceneGroup, ...] = ()
        self._resources = ExitStack()
        self._variants: torch.Tensor
        self._physical: torch.Tensor
        self._local: torch.Tensor

    @classmethod
    def from_configs(
        cls,
        configs: Sequence[EdenConfig],
        *,
        num_envs: int,
        plan: ScenePlan | None = None,
        max_groups: int | None = None,
        **grouping,
    ) -> Self:
        """Keep each complete task config and require a common clock and dense policy interface.

        Extra keywords configure GroupedSceneOptions. Only the local row count and the compiled
        morph order change in a child. Renderer options, cameras and sensors remain child-local.
        """
        if not configs:
            raise ValueError("Supply at least one EdenConfig.")
        first = configs[0]
        contract = _task_contract(first)
        for i, cfg in enumerate(configs):
            cfg.check_bindings()
            settings = cfg.env_options
            if (settings.sim_dt, settings.decimation) != (first.env_options.sim_dt, first.env_options.decimation):
                raise ValueError(f"configs[{i}] must use the same sim_dt and decimation as configs[0].")
            if settings.record_final_observations != first.env_options.record_final_observations:
                raise ValueError(f"configs[{i}] must use the same record_final_observations as configs[0].")
            if env_class_for_config(cfg) is not env_class_for_config(first):
                raise ValueError(f"configs[{i}] requires a different environment class from configs[0].")
            if _task_contract(cfg) != contract:
                raise ValueError(
                    f"configs[{i}] has incompatible action, observation, command, reward or termination terms. "
                    "Use a common policy interface or run separate batches."
                )
        batch = cls(
            env_options=first.env_options.updated(num_envs=num_envs),
            scene_options=GroupedSceneOptions(grouped_scenes=[cfg.scene_options for cfg in configs], **grouping),
            plan=plan,
            max_groups=max_groups,
        )
        batch._configs = tuple(cfg.updated() for cfg in configs)
        return batch

    def __enter__(self) -> Self:
        self.build()
        return self

    def __exit__(self, *exc) -> None:
        self.destroy()

    @property
    def is_built(self) -> bool:
        return bool(self._groups)

    @property
    def groups(self) -> tuple[SceneGroup, ...]:
        """Active children in physical group order. Declaration IDs can repeat or be skipped."""
        self._require_built()
        return self._groups

    @property
    def env_variant_idx(self) -> torch.Tensor:
        """Declared scene ID for each global row."""
        self._require_built()
        return self._variants.clone()

    @property
    def env_group_idx(self) -> torch.Tensor:
        """Index into groups for each global row."""
        self._require_built()
        return self._physical.clone()

    @property
    def env_local_idx(self) -> torch.Tensor:
        """Native row in the selected physical child for each global row."""
        self._require_built()
        return self._local.clone()

    def _require_built(self) -> None:
        if not self.is_built:
            raise RuntimeError("Call GroupedEnv.build() before accessing the batch.")

    def build(self) -> None:
        """Validate the complete assignment before allocating scenes. Roll back a failed build."""
        if self.is_built:
            raise RuntimeError("GroupedEnv is already built. Call destroy() before rebuilding.")
        self.plan.validate_for(self._scene_options, self.num_envs)
        groups = []
        signature = None
        with ExitStack() as stack:
            for group in self.plan.groups:
                variant = group.scene_idx
                count = len(group.envs_idx)
                scene = self._scene_options.grouped_scenes[variant].updated()
                scene._variant_slots = dict(group.slots)
                try:
                    if self._configs:
                        cfg = self._configs[variant]
                        cfg = cfg.updated(env_options=cfg.env_options.updated(num_envs=count), scene_options=scene)
                        child = env_class_for_config(cfg).from_config(cfg)
                    else:
                        child = EnvBase(env_options=self._env_options.updated(num_envs=count), scene_options=scene)
                    stack.callback(child.destroy)
                    child.build()
                    if self._configs:
                        schema = _built_contract(child)
                        if signature is not None and schema != signature:
                            raise ValueError(f"Scene {variant} has incompatible action, observation or joint ordering.")
                        signature = schema
                except Exception as exc:
                    exc.add_note(f"While building grouped_scenes[{variant}] with {count} environments.")
                    raise
                rows = torch.tensor(group.envs_idx, dtype=torch.long, device=child.device)
                groups.append(SceneGroup(variant, child, rows))

            device = groups[0].env.device
            self._variants = torch.tensor(self.plan.env_variant_idx, dtype=torch.long, device=device)
            self._physical = torch.empty_like(self._variants)
            self._local = torch.empty_like(self._variants)
            for index, child_group in enumerate(groups):
                self._physical[child_group._rows] = index
                self._local[child_group._rows] = torch.arange(child_group.env.num_envs, device=device)
            self._resources = stack.pop_all()
            self._groups = tuple(groups)

    def destroy(self) -> None:
        """Tear down every child, including when another child's teardown fails."""
        if self.is_built:
            self._groups = ()
            del self._variants, self._local, self._physical
            self._resources.close()

    def step(self, action: torch.Tensor | None = None) -> VecEnvStep:
        """Scatter a dense action and gather each child's complete step, including RL auto-resets."""
        groups = self.groups
        if action is not None:
            expected = (self.num_envs, groups[0].env.action_manager.total_action_dim)
            if not isinstance(action, torch.Tensor) or action.shape != expected:
                raise ValueError(f"Expected a dense action tensor of shape {expected}.")
            action = action.to(self._variants.device)
        try:
            results = [g.env.step(None if action is None else action.index_select(0, g._rows)) for g in groups]
            obs, reward, done, timeout, extras = zip(*results, strict=True)
            info = {"groups": extras}
            if any("final_observations" in child for child in extras):
                info["final_observations"] = self._gather([child.get("final_observations") for child in extras])
            return (
                self._gather(obs),
                self._gather(reward),
                self._gather(done),
                self._gather(timeout),
                info,
            )
        except Exception:
            # Earlier children may already have advanced. Never continue with divergent clocks.
            self.destroy()
            raise

    def reset(self, envs_idx: slice | torch.Tensor | None = None) -> VecEnvReset:
        """Reset selected global rows once each without changing assignments."""
        groups = self.groups
        local_ids = [None] * len(groups)
        advance = True
        if envs_idx is not None:
            selected = torch.zeros(self.num_envs, dtype=torch.bool, device=self._variants.device)
            selected[sanitize_envs_idx(envs_idx, self.num_envs, prefer_slice=False)] = True
            local_ids = [selected[group._rows].nonzero().flatten() for group in groups]
            advance = any(ids.numel() for ids in local_ids)
        observations, extras = [], []
        try:
            for group, ids in zip(groups, local_ids, strict=True):
                if ids is None or ids.numel():
                    obs, info = group.env.reset(ids)
                else:
                    # EnvBase.reset pushes one frame for every row. Keep histories and
                    # modifiers on that same clock without resetting an untouched child.
                    if advance or group.env.obs_buf is None:
                        group.env.obs_buf = group.env.observation_manager.compute(update_history=advance)
                    obs, info = group.env.obs_buf, {}
                observations.append(obs)
                extras.append(info)
            return self._gather(observations), {"groups": tuple(extras)}
        except Exception:
            self.destroy()
            raise

    def gather(self, read: Callable[[EnvBase], torch.Tensor]) -> torch.Tensor:
        """Collect a per-row tensor from every child in global environment order."""
        return self._gather([read(group.env) for group in self.groups])

    def _gather(self, values):
        if all(value is None for value in values):
            return None
        first = values[0]
        if isinstance(first, dict):
            if not all(isinstance(value, dict) and value.keys() == first.keys() for value in values):
                raise ValueError("Child observation keys differ. Use compatible observation groups.")
            return {key: self._gather([value[key] for value in values]) for key in first}
        result = None
        for group, value in zip(self.groups, values, strict=True):
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"Scene {group.variant_idx} must return a tensor for this field.")
            if value.ndim < 1 or value.shape[0] != group.env.num_envs or value.device != group._rows.device:
                raise ValueError(
                    f"Scene {group.variant_idx} returned shape {tuple(value.shape)} on {value.device}. "
                    f"Return one row per local environment ({group.env.num_envs}) on {group._rows.device}."
                )
            if result is None:
                result = value.new_empty((self.num_envs, *value.shape[1:]))
            elif value.shape[1:] != result.shape[1:] or value.dtype != result.dtype:
                raise ValueError(
                    f"Scene {group.variant_idx} returned rows of shape {tuple(value.shape[1:])} and dtype {value.dtype}. "
                    f"Expected {tuple(result.shape[1:])} and {result.dtype}. Read incompatible data through groups."
                )
            result.index_copy_(0, group._rows, value)
        assert result is not None
        return result

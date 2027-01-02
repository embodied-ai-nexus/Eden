"""Build and run a planned batch of heterogeneous Eden scenes."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Generic, Literal, Self, Unpack, cast, overload
from typing_extensions import TypeVar

import torch
from genesis.typing import Vec2FType
from pydantic import BeforeValidator, Field, PrivateAttr, StrictInt

from eden.entities.rigid import RigidEntity
from eden.envs.base import EnvBase, RLEnvBase, env_class_for_config
from eden.envs.scene_plan import ScenePlan
from eden.options import EnvOptions, GroupedSceneOptions
from eden.options.grouped import SceneGroupingKwargs, SceneGroupingOptions
from eden.options.options import ConfigurableOptions
from eden.types import LearnerAction, LearnerStep, VecEnvReset, VecEnvStep
from eden.utils.configs import (
    EdenConfig,
    EdenRLConfig,
    SavedConfig,
    _deep_merge,
    config_qualname,
    same_config_class,
    serialize_obj_with_metadata,
)
from eden.utils.misc import sanitize_envs_idx


Compatibility = Literal["strict", "interface"]


class GroupedCheckpointMismatch(ValueError):
    """A checkpoint belongs to a different scene plan or set of tasks."""


@dataclass(frozen=True, eq=False)
class SceneGroup:
    """One physical child. Several children can refer to the same declared layout."""

    variant_idx: int
    env: EnvBase
    _rows: torch.Tensor = field(repr=False)
    log_key: str

    @property
    def scene_idx(self) -> int:
        """Stable declaration ID shared by all physical parts of this scene."""
        return self.variant_idx

    @property
    def envs_idx(self) -> torch.Tensor:
        """Global row IDs in this child's native order."""
        return self._rows.clone()


def _rl_child(env: EnvBase) -> RLEnvBase:
    """Narrow an individual scene before accessing RL-only managers or counters."""
    if not isinstance(env, RLEnvBase):
        raise TypeError("Training requires a batch of EdenRLConfig tasks.")
    return env


def _task_contract(cfg: EdenConfig) -> dict[str, str]:
    """Match authored term names, order and parameters, including targets, scales and frames."""
    fields = ["action_options", "observation_options"]
    if isinstance(cfg, EdenRLConfig):
        fields.extend(["command_options", "reward_options", "termination_options"])
    return {field: json.dumps(serialize_obj_with_metadata(getattr(cfg, field))) for field in fields}


def _built_contract(env: EnvBase) -> dict[str, object]:
    """Describe policy-visible tensors and the joint order of the entities they use."""
    actions = env.action_manager
    observations = env.observation_manager
    group_terms = observations.group_term_names
    intervals = observations.update_intervals
    action_terms = [actions.get_term(name) for name in actions.active_terms]
    terms = [*action_terms, *(term for _, _, term in observations.iter_terms())]
    referenced = set()
    for term in terms:
        name = getattr(term, "entity_name", None)
        if isinstance(name, str):
            referenced.add(name)
        params = getattr(term, "params", None)
        if isinstance(params, dict) and isinstance(params.get("entity_name"), str):
            referenced.add(params["entity_name"])
    joints = {
        name: tuple(entity.dofs_name)
        for name, entity in env.entities.items()
        if name in referenced and isinstance(entity, RigidEntity) and entity.dofs_name
    }
    return {
        "action terms": actions.active_terms,
        "action widths": actions.action_term_dim,
        "action joint order": [
            (getattr(term, "entity_name", None), tuple(getattr(term, "dofs_name", ()))) for term in action_terms
        ],
        "observation groups": list(observations.group_obs_dim),
        "nested observation keys": {
            name: keys for name, keys in group_terms.items() if isinstance(observations.group_obs_dim[name], list)
        },
        "observation dimensions": observations.group_obs_dim,
        "observation term dimensions": observations.group_obs_term_dim,
        "observation dtypes": observations.group_obs_term_dtypes,
        # The policy sees concatenated columns by position. Only nested keys must match by name.
        "observation update intervals": {
            group: [intervals.get((group, name)) for name in names] for group, names in group_terms.items()
        },
        "joint order": joints,
        "reward groups": list(env.reward_manager.group_term_names) if isinstance(env, RLEnvBase) else [],
    }


def _check_recording(configs: Sequence[EdenConfig]) -> None:
    """Check the task settings before a wrapper can override them for the entire batch."""
    for i, cfg in enumerate(configs):
        if cfg.env_options.record_final_observations != configs[0].env_options.record_final_observations:
            raise ValueError(f"configs[{i}] must use the same record_final_observations as configs[0].")


def _check_clocks(configs: Sequence[EdenConfig]) -> None:
    first = configs[0].env_options
    for i, cfg in enumerate(configs[1:], start=1):
        settings = cfg.env_options
        fields = ["sim_dt", "decimation"]
        if isinstance(cfg, EdenRLConfig):
            fields.append("episode_length_s")
        for field_name in fields:
            actual, expected = getattr(settings, field_name), getattr(first, field_name)
            if actual != expected:
                raise ValueError(
                    f"configs[{i}].env_options.{field_name}={actual!r} differs from configs[0] ({expected!r}). "
                    f"Use the same {field_name} for every task."
                )


def _check_tasks(configs: Sequence[EdenConfig], compatibility: Compatibility) -> None:
    """Check all declared tasks, even layouts that the planner will assign zero rows."""
    for i, cfg in enumerate(configs):
        try:
            cfg.check_bindings()
        except Exception as exc:
            exc.add_note(f"While checking tasks[{i}] ({type(cfg).__name__}).")
            raise

    if compatibility not in ("strict", "interface"):
        raise ValueError(f"Unknown compatibility={compatibility!r}. Choose 'strict' or 'interface'.")
    _check_clocks(configs)
    first = configs[0]
    contract = _task_contract(first) if compatibility == "strict" else {}
    for i, cfg in enumerate(configs[1:], start=1):
        if env_class_for_config(cfg) is not env_class_for_config(first):
            raise ValueError(
                f"configs[{i}] requires {env_class_for_config(cfg).__name__}, "
                f"but configs[0] requires {env_class_for_config(first).__name__}. Use separate batches."
            )
        if compatibility == "interface":
            continue
        other = _task_contract(cfg)
        differences = [field for field in contract if other[field] != contract[field]]
        if differences:
            raise ValueError(
                f"configs[{i}] has incompatible {', '.join(differences)} compared with configs[0]. "
                "Match the term names, order and parameters or use separate batches."
            )


def _batch_size(tasks: Sequence[EdenConfig], num_envs: int | None) -> int:
    """A common task size is the global size. Never sum per-task defaults."""
    if num_envs is not None:
        return num_envs
    size = tasks[0].env_options.num_envs
    if any(task.env_options.num_envs != size for task in tasks):
        raise ValueError("Tasks have different batch sizes. Pass num_envs= to set the global row count.")
    return size


class BatchEnvOptions(ConfigurableOptions):
    """Only options the learner can apply to every scene. None preserves child-local spacing."""

    num_envs: int = Field(strict=True, gt=0)
    record_final_observations: bool
    sim_dt: float = Field(gt=0, allow_inf_nan=False)
    decimation: int = Field(strict=True, gt=0)
    episode_length_s: float = Field(gt=0, allow_inf_nan=False)
    env_spacing: Vec2FType | None = None
    center_envs_at_origin: bool | None = None

    @classmethod
    def from_tasks(cls, tasks: Sequence[EdenConfig], size: int, *, inherit_layout: bool = False) -> Self:
        first = tasks[0].env_options
        return cls(
            num_envs=size,
            record_final_observations=first.record_final_observations,
            sim_dt=first.sim_dt,
            decimation=first.decimation,
            episode_length_s=first.episode_length_s,
            env_spacing=first.env_spacing
            if not inherit_layout and all(tuple(t.env_options.env_spacing) == tuple(first.env_spacing) for t in tasks)
            else None,
            center_envs_at_origin=first.center_envs_at_origin
            if not inherit_layout
            and all(t.env_options.center_envs_at_origin == first.center_envs_at_origin for t in tasks)
            else None,
        )

    def for_task(self, task: EdenConfig, size: int) -> EnvOptions:
        fields = self.model_dump(exclude_none=True)
        fields["num_envs"] = size
        return task.env_options.updated(**fields)


# Older saved learner configs record this class name in the options metadata.
_BatchOptions = BatchEnvOptions


def _restore_plan(value):
    # JSON and YAML encode the plan's immutable tuples as arrays. Keep strict
    # validation of the contents, just as standalone ScenePlan replay does.
    if isinstance(value, dict):
        return ScenePlan.model_validate_json(json.dumps(value))
    return value


class _GroupingKwargs(SceneGroupingKwargs, total=False):
    """Additional keywords accepted by the grouped environment factories."""

    plan: ScenePlan | None
    max_groups: int | None
    compatibility: Compatibility


class GroupingOptions(SceneGroupingOptions):
    """Editable selectors, replay plan and learner compatibility policy."""

    plan: Annotated[ScenePlan | None, BeforeValidator(_restore_plan)] = None
    max_groups: Annotated[StrictInt, Field(gt=0)] | None = None
    compatibility: Compatibility = "strict"

    if TYPE_CHECKING:

        def __init__(self, **selectors: Unpack[_GroupingKwargs]): ...

    def keys(self) -> tuple[str, ...]:
        """Keep omitted selectors distinct from explicit nulls when expanding **grouping."""
        return tuple(
            key for key in type(self).model_fields if key in self.model_fields_set or getattr(self, key) is not None
        )

    def as_kwargs(self) -> _GroupingKwargs:
        fields = {key: getattr(self, key) for key in self.keys()}
        # updated() and in-place list edits bypass construction-time field validation.
        checked = type(self).model_validate(fields)
        return cast(_GroupingKwargs, {key: getattr(checked, key) for key in fields})

    def __getitem__(self, key: str):
        if key == "env_scene_idx":
            key = "env_variant_idx"
        if key not in type(self).model_fields:
            raise KeyError(key)
        return getattr(self, key)

    def __setitem__(self, key: str, value) -> None:
        if key == "env_scene_idx":
            key = "env_variant_idx"
        if key not in type(self).model_fields:
            raise KeyError(key)
        setattr(self, key, value)

    def update(self, changes: dict) -> None:
        """Apply mapping edits with the same validation and locking as attribute writes."""
        changes = self.normalize_overrides(changes)
        validated = type(self).model_validate({**self.as_kwargs(), **changes})
        for name in changes:
            setattr(self, name, getattr(validated, name))

    def pop(self, key: str, default=None):
        """Restore a selector's default, including when removing an explicit replay plan."""
        if key == "env_scene_idx":
            key = "env_variant_idx"
        if key not in type(self).model_fields or key not in self.model_fields_set:
            return default
        value = getattr(self, key)
        setattr(self, key, type(self).model_fields[key].default)
        self.model_fields_set.discard(key)
        return value


class GroupedRLConfig(SavedConfig):
    """A batch of complete RL tasks for the learner wrappers.

    Each task owns its scene and checks its requirements in ``check_bindings()``.
    Use GroupedSceneOptions directly with GroupedEnv for physics-only layouts.

    The first task supplies the default runner.
    Shared clock and recording overrides apply to every child.
    """

    tasks: tuple[EdenRLConfig, ...] = Field(min_length=1)
    env_options: BatchEnvOptions
    runner_options: ConfigurableOptions | None = None
    grouping: GroupingOptions = Field(default_factory=GroupingOptions)
    _original_settings: dict = PrivateAttr(default_factory=dict)

    def model_post_init(self, context) -> None:
        super().model_post_init(context)
        # Batch overrides may legitimately differ from the values the source tasks had.
        self._original_settings = {
            key: getattr(self.tasks[0].env_options, key)
            for key in ("sim_dt", "decimation", "episode_length_s", "record_final_observations")
        }

    def _check_shared_settings(self) -> None:
        _check_recording(self.tasks)
        _check_clocks(self.tasks)
        for key, original in self._original_settings.items():
            value = getattr(self.tasks[0].env_options, key)
            shared = getattr(self.env_options, key)
            if value != original and value != shared:
                raise ValueError(
                    f"All tasks changed {key} to {value!r}, but the batch uses {shared!r}. "
                    f"Set cfg.env_options.{key} = {value!r} or undo the task edits."
                )

    def _to_dict(self) -> dict:
        self._check_shared_settings()
        return super()._to_dict()

    def with_overrides_from_dict(self, data_dict: dict, source: str = "an override") -> Self:
        """Merge sparse sampling edits by scene ID for both list and mapping configs."""
        if isinstance(grouping := data_dict.get("grouping"), dict):
            grouping = GroupingOptions.normalize_overrides(grouping)
            sampling = self.grouping.sampling
            if isinstance(sampling, list) and isinstance(patch := grouping.get("sampling"), dict):
                # SavedConfig replaces lists wholesale. Apply sparse edits to a copy
                # first so untouched scenes and omitted fields keep their settings.
                rules = serialize_obj_with_metadata(sampling)
                for index, change in patch.items():
                    if not 0 <= index < len(rules):
                        raise ValueError(f"sampling scene index {index} must be in [0, {len(rules)}).")
                    rules[index] = _deep_merge(rules[index], change) if isinstance(change, dict) else change
                grouping["sampling"] = rules
            data_dict = {**data_dict, "grouping": grouping}
        return super().with_overrides_from_dict(data_dict, source=source)

    @property
    def observation_options(self):
        return self.tasks[0].observation_options

    def _resolved_tasks(self) -> list[EdenRLConfig]:
        """Check bindings and build from the same effective runner and recording settings."""
        self._check_shared_settings()
        shared = BatchEnvOptions.model_validate(self.env_options.model_dump(), strict=True)
        return [
            task.updated(
                env_options=shared.for_task(task, task.env_options.num_envs),
                # updated() unlocks the result recursively, including replacement values.
                runner_options=deepcopy(self.runner_options),
            )
            for task in self.tasks
        ]

    def check_bindings(self) -> None:
        """Check all tasks, selectors, replay identity and the native scene budget without building."""
        # GroupedEnv construction only resolves the plan. Keep one validation path.
        GroupedEnv.from_config(self)

    @classmethod
    def from_configs(
        cls, tasks: Sequence[EdenRLConfig], *, num_envs: int | None = None, **grouping: Unpack[_GroupingKwargs]
    ) -> Self:
        """Copy the tasks and selectors without modifying the originals.

        The default global batch size is the tasks' common row count. Pass num_envs
        when sizes differ. Call check_bindings() to validate before creating the env.
        """
        if not tasks:
            raise ValueError("Supply at least one RL task.")
        for i, task in enumerate(tasks):
            if not isinstance(task, EdenRLConfig):
                raise TypeError(
                    f"tasks[{i}] is a {type(task).__name__}. Use EdenRLConfig tasks for learning "
                    "or GroupedEnv.from_configs for physics-only scenes."
                )
        _check_recording(tasks)
        size = _batch_size(tasks, num_envs)
        owned = tuple(task.updated() for task in tasks)
        return cls(
            tasks=owned,
            # A common value at copy time must not become an implicit override of future child edits.
            env_options=BatchEnvOptions.from_tasks(owned, size, inherit_layout=True),
            runner_options=deepcopy(owned[0].runner_options),
            grouping=GroupingOptions.model_validate(deepcopy(grouping)),
        )


@dataclass(frozen=True)
class _Actions:
    batch: GroupedEnv

    @property
    def total_action_dim(self):
        return self.batch.groups[0].env.action_manager.total_action_dim

    @property
    def action_term_dim(self):
        return self.batch.groups[0].env.action_manager.action_term_dim

    @property
    def active_terms(self):
        return self.batch.groups[0].env.action_manager.active_terms

    @property
    def action(self):
        return self.batch.gather(lambda env: env.action_manager.action)


@dataclass(frozen=True)
class _Observations:
    batch: GroupedEnv

    @property
    def group_term_names(self):
        return self.batch.groups[0].env.observation_manager.group_term_names

    @property
    def group_obs_dim(self):
        return self.batch.groups[0].env.observation_manager.group_obs_dim

    @property
    def update_intervals(self) -> dict[tuple[str, str], int]:
        # The built contract verifies every active child's group-qualified cadence.
        return self.batch.groups[0].env.observation_manager.update_intervals

    def compute(self):
        self.batch._write_clocks()
        return self.batch._gather([group.env.observation_manager.compute() for group in self.batch.groups])


@dataclass(frozen=True)
class _Terminations:
    batch: GroupedEnv

    @property
    def solver_errors(self):
        return self.batch.gather(lambda env: _rl_child(env).termination_manager.solver_errors)


@dataclass(frozen=True)
class _Rewards:
    batch: GroupedEnv

    @property
    def group_term_names(self):
        return _rl_child(self.batch.groups[0].env).reward_manager.group_term_names

    def get_group_reward(self, group: str) -> torch.Tensor:
        return self.batch.gather(lambda env: _rl_child(env).reward_manager.get_group_reward(group))


def _extras(groups: tuple[SceneGroup, ...], infos):
    # Some scalars describe completed episodes, others a curriculum or throughput.
    # Preserve the source labels instead of inventing a reduction.
    return {
        "groups": tuple(infos),
        "log": {
            f"{group.log_key}/{name}": value
            for group, info in zip(groups, infos, strict=True)
            for name, value in (info.get("log") or {}).items()
        },
    }


_Step = TypeVar("_Step", bound=VecEnvStep, default=VecEnvStep, covariant=True)


class GroupedEnv(Generic[_Step]):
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
        self._env_options: EnvOptions | BatchEnvOptions = env_options.updated()
        self._sim_dt = env_options.sim_dt
        self._scene_options = scene_options._validated().updated()
        self.training = True
        self._grouping: _GroupingKwargs = {}
        self.action_manager = _Actions(self)
        self.observation_manager = _Observations(self)
        self.termination_manager = _Terminations(self)
        self.reward_manager = _Rewards(self)
        self._configs: tuple[EdenConfig, ...] = ()
        self._plan = plan if plan is not None else self._scene_options.plan(self._env_options.num_envs)
        if plan is not None:
            plan.validate_for(self._scene_options, self._env_options.num_envs)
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

    @overload
    @classmethod
    def from_configs(
        cls,
        configs: Sequence[EdenRLConfig],
        *,
        num_envs: int | None = None,
        eval_mode: bool = False,
        **grouping: Unpack[_GroupingKwargs],
    ) -> GroupedEnv[LearnerStep]: ...

    @overload
    @classmethod
    def from_configs(
        cls,
        configs: Sequence[EdenConfig],
        *,
        num_envs: int | None = None,
        eval_mode: bool = False,
        **grouping: Unpack[_GroupingKwargs],
    ) -> GroupedEnv[VecEnvStep]: ...

    @classmethod
    def from_configs(
        cls,
        configs: Sequence[EdenConfig],
        *,
        num_envs: int | None = None,
        plan: ScenePlan | None = None,
        max_groups: int | None = None,
        compatibility: Compatibility = "strict",
        eval_mode: bool = False,
        **grouping,
    ) -> GroupedEnv[VecEnvStep]:
        """Keep each complete task config and require a common clock and dense policy interface.

        The default global row count is the tasks' common num_envs. Extra keywords configure
        GroupedSceneOptions. The local row count and compiled morph order change in each child.
        Renderer options, cameras and sensors remain child-local.
        """
        if not configs:
            raise ValueError("Supply at least one EdenConfig.")
        _check_recording(configs)
        num_envs = _batch_size(configs, num_envs)
        _check_tasks(configs, compatibility)
        first = configs[0]
        batch = cls(
            env_options=first.env_options.updated(num_envs=num_envs),
            scene_options=GroupedSceneOptions(grouped_scenes=[cfg.scene_options for cfg in configs], **grouping),
            plan=plan,
            max_groups=max_groups,
        )
        batch.training = not eval_mode
        if isinstance(first, EdenRLConfig):
            batch._env_options = BatchEnvOptions.from_tasks(configs, num_envs)
        # Keep replay strict only when the caller supplied a plan. Editable snapshots
        # of automatically planned tasks should recompile when their inputs change.
        batch._grouping = cast(
            _GroupingKwargs, dict(deepcopy(grouping), plan=plan, max_groups=max_groups, compatibility=compatibility)
        )
        batch._configs = tuple(cfg.updated() for cfg in configs)
        return batch

    @classmethod
    def from_config(
        cls, cfg: GroupedRLConfig, *, show_viewer: bool = False, eval_mode: bool = False
    ) -> GroupedEnv[LearnerStep]:
        if show_viewer:
            raise ValueError("Grouped tasks use headless operation. Use show_viewer=False.")
        grouping = cfg.grouping.as_kwargs()
        return cls.from_configs(
            cfg._resolved_tasks(), num_envs=cfg.env_options.num_envs, eval_mode=eval_mode, **grouping
        )

    def _task_env_options(self, task: EdenConfig, num_envs: int) -> EnvOptions:
        """Apply the shared clock and recording settings without replacing scene-specific options."""
        if isinstance(self._env_options, BatchEnvOptions):
            return self._env_options.for_task(task, num_envs)
        return task.env_options.updated(
            num_envs=num_envs,
            sim_dt=self.env_options.sim_dt,
            decimation=self.env_options.decimation,
            episode_length_s=self.env_options.episode_length_s,
            record_final_observations=self.env_options.record_final_observations,
        )

    @property
    def config(self) -> GroupedRLConfig:
        """Independent snapshot of an RL batch. Physics-only batches have no learner config."""
        if not self.is_rl:
            raise TypeError("Training requires a batch of EdenRLConfig tasks.")
        tasks = [
            task.model_copy(update={"env_options": self._task_env_options(task, task.env_options.num_envs)})
            for task in cast(tuple[EdenRLConfig, ...], self._configs)
        ]
        return GroupedRLConfig.from_configs(tasks, num_envs=self.num_envs, **self._grouping)

    @property
    def is_rl(self) -> bool:
        return bool(self._configs) and all(isinstance(cfg, EdenRLConfig) for cfg in self._configs)

    @property
    def unwrapped(self) -> Self:
        if not self.is_rl:
            raise TypeError("Training requires a batch of EdenRLConfig tasks.")
        return self

    @property
    def plan(self) -> ScenePlan:
        """The assignment used for row routing and checkpoint identity throughout this batch."""
        return self._plan

    @property
    def num_envs(self) -> int:
        """Global row count fixed by the plan. Create a new batch to resize."""
        return len(self._plan.env_variant_idx)

    @property
    def env_options(self) -> EnvOptions | BatchEnvOptions:
        """Set the shared clock and final-observation flag before build. The plan fixes the row count."""
        return self._env_options

    @property
    def dt(self) -> float:
        return self.env_options.sim_dt * self.env_options.decimation

    @property
    def device(self) -> torch.device:
        return self.groups[0].env.device

    @property
    def max_episode_length(self) -> int:
        return _rl_child(self.groups[0].env).max_episode_length

    @property
    def common_step_counter(self) -> int:
        return _rl_child(self.groups[0].env).common_step_counter

    @common_step_counter.setter
    def common_step_counter(self, value: int) -> None:
        for group in self.groups:
            _rl_child(group.env).common_step_counter = value

    def summary(self) -> str:
        return f"GroupedEnv with {self.num_envs} rows across {len(self.groups)} native scenes."

    seed = staticmethod(EnvBase.seed)

    @property
    def episode_length_buf(self) -> torch.Tensor:
        """Writable global episode clocks. Allocate only when a learner needs them."""
        self._require_built()
        if self._clocks is None:
            with torch.inference_mode(False):
                self._clocks = torch.empty_like(self._variants)
            self._read_clocks()
        return self._clocks

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        if value.shape != (self.num_envs,) or value.dtype != torch.long:
            raise ValueError(f"Expected episode lengths of shape ({self.num_envs},) and dtype torch.long.")
        self.episode_length_buf.copy_(value)
        self._write_clocks()

    def _write_clocks(self) -> None:
        # Both episode_length_buf = ... and episode_length_buf.copy_(...) are in use by learners.
        if self._clocks is None:
            return
        for group in self.groups:
            group.env.episode_length_buf.copy_(self._clocks.index_select(0, group._rows))

    def _read_clocks(self) -> None:
        if self._clocks is None:
            return
        for group in self.groups:
            self._clocks.index_copy_(0, group._rows, group.env.episode_length_buf)

    def state_dict(self) -> dict:
        return {
            "common_step_counter": self.common_step_counter,
            "scene_plan": self.plan.fingerprint,
            "task_classes": [config_qualname(task) for task in self._configs],
            "children": [_rl_child(group.env).state_dict() for group in self.groups],
        }

    def load_state_dict(self, state: dict) -> None:
        """Validate every child before restoring any schedule counters."""
        if not isinstance(state.get("scene_plan"), str):
            raise ValueError("Checkpoint is missing a scene plan fingerprint. Supply a complete grouped checkpoint.")
        tasks = state.get("task_classes")
        if not isinstance(tasks, list) or not tasks or not all(isinstance(task, str) for task in tasks):
            raise ValueError("Checkpoint needs the saved task classes in declaration order.")
        children = state.get("children")
        step = state.get("common_step_counter")
        if type(step) is not int or step < 0 or not isinstance(children, list) or not children:
            raise ValueError("Checkpoint needs a nonnegative integer step counter and one child per physical scene.")
        for index, child in enumerate(children):
            child_step = child.get("common_step_counter") if isinstance(child, dict) else None
            if type(child_step) is not int or child_step != step:
                raise ValueError(
                    f"Checkpoint child {index} has step counter {child_step!r}. Expected the integer {step}."
                )
        if len(tasks) != len(self._configs) or not all(
            same_config_class(saved, config_qualname(task)) for saved, task in zip(tasks, self._configs, strict=True)
        ):
            raise GroupedCheckpointMismatch(
                "Checkpoint tasks do not match this batch. Use the original task classes in order."
            )
        if state["scene_plan"] != self.plan.fingerprint:
            raise GroupedCheckpointMismatch(
                "Checkpoint scene plan does not match this batch. Restore with the original plan."
            )
        if len(children) != len(self.groups):
            raise ValueError(
                f"Checkpoint contains {len(children)} children. The matching plan requires {len(self.groups)}."
            )
        for group, saved in zip(self.groups, children, strict=True):
            _rl_child(group.env).load_state_dict(saved)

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
    def env_scene_idx(self) -> torch.Tensor:
        """Declared layout IDs, independent of split or unassigned layouts."""
        return self.env_variant_idx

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
        if self.env_options.sim_dt != self._sim_dt:
            raise ValueError("Set sim_dt on the config before constructing the environment.")
        if self.env_options.num_envs != self.num_envs:
            raise ValueError(
                f"env_options.num_envs={self.env_options.num_envs} differs from the planned {self.num_envs} rows. "
                "Create a new GroupedEnv to change the batch size."
            )
        if isinstance(self._env_options, BatchEnvOptions):
            BatchEnvOptions.model_validate(self._env_options.model_dump(), strict=True)
        self.plan.validate_for(self._scene_options, self.num_envs)
        groups = []
        signature = None
        reference = None
        planned = self.plan.groups
        counts = Counter(part.scene_idx for part in planned)
        parts: Counter[int] = Counter()
        with ExitStack() as stack:
            for group in planned:
                variant = group.scene_idx
                count = len(group.envs_idx)
                scene = self._scene_options.grouped_scenes[variant].updated()
                scene._variant_slots = dict(group.slots)
                try:
                    if self._configs:
                        cfg = self._configs[variant]
                        cfg = cfg.updated(env_options=self._task_env_options(cfg, count), scene_options=scene)
                        child = env_class_for_config(cfg).from_config(cfg, eval_mode=not self.training)
                    else:
                        assert isinstance(self._env_options, EnvOptions)
                        child = EnvBase(env_options=self._env_options.updated(num_envs=count), scene_options=scene)
                    stack.callback(child.destroy)
                    child.scene_options._variant_slots.clear()
                    child.build()
                    if self._configs:
                        schema = _built_contract(child)
                        if signature is None:
                            signature, reference = schema, variant
                        else:
                            for field_name, expected in signature.items():
                                if schema[field_name] != expected:
                                    raise ValueError(
                                        f"Scene {variant} has incompatible {field_name} {schema[field_name]!r}. "
                                        f"Expected {expected!r} from scene {reference}. Match this field or use separate batches."
                                    )
                except Exception as exc:
                    exc.add_note(f"While building grouped_scenes[{variant}] with {count} environments.")
                    raise
                rows = torch.tensor(group.envs_idx, dtype=torch.long, device=child.device)
                log_key = f"group_{variant}"
                if counts[variant] > 1:
                    log_key += f"_part_{parts[variant]}"
                    parts[variant] += 1
                groups.append(SceneGroup(variant, child, rows, log_key))

            device = groups[0].env.device
            self._variants = torch.tensor(self.plan.env_variant_idx, dtype=torch.long, device=device)
            self._physical = torch.empty_like(self._variants)
            self._local = torch.empty_like(self._variants)
            for index, child_group in enumerate(groups):
                self._physical[child_group._rows] = index
                self._local[child_group._rows] = torch.arange(child_group.env.num_envs, device=device)
            self._clocks: torch.Tensor | None = None
            # Wrappers query this same object after build. Keep it consistent with the live children.
            self._env_options.lock()
            stack.callback(self._env_options.unlock)
            self._resources = stack.pop_all()
            self._groups = tuple(groups)

    def destroy(self) -> None:
        """Tear down every child, including when another child's teardown fails."""
        if self.is_built:
            self._groups = ()
            del self._variants, self._local, self._physical, self._clocks
            self._resources.close()

    def step(self, action: LearnerAction | None = None) -> _Step:
        """Scatter dense or named actions, preserving omitted terms and global row order."""
        groups = self.groups
        if isinstance(action, dict):
            widths = dict(zip(self.action_manager.active_terms, self.action_manager.action_term_dim, strict=True))
            for name, value in action.items():
                if name not in widths:
                    raise KeyError(f"Unknown action term {name!r}. Active terms are {list(widths)}.")
                expected = (self.num_envs, widths[name])
                if not isinstance(value, torch.Tensor) or value.shape != expected:
                    raise ValueError(f"Expected action term {name!r} to have shape {expected}.")
            action = {name: value.to(self._variants.device) for name, value in action.items()}
        elif action is not None:
            expected = (self.num_envs, groups[0].env.action_manager.total_action_dim)
            if not isinstance(action, torch.Tensor) or action.shape != expected:
                raise ValueError(f"Expected a dense action tensor of shape {expected}.")
            action = action.to(self._variants.device)
        try:
            self._write_clocks()
            results = []
            for child in groups:
                if isinstance(action, dict):
                    local = {name: value.index_select(0, child._rows) for name, value in action.items()}
                else:
                    local = None if action is None else action.index_select(0, child._rows)
                results.append(child.env.step(local))
            obs, reward, done, timeout, extras = zip(*results, strict=True)
            self._read_clocks()
            info = _extras(groups, extras)
            if any("final_observations" in child for child in extras):
                info["final_observations"] = self._gather([child.get("final_observations") for child in extras])
            # The RL overloads only construct children that return all three RL tensors.
            return cast(
                _Step,
                (
                    self._gather(obs),
                    self._gather(reward),
                    self._gather(done),
                    self._gather(timeout),
                    info,
                ),
            )
        except BaseException:
            # Earlier children may already have advanced. Never continue with divergent clocks.
            self.destroy()
            raise

    def reset(self, envs_idx: slice | torch.Tensor | None = None, *, seed: int | None = None) -> VecEnvReset:
        """Reset selected global rows once each without changing assignments."""
        groups = self.groups
        local_ids = [None] * len(groups)
        advance = True
        if envs_idx is not None:
            selected = torch.zeros(self.num_envs, dtype=torch.bool, device=self._variants.device)
            selected[sanitize_envs_idx(envs_idx, self.num_envs, prefer_slice=False)] = True
            local_ids = [selected[group._rows].nonzero().flatten() for group in groups]
            advance = any(ids.numel() for ids in local_ids)
        if seed is not None:
            self.seed(seed)
        observations, extras = [], []
        try:
            self._write_clocks()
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
            self._read_clocks()
            return self._gather(observations), _extras(groups, extras)
        except BaseException:
            self.destroy()
            raise

    def gather(self, read: Callable[[EnvBase], torch.Tensor]) -> torch.Tensor:
        """Collect a per-row tensor from every child in global environment order."""
        self._require_built()
        self._write_clocks()  # The callback can read a clock that the learner just modified in place.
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

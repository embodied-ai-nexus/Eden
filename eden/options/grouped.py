"""Declarative scene membership and per-layout sampling policies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal, Never, Self, Unpack
from typing_extensions import TypedDict

from pydantic import AliasChoices, ConfigDict, Field, StrictInt, field_validator

from eden.options.entities import SceneOptions
from eden.options.options import ConfigurableOptions

if TYPE_CHECKING:
    from eden.envs.scene_plan import ScenePlan

Weight = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


def _refuse_edit(*args, **kwargs) -> Never:
    raise RuntimeError("Scene selectors are locked. Use cfg.updated() to edit an independent copy.")


class _LockedList(list):
    """Keep list equality and serialization while disallowing in-place edits."""

    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse_edit
    append = clear = extend = insert = pop = remove = reverse = sort = _refuse_edit

    def __reduce__(self):
        # Reconstruct in one call. Pickle's default would append to an empty locked list.
        return type(self), (list(self),)


class _LockedDict(dict):
    __setitem__ = __delitem__ = __ior__ = _refuse_edit
    clear = pop = popitem = setdefault = update = _refuse_edit

    def __reduce__(self):
        return type(self), (dict(self),)


def _selector_container(value, locked: bool):
    if isinstance(value, list):
        return (_LockedList if locked else list)(_selector_container(v, locked) for v in value)
    if isinstance(value, dict):
        return (_LockedDict if locked else dict)((k, _selector_container(v, locked)) for k, v in value.items())
    return value


class _SelectorOptions(ConfigurableOptions):
    """Detach mutable selector containers on lock. The base class handles nested options."""

    def lock(self) -> None:
        if not self._locked:
            super().lock()
            self._set_container_lock(True)

    def unlock(self) -> None:
        if self._locked:
            super().unlock()
            self._set_container_lock(False)

    def _set_container_lock(self, locked: bool) -> None:
        # Change representation only, without marking any default field explicitly set.
        for name in type(self).model_fields:
            value = self.__dict__[name]
            if isinstance(value, (list, dict)):
                self.__dict__[name] = _selector_container(value, locked)


class VariantSamplingOptions(_SelectorOptions):
    """Choose named variants inside one scene. Each combination names every bank exactly once.

    Cartesian sampling covers the full product when it fits. Paired sampling aligns each bank's
    balanced blocks. Random sampling draws independently with replacement. Weights apply to explicit
    combinations. In random mode, variant_weights instead weights individual banks. Matching tags
    restrict the product to variants sharing a label across the named banks.
    """

    model_config = ConfigDict(revalidate_instances="always")
    mode: Literal["cartesian", "paired", "random"] = "cartesian"
    combinations: list[dict[str, StrictInt]] | None = Field(default=None, min_length=1)
    weights: list[Weight] | None = None
    variant_weights: dict[str, list[Weight]] | None = Field(default=None, min_length=1)
    match_tags: dict[str, list[str]] | None = Field(default=None, min_length=2)


class SceneGroupingKwargs(TypedDict, total=False):
    """Keyword interface shared by both factories, including the legacy scene ID spelling."""

    env_scene_idx: list[int] | None
    env_variant_idx: list[int] | None
    weights: list[float] | None
    assignment: Literal["balanced", "random"]
    seed: int
    sampling: list[VariantSamplingOptions] | dict[int, VariantSamplingOptions] | None
    asset_revision: str


class SceneGroupingOptions(_SelectorOptions):
    """Layout selection and entity sampling shared by physics and learning configs."""

    # Preserve the serialized name so version 1 scene plans keep their replay identity.
    env_variant_idx: list[StrictInt] | None = Field(
        default=None, validation_alias=AliasChoices("env_variant_idx", "env_scene_idx")
    )
    weights: list[Weight] | None = None
    assignment: Literal["balanced", "random"] = "balanced"
    seed: StrictInt = Field(default=0, ge=0)
    sampling: list[VariantSamplingOptions] | dict[int, VariantSamplingOptions] | None = None
    asset_revision: str = ""

    @field_validator("sampling", mode="before")
    @classmethod
    def _sampling_indices(cls, value):
        if not isinstance(value, dict):
            return value
        # JSON object keys are strings. Accept only their canonical integer spelling,
        # and reject collisions before Pydantic can silently overwrite a sampling rule.
        rules = {}
        for key, rule in value.items():
            index = int(key) if isinstance(key, str) and key.isascii() and key.isdecimal() else key
            if type(index) is not int or str(index) != str(key) or index in rules:
                raise ValueError(f"Invalid or duplicate sampling scene index {key!r}. Use one integer ID per layout.")
            rules[index] = rule
        return rules

    @classmethod
    def normalize_overrides(cls, updates: dict) -> dict:
        """Use the same field names and scene IDs as the live config before a partial merge."""
        updates = updates.copy()
        if "env_scene_idx" in updates:
            if "env_variant_idx" in updates:
                raise ValueError("Pass only env_scene_idx. The legacy env_variant_idx names the same scene IDs.")
            updates["env_variant_idx"] = updates.pop("env_scene_idx")
        if "sampling" in updates:
            # A JSON patch for "1" must update the existing integer key 1, preserving the rest of that rule.
            updates["sampling"] = cls._sampling_indices(updates["sampling"])
        return updates

    @property
    def env_scene_idx(self) -> list[int] | None:
        """Explicit declared scene IDs in global row order, before automatic assignment."""
        return self.env_variant_idx

    @env_scene_idx.setter
    def env_scene_idx(self, value: list[int] | None) -> None:
        self.env_variant_idx = value

    def updated(self, **updates) -> Self:
        """Copy the selectors, accepting either spelling of the layout IDs."""
        return super().updated(**self.normalize_overrides(updates))


class GroupedSceneOptions(SceneGroupingOptions):
    """Complete alternative layouts, each with independent entity banks and a stable declaration ID.

    Use scene weights or supply an exact scene ID per global row. Each entry of sampling applies to
    the corresponding scene. Bump asset_revision when replacing asset contents at an unchanged path.
    """

    grouped_scenes: list[SceneOptions] = Field(min_length=1)

    if TYPE_CHECKING:
        # Pydantic's generated signature cannot express both validation aliases.
        def __init__(self, *, grouped_scenes: list[SceneOptions], **selectors: Unpack[SceneGroupingKwargs]): ...

    def _validated(self) -> Self:
        """Validate edits without dumping concrete entities through their base schemas."""
        # updated() checks field names only. Keep unset None fields absent, as in Eden's
        # config serialization, so revalidation preserves the replay fingerprint.
        fields = {
            name: getattr(self, name)
            for name in type(self).model_fields
            if name in self.model_fields_set or getattr(self, name) is not None
        }
        if isinstance(self.sampling, dict):
            count = len(self.grouped_scenes)
            for index in self.sampling:
                if type(index) is not int or not 0 <= index < count:
                    raise ValueError(f"sampling scene index {index!r} must be in [0, {count}).")
            fields["sampling"] = [self.sampling.get(i, VariantSamplingOptions()) for i in range(count)]
        elif isinstance(self.sampling, list):
            # Parse mapping edits through the same path as an authored options instance.
            fields["sampling"] = [
                VariantSamplingOptions.model_validate(rule, strict=True) if isinstance(rule, dict) else rule
                for rule in self.sampling
            ]
        return type(self).model_validate(fields, strict=True)

    def plan(self, num_envs: int) -> ScenePlan:
        """Resolve scene and entity choices without constructing any simulation resources."""
        from eden.envs.scene_plan import ScenePlan

        return ScenePlan.compile(self, num_envs)

"""Declarative scene membership and per-layout sampling policies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal, Self, Unpack
from typing_extensions import TypedDict

from pydantic import AliasChoices, ConfigDict, Field, StrictInt

from eden.options.entities import SceneOptions
from eden.options.options import ConfigurableOptions

if TYPE_CHECKING:
    from eden.envs.scene_plan import ScenePlan

Weight = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class VariantSamplingOptions(ConfigurableOptions):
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


class SceneGroupingOptions(ConfigurableOptions):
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

    @property
    def env_scene_idx(self) -> list[int] | None:
        """Explicit declared scene IDs in global row order, before automatic assignment."""
        return self.env_variant_idx

    @env_scene_idx.setter
    def env_scene_idx(self, value: list[int] | None) -> None:
        self.env_variant_idx = value

    def updated(self, **updates) -> Self:
        """Copy the selectors, accepting either spelling of the layout IDs."""
        if "env_scene_idx" in updates:
            if "env_variant_idx" in updates:
                raise ValueError("Pass only env_scene_idx. The legacy env_variant_idx names the same scene IDs.")
            updates["env_variant_idx"] = updates.pop("env_scene_idx")
        return super().updated(**updates)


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

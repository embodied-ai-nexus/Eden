"""Declarative scene membership and per-layout sampling policies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import ConfigDict, Field, StrictInt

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


class GroupedSceneOptions(ConfigurableOptions):
    """Complete alternative layouts, each with independent entity banks and a stable declaration ID.

    Use scene weights or supply an exact scene ID per global row. Each entry of sampling applies to
    the corresponding scene. Bump asset_revision when replacing asset contents at an unchanged path.
    """

    grouped_scenes: list[SceneOptions] = Field(min_length=1)
    env_variant_idx: list[StrictInt] | None = None
    weights: list[Weight] | None = None
    assignment: Literal["balanced", "random"] = "balanced"
    seed: StrictInt = Field(default=0, ge=0)
    sampling: list[VariantSamplingOptions] | None = None
    asset_revision: str = ""

    def _validated(self) -> Self:
        """Validate edits without dumping concrete entities through their base schemas."""
        # updated() checks field names only. Keep unset None fields absent, as in Eden's
        # config serialization, so revalidation preserves the replay fingerprint.
        fields = {
            name: getattr(self, name)
            for name in type(self).model_fields
            if name in self.model_fields_set or getattr(self, name) is not None
        }
        if isinstance(self.sampling, list):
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

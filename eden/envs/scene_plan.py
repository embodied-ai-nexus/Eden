"""Resolve logical scene choices before allocating solvers. All indices here are host-side."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from fractions import Fraction
from itertools import combinations, groupby
from typing import Literal

from pydantic import BaseModel, ConfigDict

from eden.options import GroupedEntityOptions, GroupedSceneOptions, SceneOptions, VariantSamplingOptions
from eden.utils.configs import serialize_obj_with_metadata


def _allocate(n: int, count: int, weights: list[float] | None = None, rng: random.Random | None = None) -> list[int]:
    """Largest remainders, with declaration order breaking ties, or seeded independent draws."""
    if weights is not None:
        if (
            len(weights) != count
            or any(not math.isfinite(w) or w < 0 for w in weights)
            or not 0 < sum(weights) < math.inf
        ):
            raise ValueError(f"Expected {count} finite nonnegative weights with positive finite total, got {weights}.")
    if rng is not None:
        return rng.choices(range(count), weights=weights, k=n)
    if weights is None:
        size, extra = divmod(n, count)
        return [i for i in range(count) for _ in range(size + (i < extra))]
    # Compare exact remainders of the declared decimal weights. Subtracting the integer
    # part of a float quota can make 5 + 1/3 lose a tie with 1 + 1/3.
    masses = [Fraction(str(w)) for w in weights]
    total = sum(masses)
    sizes, remainders = zip(*(divmod(w * n, total) for w in masses), strict=True)
    sizes = list(sizes)
    for i in sorted(range(count), key=remainders.__getitem__, reverse=True)[: n - sum(sizes)]:
        sizes[i] += 1
    return [i for i, size in enumerate(sizes) for _ in range(size)]


def _banks(scene: SceneOptions) -> dict[str, int]:
    sizes = {}
    for name, entity in scene.named_entities().items():
        if isinstance(entity, GroupedEntityOptions):
            if not entity.grouped_entities:
                raise ValueError(f"Empty grouped_entities for {name!r}. Declare at least one variant.")
            entity.check_variants()
            sizes[name] = len(entity.grouped_entities)
    return sizes


def _decode(axes: Sequence[Sequence[int]], rank: int, *, cover: bool = False) -> tuple[int, ...]:
    """Decode one product rank. For small batches, cycle every axis before repeating a variant.

    The widest axis supplies the phase. Holding that phase fixed, each other axis is a rotation
    of its own mixed-radix digit. This permutation visits each tuple once, even for equal sizes.
    """
    values = [0] * len(axes)
    pivot, phase = -1, 0
    if cover and axes:
        pivot = max(range(len(axes)), key=lambda i: len(axes[i]))
        rank, phase = divmod(rank, len(axes[pivot]))
        values[pivot] = axes[pivot][phase]
    for i in reversed(range(len(axes))):
        if i != pivot:
            rank, digit = divmod(rank, len(axes[i]))
            values[i] = axes[i][(digit + phase) % len(axes[i])]
    return tuple(values)


def _sample(
    banks: dict[str, int], n: int, rule: VariantSamplingOptions, rng: random.Random
) -> tuple[int, list[tuple[int, ...]]]:
    """Return the allowed count and the selected tuples, using space proportional to the input and batch."""
    names = tuple(banks)
    if rule.variant_weights is not None:
        if rule.mode != "random" or rule.combinations is not None:
            raise ValueError("variant_weights requires random sampling without explicit combinations.")
        for name, weights in rule.variant_weights.items():
            if name not in banks or len(weights) != banks[name] or not 0 < sum(weights) < math.inf:
                raise ValueError(f"Invalid variant_weights for {name!r}. Supply positive total mass per bank: {banks}.")
    if rule.mode == "paired":
        if rule.combinations is not None or rule.match_tags is not None or rule.weights is not None:
            raise ValueError(
                "Paired banks already determine the assignment. Remove combinations, match_tags and weights."
            )
        columns = [_allocate(n, size) for size in banks.values()]
        rows = list(zip(*columns, strict=True)) if columns else [()] * n
        return len(set(rows)), rows
    if rule.combinations is not None:
        if rule.match_tags is not None:
            raise ValueError("Use either explicit combinations or match_tags.")
        choices = []
        for i, row in enumerate(rule.combinations):
            if row.keys() != banks.keys():
                raise ValueError(f"combinations[{i}] names {list(row)}. Supply exactly {list(names)}.")
            for name, index in row.items():
                if type(index) is not int or not 0 <= index < banks[name]:
                    raise ValueError(f"combinations[{i}][{name!r}]={index!r} must be in [0, {banks[name]}).")
            choices.append(tuple(row[name] for name in names))
        if len(set(choices)) != len(choices) and (
            rule.weights is not None or len(choices) != n or rule.mode == "random"
        ):
            raise ValueError(
                "Duplicate combinations require one unweighted row per environment. Otherwise use weights."
            )
        indices = _allocate(n, len(choices), rule.weights, rng if rule.mode == "random" else None)
        return len(set(choices)), [choices[i] for i in indices]
    if rule.weights is not None:
        raise ValueError("Entity weights require an explicit list of combinations.")

    # Matching partitions the product into disjoint products, one per common tag. Untagged banks
    # remain independent. Keep each candidate list once, including across untagged slots.
    axes = {name: range(size) for name, size in banks.items()}
    buckets = {}
    for name, labels in (rule.match_tags or {}).items():
        if name not in banks or len(labels) != banks[name] or not all(labels):
            raise ValueError(f"match_tags[{name!r}] needs one nonempty label per variant. Available banks: {banks}.")
        by_tag = defaultdict(list)
        for i, label in enumerate(labels):
            by_tag[label].append(i)
        buckets[name] = by_tag
    if buckets:
        common = set.intersection(*(set(groups) for groups in buckets.values()))
        if not common:
            raise ValueError(f"No common match_tags value across {list(buckets)}.")
        families = [[buckets[name][tag] if name in buckets else axes[name] for name in names] for tag in sorted(common)]
    else:
        families = [list(axes.values())]
    sizes = [math.prod(map(len, family)) for family in families]
    total = sum(sizes)
    rows = []
    if rule.mode == "random":
        # Family mass factors into the product of the sums of the compatible weights in each bank.
        # Accumulating logs also works for catalogs whose product exceeds floating-point range.
        per_bank = rule.variant_weights or {}
        logs = []
        for family in families:
            masses = [
                sum(per_bank[name][i] for i in ids) if name in per_bank else len(ids)
                for name, ids in zip(names, family, strict=True)
            ]
            logs.append(sum(map(math.log, masses)) if all(masses) else -math.inf)
        peak = max(logs)
        if peak == -math.inf:
            raise ValueError("No compatible combination has positive weight.")
        draws = rng.choices(range(len(families)), [math.exp(x - peak) for x in logs], k=n)
        targets = defaultdict(list)
        for row, index in enumerate(draws):
            targets[index].append(row)
        rows = [()] * n
        for index, positions in targets.items():
            columns = [
                rng.choices(ids, [per_bank[name][i] for i in ids] if name in per_bank else None, k=len(positions))
                for name, ids in zip(names, families[index], strict=True)
            ]
            if columns:
                for row, values in zip(positions, zip(*columns, strict=True), strict=True):
                    rows[row] = values
    elif n >= total:
        base, extra = divmod(n, total)
        for size, family in zip(sizes, families, strict=True):
            for i in range(size):
                rows.extend([_decode(family, i)] * (base + (extra > 0)))
                extra = max(0, extra - 1)
    elif len(families) == 1:
        rows = [_decode(families[0], rank, cover=True) for rank in range(n)]
    else:
        # First cover each tagged axis within its family. Untagged banks continue cycling across
        # families, so a one-row family need not force every free bank back to its first variant.
        minimum = [
            max((len(axis) for name, axis in zip(names, family, strict=True) if name in buckets), default=0)
            for family in families
        ]
        counts = [0] * len(sizes)
        remaining = n
        for limits in (minimum, sizes):
            active = [i for i, limit in enumerate(limits) if counts[i] < limit]
            while remaining and active:
                for i in active[:remaining]:
                    counts[i] += 1
                    remaining -= 1
                active = [i for i in active if counts[i] < limits[i]]
        for family, count in zip(families, counts, strict=True):
            offset = len(rows)
            for rank in range(count):
                decoded = _decode(family, rank, cover=True)
                rows.append(
                    tuple(
                        value if name in buckets else (value + offset) % banks[name]
                        for name, value in zip(names, decoded, strict=True)
                    )
                )
    return total, rows


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class SceneGroupPlan(_Record):
    """A physical child and its authored IDs in native morph order, one column per named bank."""

    scene_idx: int
    envs_idx: tuple[int, ...]
    slots: tuple[tuple[str, tuple[int, ...]], ...]


class LayoutPlan(_Record):
    """One declared layout, including layouts with no assigned environments."""

    scene_idx: int
    envs_idx: tuple[int, ...]
    names: tuple[str, ...]
    sizes: tuple[int, ...]
    choices: tuple[tuple[int, ...], ...]
    num_combinations: int

    def coverage(self) -> dict:
        """Report concrete tuples, unused variant IDs and pair counts without expanding the product."""
        columns = {name: Counter(row[i] for row in self.choices) for i, name in enumerate(self.names)}
        return {
            "scene": self.scene_idx,
            "rows": len(self.envs_idx),
            "allowed": self.num_combinations,
            "selected": len(set(self.choices)),
            "counts": {
                name: [columns[name][i] for i in range(size)] for name, size in zip(self.names, self.sizes, strict=True)
            },
            "unused": {
                name: [i for i in range(size) if i not in columns[name]]
                for name, size in zip(self.names, self.sizes, strict=True)
            },
            "pair_counts": {
                (self.names[i], self.names[j]): len({(row[i], row[j]) for row in self.choices})
                for i, j in combinations(range(len(self.names)), 2)
            },
        }

    def groups(self) -> tuple[SceneGroupPlan, ...]:
        """Lower selected tuples to the balanced blocks supported by stock Genesis.

        Keep the native banks when their existing assignment is exact. Otherwise consecutive
        frequencies k and k-1 can share a build by placing k first. Each distinct tuple then
        needs just one native slot per bank, regardless of its number of environments.
        """
        if not self.envs_idx:
            return ()
        if all(
            size <= len(self.choices) and [row[i] for row in self.choices] == _allocate(len(self.choices), size)
            for i, size in enumerate(self.sizes)
        ):
            return (SceneGroupPlan(scene_idx=self.scene_idx, envs_idx=self.envs_idx, slots=()),)
        members = defaultdict(list)
        for env, row in zip(self.envs_idx, self.choices, strict=True):
            members[row].append(env)
        ordered = sorted(members, key=lambda row: -len(members[row]))
        groups = []
        start = 0
        while start < len(ordered):
            largest = len(members[ordered[start]])
            end = start + 1
            while end < len(ordered) and len(members[ordered[end]]) >= largest - 1:
                end += 1
            block = ordered[start:end]
            ids = tuple(env for row in block for env in members[row])
            slots = []
            for i, name in enumerate(self.names):
                # Reuse one copy of a repeated morph if its contiguous runs are already balanced.
                column = tuple(row[i] for row in block)
                runs = tuple(key for key, _ in groupby(column))
                if len(runs) < len(column) and all(
                    runs[slot] == value
                    for slot, value in zip(
                        _allocate(len(ids), len(runs)), (r[i] for r in block for _ in members[r]), strict=True
                    )
                ):
                    column = runs
                slots.append((name, column))
            groups.append(SceneGroupPlan(scene_idx=self.scene_idx, envs_idx=ids, slots=tuple(slots)))
            start = end
        return tuple(groups)


class ScenePlan(_Record):
    """Immutable assignment in global row order. Serialize with model_dump_json and reload with model_validate_json."""

    version: Literal[1] = 1
    env_variant_idx: tuple[int, ...]
    layouts: tuple[LayoutPlan, ...]
    fingerprint: str

    @staticmethod
    def _fingerprint(options: GroupedSceneOptions, layouts: tuple[LayoutPlan, ...], assignment: tuple[int, ...]) -> str:
        # Include the actual rows, bank order, concrete option types and asset revision in replay identity.
        # Keep the version 1 order even when selectors are inherited from a common base.
        data = serialize_obj_with_metadata(options)
        data = {"grouped_scenes": data.pop("grouped_scenes"), **data}
        payload = [data, [layout.model_dump() for layout in layouts], assignment]
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()

    @classmethod
    def compile(cls, options: GroupedSceneOptions, num_envs: int) -> ScenePlan:
        """Resolve complete layouts first, then assign variants only within their own rows."""
        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError(f"num_envs must be a positive integer, got {num_envs!r}.")
        options = options._validated()
        count = len(options.grouped_scenes)
        if not count or (options.sampling is not None and len(options.sampling) != count):
            raise ValueError(f"Supply one sampling rule per scene and at least one scene. Got {count} scenes.")
        if options.env_variant_idx is None:
            rng = random.Random(f"{options.seed}:scenes") if options.assignment == "random" else None
            assignment = tuple(_allocate(num_envs, count, options.weights, rng))
        else:
            if options.weights is not None or options.assignment != "balanced":
                raise ValueError("Explicit env_variant_idx conflicts with scene weights or random assignment.")
            assignment = tuple(options.env_variant_idx)
            if len(assignment) != num_envs:
                raise ValueError(f"Supply one env_variant_idx per environment (num_envs={num_envs}).")
        members: list[list[int]] = [[] for _ in range(count)]
        for env, scene_id in enumerate(assignment):
            if type(scene_id) is not int or not 0 <= scene_id < count:
                raise ValueError(f"env_variant_idx[{env}]={scene_id!r} must be in [0, {count}).")
            members[scene_id].append(env)

        layouts = []
        for i, scene in enumerate(options.grouped_scenes):
            try:
                rule = options.sampling[i] if options.sampling is not None else VariantSamplingOptions()
                banks = _banks(scene)
                total, choices = _sample(banks, len(members[i]), rule, random.Random(f"{options.seed}:entities:{i}"))
            except ValueError as exc:
                raise ValueError(f"grouped_scenes[{i}] {exc}") from exc
            layouts.append(
                LayoutPlan(
                    scene_idx=i,
                    envs_idx=tuple(members[i]),
                    names=tuple(banks),
                    sizes=tuple(banks.values()),
                    choices=tuple(choices),
                    num_combinations=total,
                )
            )
        return cls(
            env_variant_idx=assignment,
            layouts=tuple(layouts),
            fingerprint=cls._fingerprint(options, tuple(layouts), assignment),
        )

    def validate_for(self, options: GroupedSceneOptions, num_envs: int) -> None:
        """Reject a stale or edited assignment before any simulation state is touched."""
        options = options._validated()
        if len(self.env_variant_idx) != num_envs:
            raise ValueError(
                f"ScenePlan does not match num_envs={num_envs}. It has {len(self.env_variant_idx)} rows. "
                "Remove the explicit plan to replan or restore the original batch size."
            )
        if self.fingerprint != self._fingerprint(options, self.layouts, self.env_variant_idx):
            raise ValueError(
                "ScenePlan does not match these layouts, assignments or asset revision. "
                "Restore the original options or remove the explicit plan to replan."
            )

    @property
    def env_scene_idx(self) -> tuple[int, ...]:
        """Declared layout IDs in global row order."""
        return self.env_variant_idx

    @property
    def groups(self) -> tuple[SceneGroupPlan, ...]:
        """Physical builds in declaration order. A scene may own several or none."""
        return tuple(group for layout in self.layouts for group in layout.groups())

    def coverage(self) -> list[dict]:
        """Report coverage even for unassigned layouts."""
        return [layout.coverage() for layout in self.layouts]

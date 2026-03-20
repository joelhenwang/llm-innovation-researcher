from __future__ import annotations

from collections import defaultdict

from research_lab.types import DatasetCatalogEntry, MixDeficitReport, MixRecipe, MixRecipeComponent


def _normalize(weights: dict[str, int]) -> dict[str, float]:
    total = sum(max(0, v) for v in weights.values())
    if total <= 0:
        return {}
    return {k: max(0, v) / total for k, v in weights.items()}


class StratifiedMixPlanner:
    def __init__(self, source_cap_ratio: float = 0.35) -> None:
        self.source_cap_ratio = max(0.05, min(1.0, source_cap_ratio))

    def desired_distribution(self, catalog: list[DatasetCatalogEntry]) -> dict[str, float]:
        pool: dict[str, int] = defaultdict(int)
        for entry in catalog:
            if not entry.has_text:
                continue
            pool[entry.stratum] += max(0, entry.estimated_tokens)
        return _normalize(pool)

    def build_recipe(
        self,
        catalog: list[DatasetCatalogEntry],
        target_tokens: int,
        base_recipe: MixRecipe | None = None,
    ) -> tuple[MixRecipe, MixDeficitReport]:
        valid = [entry for entry in catalog if entry.has_text and "read_error" not in " ".join(entry.quality_flags)]
        base_tokens = 0
        merged_components: dict[str, MixRecipeComponent] = {}
        if base_recipe is not None:
            for component in base_recipe.components:
                base_tokens += component.achieved_tokens or component.allocated_tokens
                merged_components[component.source_id] = MixRecipeComponent(
                    source_id=component.source_id,
                    path=component.path,
                    stratum=component.stratum,
                    format=component.format,
                    allocated_tokens=component.allocated_tokens,
                    achieved_tokens=component.achieved_tokens,
                )
        required = max(0, target_tokens - base_tokens)
        desired = self.desired_distribution(valid)

        if required == 0:
            recipe = MixRecipe(
                target_tokens=target_tokens,
                base_mix_id=base_recipe.base_mix_id if base_recipe else None,
                components=list(merged_components.values()),
                stratum_ratios=desired,
            )
            achieved = sum(c.achieved_tokens or c.allocated_tokens for c in recipe.components)
            deficit = MixDeficitReport(
                target_tokens=target_tokens,
                achieved_tokens=achieved,
                deficit_tokens=max(0, target_tokens - achieved),
                by_stratum={},
                partial=achieved < target_tokens,
            )
            return recipe, deficit

        cap_per_source = max(1, int(required * self.source_cap_ratio))
        by_stratum: dict[str, list[DatasetCatalogEntry]] = defaultdict(list)
        for entry in valid:
            by_stratum[entry.stratum].append(entry)
        for values in by_stratum.values():
            values.sort(key=lambda x: x.estimated_tokens, reverse=True)

        allocation_by_source: dict[str, int] = defaultdict(int)
        deficit_by_stratum: dict[str, int] = {}

        for stratum, ratio in desired.items():
            target_for_stratum = int(required * ratio)
            remaining = target_for_stratum
            for entry in by_stratum.get(stratum, []):
                if remaining <= 0:
                    break
                available = max(0, entry.estimated_tokens - allocation_by_source[entry.source_id])
                source_room = max(0, cap_per_source - allocation_by_source[entry.source_id])
                add = min(remaining, available, source_room)
                if add <= 0:
                    continue
                allocation_by_source[entry.source_id] += add
                remaining -= add
            if remaining > 0:
                deficit_by_stratum[stratum] = remaining

        leftover = required - sum(allocation_by_source.values())
        if leftover > 0:
            for entry in sorted(valid, key=lambda x: x.estimated_tokens - allocation_by_source[x.source_id], reverse=True):
                if leftover <= 0:
                    break
                available = max(0, entry.estimated_tokens - allocation_by_source[entry.source_id])
                source_room = max(0, cap_per_source - allocation_by_source[entry.source_id])
                add = min(leftover, available, source_room)
                if add <= 0:
                    continue
                allocation_by_source[entry.source_id] += add
                leftover -= add

        catalog_by_id = {entry.source_id: entry for entry in valid}
        for source_id, allocated in allocation_by_source.items():
            if allocated <= 0:
                continue
            entry = catalog_by_id[source_id]
            component = merged_components.get(source_id)
            if component is None:
                merged_components[source_id] = MixRecipeComponent(
                    source_id=entry.source_id,
                    path=entry.path,
                    stratum=entry.stratum,
                    format=entry.format,
                    allocated_tokens=allocated,
                    achieved_tokens=0,
                )
            else:
                component.allocated_tokens += allocated

        recipe = MixRecipe(
            target_tokens=target_tokens,
            base_mix_id=base_recipe.base_mix_id if base_recipe else None,
            components=list(merged_components.values()),
            stratum_ratios=desired,
        )
        achieved = sum(component.allocated_tokens for component in recipe.components)
        deficit = MixDeficitReport(
            target_tokens=target_tokens,
            achieved_tokens=achieved,
            deficit_tokens=max(0, target_tokens - achieved),
            by_stratum=deficit_by_stratum,
            partial=achieved < target_tokens,
        )
        return recipe, deficit

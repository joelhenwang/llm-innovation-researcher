from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

from research_lab.config import LabConfig
from research_lab.mix.cache import MixCacheStore
from research_lab.mix.catalog import DatasetCatalogBuilder
from research_lab.mix.planner import StratifiedMixPlanner
from research_lab.mix.readers import iter_texts
from research_lab.training.tokenizer import QwenTokenizerPreflight
from research_lab.types import MixArtifact, MixDeficitReport, MixRecipe, MixReuseDecision, MixTarget


DEFAULT_MIX_TARGETS: tuple[str, ...] = ("2M", "10M", "50M", "100M", "500M", "1B", "10B", "100B", "1T")


def parse_token_label(label: str) -> int:
    text = label.strip().upper().replace("_", "")
    if text.endswith("M"):
        return int(float(text[:-1]) * 1_000_000)
    if text.endswith("B"):
        return int(float(text[:-1]) * 1_000_000_000)
    if text.endswith("T"):
        return int(float(text[:-1]) * 1_000_000_000_000)
    return int(text)


def format_token_label(tokens: int) -> str:
    if tokens >= 1_000_000_000_000 and tokens % 1_000_000_000_000 == 0:
        return f"{tokens // 1_000_000_000_000}T"
    if tokens >= 1_000_000_000 and tokens % 1_000_000_000 == 0:
        return f"{tokens // 1_000_000_000}B"
    if tokens >= 1_000_000 and tokens % 1_000_000 == 0:
        return f"{tokens // 1_000_000}M"
    return str(tokens)


def _distribution_from_recipe(recipe: MixRecipe) -> dict[str, float]:
    pool: dict[str, int] = {}
    total = 0
    for component in recipe.components:
        value = component.achieved_tokens or component.allocated_tokens
        pool[component.stratum] = pool.get(component.stratum, 0) + value
        total += value
    if total <= 0:
        return {}
    return {key: value / total for key, value in pool.items()}


class MixManager:
    def __init__(self, config: LabConfig) -> None:
        self.config = config
        self.catalog_builder = DatasetCatalogBuilder(config.datasets_dir)
        self.cache = MixCacheStore(config.mix_cache_dir)
        self.planner = StratifiedMixPlanner(source_cap_ratio=config.mix_source_cap_ratio)
        self.tokenizer = QwenTokenizerPreflight(tokenizer_name="Qwen/Qwen3.5-0.8B")

    def _mix_id(self, label: str, snapshot_hash: str) -> str:
        return f"mix_{label.lower()}_{snapshot_hash[:8]}_{uuid4().hex[:8]}"

    def _write_mix_manifest(self, mix_id: str, recipe: MixRecipe, target_label: str) -> Path:
        manifest_path = self.cache.manifests_dir / f"{mix_id}.yaml"
        total = sum(max(0, c.allocated_tokens) for c in recipe.components) or 1
        shards = []
        for component in recipe.components:
            shards.append(
                {
                    "uri": component.path,
                    "weight": round(component.allocated_tokens / total, 8),
                    "tags": [component.stratum, component.format, f"target:{target_label}"],
                    "allocated_tokens": component.allocated_tokens,
                    "achieved_tokens": component.achieved_tokens,
                }
            )
        payload = {
            "name": f"mix-{mix_id}",
            "description": f"Auto-generated stratified mix for target {target_label}",
            "shards": shards,
            "license": "BYO",
            "language": "mixed",
            "metadata": {"mix_id": mix_id, "target": target_label, "policy_version": self.config.mix_policy_version},
        }
        manifest_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return manifest_path

    def _exact_verify_recipe(self, recipe: MixRecipe) -> int:
        total = 0
        for component in recipe.components:
            allocated = max(0, component.allocated_tokens)
            if allocated <= 0:
                component.achieved_tokens = 0
                continue
            counted = 0
            path = Path(component.path)
            try:
                for text in iter_texts(path, component.format):
                    counted += self.tokenizer.count_text_tokens(text)
                    if counted >= allocated:
                        break
            except Exception:
                counted = min(allocated, component.achieved_tokens)
            component.achieved_tokens = counted
            total += counted
        return total

    def _find_base_artifact(self, artifacts: list[MixArtifact], target_tokens: int) -> MixArtifact | None:
        eligible = [artifact for artifact in artifacts if artifact.achieved_tokens <= target_tokens]
        if not eligible:
            return None
        eligible.sort(key=lambda a: a.achieved_tokens, reverse=True)
        return eligible[0]

    def resolve_training_manifest_path(self) -> Path:
        if self.config.mix_id:
            artifact = self.cache.load_artifact(self.config.mix_id)
            return Path(artifact.manifest_path)
        return self.config.manifest_path

    def build(self, targets: list[str] | None = None) -> dict[str, object]:
        target_labels = targets or list(DEFAULT_MIX_TARGETS)
        mix_targets = sorted(
            [MixTarget(label=label, tokens=parse_token_label(label)) for label in target_labels],
            key=lambda item: item.tokens,
        )

        catalog, snapshot_hash = self.catalog_builder.build()
        if not catalog:
            return {
                "status": "no_datasets",
                "message": f"No supported files found under {self.config.datasets_dir}",
                "targets": [target.label for target in mix_targets],
            }

        desired_distribution = self.planner.desired_distribution(catalog)
        built_or_reused: list[MixArtifact] = []
        decisions: list[MixReuseDecision] = []

        for target in mix_targets:
            reuse = self.cache.find_reusable(
                target_tokens=target.tokens,
                tokenizer_name=self.tokenizer.tokenizer_name,
                policy_version=self.config.mix_policy_version,
                source_snapshot_hash=snapshot_hash,
                desired_distribution=desired_distribution,
                token_tolerance=self.config.mix_reuse_token_tolerance,
                distribution_tolerance=self.config.mix_reuse_distribution_tolerance,
            )
            decisions.append(reuse)
            if reuse.reused and reuse.mix_id:
                artifact = self.cache.load_artifact(reuse.mix_id)
                built_or_reused.append(artifact)
                continue

            base = self._find_base_artifact(built_or_reused, target.tokens)
            base_recipe = base.recipe if base else None
            recipe, deficit_estimate = self.planner.build_recipe(catalog, target.tokens, base_recipe=base_recipe)
            recipe.base_mix_id = base.mix_id if base else None
            achieved = self._exact_verify_recipe(recipe)
            deficit = MixDeficitReport(
                target_tokens=target.tokens,
                achieved_tokens=achieved,
                deficit_tokens=max(0, target.tokens - achieved),
                by_stratum=deficit_estimate.by_stratum,
                partial=achieved < target.tokens,
            )
            mix_id = self._mix_id(target.label, snapshot_hash)
            manifest_path = self._write_mix_manifest(mix_id=mix_id, recipe=recipe, target_label=target.label)
            artifact = MixArtifact(
                mix_id=mix_id,
                target_label=target.label,
                target_tokens=target.tokens,
                achieved_tokens=achieved,
                tokenizer_name=self.tokenizer.tokenizer_name,
                source_snapshot_hash=snapshot_hash,
                policy_version=self.config.mix_policy_version,
                created_at=datetime.now(timezone.utc),
                recipe=recipe,
                stratum_distribution=_distribution_from_recipe(recipe),
                manifest_path=str(manifest_path),
                deficit=deficit if deficit.partial else None,
            )
            self.cache.save_artifact(artifact)
            built_or_reused.append(artifact)

        rows = []
        for artifact in built_or_reused:
            rows.append(
                {
                    "mix_id": artifact.mix_id,
                    "target": artifact.target_label,
                    "target_tokens": artifact.target_tokens,
                    "achieved_tokens": artifact.achieved_tokens,
                    "deficit_tokens": max(0, artifact.target_tokens - artifact.achieved_tokens),
                    "manifest_path": artifact.manifest_path,
                    "partial": artifact.deficit.partial if artifact.deficit else False,
                }
            )
        return {
            "status": "ok",
            "datasets_root": str(self.config.datasets_dir),
            "snapshot_hash": snapshot_hash,
            "policy_version": self.config.mix_policy_version,
            "rows": rows,
            "reuse": [item.model_dump(mode="json") for item in decisions],
        }

    def list(self) -> dict[str, object]:
        artifacts = self.cache.list_artifacts()
        rows = []
        for artifact in artifacts:
            rows.append(
                {
                    "mix_id": artifact.mix_id,
                    "target": artifact.target_label,
                    "target_tokens": artifact.target_tokens,
                    "achieved_tokens": artifact.achieved_tokens,
                    "manifest_path": artifact.manifest_path,
                    "materialized_path": artifact.materialized_path,
                    "created_at": artifact.created_at.isoformat(),
                }
            )
        return {"status": "ok", "rows": rows}

    def verify(self, mix_id: str) -> dict[str, object]:
        artifact = self.cache.load_artifact(mix_id)
        recomputed = self._exact_verify_recipe(artifact.recipe)
        drift = abs(recomputed - artifact.achieved_tokens)
        return {
            "status": "ok",
            "mix_id": mix_id,
            "stored_achieved_tokens": artifact.achieved_tokens,
            "recomputed_achieved_tokens": recomputed,
            "drift_tokens": drift,
            "within_tolerance": drift <= int(max(1, self.config.mix_reuse_token_tolerance * max(1, artifact.target_tokens))),
        }

    def materialize(self, mix_id: str) -> dict[str, object]:
        artifact = self.cache.load_artifact(mix_id)
        output_path = self.cache.materialized_dir / f"{mix_id}.jsonl"
        if output_path.exists():
            return {"status": "ok", "mix_id": mix_id, "materialized_path": str(output_path), "reused": True}

        written_tokens = 0
        written_rows = 0
        with output_path.open("w", encoding="utf-8") as fh:
            for component in artifact.recipe.components:
                target = component.achieved_tokens or component.allocated_tokens
                if target <= 0:
                    continue
                counted = 0
                for text in iter_texts(Path(component.path), component.format):
                    encoded = json.dumps({"text": text}, ensure_ascii=False)
                    fh.write(encoded + "\n")
                    written_rows += 1
                    tok = self.tokenizer.count_text_tokens(text)
                    counted += tok
                    written_tokens += tok
                    if counted >= target:
                        break
        return {
            "status": "ok",
            "mix_id": mix_id,
            "materialized_path": str(output_path),
            "written_rows": written_rows,
            "written_tokens": written_tokens,
            "reused": False,
        }

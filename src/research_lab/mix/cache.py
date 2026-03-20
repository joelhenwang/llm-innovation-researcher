from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from research_lab.types import MixArtifact, MixReuseDecision


def _l1_distribution_distance(left: dict[str, float], right: dict[str, float]) -> float:
    keys = set(left) | set(right)
    if not keys:
        return 0.0
    return 0.5 * sum(abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys)


class MixCacheStore:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.artifacts_dir = cache_dir / "artifacts"
        self.manifests_dir = cache_dir / "manifests"
        self.materialized_dir = cache_dir / "materialized"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        self.materialized_dir.mkdir(parents=True, exist_ok=True)

    def save_artifact(self, artifact: MixArtifact) -> Path:
        path = self.artifacts_dir / f"{artifact.mix_id}.json"
        path.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_artifact(self, mix_id: str) -> MixArtifact:
        path = self.artifacts_dir / f"{mix_id}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        return MixArtifact.model_validate(data)

    def list_artifacts(self) -> list[MixArtifact]:
        artifacts: list[MixArtifact] = []
        for path in sorted(self.artifacts_dir.glob("*.json")):
            try:
                artifacts.append(MixArtifact.model_validate_json(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return artifacts

    def find_reusable(
        self,
        target_tokens: int,
        tokenizer_name: str,
        policy_version: str,
        source_snapshot_hash: str,
        desired_distribution: dict[str, float],
        token_tolerance: float,
        distribution_tolerance: float,
    ) -> MixReuseDecision:
        candidates = []
        for artifact in self.list_artifacts():
            if artifact.tokenizer_name != tokenizer_name:
                continue
            if artifact.policy_version != policy_version:
                continue
            if artifact.source_snapshot_hash != source_snapshot_hash:
                continue
            token_error_ratio = (
                abs(artifact.achieved_tokens - target_tokens) / target_tokens if target_tokens > 0 else 0.0
            )
            drift = _l1_distribution_distance(artifact.stratum_distribution, desired_distribution)
            if token_error_ratio <= token_tolerance and drift <= distribution_tolerance:
                candidates.append((token_error_ratio + drift, artifact, token_error_ratio, drift))

        if not candidates:
            return MixReuseDecision(reused=False, reason="cache_miss")
        candidates.sort(key=lambda item: item[0])
        _, best, token_error_ratio, drift = candidates[0]
        return MixReuseDecision(
            reused=True,
            reason="within_tolerance",
            mix_id=best.mix_id,
            drift=drift,
            token_error_ratio=token_error_ratio,
        )

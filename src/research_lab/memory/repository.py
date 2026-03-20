from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

from research_lab.config import LabConfig
from research_lab.memory.db import LabDatabase
from research_lab.memory.vector_index import LocalVectorIndex
from research_lab.types import (
    ArchitectureSpec,
    IdeaRecord,
    PromotionDecision,
    ReflectionNote,
    RunResult,
    SourceRecord,
)


class MemoryRepository:
    def __init__(self, config: LabConfig) -> None:
        self.config = config
        self.db = LabDatabase(config.db_path)
        self.vector = LocalVectorIndex(config.vector_path)

    def insert_source(self, source: SourceRecord) -> bool:
        return self.db.insert_source(
            title=source.title,
            url=str(source.url),
            published_at=source.published_at,
            summary=source.summary,
            source_type=source.source_type,
            fingerprint=source.fingerprint,
        )

    def has_source_fingerprint(self, fingerprint: str) -> bool:
        return self.db.has_source_fingerprint(fingerprint)

    def upsert_idea(self, idea: IdeaRecord) -> None:
        self.db.upsert_idea(
            idea_id=idea.id,
            title=idea.title,
            mechanism=idea.mechanism,
            source_refs=idea.source_refs,
            novelty_score=idea.novelty_score,
            feasibility_score=idea.feasibility_score,
            unresolved_gap=idea.unresolved_gap,
            status=idea.status.value,
            metadata=idea.metadata,
        )
        self.vector.upsert(idea.id, f"{idea.title}\n{idea.mechanism}")

    def list_ideas(self) -> list[IdeaRecord]:
        rows = self.db.list_ideas()
        ideas: list[IdeaRecord] = []
        for row in rows:
            ideas.append(
                IdeaRecord(
                    id=row["id"],
                    title=row["title"],
                    mechanism=row["mechanism"],
                    source_refs=json.loads(row["source_refs_json"]),
                    novelty_score=row["novelty_score"],
                    feasibility_score=row["feasibility_score"],
                    unresolved_gap=row["unresolved_gap"],
                    status=row["status"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    metadata=json.loads(row["metadata_json"]),
                )
            )
        return ideas

    def top_k_ideas(self, k: int) -> list[IdeaRecord]:
        ideas = self.list_ideas()
        now = datetime.now(timezone.utc)

        def score(idea: IdeaRecord) -> float:
            created = idea.created_at.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (now - created).total_seconds() / 86_400.0)
            recency = max(0.0, 1.0 - (age_days / 30.0))
            prior_win_rate = float(idea.metadata.get("prior_win_rate", 0.5))
            return (
                0.35 * idea.novelty_score
                + 0.25 * recency
                + 0.20 * idea.unresolved_gap
                + 0.20 * prior_win_rate
            )

        return sorted(ideas, key=score, reverse=True)[:k]

    def find_similar_idea(self, text: str, threshold: float = 0.92) -> tuple[str, float] | None:
        candidates = self.vector.query(text, top_k=1)
        if not candidates:
            return None
        candidate_id, similarity = candidates[0]
        if similarity >= threshold:
            return candidate_id, similarity
        return None

    def link_alternate_source(self, idea_id: str, source_url: str, fingerprint: str, similarity: float | None) -> None:
        self.db.link_alternate_source(
            idea_id=idea_id,
            source_url=source_url,
            fingerprint=fingerprint,
            similarity=similarity,
        )

    def set_idea_status(self, idea_id: str, status: str, unresolved_gap: float | None = None) -> None:
        self.db.update_idea_status(idea_id, status, unresolved_gap)

    def save_architecture(self, spec: ArchitectureSpec) -> None:
        self.db.insert_architecture_spec(
            spec_id=spec.id,
            name=spec.name,
            paradigm=spec.paradigm,
            payload=spec.model_dump(mode="json"),
        )

    def save_experiment(self, experiment_id: str, payload: dict[str, str | int | dict[str, str]]) -> None:
        self.db.insert_experiment(
            experiment_id=experiment_id,
            architecture_spec_id=str(payload["architecture_spec_id"]),
            dataset_manifest_ref=str(payload["dataset_manifest_ref"]),
            stage=str(payload["stage"]),
            optimizer=str(payload["optimizer"]),
            scheduler=str(payload["scheduler"]),
            seed=int(payload["seed"]),
            stop_conditions=dict(payload["stop_conditions"]),
        )

    def save_run_result(self, result: RunResult) -> None:
        self.db.insert_metric(
            {
                "experiment_id": result.experiment_id,
                "stage": result.stage.value,
                "loss": result.loss,
                "ppl": result.ppl,
                "throughput_toks_s": result.throughput_toks_s,
                "stability": result.stability,
                "max_memory_gb": result.max_memory_gb,
                "had_nan": result.had_nan,
                "failed": result.failed,
                "runtime_sec": result.runtime_sec,
                "task_score": result.task_score,
                "artifacts": result.artifacts,
            }
        )
        self.db.insert_artifacts(result.experiment_id, result.artifacts)

    def save_decision(self, decision: PromotionDecision) -> None:
        self.db.insert_decision(
            experiment_id=decision.experiment_id,
            pass_gate=decision.pass_gate,
            rationale=decision.rationale,
            required_fixes=decision.required_fixes,
            next_stage=decision.next_stage.value if decision.next_stage else None,
            score=decision.score,
        )

    def save_reflection(self, note: ReflectionNote) -> None:
        self.db.insert_reflection(
            experiment_id=note.experiment_id,
            conclusions=note.conclusions,
            transferable_patterns=note.transferable_patterns,
            spawned_ideas=[x.model_dump(mode="json") for x in note.spawned_ideas],
        )
        for idea in note.spawned_ideas:
            self.upsert_idea(idea)

    def latest_experiment_id(self) -> str | None:
        return self.db.latest_experiment_id()

    def report_rows(self, limit: int = 20):
        return self.db.fetch_report_rows(limit=limit)

    @staticmethod
    def new_idea_id(prefix: str = "idea") -> str:
        return f"{prefix}_{uuid4().hex[:12]}"

    @staticmethod
    def new_experiment_id(prefix: str = "exp") -> str:
        return f"{prefix}_{uuid4().hex[:12]}"

from __future__ import annotations

import logging
import os

from research_lab.config import LabConfig
from research_lab.ingestion.normalizer import IdeaNormalizer
from research_lab.ingestion.sources import SourceSeed, WHITELISTED_FEEDS
from research_lab.ingestion.workers import WORKER_BY_KIND, WorkerContext
from research_lab.memory.repository import MemoryRepository
from research_lab.types import IdeaRecord

logger = logging.getLogger(__name__)


class SourceCrawler:
    def __init__(self, config: LabConfig, repository: MemoryRepository) -> None:
        self.config = config
        self.repository = repository
        self.normalizer = IdeaNormalizer(repository)

    def ingest_once(self, limit: int = 50) -> dict[str, int]:
        inserted_sources = 0
        inserted_ideas = 0
        deduped = 0
        worker_failures = 0

        for feed in WHITELISTED_FEEDS:
            worker_cls = WORKER_BY_KIND.get(feed.kind)
            if worker_cls is None:
                logger.warning("No worker registered for source kind: %s", feed.kind)
                continue
            worker = worker_cls()
            seed = feed
            if feed.kind == "github":
                token = os.environ.get("GITHUB_TOKEN", "").strip()
                if token:
                    meta = dict(feed.meta)
                    meta["github_token"] = token
                    seed = SourceSeed(
                        name=feed.name,
                        kind=feed.kind,
                        url=feed.url,
                        source_type=feed.source_type,
                        meta=meta,
                    )
            try:
                records = worker.fetch(WorkerContext(seed=seed, limit=max(1, limit - inserted_sources)))
            except Exception as exc:
                worker_failures += 1
                logger.warning("Worker failed for %s: %s", feed.name, exc)
                continue

            for source in records:
                if inserted_sources >= limit:
                    break

                if self.repository.has_source_fingerprint(source.fingerprint):
                    deduped += 1
                    continue

                candidate_idea = self.normalizer.to_idea_record(source)
                similar = self.repository.find_similar_idea(
                    f"{candidate_idea.title}\n{candidate_idea.mechanism}",
                    threshold=self.config.ingest_similarity_cutoff,
                )
                if similar:
                    similar_id, similarity = similar
                    self.repository.link_alternate_source(
                        idea_id=similar_id,
                        source_url=str(source.url),
                        fingerprint=source.fingerprint,
                        similarity=similarity,
                    )
                    deduped += 1
                    continue

                if self.repository.insert_source(source):
                    inserted_sources += 1
                self.repository.upsert_idea(candidate_idea)
                inserted_ideas += 1

            if inserted_sources >= limit:
                break

        return {
            "inserted_sources": inserted_sources,
            "inserted_ideas": inserted_ideas,
            "deduped": deduped,
            "worker_failures": worker_failures,
        }

    def infer_ideas_from_reflection(self, experiment_id: str, text: str, source_refs: list[str]) -> list[IdeaRecord]:
        if not text.strip():
            return []
        seeds = [segment.strip() for segment in text.split("\n") if segment.strip()]
        ideas: list[IdeaRecord] = []
        for seed in seeds[:4]:
            idea = IdeaRecord(
                id=self.repository.new_idea_id(prefix="spawned"),
                title=f"Spawned idea from {experiment_id}",
                mechanism=seed[:400],
                source_refs=source_refs,
                novelty_score=0.72,
                feasibility_score=0.62,
                unresolved_gap=0.9,
                metadata={"spawned_from": experiment_id},
            )
            ideas.append(idea)
        return ideas

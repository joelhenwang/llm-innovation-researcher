from __future__ import annotations

import hashlib
import re
from datetime import datetime
from urllib.parse import urlparse

from research_lab.memory.repository import MemoryRepository
from research_lab.types import IdeaRecord, SourceRecord


class IdeaNormalizer:
    def __init__(self, repository: MemoryRepository) -> None:
        self.repository = repository

    @staticmethod
    def fingerprint(title: str, url: str) -> str:
        domain = urlparse(url).netloc.lower()
        canonical = f"{domain}|{title.strip().lower()}|{url.strip().lower()}"
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def source_type_from_url(url: str) -> str:
        host = urlparse(url).netloc.lower()
        if "arxiv" in host or "openreview" in host:
            return "paper"
        if "github.com" in host:
            return "repo"
        return "blog"

    def to_source_record(
        self,
        title: str,
        url: str,
        summary: str,
        published_at: datetime | None = None,
    ) -> SourceRecord:
        return SourceRecord(
            title=title.strip(),
            url=url,
            summary=summary.strip(),
            source_type=self.source_type_from_url(url),  # type: ignore[arg-type]
            published_at=published_at,
            fingerprint=self.fingerprint(title, url),
        )

    @staticmethod
    def _mechanism(summary: str) -> str:
        text = summary.lower()
        if "mixture of experts" in text or "moe" in text:
            return "Sparse routing + conditional computation"
        if "linear attention" in text or "state space" in text:
            return "Sub-quadratic sequence modeling with recurrent state"
        if "distill" in text:
            return "Teacher-student distillation with architecture transfer"
        return "Novel transformer block or training dynamic"

    @staticmethod
    def _novelty(title: str, summary: str) -> float:
        text = f"{title.lower()} {summary.lower()}"
        score = 0.45
        novelty_terms = ["novel", "new", "first", "scaling", "efficient", "hybrid", "sparse", "adaptive"]
        for term in novelty_terms:
            if term in text:
                score += 0.06
        return min(1.0, score)

    @staticmethod
    def _feasibility(summary: str) -> float:
        text = summary.lower()
        if any(token in text for token in ("rocm", "pytorch", "code", "open-source", "github")):
            return 0.8
        if "theory" in text and "implementation" not in text:
            return 0.45
        return 0.65

    def to_idea_record(self, source: SourceRecord) -> IdeaRecord:
        title_words = re.findall(r"[A-Za-z0-9]+", source.title)[:10]
        title = " ".join(title_words) if title_words else source.title
        mechanism = self._mechanism(source.summary or source.title)
        return IdeaRecord(
            id=self.repository.new_idea_id(),
            title=f"{title}: architecture hypothesis",
            mechanism=mechanism,
            source_refs=[str(source.url)],
            novelty_score=self._novelty(source.title, source.summary),
            feasibility_score=self._feasibility(source.summary),
            unresolved_gap=1.0,
            metadata={"source_fingerprint": source.fingerprint},
        )

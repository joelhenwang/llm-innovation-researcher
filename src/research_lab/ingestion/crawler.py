from __future__ import annotations

import logging
from datetime import datetime
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

import requests

try:
    import feedparser
except Exception:  # pragma: no cover
    feedparser = None  # type: ignore[assignment]

from research_lab.config import LabConfig
from research_lab.ingestion.normalizer import IdeaNormalizer
from research_lab.ingestion.sources import WHITELISTED_FEEDS
from research_lab.memory.repository import MemoryRepository
from research_lab.types import IdeaRecord, SourceRecord

logger = logging.getLogger(__name__)


class SourceCrawler:
    def __init__(self, config: LabConfig, repository: MemoryRepository) -> None:
        self.config = config
        self.repository = repository
        self.normalizer = IdeaNormalizer(repository)

    @staticmethod
    def _entry_date(entry) -> datetime | None:
        if getattr(entry, "published", None):
            try:
                return parsedate_to_datetime(entry.published)  # type: ignore[arg-type]
            except Exception:
                return None
        return None

    def _parse_feed(self, url: str):
        if feedparser is not None:
            return feedparser.parse(url)
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        root = ElementTree.fromstring(response.text)
        entries = []
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("atom:entry", ns):
            title = entry.findtext("atom:title", default="", namespaces=ns)
            summary = entry.findtext("atom:summary", default="", namespaces=ns)
            link_el = entry.find("atom:link", ns)
            link = link_el.attrib.get("href", "") if link_el is not None else ""
            published = entry.findtext("atom:published", default="", namespaces=ns)
            entries.append(type("Entry", (), {"title": title, "summary": summary, "link": link, "published": published}))
        return type("ParsedFeed", (), {"entries": entries})

    def ingest_once(self, limit: int = 50) -> dict[str, int]:
        inserted_sources = 0
        inserted_ideas = 0
        deduped = 0

        for feed in WHITELISTED_FEEDS:
            parsed = self._parse_feed(feed.url)
            entries = getattr(parsed, "entries", [])
            if not entries:
                logger.warning("Feed returned no entries: %s", feed.name)
                continue

            for entry in entries:
                if inserted_sources >= limit:
                    break
                title = getattr(entry, "title", "").strip()
                link = getattr(entry, "link", "").strip()
                summary = getattr(entry, "summary", "").strip() or getattr(entry, "description", "").strip()
                if not title or not link:
                    continue

                source = self.normalizer.to_source_record(
                    title=title,
                    url=link,
                    summary=summary[:5000],
                    published_at=self._entry_date(entry),
                )

                if self.repository.has_source_fingerprint(source.fingerprint):
                    deduped += 1
                    continue

                candidate_idea = self.normalizer.to_idea_record(source)
                similar = self.repository.find_similar_idea(
                    f"{candidate_idea.title}\n{candidate_idea.mechanism}",
                    threshold=self.config.ingest_similarity_cutoff,
                )
                if similar:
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

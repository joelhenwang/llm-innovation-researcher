from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from xml.etree import ElementTree

import requests

from research_lab.ingestion.normalizer import IdeaNormalizer
from research_lab.ingestion.sources import SourceSeed
from research_lab.types import SourceRecord

logger = logging.getLogger(__name__)

try:
    import feedparser
except Exception:  # pragma: no cover
    feedparser = None  # type: ignore[assignment]


def _to_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1000 if value > 10_000_000_000 else value, tz=timezone.utc)
    if isinstance(value, str):
        try:
            parsed = parsedate_to_datetime(value)
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except Exception:
            try:
                parsed_iso = datetime.fromisoformat(value.replace("Z", "+00:00"))
                return parsed_iso if parsed_iso.tzinfo else parsed_iso.replace(tzinfo=timezone.utc)
            except Exception:
                return None
    return None


def _extract_value(item: Any) -> str:
    if isinstance(item, dict):
        for key in ("value", "text", "raw"):
            if key in item and isinstance(item[key], str):
                return item[key]
        return ""
    if isinstance(item, str):
        return item
    return ""


@dataclass
class WorkerContext:
    seed: SourceSeed
    limit: int


class BaseSourceWorker:
    def __init__(self, session: requests.Session | None = None) -> None:
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "auto-agentic-llm-lab/0.1")

    def fetch(self, ctx: WorkerContext) -> list[SourceRecord]:
        raise NotImplementedError

    @staticmethod
    def _record(title: str, url: str, summary: str, source_type: str, published_at: datetime | None = None) -> SourceRecord:
        return SourceRecord(
            title=title.strip(),
            url=url.strip(),
            summary=summary.strip()[:5000],
            source_type=source_type,  # type: ignore[arg-type]
            published_at=published_at,
            fingerprint=IdeaNormalizer.fingerprint(title, url),
        )


class ArxivWorker(BaseSourceWorker):
    def fetch(self, ctx: WorkerContext) -> list[SourceRecord]:
        if feedparser is not None:
            parsed = feedparser.parse(ctx.seed.url)
            entries = getattr(parsed, "entries", [])[: ctx.limit]
            out: list[SourceRecord] = []
            for entry in entries:
                title = getattr(entry, "title", "")
                link = getattr(entry, "link", "")
                summary = getattr(entry, "summary", "") or getattr(entry, "description", "")
                published = _to_datetime(getattr(entry, "published", None))
                if title and link:
                    out.append(self._record(title=title, url=link, summary=summary, source_type="paper", published_at=published))
            return out

        response = self.session.get(ctx.seed.url, timeout=20)
        response.raise_for_status()
        root = ElementTree.fromstring(response.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        out: list[SourceRecord] = []
        for entry in root.findall("atom:entry", ns)[: ctx.limit]:
            title = entry.findtext("atom:title", default="", namespaces=ns)
            summary = entry.findtext("atom:summary", default="", namespaces=ns)
            link = ""
            for link_el in entry.findall("atom:link", ns):
                href = link_el.attrib.get("href", "")
                if href and "abs" in href:
                    link = href
                    break
            published = _to_datetime(entry.findtext("atom:published", default="", namespaces=ns))
            if title and link:
                out.append(self._record(title=title, url=link, summary=summary, source_type="paper", published_at=published))
        return out


class OpenReviewWorker(BaseSourceWorker):
    def fetch(self, ctx: WorkerContext) -> list[SourceRecord]:
        response = self.session.get(ctx.seed.url, timeout=25)
        response.raise_for_status()
        payload = response.json()
        notes = payload.get("notes") or payload.get("results") or payload.get("data") or []
        if not isinstance(notes, list):
            return []

        out: list[SourceRecord] = []
        for note in notes[: ctx.limit]:
            if not isinstance(note, dict):
                continue
            content = note.get("content", {})
            if not isinstance(content, dict):
                content = {}
            note_id = str(note.get("id") or note.get("forum") or "").strip()
            title = _extract_value(content.get("title"))
            summary = _extract_value(content.get("abstract")) or _extract_value(content.get("summary"))
            if not title:
                title = str(note.get("title", "")).strip()
            if not summary:
                summary = str(note.get("details", ""))[:1200]
            if not note_id or not title:
                continue
            link = f"https://openreview.net/forum?id={note_id}"
            published = _to_datetime(note.get("cdate") or note.get("tcdate") or note.get("mdate"))
            out.append(self._record(title=title, url=link, summary=summary, source_type="paper", published_at=published))
        return out


class GitHubWorker(BaseSourceWorker):
    def fetch(self, ctx: WorkerContext) -> list[SourceRecord]:
        headers = dict(self.session.headers)
        token = ctx.seed.meta.get("github_token")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        response = self.session.get(ctx.seed.url, timeout=20, headers=headers)
        response.raise_for_status()
        payload = response.json()
        items = payload.get("items", [])
        if not isinstance(items, list):
            return []

        out: list[SourceRecord] = []
        for repo in items[: ctx.limit]:
            if not isinstance(repo, dict):
                continue
            title = str(repo.get("full_name") or repo.get("name") or "").strip()
            link = str(repo.get("html_url") or "").strip()
            desc = str(repo.get("description") or "").strip()
            stars = repo.get("stargazers_count", 0)
            topics = repo.get("topics") or []
            topics_str = ", ".join(topics) if isinstance(topics, list) else ""
            summary = f"{desc}\nStars: {stars}\nTopics: {topics_str}"
            published = _to_datetime(repo.get("pushed_at") or repo.get("updated_at") or repo.get("created_at"))
            if title and link:
                out.append(self._record(title=title, url=link, summary=summary, source_type="repo", published_at=published))
        return out


class RssWorker(BaseSourceWorker):
    def fetch(self, ctx: WorkerContext) -> list[SourceRecord]:
        if feedparser is not None:
            parsed = feedparser.parse(ctx.seed.url)
            entries = getattr(parsed, "entries", [])[: ctx.limit]
            out: list[SourceRecord] = []
            for entry in entries:
                title = getattr(entry, "title", "")
                link = getattr(entry, "link", "")
                summary = getattr(entry, "summary", "") or getattr(entry, "description", "")
                published = _to_datetime(getattr(entry, "published", None))
                if title and link:
                    out.append(self._record(title=title, url=link, summary=summary, source_type=ctx.seed.source_type, published_at=published))
            return out

        response = self.session.get(ctx.seed.url, timeout=20)
        response.raise_for_status()
        text = response.text
        # Minimal non-feedparser fallback: skip if cannot parse reliably.
        if "<item>" not in text and "<entry>" not in text:
            return []
        root = ElementTree.fromstring(text)
        out: list[SourceRecord] = []
        for item in root.findall(".//item")[: ctx.limit]:
            title = item.findtext("title", default="")
            link = item.findtext("link", default="")
            summary = item.findtext("description", default="")
            published = _to_datetime(item.findtext("pubDate", default=""))
            if title and link:
                out.append(self._record(title=title, url=link, summary=summary, source_type=ctx.seed.source_type, published_at=published))
        return out


WORKER_BY_KIND = {
    "arxiv": ArxivWorker,
    "openreview": OpenReviewWorker,
    "github": GitHubWorker,
    "rss": RssWorker,
}

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SourceSeed:
    name: str
    kind: Literal["arxiv", "openreview", "github", "rss"]
    url: str
    source_type: str
    meta: dict[str, str]


WHITELISTED_FEEDS: tuple[SourceSeed, ...] = (
    SourceSeed(
        name="arxiv-cs-cl",
        kind="arxiv",
        url="https://export.arxiv.org/api/query?search_query=cat:cs.CL+AND+submittedDate:[202501010000+TO+300012312359]&start=0&max_results=100&sortBy=submittedDate&sortOrder=descending",
        source_type="paper",
        meta={},
    ),
    SourceSeed(
        name="arxiv-cs-lg",
        kind="arxiv",
        url="https://export.arxiv.org/api/query?search_query=cat:cs.LG+AND+submittedDate:[202501010000+TO+300012312359]&start=0&max_results=100&sortBy=submittedDate&sortOrder=descending",
        source_type="paper",
        meta={},
    ),
    SourceSeed(
        name="openreview-iclr26",
        kind="openreview",
        url="https://api2.openreview.net/notes?invitation=ICLR.cc/2026/Conference/-/Blind_Submission&limit=100&offset=0",
        source_type="paper",
        meta={},
    ),
    SourceSeed(
        name="openreview-iclr26-legacy",
        kind="openreview",
        url="https://api.openreview.net/notes?invitation=ICLR.cc/2026/Conference/-/Blind_Submission&limit=100&offset=0",
        source_type="paper",
        meta={},
    ),
    SourceSeed(
        name="huggingface-blog",
        kind="rss",
        url="https://huggingface.co/blog/feed.xml",
        source_type="blog",
        meta={},
    ),
    SourceSeed(
        name="github-llm-repos",
        kind="github",
        url="https://api.github.com/search/repositories?q=llm+transformer+pytorch+created:%3E=2025-01-01&sort=updated&order=desc&per_page=100",
        source_type="repo",
        meta={},
    ),
)

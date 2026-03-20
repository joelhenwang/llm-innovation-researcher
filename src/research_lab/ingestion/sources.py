from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceFeed:
    name: str
    url: str
    source_type: str


WHITELISTED_FEEDS: tuple[SourceFeed, ...] = (
    SourceFeed(
        name="arxiv-cs-cl",
        url="https://export.arxiv.org/api/query?search_query=cat:cs.CL+AND+submittedDate:[202501010000+TO+300012312359]&start=0&max_results=100&sortBy=submittedDate&sortOrder=descending",
        source_type="paper",
    ),
    SourceFeed(
        name="arxiv-cs-lg",
        url="https://export.arxiv.org/api/query?search_query=cat:cs.LG+AND+submittedDate:[202501010000+TO+300012312359]&start=0&max_results=100&sortBy=submittedDate&sortOrder=descending",
        source_type="paper",
    ),
    SourceFeed(
        name="openreview-ml",
        url="https://openreview.net/notes?invitation=ICLR.cc/2026/Conference/-/Blind_Submission",
        source_type="paper",
    ),
    SourceFeed(
        name="huggingface-blog",
        url="https://huggingface.co/blog/feed.xml",
        source_type="blog",
    ),
    SourceFeed(
        name="github-trending-ml",
        url="https://github.com/trending/python?since=weekly",
        source_type="repo",
    ),
)

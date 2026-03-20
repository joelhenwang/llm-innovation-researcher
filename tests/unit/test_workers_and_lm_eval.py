from __future__ import annotations

from pathlib import Path

from research_lab.config import LabConfig
from research_lab.ingestion.crawler import SourceCrawler
from research_lab.ingestion.sources import SourceSeed
from research_lab.ingestion.workers import GitHubWorker, OpenReviewWorker, WorkerContext
from research_lab.memory.repository import MemoryRepository
from research_lab.training.lm_eval_adapter import LMEvalHarnessAdapter
from research_lab.types import IdeaRecord, SourceRecord


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload
        self.text = ""

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.headers = {}

    def get(self, url, timeout=20, headers=None):
        return _FakeResponse(self.payload)


def _mk_config(tmp_path: Path) -> LabConfig:
    config = LabConfig(
        workspace_dir=tmp_path,
        data_dir=tmp_path / ".lab_data",
        db_path=tmp_path / ".lab_data" / "memory.sqlite3",
        vector_path=tmp_path / ".lab_data" / "vector_index.npz",
        artifacts_dir=tmp_path / ".lab_data" / "artifacts",
        manifest_path=tmp_path / "manifest.yaml",
    )
    config.ensure_dirs()
    return config


def test_openreview_worker_parses_api_payload() -> None:
    payload = {
        "notes": [
            {
                "id": "abc123",
                "content": {"title": {"value": "Novel Sparse Layer"}, "abstract": {"value": "Fast and stable model."}},
                "cdate": 1735689600000,
            }
        ]
    }
    worker = OpenReviewWorker(session=_FakeSession(payload))
    seed = SourceSeed(
        name="openreview-test",
        kind="openreview",
        url="https://api2.openreview.net/notes?invitation=x",
        source_type="paper",
        meta={},
    )
    records = worker.fetch(WorkerContext(seed=seed, limit=10))
    assert len(records) == 1
    assert records[0].title == "Novel Sparse Layer"
    assert "openreview.net/forum?id=abc123" in str(records[0].url)


def test_github_worker_parses_repository_payload() -> None:
    payload = {
        "items": [
            {
                "full_name": "org/repo",
                "html_url": "https://github.com/org/repo",
                "description": "LLM architecture experiments",
                "stargazers_count": 1234,
                "topics": ["llm", "pytorch"],
                "updated_at": "2026-01-01T00:00:00Z",
            }
        ]
    }
    worker = GitHubWorker(session=_FakeSession(payload))
    seed = SourceSeed(
        name="github-test",
        kind="github",
        url="https://api.github.com/search/repositories?q=llm",
        source_type="repo",
        meta={},
    )
    records = worker.fetch(WorkerContext(seed=seed, limit=10))
    assert len(records) == 1
    assert records[0].title == "org/repo"
    assert "Stars: 1234" in records[0].summary


def test_crawler_links_alternate_sources_on_similarity(tmp_path: Path, monkeypatch) -> None:
    config = _mk_config(tmp_path)
    repo = MemoryRepository(config)
    crawler = SourceCrawler(config=config, repository=repo)
    base_idea = IdeaRecord(
        id=repo.new_idea_id(),
        title="Novel Sparse Layer architecture hypothesis",
        mechanism="Sparse routing + conditional computation",
        source_refs=["https://example.com/base"],
    )
    repo.upsert_idea(base_idea)

    linked: list[tuple[str, str]] = []
    original_link = repo.link_alternate_source

    def _spy_link(idea_id: str, source_url: str, fingerprint: str, similarity: float | None):
        linked.append((idea_id, source_url))
        return original_link(idea_id, source_url, fingerprint, similarity)

    monkeypatch.setattr(repo, "link_alternate_source", _spy_link)

    class _StubWorker:
        def fetch(self, ctx):
            return [
                SourceRecord(
                    title="Novel Sparse Layer",
                    url="https://example.com/alt",
                    summary="MoE style sparse routing and conditional computation",
                    source_type="paper",
                    fingerprint="fp_alt_001",
                )
            ]

    monkeypatch.setattr("research_lab.ingestion.crawler.WORKER_BY_KIND", {"arxiv": _StubWorker})
    monkeypatch.setattr(
        "research_lab.ingestion.crawler.WHITELISTED_FEEDS",
        (
            SourceSeed(
                name="stub",
                kind="arxiv",
                url="https://example.com/feed",
                source_type="paper",
                meta={},
            ),
        ),
    )

    result = crawler.ingest_once(limit=5)
    assert result["deduped"] >= 1
    assert linked


def test_lm_eval_adapter_fallback_and_success(tmp_path: Path, monkeypatch) -> None:
    config = _mk_config(tmp_path)
    adapter = LMEvalHarnessAdapter(config=config)
    assert adapter.evaluate(checkpoint_path="some/path") is None

    config.use_lm_eval = True

    class _FakeEval:
        @staticmethod
        def simple_evaluate(**kwargs):
            return {"results": {"hellaswag": {"acc_norm,none": 0.42}, "arc_easy": {"acc,none": 0.60}}}

    monkeypatch.setattr("research_lab.training.lm_eval_adapter.lm_evaluator", _FakeEval)
    config.lm_eval_tasks = ["hellaswag", "arc_easy"]
    adapter = LMEvalHarnessAdapter(config=config)
    score = adapter.evaluate(checkpoint_path="dummy")
    assert score is not None
    assert 0.49 <= score <= 0.51

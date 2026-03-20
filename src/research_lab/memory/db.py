from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS sources (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  url TEXT NOT NULL UNIQUE,
  published_at TEXT,
  summary TEXT NOT NULL,
  source_type TEXT NOT NULL,
  fingerprint TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS idea_box (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  mechanism TEXT NOT NULL,
  source_refs_json TEXT NOT NULL,
  novelty_score REAL NOT NULL,
  feasibility_score REAL NOT NULL,
  unresolved_gap REAL NOT NULL,
  status TEXT NOT NULL,
  metadata_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS architecture_specs (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  paradigm TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS experiments (
  id TEXT PRIMARY KEY,
  architecture_spec_id TEXT NOT NULL,
  dataset_manifest_ref TEXT NOT NULL,
  stage TEXT NOT NULL,
  optimizer TEXT NOT NULL,
  scheduler TEXT NOT NULL,
  seed INTEGER NOT NULL,
  stop_conditions_json TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS metrics (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  experiment_id TEXT NOT NULL,
  stage TEXT NOT NULL,
  loss REAL NOT NULL,
  ppl REAL NOT NULL,
  throughput_toks_s REAL NOT NULL,
  stability REAL NOT NULL,
  max_memory_gb REAL NOT NULL,
  had_nan INTEGER NOT NULL,
  failed INTEGER NOT NULL,
  runtime_sec REAL NOT NULL,
  task_score REAL NOT NULL,
  artifacts_json TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS reflections (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  experiment_id TEXT NOT NULL,
  conclusions TEXT NOT NULL,
  transferable_patterns_json TEXT NOT NULL,
  spawned_ideas_json TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS artifacts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  experiment_id TEXT NOT NULL,
  key TEXT NOT NULL,
  path TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  experiment_id TEXT NOT NULL,
  pass_gate INTEGER NOT NULL,
  rationale TEXT NOT NULL,
  required_fixes_json TEXT NOT NULL,
  next_stage TEXT,
  score REAL NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS idea_source_links (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  idea_id TEXT NOT NULL,
  source_url TEXT NOT NULL,
  fingerprint TEXT NOT NULL,
  similarity REAL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_idea_box_status ON idea_box(status);
CREATE INDEX IF NOT EXISTS idx_metrics_experiment ON metrics(experiment_id);
CREATE INDEX IF NOT EXISTS idx_decisions_experiment ON decisions(experiment_id);
CREATE INDEX IF NOT EXISTS idx_idea_source_links_idea ON idea_source_links(idea_id);
"""


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=True)


class LabDatabase:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _init(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def insert_source(
        self,
        title: str,
        url: str,
        published_at: datetime | None,
        summary: str,
        source_type: str,
        fingerprint: str,
    ) -> bool:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO sources(title, url, published_at, summary, source_type, fingerprint)
                VALUES(?, ?, ?, ?, ?, ?)
                """,
                (
                    title,
                    url,
                    published_at.isoformat() if published_at else None,
                    summary,
                    source_type,
                    fingerprint,
                ),
            )
            return cursor.rowcount > 0

    def has_source_fingerprint(self, fingerprint: str) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM sources WHERE fingerprint = ? LIMIT 1",
                (fingerprint,),
            ).fetchone()
            return row is not None

    def upsert_idea(
        self,
        idea_id: str,
        title: str,
        mechanism: str,
        source_refs: list[str],
        novelty_score: float,
        feasibility_score: float,
        unresolved_gap: float,
        status: str,
        metadata: dict[str, Any],
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO idea_box(
                  id, title, mechanism, source_refs_json, novelty_score, feasibility_score,
                  unresolved_gap, status, metadata_json, created_at, updated_at
                )
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT(id) DO UPDATE SET
                  title=excluded.title,
                  mechanism=excluded.mechanism,
                  source_refs_json=excluded.source_refs_json,
                  novelty_score=excluded.novelty_score,
                  feasibility_score=excluded.feasibility_score,
                  unresolved_gap=excluded.unresolved_gap,
                  status=excluded.status,
                  metadata_json=excluded.metadata_json,
                  updated_at=CURRENT_TIMESTAMP
                """,
                (
                    idea_id,
                    title,
                    mechanism,
                    _json(source_refs),
                    novelty_score,
                    feasibility_score,
                    unresolved_gap,
                    status,
                    _json(metadata),
                ),
            )

    def list_ideas(self) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return conn.execute(
                "SELECT * FROM idea_box ORDER BY updated_at DESC"
            ).fetchall()

    def update_idea_status(self, idea_id: str, status: str, unresolved_gap: float | None = None) -> None:
        query = "UPDATE idea_box SET status=?, updated_at=CURRENT_TIMESTAMP"
        args: list[Any] = [status]
        if unresolved_gap is not None:
            query += ", unresolved_gap=?"
            args.append(unresolved_gap)
        query += " WHERE id=?"
        args.append(idea_id)
        with self.connect() as conn:
            conn.execute(query, tuple(args))

    def insert_architecture_spec(self, spec_id: str, name: str, paradigm: str, payload: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO architecture_specs(id, name, paradigm, payload_json)
                VALUES(?, ?, ?, ?)
                """,
                (spec_id, name, paradigm, _json(payload)),
            )

    def insert_experiment(
        self,
        experiment_id: str,
        architecture_spec_id: str,
        dataset_manifest_ref: str,
        stage: str,
        optimizer: str,
        scheduler: str,
        seed: int,
        stop_conditions: dict[str, Any],
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments(
                  id, architecture_spec_id, dataset_manifest_ref, stage, optimizer, scheduler, seed, stop_conditions_json
                )
                VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    architecture_spec_id,
                    dataset_manifest_ref,
                    stage,
                    optimizer,
                    scheduler,
                    seed,
                    _json(stop_conditions),
                ),
            )

    def insert_metric(self, payload: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO metrics(
                  experiment_id, stage, loss, ppl, throughput_toks_s, stability,
                  max_memory_gb, had_nan, failed, runtime_sec, task_score, artifacts_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["experiment_id"],
                    payload["stage"],
                    payload["loss"],
                    payload["ppl"],
                    payload["throughput_toks_s"],
                    payload["stability"],
                    payload["max_memory_gb"],
                    int(payload["had_nan"]),
                    int(payload["failed"]),
                    payload["runtime_sec"],
                    payload["task_score"],
                    _json(payload.get("artifacts", {})),
                ),
            )

    def insert_reflection(
        self,
        experiment_id: str,
        conclusions: str,
        transferable_patterns: list[str],
        spawned_ideas: list[dict[str, Any]],
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO reflections(experiment_id, conclusions, transferable_patterns_json, spawned_ideas_json)
                VALUES (?, ?, ?, ?)
                """,
                (experiment_id, conclusions, _json(transferable_patterns), _json(spawned_ideas)),
            )

    def insert_artifacts(self, experiment_id: str, artifacts: dict[str, str]) -> None:
        if not artifacts:
            return
        with self.connect() as conn:
            for key, path in artifacts.items():
                conn.execute(
                    "INSERT INTO artifacts(experiment_id, key, path) VALUES (?, ?, ?)",
                    (experiment_id, key, path),
                )

    def insert_decision(
        self,
        experiment_id: str,
        pass_gate: bool,
        rationale: str,
        required_fixes: list[str],
        next_stage: str | None,
        score: float,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO decisions(experiment_id, pass_gate, rationale, required_fixes_json, next_stage, score)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (experiment_id, int(pass_gate), rationale, _json(required_fixes), next_stage, score),
            )

    def latest_experiment_id(self) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT id FROM experiments ORDER BY created_at DESC LIMIT 1").fetchone()
            return row["id"] if row else None

    def link_alternate_source(self, idea_id: str, source_url: str, fingerprint: str, similarity: float | None) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO idea_source_links(idea_id, source_url, fingerprint, similarity)
                VALUES (?, ?, ?, ?)
                """,
                (idea_id, source_url, fingerprint, similarity),
            )

    def fetch_report_rows(self, limit: int = 20) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return conn.execute(
                """
                SELECT e.id AS experiment_id,
                       e.stage,
                       e.created_at,
                       m.ppl,
                       m.task_score,
                       m.throughput_toks_s,
                       d.pass_gate,
                       d.score,
                       d.rationale
                FROM experiments e
                LEFT JOIN metrics m ON m.experiment_id = e.id
                LEFT JOIN decisions d ON d.experiment_id = e.id
                ORDER BY e.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

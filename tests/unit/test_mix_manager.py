from __future__ import annotations

import json
from pathlib import Path

import yaml

from research_lab.config import LabConfig
from research_lab.mix.manager import MixManager


def _mk_config(tmp_path: Path) -> LabConfig:
    cfg = LabConfig(
        workspace_dir=tmp_path,
        data_dir=tmp_path / ".lab_data",
        db_path=tmp_path / ".lab_data" / "memory.sqlite3",
        vector_path=tmp_path / ".lab_data" / "vector_index.npz",
        artifacts_dir=tmp_path / ".lab_data" / "artifacts",
        manifest_path=tmp_path / "manifest.yaml",
        datasets_dir=tmp_path / "datasets",
        mix_cache_dir=tmp_path / ".lab_data" / "mix_cache",
    )
    cfg.ensure_dirs()
    cfg.datasets_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def test_mix_build_hierarchy_and_reuse(tmp_path: Path, monkeypatch) -> None:
    cfg = _mk_config(tmp_path)
    cfg.mix_reuse_token_tolerance = 0.5
    cfg.mix_reuse_distribution_tolerance = 1.0
    _write_jsonl(cfg.datasets_dir / "general" / "a.jsonl", [{"text": "one two three"}] * 400)
    _write_jsonl(cfg.datasets_dir / "code" / "b.jsonl", [{"text": "def f(x): return x"}] * 400)

    monkeypatch.setattr(
        "research_lab.training.tokenizer.QwenTokenizerPreflight.count_text_tokens",
        lambda self, text: max(1, len(str(text).split())),
    )

    manager = MixManager(cfg)
    result = manager.build(targets=["20", "40"])
    assert result["status"] == "ok"
    rows = result["rows"]
    assert len(rows) == 2
    assert rows[1]["achieved_tokens"] >= rows[0]["achieved_tokens"]

    second = manager.build(targets=["20", "40"])
    reuse = second["reuse"]
    assert all(item["reused"] for item in reuse)


def test_mix_deficit_report(tmp_path: Path, monkeypatch) -> None:
    cfg = _mk_config(tmp_path)
    _write_jsonl(cfg.datasets_dir / "tiny" / "a.jsonl", [{"text": "few tokens"}] * 2)
    monkeypatch.setattr(
        "research_lab.training.tokenizer.QwenTokenizerPreflight.count_text_tokens",
        lambda self, text: max(1, len(str(text).split())),
    )

    manager = MixManager(cfg)
    result = manager.build(targets=["1000"])
    row = result["rows"][0]
    assert row["partial"] is True
    assert row["deficit_tokens"] > 0


def test_materialize_and_verify(tmp_path: Path, monkeypatch) -> None:
    cfg = _mk_config(tmp_path)
    _write_jsonl(cfg.datasets_dir / "general" / "a.jsonl", [{"text": "x y z"}] * 30)
    monkeypatch.setattr(
        "research_lab.training.tokenizer.QwenTokenizerPreflight.count_text_tokens",
        lambda self, text: max(1, len(str(text).split())),
    )
    manager = MixManager(cfg)
    result = manager.build(targets=["30"])
    mix_id = result["rows"][0]["mix_id"]

    verify = manager.verify(mix_id)
    assert verify["status"] == "ok"
    assert verify["recomputed_achieved_tokens"] > 0

    materialized = manager.materialize(mix_id)
    assert materialized["status"] == "ok"
    assert Path(materialized["materialized_path"]).exists()

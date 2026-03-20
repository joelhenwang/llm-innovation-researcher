from __future__ import annotations

import json
from pathlib import Path

from research_lab.config import LabConfig
from research_lab.control.director import ResearchService


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def test_preflight_uses_mix_manifest(tmp_path: Path, monkeypatch) -> None:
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
    _write_jsonl(cfg.datasets_dir / "general" / "a.jsonl", [{"text": "alpha beta gamma"}] * 120)

    monkeypatch.setattr(
        "research_lab.training.tokenizer.QwenTokenizerPreflight.count_text_tokens",
        lambda self, text: max(1, len(str(text).split())),
    )
    monkeypatch.setattr(
        "research_lab.training.tokenizer.QwenTokenizerPreflight.count_manifest_tokens",
        lambda self, manifest, max_bytes_per_shard=256_000: 1234,
    )

    service = ResearchService(cfg)
    built = service.mix_build(targets=["50"])
    mix_id = built["rows"][0]["mix_id"]
    cfg.mix_id = mix_id
    service = ResearchService(cfg)
    preflight = service._preflight_manifest()
    assert preflight["mix_id"] == mix_id
    assert str(preflight["manifest"]).endswith(".yaml")

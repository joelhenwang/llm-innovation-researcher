from __future__ import annotations

import json
from pathlib import Path

import pytest

from research_lab.mix.readers import detect_format, iter_texts


def test_detect_format() -> None:
    assert detect_format(Path("a.jsonl")) == "jsonl"
    assert detect_format(Path("b.jsonl.zst")) == "jsonl.zst"
    assert detect_format(Path("c.parquet")) == "parquet"
    assert detect_format(Path("d.txt")) is None


def test_iter_jsonl_text(tmp_path: Path) -> None:
    path = tmp_path / "sample.jsonl"
    rows = [{"text": "hello world"}, {"text": "foo bar"}, {"value": "ignored"}]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    out = list(iter_texts(path, "jsonl"))
    assert out == ["hello world", "foo bar"]


def test_iter_jsonl_zst_text(tmp_path: Path) -> None:
    zstd = pytest.importorskip("zstandard")
    path = tmp_path / "sample.jsonl.zst"
    payload = '\n'.join([json.dumps({"text": "z one"}), json.dumps({"text": "z two"})]).encode("utf-8")
    compressor = zstd.ZstdCompressor()
    path.write_bytes(compressor.compress(payload))
    out = list(iter_texts(path, "jsonl.zst"))
    assert out == ["z one", "z two"]


def test_iter_parquet_text(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "sample.parquet"
    table = pa.table({"text": ["p one", "p two"], "x": [1, 2]})
    pq.write_table(table, path)
    out = list(iter_texts(path, "parquet"))
    assert out == ["p one", "p two"]


def test_iter_parquet_missing_text_column(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "missing_text.parquet"
    table = pa.table({"body": ["a", "b"]})
    pq.write_table(table, path)
    out = list(iter_texts(path, "parquet"))
    assert out == []

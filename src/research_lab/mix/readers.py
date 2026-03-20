from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Iterator

try:
    import zstandard as zstd
except Exception:  # pragma: no cover
    zstd = None  # type: ignore[assignment]

try:
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover
    pq = None  # type: ignore[assignment]


def detect_format(path: Path) -> str | None:
    name = path.name.lower()
    if name.endswith(".jsonl"):
        return "jsonl"
    if name.endswith(".jsonl.zst"):
        return "jsonl.zst"
    if name.endswith(".parquet"):
        return "parquet"
    return None


def _iter_jsonl_lines(stream: io.TextIOBase) -> Iterator[str]:
    for raw in stream:
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = obj.get("text")
        if isinstance(text, str) and text:
            yield text


def iter_jsonl_text(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="ignore") as stream:
        yield from _iter_jsonl_lines(stream)


def iter_jsonl_zst_text(path: Path) -> Iterator[str]:
    if zstd is None:
        raise RuntimeError("zstandard is required to read .jsonl.zst files.")
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as fh:
        with dctx.stream_reader(fh) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
            yield from _iter_jsonl_lines(text_stream)


def iter_parquet_text(path: Path, batch_size: int = 1024) -> Iterator[str]:
    if pq is None:
        raise RuntimeError("pyarrow is required to read .parquet files.")
    parquet_file = pq.ParquetFile(path)
    names = set(parquet_file.schema_arrow.names)
    if "text" not in names:
        return
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=["text"]):
        col = batch.column(0)
        for item in col.to_pylist():
            if isinstance(item, str) and item:
                yield item


def iter_texts(path: Path, file_format: str) -> Iterator[str]:
    if file_format == "jsonl":
        yield from iter_jsonl_text(path)
        return
    if file_format == "jsonl.zst":
        yield from iter_jsonl_zst_text(path)
        return
    if file_format == "parquet":
        yield from iter_parquet_text(path)
        return
    raise ValueError(f"Unsupported file format: {file_format}")

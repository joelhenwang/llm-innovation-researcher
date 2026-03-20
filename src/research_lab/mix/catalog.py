from __future__ import annotations

import hashlib
import os
from pathlib import Path

from research_lab.mix.readers import detect_format, iter_texts
from research_lab.training.tokenizer import QwenTokenizerPreflight
from research_lab.types import DatasetCatalogEntry


class DatasetCatalogBuilder:
    def __init__(self, datasets_root: Path, tokenizer_name: str = "Qwen/Qwen3.5-0.8B") -> None:
        self.datasets_root = datasets_root
        self.tokenizer = QwenTokenizerPreflight(tokenizer_name=tokenizer_name)

    @staticmethod
    def _source_id(relative_path: str, file_size: int, mtime_ns: int) -> str:
        payload = f"{relative_path}|{file_size}|{mtime_ns}"
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _stratum(relative_path: str, file_format: str) -> str:
        parts = Path(relative_path).parts
        folder = parts[0] if parts else "_root"
        return f"{folder}|{file_format}"

    def _sample_entry(self, path: Path, file_format: str, sample_limit_rows: int = 256) -> tuple[int, int, int, list[str], bool]:
        sample_rows = 0
        sample_tokens = 0
        sample_bytes = 0
        quality_flags: list[str] = []
        has_text = False
        try:
            for text in iter_texts(path, file_format):
                has_text = True
                sample_rows += 1
                sample_bytes += len(text.encode("utf-8", errors="ignore"))
                sample_tokens += self.tokenizer.count_text_tokens(text)
                if sample_rows >= sample_limit_rows:
                    break
        except Exception as exc:
            quality_flags.append(f"read_error:{type(exc).__name__}")

        if not has_text:
            quality_flags.append("missing_text")
        if sample_rows == 0:
            quality_flags.append("empty_sample")
        return sample_rows, sample_tokens, sample_bytes, quality_flags, has_text

    def build(self) -> tuple[list[DatasetCatalogEntry], str]:
        if not self.datasets_root.exists():
            return [], ""
        entries: list[DatasetCatalogEntry] = []
        for path in sorted(self.datasets_root.rglob("*")):
            if not path.is_file():
                continue
            file_format = detect_format(path)
            if not file_format:
                continue
            stat = path.stat()
            relative_path = str(path.relative_to(self.datasets_root))
            sample_rows, sample_tokens, sample_bytes, quality_flags, has_text = self._sample_entry(path, file_format)
            tokens_per_byte = (sample_tokens / sample_bytes) if sample_bytes > 0 else 0.0
            estimated_tokens = int(tokens_per_byte * stat.st_size)
            if estimated_tokens == 0 and has_text:
                estimated_tokens = sample_tokens
            entry = DatasetCatalogEntry(
                source_id=self._source_id(relative_path, stat.st_size, stat.st_mtime_ns),
                path=str(path.resolve()),
                relative_path=relative_path,
                format=file_format,  # type: ignore[arg-type]
                stratum=self._stratum(relative_path, file_format),
                file_size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
                has_text=has_text,
                sample_rows=sample_rows,
                sample_tokens=sample_tokens,
                sample_bytes=sample_bytes,
                estimated_tokens=max(0, estimated_tokens),
                quality_flags=quality_flags,
            )
            entries.append(entry)

        snapshot = self.snapshot_hash(entries)
        return entries, snapshot

    @staticmethod
    def snapshot_hash(entries: list[DatasetCatalogEntry]) -> str:
        if not entries:
            return ""
        payload = "|".join(
            sorted(f"{e.relative_path}:{e.file_size_bytes}:{e.mtime_ns}:{e.format}" for e in entries)
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

from __future__ import annotations

from pathlib import Path

from research_lab.training.manifest import CorpusManifest

try:
    from transformers import AutoTokenizer
except Exception:  # pragma: no cover
    AutoTokenizer = None  # type: ignore[assignment]


class QwenTokenizerPreflight:
    def __init__(self, tokenizer_name: str = "Qwen/Qwen3.5-0.8B") -> None:
        self.tokenizer_name = tokenizer_name
        self._tokenizer = None

    def _get_tokenizer(self):
        if AutoTokenizer is None:
            raise RuntimeError("transformers is not installed; cannot run tokenizer preflight.")
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, trust_remote_code=True)
        return self._tokenizer

    def count_text_tokens(self, text: str) -> int:
        tokenizer = self._get_tokenizer()
        return len(tokenizer.encode(text, add_special_tokens=False))

    def count_manifest_tokens(self, manifest: CorpusManifest, max_bytes_per_shard: int = 256_000) -> int:
        total = 0
        tokenizer = self._get_tokenizer()
        for shard in manifest.shards:
            path = Path(shard.uri)
            if not path.exists():
                continue
            raw = path.read_bytes()[:max_bytes_per_shard]
            text = raw.decode("utf-8", errors="ignore")
            tokens = tokenizer.encode(text, add_special_tokens=False)
            multiplier = max(1, int(shard.weight))
            total += len(tokens) * multiplier
        return total

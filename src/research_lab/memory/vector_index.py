from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np


class LocalVectorIndex:
    """
    Lightweight local vector index with deterministic hashed embeddings.
    This avoids external embedding services while still providing semantic-ish recall.
    """

    def __init__(self, path: Path, dim: int = 512) -> None:
        self.path = path
        self.dim = dim
        self._ids: list[str] = []
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self._load()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9_]+", text.lower())

    def embed(self, text: str) -> np.ndarray:
        tokens = self._tokenize(text)
        vector = np.zeros(self.dim, dtype=np.float32)
        if not tokens:
            return vector
        for token in tokens:
            idx = hash(token) % self.dim
            vector[idx] += 1.0
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector

    def upsert(self, item_id: str, text: str) -> None:
        vector = self.embed(text)
        try:
            row = self._ids.index(item_id)
        except ValueError:
            self._ids.append(item_id)
            self._vectors = np.vstack([self._vectors, vector])
        else:
            self._vectors[row] = vector
        self._save()

    def query(self, text: str, top_k: int = 5) -> list[tuple[str, float]]:
        if len(self._ids) == 0:
            return []
        q = self.embed(text)
        if float(np.linalg.norm(q)) == 0.0:
            return []
        scores = np.dot(self._vectors, q)
        idx = np.argsort(scores)[::-1][:top_k]
        return [(self._ids[i], float(scores[i])) for i in idx]

    def similarity(self, left: str, right: str) -> float:
        v1 = self.embed(left)
        v2 = self.embed(right)
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
        if math.isclose(float(denom), 0.0):
            return 0.0
        return float(np.dot(v1, v2) / denom)

    def _save(self) -> None:
        np.savez(
            self.path,
            ids=np.array(self._ids, dtype=object),
            vectors=self._vectors,
            dim=np.array([self.dim], dtype=np.int32),
        )

    def _load(self) -> None:
        data = np.load(self.path, allow_pickle=True)
        self._ids = [str(x) for x in data["ids"].tolist()]
        self._vectors = data["vectors"].astype(np.float32)
        self.dim = int(data["dim"][0])

    def dump_metadata(self) -> str:
        payload = {"size": len(self._ids), "dim": self.dim}
        return json.dumps(payload, ensure_ascii=True)

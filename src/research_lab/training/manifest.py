from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ManifestShard(BaseModel):
    uri: str
    weight: float = 1.0
    tags: list[str] = Field(default_factory=list)


class CorpusManifest(BaseModel):
    name: str
    description: str = ""
    shards: list[ManifestShard]
    license: str = "BYO"
    language: str = "mixed"


def load_manifest(path: Path) -> CorpusManifest:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return CorpusManifest.model_validate(data)

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


class LabConfig(BaseModel):
    workspace_dir: Path = Field(default_factory=lambda: Path.cwd())
    data_dir: Path = Field(default_factory=lambda: Path.cwd() / ".lab_data")
    db_path: Path = Field(default_factory=lambda: Path.cwd() / ".lab_data" / "memory.sqlite3")
    vector_path: Path = Field(default_factory=lambda: Path.cwd() / ".lab_data" / "vector_index.npz")
    artifacts_dir: Path = Field(default_factory=lambda: Path.cwd() / ".lab_data" / "artifacts")
    manifest_path: Path = Field(default_factory=lambda: Path.cwd() / "configs" / "manifest.yaml")
    opencode_url: str = "http://127.0.0.1:4096"
    opencode_agent: str = "researcher"
    opencode_model_primary: str = "zai/glm-5-turbo"
    opencode_model_fallback: str = "zai/glm-5"
    simulate_training: bool = True
    max_param_budget: int = 2_100_000_000
    ranking_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "novelty": 0.35,
            "task_quality": 0.25,
            "ppl_gain": 0.20,
            "efficiency": 0.10,
            "stability": 0.10,
        }
    )
    promotion_threshold: float = 0.62
    task_floor: float = 0.15
    stability_floor: float = 0.70
    memory_limit_gb: float = 90.0
    top_k_ideas: int = 5
    ingest_similarity_cutoff: float = 0.92

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "LabConfig":
        kwargs: dict[str, object] = {}
        if value := os.environ.get("LAB_SIMULATE_TRAINING"):
            kwargs["simulate_training"] = value.lower() in {"1", "true", "yes", "on"}
        if value := os.environ.get("LAB_MANIFEST_PATH"):
            kwargs["manifest_path"] = Path(value)
        if value := os.environ.get("LAB_OPENCODE_URL"):
            kwargs["opencode_url"] = value
        if value := os.environ.get("LAB_OPENCODE_AGENT"):
            kwargs["opencode_agent"] = value
        if value := os.environ.get("LAB_WORKSPACE_DIR"):
            kwargs["workspace_dir"] = Path(value)
        config = cls(**kwargs)
        config.ensure_dirs()
        return config

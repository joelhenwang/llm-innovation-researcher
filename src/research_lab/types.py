from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator


class IdeaStatus(str, Enum):
    NEW = "new"
    NEEDS_TEST = "needs_test"
    IN_PROGRESS = "in_progress"
    PROMOTED = "promoted"
    REJECTED = "rejected"
    ARCHIVED = "archived"


class TokenStage(str, Enum):
    SANITY_2M = "2M"
    SMOKE_20M = "20M"
    PILOT_100M = "100M"
    CONTENDER_300M = "300M"
    PROMOTION_1B = "1B"

    @property
    def token_count(self) -> int:
        return {
            TokenStage.SANITY_2M: 2_000_000,
            TokenStage.SMOKE_20M: 20_000_000,
            TokenStage.PILOT_100M: 100_000_000,
            TokenStage.CONTENDER_300M: 300_000_000,
            TokenStage.PROMOTION_1B: 1_000_000_000,
        }[self]


class SourceRecord(BaseModel):
    title: str
    url: HttpUrl
    published_at: datetime | None = None
    summary: str = ""
    source_type: Literal["paper", "blog", "project", "repo"] = "paper"
    fingerprint: str


class IdeaRecord(BaseModel):
    id: str
    title: str
    mechanism: str
    source_refs: list[str] = Field(default_factory=list)
    novelty_score: float = 0.5
    feasibility_score: float = 0.5
    status: IdeaStatus = IdeaStatus.NEW
    unresolved_gap: float = 1.0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("novelty_score", "feasibility_score", "unresolved_gap")
    @classmethod
    def _validate_scores(cls, value: float) -> float:
        return max(0.0, min(1.0, value))


class ArchitectureBlock(BaseModel):
    kind: str
    width: int
    depth: int
    heads: int | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ArchitectureSpec(BaseModel):
    id: str
    name: str
    paradigm: Literal["dense", "moe"]
    tokenizer: str = "Qwen/Qwen3.5-0.8B"
    param_budget: int = 2_100_000_000
    blocks: list[ArchitectureBlock]
    routing: dict[str, Any] = Field(default_factory=dict)
    training_plan: dict[str, Any] = Field(default_factory=dict)
    expected_risks: list[str] = Field(default_factory=list)


class ExperimentSpec(BaseModel):
    id: str
    architecture_spec_id: str
    dataset_manifest_ref: str
    token_budget_stage: TokenStage
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    seed: int = 42
    stop_conditions: dict[str, Any] = Field(default_factory=dict)


class RunResult(BaseModel):
    experiment_id: str
    stage: TokenStage
    loss: float
    ppl: float
    throughput_toks_s: float
    stability: float
    max_memory_gb: float
    had_nan: bool = False
    failed: bool = False
    runtime_sec: float
    task_score: float = 0.0
    artifacts: dict[str, str] = Field(default_factory=dict)


class PromotionDecision(BaseModel):
    experiment_id: str
    pass_gate: bool
    rationale: str
    required_fixes: list[str] = Field(default_factory=list)
    next_stage: TokenStage | None = None
    score: float = 0.0


class ReflectionNote(BaseModel):
    experiment_id: str
    conclusions: str
    transferable_patterns: list[str] = Field(default_factory=list)
    spawned_ideas: list[IdeaRecord] = Field(default_factory=list)


class DatasetCatalogEntry(BaseModel):
    source_id: str
    path: str
    relative_path: str
    format: Literal["jsonl", "jsonl.zst", "parquet"]
    stratum: str
    file_size_bytes: int
    mtime_ns: int
    has_text: bool
    sample_rows: int = 0
    sample_tokens: int = 0
    sample_bytes: int = 0
    estimated_tokens: int = 0
    quality_flags: list[str] = Field(default_factory=list)


class MixTarget(BaseModel):
    label: str
    tokens: int


class MixRecipeComponent(BaseModel):
    source_id: str
    path: str
    stratum: str
    format: Literal["jsonl", "jsonl.zst", "parquet"]
    allocated_tokens: int
    achieved_tokens: int = 0


class MixRecipe(BaseModel):
    target_tokens: int
    base_mix_id: str | None = None
    components: list[MixRecipeComponent] = Field(default_factory=list)
    stratum_ratios: dict[str, float] = Field(default_factory=dict)


class MixDeficitReport(BaseModel):
    target_tokens: int
    achieved_tokens: int
    deficit_tokens: int
    by_stratum: dict[str, int] = Field(default_factory=dict)
    partial: bool = False


class MixArtifact(BaseModel):
    mix_id: str
    target_label: str
    target_tokens: int
    achieved_tokens: int
    tokenizer_name: str
    source_snapshot_hash: str
    policy_version: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    recipe: MixRecipe
    stratum_distribution: dict[str, float] = Field(default_factory=dict)
    manifest_path: str
    deficit: MixDeficitReport | None = None
    materialized_path: str | None = None


class MixReuseDecision(BaseModel):
    reused: bool
    reason: str
    mix_id: str | None = None
    drift: float = 0.0
    token_error_ratio: float = 0.0

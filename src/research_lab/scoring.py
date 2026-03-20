from __future__ import annotations

from research_lab.config import LabConfig
from research_lab.types import PromotionDecision, RunResult, TokenStage


def compute_stage_score(config: LabConfig, novelty: float, result: RunResult) -> float:
    weights = config.ranking_weights
    ppl_gain = max(0.0, min(1.0, 1.0 - (result.ppl / 120.0)))
    efficiency = max(0.0, min(1.0, result.throughput_toks_s / 100_000.0))
    score = (
        weights["novelty"] * novelty
        + weights["task_quality"] * result.task_score
        + weights["ppl_gain"] * ppl_gain
        + weights["efficiency"] * efficiency
        + weights["stability"] * result.stability
    )
    return max(0.0, min(1.0, score))


def make_decision(
    config: LabConfig,
    experiment_id: str,
    current_stage: TokenStage,
    next_stage: TokenStage | None,
    novelty: float,
    result: RunResult,
) -> PromotionDecision:
    score = compute_stage_score(config=config, novelty=novelty, result=result)

    hard_failures: list[str] = []
    if result.had_nan or result.failed:
        hard_failures.append("numerical instability or failed run")
    if result.max_memory_gb > config.memory_limit_gb:
        hard_failures.append("memory ceiling exceeded")
    if result.task_score < config.task_floor:
        hard_failures.append("task score below minimum floor")
    if result.stability < config.stability_floor:
        hard_failures.append("stability below minimum floor")

    if hard_failures:
        rationale = f"Rejected at {current_stage.value}: " + "; ".join(hard_failures)
        return PromotionDecision(
            experiment_id=experiment_id,
            pass_gate=False,
            rationale=rationale,
            required_fixes=hard_failures,
            next_stage=None,
            score=score,
        )

    passes_threshold = score >= config.promotion_threshold
    rationale = (
        f"Promoted at {current_stage.value} with score={score:.3f}"
        if passes_threshold
        else f"Hold at {current_stage.value}; score={score:.3f} below threshold {config.promotion_threshold:.2f}"
    )
    return PromotionDecision(
        experiment_id=experiment_id,
        pass_gate=passes_threshold,
        rationale=rationale,
        required_fixes=[] if passes_threshold else ["improve quality and/or efficiency"],
        next_stage=next_stage if passes_threshold else None,
        score=score,
    )

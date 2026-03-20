from research_lab.config import LabConfig
from research_lab.scoring import compute_stage_score, make_decision
from research_lab.training.scheduler import AdaptiveStageScheduler
from research_lab.types import RunResult, TokenStage


def test_scheduler_respects_approval_gate() -> None:
    scheduler = AdaptiveStageScheduler()
    assert scheduler.iter_stages(approve_1b=False) == [
        TokenStage.SANITY_2M,
        TokenStage.SMOKE_20M,
        TokenStage.PILOT_100M,
        TokenStage.CONTENDER_300M,
    ]
    assert scheduler.iter_stages(approve_1b=True)[-1] == TokenStage.PROMOTION_1B


def test_scoring_and_decision() -> None:
    config = LabConfig.from_env()
    result = RunResult(
        experiment_id="exp_1",
        stage=TokenStage.SMOKE_20M,
        loss=3.2,
        ppl=24.5,
        throughput_toks_s=85000.0,
        stability=0.92,
        max_memory_gb=48.0,
        runtime_sec=12.0,
        task_score=0.45,
    )
    score = compute_stage_score(config=config, novelty=0.8, result=result)
    assert 0 <= score <= 1
    decision = make_decision(
        config=config,
        experiment_id="exp_1",
        current_stage=TokenStage.SMOKE_20M,
        next_stage=TokenStage.PILOT_100M,
        novelty=0.8,
        result=result,
    )
    assert decision.pass_gate is True
    assert decision.next_stage == TokenStage.PILOT_100M


def test_decision_rejects_on_hard_failures() -> None:
    config = LabConfig.from_env()
    result = RunResult(
        experiment_id="exp_2",
        stage=TokenStage.PILOT_100M,
        loss=10.0,
        ppl=220.0,
        throughput_toks_s=12000.0,
        stability=0.2,
        max_memory_gb=120.0,
        runtime_sec=8.0,
        task_score=0.01,
        had_nan=True,
        failed=True,
    )
    decision = make_decision(
        config=config,
        experiment_id="exp_2",
        current_stage=TokenStage.PILOT_100M,
        next_stage=TokenStage.CONTENDER_300M,
        novelty=0.9,
        result=result,
    )
    assert decision.pass_gate is False
    assert decision.next_stage is None
    assert decision.required_fixes

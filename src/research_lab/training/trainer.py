from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_lab.config import LabConfig
from research_lab.types import ArchitectureSpec, RunResult, TokenStage

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    F = None


@dataclass
class TrainingArtifacts:
    checkpoint_path: Path
    trace_path: Path


class StageTrainer:
    def __init__(self, config: LabConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed=42)

    def _simulated_train(
        self,
        experiment_id: str,
        stage: TokenStage,
        param_count: int,
    ) -> RunResult:
        start = time.perf_counter()
        stage_multiplier = {
            TokenStage.SANITY_2M: 0.02,
            TokenStage.SMOKE_20M: 0.08,
            TokenStage.PILOT_100M: 0.22,
            TokenStage.CONTENDER_300M: 0.46,
            TokenStage.PROMOTION_1B: 0.90,
        }[stage]
        base_loss = 4.3 - stage_multiplier + self.rng.normal(0, 0.05)
        ppl = float(math.exp(max(1.0, base_loss)))
        throughput = max(1_000.0, 150_000 / (1 + param_count / 100_000_000))
        stability = float(max(0.0, min(1.0, 0.78 + self.rng.normal(0, 0.08))))
        max_memory = float(min(95.0, 20 + param_count / 40_000_000))
        had_nan = stability < 0.25
        failed = had_nan
        elapsed = time.perf_counter() - start
        stage_dir = self.config.artifacts_dir / experiment_id / stage.value
        stage_dir.mkdir(parents=True, exist_ok=True)
        trace_path = stage_dir / "trace.json"
        trace_payload = {
            "stage": stage.value,
            "param_count": param_count,
            "loss": float(base_loss),
            "ppl": ppl,
            "throughput_toks_s": float(throughput),
            "stability": stability,
        }
        trace_path.write_text(json.dumps(trace_payload, ensure_ascii=True, indent=2), encoding="utf-8")
        return RunResult(
            experiment_id=experiment_id,
            stage=stage,
            loss=float(base_loss),
            ppl=ppl,
            throughput_toks_s=float(throughput),
            stability=stability,
            max_memory_gb=max_memory,
            had_nan=had_nan,
            failed=failed,
            runtime_sec=elapsed,
            task_score=float(max(0.0, min(1.0, 0.2 + stage_multiplier + self.rng.normal(0, 0.03)))),
            artifacts={"trace": str(trace_path)},
        )

    def _real_train(
        self,
        experiment_id: str,
        stage: TokenStage,
        model: object,
        seq_len: int = 128,
        steps: int = 10,
        vocab_size: int = 151_936,
    ) -> RunResult:
        if torch is None or F is None:
            raise RuntimeError("torch is not available for real training mode.")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch_model = model.to(device)  # type: ignore[attr-defined]
        optimizer = torch.optim.AdamW(torch_model.parameters(), lr=3e-4)

        start = time.perf_counter()
        losses: list[float] = []
        for _ in range(steps):
            x = torch.randint(0, vocab_size, (2, seq_len), device=device)
            y = torch.randint(0, vocab_size, (2, seq_len), device=device)
            logits = torch_model(x)
            loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            if torch.isnan(loss):
                return RunResult(
                    experiment_id=experiment_id,
                    stage=stage,
                    loss=float("inf"),
                    ppl=float("inf"),
                    throughput_toks_s=0.0,
                    stability=0.0,
                    max_memory_gb=0.0,
                    had_nan=True,
                    failed=True,
                    runtime_sec=time.perf_counter() - start,
                    task_score=0.0,
                    artifacts={},
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        elapsed = time.perf_counter() - start
        mean_loss = float(np.mean(losses))
        ppl = float(math.exp(min(20.0, mean_loss)))
        total_tokens = steps * 2 * seq_len
        throughput = total_tokens / max(elapsed, 1e-6)
        max_memory = 0.0
        if torch.cuda.is_available():
            max_memory = float(torch.cuda.max_memory_allocated() / (1024**3))
        stage_dir = self.config.artifacts_dir / experiment_id / stage.value
        stage_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = stage_dir / "checkpoint.pt"
        trace_path = stage_dir / "trace.json"
        torch.save(torch_model.state_dict(), checkpoint_path)
        trace_payload = {
            "stage": stage.value,
            "loss": mean_loss,
            "ppl": ppl,
            "throughput_toks_s": throughput,
            "max_memory_gb": max_memory,
            "steps": steps,
            "seq_len": seq_len,
        }
        trace_path.write_text(json.dumps(trace_payload, ensure_ascii=True, indent=2), encoding="utf-8")
        return RunResult(
            experiment_id=experiment_id,
            stage=stage,
            loss=mean_loss,
            ppl=ppl,
            throughput_toks_s=float(throughput),
            stability=0.95,
            max_memory_gb=max_memory,
            runtime_sec=elapsed,
            task_score=0.3,
            artifacts={"checkpoint": str(checkpoint_path), "trace": str(trace_path)},
        )

    def train_stage(
        self,
        experiment_id: str,
        stage: TokenStage,
        spec: ArchitectureSpec,
        model: object,
        param_count: int,
    ) -> RunResult:
        if self.config.simulate_training:
            return self._simulated_train(experiment_id=experiment_id, stage=stage, param_count=param_count)
        return self._real_train(experiment_id=experiment_id, stage=stage, model=model)

from __future__ import annotations

from typing import Any

from research_lab.config import LabConfig

try:
    from lm_eval import evaluator as lm_evaluator
except Exception:  # pragma: no cover
    lm_evaluator = None  # type: ignore[assignment]


class LMEvalHarnessAdapter:
    def __init__(self, config: LabConfig) -> None:
        self.config = config

    @staticmethod
    def _extract_numeric_metric(task_metrics: dict[str, Any]) -> float | None:
        priority = ("acc_norm,none", "acc,none", "exact_match,none", "f1,none", "mc2,none", "mc1,none")
        for key in priority:
            value = task_metrics.get(key)
            if isinstance(value, (int, float)):
                return float(value)
        for value in task_metrics.values():
            if isinstance(value, (int, float)):
                return float(value)
        return None

    def evaluate(self, checkpoint_path: str | None) -> float | None:
        if not self.config.use_lm_eval or lm_evaluator is None or not checkpoint_path:
            return None
        try:
            result = lm_evaluator.simple_evaluate(
                model="hf",
                model_args=f"pretrained={checkpoint_path}",
                tasks=self.config.lm_eval_tasks,
                num_fewshot=self.config.lm_eval_num_fewshot,
                batch_size=self.config.lm_eval_batch_size,
                device=self.config.lm_eval_device,
                log_samples=False,
            )
        except Exception:
            return None

        task_table = result.get("results", {})
        values: list[float] = []
        for task in self.config.lm_eval_tasks:
            metrics = task_table.get(task, {})
            if not isinstance(metrics, dict):
                continue
            value = self._extract_numeric_metric(metrics)
            if value is not None:
                values.append(value)
        if not values:
            return None
        avg = sum(values) / len(values)
        return max(0.0, min(1.0, avg))

from __future__ import annotations

from research_lab.config import LabConfig
from research_lab.training.lm_eval_adapter import LMEvalHarnessAdapter
from research_lab.types import RunResult


class LightweightTaskBench:
    """
    Placeholder lightweight evaluation suite.
    Extend with lm-eval harness adapters as needed.
    """

    def evaluate(self, result: RunResult) -> float:
        # Blend stability and perplexity into a normalized pseudo task score.
        ppl_component = max(0.0, min(1.0, 1.0 - (result.ppl / 120.0)))
        return max(0.0, min(1.0, 0.6 * ppl_component + 0.4 * result.stability))


class CompositeTaskBench:
    def __init__(self, config: LabConfig) -> None:
        self.config = config
        self.lightweight = LightweightTaskBench()
        self.lm_eval = LMEvalHarnessAdapter(config=config)

    def evaluate(self, result: RunResult, checkpoint_path: str | None = None) -> float:
        lightweight_score = self.lightweight.evaluate(result)
        lm_eval_score = self.lm_eval.evaluate(checkpoint_path=checkpoint_path)
        if lm_eval_score is None:
            return lightweight_score
        return max(0.0, min(1.0, 0.5 * lightweight_score + 0.5 * lm_eval_score))

from __future__ import annotations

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

---
name: experiment-gatekeeper
description: Enforce promotion gates, compute novelty-first ranking, and decide progression between training stages.
license: MIT
compatibility: opencode
metadata:
  domain: llm-research
  layer: evaluation
---

# Experiment Gatekeeper

## When to use this skill
- You are deciding whether an architecture advances to the next token stage.
- You need consistent pass/fail decisions across experiments.
- You need to enforce guarded autonomy before expensive promotion runs.

## Inputs required
- Current run metrics (`ppl`, `task_score`, `stability`, `throughput`, `max_memory`, failure flags).
- Current stage and next stage candidate.
- Novelty score for the idea.
- Configured thresholds and ranking weights.

## Workflow
1. Apply hard floors first:
   - no NaN/divergence
   - memory ceiling respected
   - minimum task score and stability met
2. If any hard floor fails, reject with explicit required fixes.
3. If hard floors pass, compute weighted score using configured objective.
4. Compare score to threshold and produce promotion decision.
5. Enforce guarded rule:
   - permit auto progression through contender stage
   - require explicit approval checkpoint before `1B`
6. Persist decision metadata for reproducibility and replay.

## Output contract
- Return:
  - `pass_gate`
  - `score`
  - `rationale`
  - `required_fixes`
  - `next_stage` (or `null`)
- Rationale must identify both threshold checks and hard-floor checks.

## Guardrails
- Never promote when hard floors fail, regardless of weighted score.
- Never infer approval for `1B`; it must be explicit.
- Keep decision deterministic for identical inputs.

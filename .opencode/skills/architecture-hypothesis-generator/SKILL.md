---
name: architecture-hypothesis-generator
description: Convert idea-box entries into constrained architecture specs and testable hypotheses.
license: MIT
compatibility: opencode
metadata:
  domain: llm-research
  layer: model-design
---

# Architecture Hypothesis Generator

## When to use this skill
- You need a new architecture proposal from an idea record.
- You need hypotheses that are novel but still trainable within current constraints.
- You need machine-parseable architecture specs for downstream build/train steps.

## Inputs required
- Idea record (`title`, `mechanism`, novelty/feasibility context, source refs).
- Runtime constraints (parameter budget, paradigm, tokenizer, hardware compatibility).
- Current known failures or lessons from prior runs.

## Workflow
1. Extract the minimal mechanism change that makes the idea testable.
2. Translate mechanism into explicit modules/submodules and training assumptions.
3. Constrain design:
   - parameter budget limit
   - dense or MoE only
   - tokenizer fixed to configured value
   - avoid kernels likely to break on target runtime
4. Generate one primary spec and optional variant candidates.
5. Attach expected failure modes and observability requirements.
6. Emit strict schema-compatible output consumable by build pipeline.

## Output contract
- Produce valid architecture spec fields:
  - `id`, `name`, `paradigm`, `tokenizer`, `param_budget`
  - `blocks`, `routing`, `training_plan`, `expected_risks`
- Include 1-3 falsifiable hypotheses for the run summary.

## Guardrails
- Do not output unconstrained designs that violate budget/runtime limits.
- Avoid speculative complexity with no measurable expected gain.
- Keep hypotheses measurable by available metrics.

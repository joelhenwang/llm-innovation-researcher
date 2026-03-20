---
name: run-forensics
description: Diagnose failed or weak experiment runs using traces, checkpoints, metrics, and decision logs.
license: MIT
compatibility: opencode
metadata:
  domain: llm-research
  layer: diagnostics
---

# Run Forensics

## When to use this skill
- An experiment failed, diverged, or underperformed.
- Metrics regress without obvious code changes.
- You need a reproducible root-cause report before retrying.

## Inputs required
- Experiment id and stage.
- Metric rows, decision logs, and reflection notes.
- Artifact paths (trace, optional checkpoint).
- Recent related experiments for comparison.

## Workflow
1. Establish timeline: stage progression, decisions, and terminal failure/success state.
2. Parse traces and metrics for anomalies:
   - NaN onset
   - memory spikes
   - throughput collapse
   - task-score drift
3. Compare against nearest successful baseline (same family or prior stage).
4. Classify root cause:
   - data/mix imbalance
   - architecture instability
   - optimization/schedule issue
   - runtime/resource issue
5. Propose minimal corrective actions and retest scope.
6. Produce concise forensic report with confidence level per finding.

## Output contract
- Return:
  - `summary`
  - ordered `findings` with evidence references
  - `root_cause_hypotheses`
  - `recommended_fixes` (minimal first)
  - `retest_plan`

## Guardrails
- Do not claim causality without evidence from artifacts/metrics.
- Separate confirmed facts from hypotheses explicitly.
- Recommend smallest safe change set before broad refactors.

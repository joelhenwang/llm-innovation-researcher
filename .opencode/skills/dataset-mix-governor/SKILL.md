---
name: dataset-mix-governor
description: Build, validate, reuse, and materialize balanced dataset mixes for target token budgets.
license: MIT
compatibility: opencode
metadata:
  domain: llm-research
  layer: data
---

# Dataset Mix Governor

## When to use this skill
- You need to build or refresh token-targeted dataset mixes (`2M` to `1T`).
- You need to decide whether to reuse an existing mix cache entry.
- You need a deterministic manifest for a training run (`LAB_MIX_ID`).
- You suspect distribution drift or imbalance in cached mixes.

## Inputs required
- `datasets/` root path (default: project `datasets`).
- Target token budgets (comma-separated labels).
- Reuse tolerances and source cap ratio (or defaults from env/config).

## Workflow
1. Validate data root and supported file formats (`.jsonl`, `.jsonl.zst`, `.parquet`).
2. Build or refresh catalog and source snapshot hash.
3. Compute desired stratum distribution from available token estimates.
4. For each target, attempt tolerance-based cache reuse first.
5. If cache miss:
   - Plan stratified allocation with anti-dominance source caps.
   - Build hierarchically from the largest validated lower target when possible.
   - Run exact tokenizer verification pass before finalizing metadata.
6. Emit deficit report for partially satisfiable targets; do not fail the entire batch.
7. Persist mix artifact and manifest; optionally materialize reusable consolidated shard.
8. For training consumption, expose `mix_id` and manifest path and set `LAB_MIX_ID`.

## Output contract
- Return:
  - `status`
  - `snapshot_hash`
  - target rows with `mix_id`, `target_tokens`, `achieved_tokens`, `deficit_tokens`, `partial`, `manifest_path`
  - reuse decisions with `reason`, `drift`, and `token_error_ratio`
- On failure, include precise missing prerequisite and affected target(s).

## Guardrails
- Never oversample by default to fake target fulfillment.
- Do not treat a partial mix as full success; always mark `partial=true`.
- Preserve tokenizer/version identity in reuse keys.
- Do not bypass exact verification pass before cache finalize.

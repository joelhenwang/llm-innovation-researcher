# Auto Agentic LLM Research Lab

This repository implements a guarded-autonomous research loop for creative LLM architecture design.

## What It Does

- Runs an iterative idea -> design -> build -> train -> evaluate -> reflect cycle.
- Uses OpenCode (`opencode serve` + `opencode run`) as the research agent runtime.
- Stores deterministic lineage in SQLite and semantic recall vectors in a local index.
- Supports adaptive token budgets (`2M`, `20M`, `100M`, `300M`, `1B`) with guarded `1B` promotion.
- Supports reusable stratified dataset-mix caches (`2M` -> `1T`) with tolerance-based reuse and hierarchical build.
- Enforces architecture constraints (`< 2.1B` params, dense or MoE).

## Quickstart

1. Install dependencies:

```bash
pip install -e ".[dev,train,eval]"
```

2. Configure environment variables (example):

```bash
$env:ZAI_API_KEY="..."
# Optional:
$env:LAB_USE_LM_EVAL="true"
$env:LAB_LM_EVAL_TASKS="hellaswag,arc_easy,winogrande"
```

3. Add your corpus manifest (BYO):

```bash
copy configs\manifest.example.yaml configs\manifest.yaml
```

4. Optional: build reusable dataset mixes from `datasets/`:

```bash
research-lab mix build --targets 2M,10M,50M,100M,500M,1B,10B,100B,1T
research-lab mix list
# pick a mix_id from output:
$env:LAB_MIX_ID="<mix_id>"
```

5. Run one ingest + iteration:

```bash
research-lab ingest --limit 30
research-lab iterate
```

6. Promote to `1B` stage only when approved:

```bash
research-lab promote --approve-1b
```

## Dataset Mix Cache

- `research-lab mix build` recursively scans `datasets/` (default: project-root `datasets`).
- Supported formats: `.jsonl`, `.jsonl.zst`, `.parquet`.
- Each record/row must expose `text` (key or column).
- Mixes are cached under `.lab_data/mix_cache` and reused when token/count drift stays within configured tolerance.
- If a target cannot be fully satisfied, the tool emits a partial mix with deficit reporting.

## Commands

- `research-lab ingest`
- `research-lab iterate`
- `research-lab promote`
- `research-lab reflect`
- `research-lab resume`
- `research-lab report`
- `research-lab mix build --targets 2M,10M,50M,100M,500M,1B,10B,100B,1T`
- `research-lab mix list`
- `research-lab mix verify <mix_id>`
- `research-lab mix materialize <mix_id>`

## Notes

- OpenCode custom agent + command config is in `opencode.json`.
- Ray actor class is `research_lab.control.director.ResearchDirector`.
- Training can run in simulation mode by default for fast debugging.
- Set `LAB_MIX_ID=<mix_id>` to force training runs to use a cached mix manifest.
- Default mix root can be overridden via `LAB_DATASETS_DIR`.
- Reuse behavior can be tuned via `LAB_MIX_REUSE_TOKEN_TOLERANCE` and `LAB_MIX_REUSE_DISTRIBUTION_TOLERANCE`.
- Source cap can be tuned via `LAB_MIX_SOURCE_CAP_RATIO`.

- GitHub API token (optional, avoids low unauthenticated limits):

```bash
$env:GITHUB_TOKEN="..."
```

from __future__ import annotations

import json

from research_lab.types import IdeaRecord, RunResult


def architecture_prompt(idea: IdeaRecord, max_param_budget: int) -> str:
    return f"""
You are designing an LLM architecture experiment.
Return STRICT JSON only, no markdown.

Constraints:
- parameter_budget <= {max_param_budget}
- paradigm: dense or moe
- tokenizer: Qwen/Qwen3.5-0.8B
- keep it ROCm-friendly

Input idea:
{idea.model_dump_json(indent=2)}

Return this exact schema:
{{
  "id": "arch_<short_id>",
  "name": "string",
  "paradigm": "dense|moe",
  "tokenizer": "Qwen/Qwen3.5-0.8B",
  "param_budget": {max_param_budget},
  "blocks": [{{"kind":"string","width":768,"depth":12,"heads":12,"extra":{{}}}}],
  "routing": {{"experts": 4, "top_k": 2}},
  "training_plan": {{"optimizer":"adamw","scheduler":"cosine","notes":"string"}},
  "expected_risks": ["string"]
}}
""".strip()


def reflection_prompt(idea: IdeaRecord, result: RunResult) -> str:
    payload = {
        "idea": idea.model_dump(mode="json"),
        "result": result.model_dump(mode="json"),
    }
    return f"""
Given this experiment payload, write:
1) concise conclusion
2) 2-4 transferable patterns
3) 1-3 spawned idea lines (one per line)

Payload:
{json.dumps(payload, ensure_ascii=True, indent=2)}
""".strip()

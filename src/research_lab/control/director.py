from __future__ import annotations

import json
from pathlib import Path

from research_lab.config import LabConfig
from research_lab.ingestion import SourceCrawler
from research_lab.memory import MemoryRepository
from research_lab.mix import MixManager
from research_lab.opencode import OpenCodeResearcher
from research_lab.scoring import make_decision
from research_lab.training import AdaptiveStageScheduler, CompositeTaskBench, QwenTokenizerPreflight, StageTrainer, build_model, load_manifest
from research_lab.types import IdeaStatus, TokenStage

try:
    import ray
except Exception:  # pragma: no cover
    ray = None


class ResearchService:
    def __init__(self, config: LabConfig) -> None:
        self.config = config
        self.repo = MemoryRepository(config)
        self.crawler = SourceCrawler(config=config, repository=self.repo)
        self.mix = MixManager(config=config)
        self.researcher = OpenCodeResearcher(config=config)
        self.scheduler = AdaptiveStageScheduler()
        self.trainer = StageTrainer(config=config)
        self.task_bench = CompositeTaskBench(config=config)

    def ingest(self, limit: int = 50) -> dict[str, int]:
        return self.crawler.ingest_once(limit=limit)

    def _resolve_manifest_path(self) -> Path:
        path = self.mix.resolve_training_manifest_path()
        if path.exists():
            return path
        return self.config.manifest_path

    def _preflight_manifest(self) -> dict[str, int | str]:
        manifest_path = self._resolve_manifest_path()
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Corpus manifest not found at {manifest_path}. "
                "Copy configs/manifest.example.yaml and adapt shard URIs."
            )
        manifest = load_manifest(manifest_path)
        tokenizer = QwenTokenizerPreflight(tokenizer_name="Qwen/Qwen3.5-0.8B")
        token_count = tokenizer.count_manifest_tokens(manifest)
        payload: dict[str, int | str] = {"manifest": str(manifest_path), "token_count_preview": token_count}
        if self.config.mix_id:
            payload["mix_id"] = self.config.mix_id
        return payload

    def iterate(self, approve_1b: bool = False) -> dict[str, object]:
        ideas = self.repo.top_k_ideas(self.config.top_k_ideas)
        if not ideas:
            return {"status": "no_ideas", "message": "Idea box is empty; run ingest first."}
        idea = ideas[0]
        self.repo.set_idea_status(idea.id, IdeaStatus.IN_PROGRESS.value, unresolved_gap=0.8)

        preflight = self._preflight_manifest()
        arch = self.researcher.propose_architecture(idea=idea, max_param_budget=self.config.max_param_budget)
        self.repo.save_architecture(arch)

        built = build_model(arch)
        experiment_id = self.repo.new_experiment_id()
        manifest_path = self._resolve_manifest_path()
        self.repo.save_experiment(
            experiment_id=experiment_id,
            payload={
                "architecture_spec_id": arch.id,
                "dataset_manifest_ref": str(manifest_path),
                "stage": TokenStage.SANITY_2M.value,
                "optimizer": str(arch.training_plan.get("optimizer", "adamw")),
                "scheduler": str(arch.training_plan.get("scheduler", "cosine")),
                "seed": 42,
                "stop_conditions": {"max_nan_steps": 1, "max_runtime_min": 20},
            },
        )

        final_decision = None
        last_result = None
        for stage in self.scheduler.iter_stages(approve_1b=approve_1b):
            run_result = self.trainer.train_stage(
                experiment_id=experiment_id,
                stage=stage,
                spec=arch,
                model=built.model,
                param_count=built.param_count,
            )
            run_result.task_score = self.task_bench.evaluate(
                run_result,
                checkpoint_path=run_result.artifacts.get("checkpoint"),
            )
            self.repo.save_run_result(run_result)

            next_stage = self.scheduler.next_stage(stage, approve_1b=approve_1b)
            decision = make_decision(
                config=self.config,
                experiment_id=experiment_id,
                current_stage=stage,
                next_stage=next_stage,
                novelty=idea.novelty_score,
                result=run_result,
            )
            self.repo.save_decision(decision)
            final_decision = decision
            last_result = run_result

            if not decision.pass_gate:
                self.repo.set_idea_status(idea.id, IdeaStatus.REJECTED.value, unresolved_gap=0.7)
                break
            if stage == TokenStage.CONTENDER_300M and not approve_1b:
                self.repo.set_idea_status(idea.id, IdeaStatus.NEEDS_TEST.value, unresolved_gap=0.4)
                break
            if stage == TokenStage.PROMOTION_1B:
                self.repo.set_idea_status(idea.id, IdeaStatus.PROMOTED.value, unresolved_gap=0.0)
                break

        if last_result is None or final_decision is None:
            return {"status": "error", "message": "No training stages executed."}

        spawned = self.crawler.infer_ideas_from_reflection(
            experiment_id=experiment_id,
            text=final_decision.rationale,
            source_refs=idea.source_refs,
        )
        reflection = self.researcher.reflect(idea=idea, result=last_result, spawned_ideas=spawned)
        self.repo.save_reflection(reflection)

        return {
            "status": "ok",
            "experiment_id": experiment_id,
            "idea_id": idea.id,
            "architecture_id": arch.id,
            "param_count": built.param_count,
            "preflight": preflight,
            "decision": final_decision.model_dump(mode="json"),
        }

    def promote(self, approve_1b: bool) -> dict[str, object]:
        return self.iterate(approve_1b=approve_1b)

    def reflect(self, experiment_id: str | None = None) -> dict[str, object]:
        target = experiment_id or self.repo.latest_experiment_id()
        if not target:
            return {"status": "no_experiment", "message": "No experiment available to reflect on."}
        # Reflection is part of iterate(); explicit command returns report summary for now.
        return {"status": "ok", "experiment_id": target, "message": "Reflection already stored during iterate()."}

    def resume(self, approve_1b: bool = False) -> dict[str, object]:
        # Recovery is deterministic from DB lineage; run next iteration from current state.
        return self.iterate(approve_1b=approve_1b)

    def report(self, limit: int = 20) -> dict[str, object]:
        rows = self.repo.report_rows(limit=limit)
        payload = []
        for row in rows:
            payload.append(
                {
                    "experiment_id": row["experiment_id"],
                    "stage": row["stage"],
                    "created_at": row["created_at"],
                    "ppl": row["ppl"],
                    "task_score": row["task_score"],
                    "throughput_toks_s": row["throughput_toks_s"],
                    "pass_gate": row["pass_gate"],
                    "score": row["score"],
                    "rationale": row["rationale"],
                }
            )
        return {"status": "ok", "rows": payload}

    def mix_build(self, targets: list[str] | None = None) -> dict[str, object]:
        return self.mix.build(targets=targets)

    def mix_list(self) -> dict[str, object]:
        return self.mix.list()

    def mix_verify(self, mix_id: str) -> dict[str, object]:
        return self.mix.verify(mix_id=mix_id)

    def mix_materialize(self, mix_id: str) -> dict[str, object]:
        return self.mix.materialize(mix_id=mix_id)


if ray is not None:

    @ray.remote
    class ResearchDirector:
        def __init__(self, config_payload: dict | None = None) -> None:
            config = LabConfig.model_validate(config_payload or {})
            config.ensure_dirs()
            self.service = ResearchService(config)

        def ingest(self, limit: int = 50) -> dict[str, int]:
            return self.service.ingest(limit=limit)

        def iterate(self, approve_1b: bool = False) -> dict[str, object]:
            return self.service.iterate(approve_1b=approve_1b)

        def promote(self, approve_1b: bool = False) -> dict[str, object]:
            return self.service.promote(approve_1b=approve_1b)

        def reflect(self, experiment_id: str | None = None) -> dict[str, object]:
            return self.service.reflect(experiment_id=experiment_id)

        def resume(self, approve_1b: bool = False) -> dict[str, object]:
            return self.service.resume(approve_1b=approve_1b)

        def report(self, limit: int = 20) -> dict[str, object]:
            return self.service.report(limit=limit)

        def mix_build(self, targets: list[str] | None = None) -> dict[str, object]:
            return self.service.mix_build(targets=targets)

        def mix_list(self) -> dict[str, object]:
            return self.service.mix_list()

        def mix_verify(self, mix_id: str) -> dict[str, object]:
            return self.service.mix_verify(mix_id=mix_id)

        def mix_materialize(self, mix_id: str) -> dict[str, object]:
            return self.service.mix_materialize(mix_id=mix_id)


def create_or_get_director(config: LabConfig):
    if ray is None:
        raise RuntimeError("ray is not installed.")
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, log_to_driver=False)
    return ResearchDirector.options(name="research-director", lifetime="detached").remote(
        config.model_dump(mode="python")
    )


def pretty_json(payload: dict[str, object]) -> str:
    return json.dumps(payload, ensure_ascii=True, indent=2)

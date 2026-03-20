from pathlib import Path

import yaml

from research_lab.config import LabConfig
from research_lab.control.director import ResearchService
from research_lab.types import ArchitectureBlock, ArchitectureSpec, IdeaRecord, ReflectionNote, RunResult, TokenStage


def test_full_iteration_with_mocks(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / ".lab_data"
    manifest_path = tmp_path / "manifest.yaml"
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("hello world " * 200, encoding="utf-8")
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "name": "test-manifest",
                "description": "integration test manifest",
                "shards": [{"uri": str(sample_file), "weight": 1.0, "tags": ["general"]}],
                "license": "BYO",
                "language": "mixed",
            }
        ),
        encoding="utf-8",
    )

    config = LabConfig(
        workspace_dir=tmp_path,
        data_dir=data_dir,
        db_path=data_dir / "memory.sqlite3",
        vector_path=data_dir / "vector_index.npz",
        artifacts_dir=data_dir / "artifacts",
        manifest_path=manifest_path,
        simulate_training=True,
    )
    config.ensure_dirs()
    service = ResearchService(config=config)

    idea = IdeaRecord(
        id=service.repo.new_idea_id(),
        title="Sparse MoE with recurrent memory",
        mechanism="Combine MoE routing with recurrent memory slots.",
        source_refs=["https://arxiv.org/abs/2501.00001"],
        novelty_score=0.85,
        feasibility_score=0.7,
    )
    service.repo.upsert_idea(idea)

    monkeypatch.setattr(
        "research_lab.training.tokenizer.QwenTokenizerPreflight.count_manifest_tokens",
        lambda self, manifest, max_bytes_per_shard=256_000: 12345,
    )

    def fake_spec(self, idea, max_param_budget):
        return ArchitectureSpec(
            id="arch_test",
            name="TestArch",
            paradigm="dense",
            param_budget=max_param_budget,
            blocks=[ArchitectureBlock(kind="transformer", width=256, depth=2, heads=4, extra={})],
            training_plan={"optimizer": "adamw", "scheduler": "cosine"},
        )

    def fake_reflect(self, idea, result, spawned_ideas):
        return ReflectionNote(
            experiment_id=result.experiment_id,
            conclusions="Looks stable and worth a larger run.",
            transferable_patterns=["Small dense baseline helps debug gating logic."],
            spawned_ideas=spawned_ideas,
        )

    monkeypatch.setattr("research_lab.opencode.client.OpenCodeResearcher.propose_architecture", fake_spec)
    monkeypatch.setattr("research_lab.opencode.client.OpenCodeResearcher.reflect", fake_reflect)

    payload = service.iterate(approve_1b=False)
    assert payload["status"] == "ok"
    assert payload["decision"]["next_stage"] in {None, TokenStage.PROMOTION_1B.value}

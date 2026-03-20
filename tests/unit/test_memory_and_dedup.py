from pathlib import Path

from research_lab.config import LabConfig
from research_lab.ingestion.normalizer import IdeaNormalizer
from research_lab.memory.repository import MemoryRepository
from research_lab.types import IdeaRecord


def test_vector_dedup_similarity(tmp_path: Path) -> None:
    config = LabConfig(
        workspace_dir=tmp_path,
        data_dir=tmp_path / ".lab_data",
        db_path=tmp_path / ".lab_data" / "memory.sqlite3",
        vector_path=tmp_path / ".lab_data" / "vector_index.npz",
        artifacts_dir=tmp_path / ".lab_data" / "artifacts",
        manifest_path=tmp_path / "manifest.yaml",
    )
    config.ensure_dirs()
    repo = MemoryRepository(config)

    idea = IdeaRecord(
        id=repo.new_idea_id(),
        title="Linear recurrent attention with sparse gating",
        mechanism="Sub-quadratic recurrent backbone with sparse gates",
        source_refs=["https://arxiv.org/abs/1234.5678"],
    )
    repo.upsert_idea(idea)

    similar = repo.find_similar_idea("Linear recurrent attention sparse gating backbone", threshold=0.25)
    assert similar is not None


def test_source_fingerprint_stability() -> None:
    fp1 = IdeaNormalizer.fingerprint("My Paper", "https://arxiv.org/abs/1")
    fp2 = IdeaNormalizer.fingerprint("My Paper", "https://arxiv.org/abs/1")
    assert fp1 == fp2

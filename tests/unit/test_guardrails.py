from pathlib import Path

import pytest

from research_lab.config import LabConfig
from research_lab.control.director import ResearchService


def test_missing_manifest_raises(tmp_path: Path) -> None:
    config = LabConfig(
        workspace_dir=tmp_path,
        data_dir=tmp_path / ".lab_data",
        db_path=tmp_path / ".lab_data" / "memory.sqlite3",
        vector_path=tmp_path / ".lab_data" / "vector_index.npz",
        artifacts_dir=tmp_path / ".lab_data" / "artifacts",
        manifest_path=tmp_path / "does-not-exist.yaml",
    )
    config.ensure_dirs()
    service = ResearchService(config=config)
    with pytest.raises(FileNotFoundError):
        service._preflight_manifest()

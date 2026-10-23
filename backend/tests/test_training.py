from __future__ import annotations

from pathlib import Path

from backend.scripts.train_model import main


def test_training_creates_model_artifact() -> None:
    metadata = main()
    assert metadata["selected_model"] in metadata["trained_models"]
    assert Path("backend/app/ml/artifacts/demand_model.joblib").exists()
    assert metadata["metrics"][metadata["selected_model"]]["mae"] > 0

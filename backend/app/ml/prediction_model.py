from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from backend.app.ml.features import FEATURE_COLUMNS, make_prediction_frame

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "demand_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"


class DemandForecastingService:
    def __init__(self, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self._model: Any | None = None
        self._metadata: dict[str, Any] | None = None

    @property
    def model(self) -> Any:
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Model artifact not found at {self.model_path}. Run backend/scripts/train_model.py first."
                )
            self._model = joblib.load(self.model_path)
        return self._model

    @property
    def metadata(self) -> dict[str, Any]:
        if self._metadata is None:
            if self.metadata_path.exists():
                self._metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            else:
                self._metadata = {}
        return self._metadata

    def predict(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        features = make_prediction_frame(records)
        predictions = np.maximum(self.model.predict(features), 0)
        results: list[dict[str, Any]] = []
        for record, predicted_units in zip(records, predictions):
            stock_on_hand = float(record.get("stock_on_hand", 0))
            shortage_units = max(float(predicted_units) - stock_on_hand, 0)
            rounded_shortage = round(shortage_units, 2)
            results.append(
                {
                    "store_id": str(record.get("store_id", "unknown")),
                    "product_id": str(record.get("product_id", "unknown")),
                    "predicted_units": round(float(predicted_units), 2),
                    "stock_on_hand": stock_on_hand,
                    "shortage_units": rounded_shortage,
                    "shortage_risk": rounded_shortage > 0,
                }
            )
        return results

    def describe(self) -> dict[str, Any]:
        return {
            "selected_model": self.metadata.get("selected_model"),
            "trained_models": self.metadata.get("trained_models", []),
            "metrics": self.metadata.get("metrics", {}),
            "features": FEATURE_COLUMNS,
            "target": "units_sold",
        }

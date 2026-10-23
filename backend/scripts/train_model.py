from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.ml.features import build_preprocessor, evaluate_regression, split_features_target
from backend.scripts.generate_dataset import main as generate_dataset

DATA_PATH = ROOT / "backend" / "data" / "processed" / "retail_sales_history.csv"
ARTIFACT_DIR = ROOT / "backend" / "app" / "ml" / "artifacts"


def main() -> dict:
    if not DATA_PATH.exists():
        generate_dataset()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH).sort_values("date")
    train_size = int(len(df) * 0.8)
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]

    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)

    candidates = {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=180,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            random_state=42,
            n_estimators=260,
            learning_rate=0.045,
            max_depth=3,
        ),
    }

    metrics: dict[str, dict[str, float]] = {}
    trained: dict[str, Pipeline] = {}
    for name, estimator in candidates.items():
        pipeline = Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics[name] = evaluate_regression(y_test.to_numpy(), predictions)
        trained[name] = pipeline

    selected_name = min(metrics, key=lambda model_name: metrics[model_name]["wape"])
    joblib.dump(trained[selected_name], ARTIFACT_DIR / "demand_model.joblib")
    metadata = {
        "selected_model": selected_name,
        "trained_models": list(candidates.keys()),
        "metrics": metrics,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "target": "units_sold",
        "feature_summary": (
            "Store, product, category, price, promotion, stock, visual shelf counts, "
            "checkout counts, competitor price index, temperature, holidays and calendar seasonality."
        ),
    }
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    main()

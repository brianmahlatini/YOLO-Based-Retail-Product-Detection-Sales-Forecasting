from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET_COLUMN = "units_sold"

CATEGORICAL_COLUMNS = ["store_id", "product_id", "category"]

BASE_NUMERIC_COLUMNS = [
    "unit_price",
    "promo_flag",
    "promotion_depth",
    "stock_on_hand",
    "shelf_count",
    "checkout_count",
    "competitor_price_index",
    "temperature_c",
    "holiday_flag",
]

DERIVED_NUMERIC_COLUMNS = [
    "day_of_week",
    "month",
    "week_of_year",
    "is_weekend",
    "visual_inventory_gap",
    "promo_price",
    "stock_pressure",
]

FEATURE_COLUMNS = CATEGORICAL_COLUMNS + BASE_NUMERIC_COLUMNS + DERIVED_NUMERIC_COLUMNS


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready features from retail transactions and visual counts."""
    df = raw.copy()
    if "date" not in df.columns:
        raise ValueError("Input data must include a date column.")

    df["date"] = pd.to_datetime(df["date"])
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    for column in BASE_NUMERIC_COLUMNS:
        if column not in df.columns:
            df[column] = 0

    df["visual_inventory_gap"] = (df["stock_on_hand"] - df["shelf_count"]).clip(lower=0)
    df["promo_price"] = df["unit_price"] * (1 - df["promotion_depth"].clip(0, 0.9))
    df["stock_pressure"] = df["shelf_count"] / (df["stock_on_hand"] + 1)

    for column in CATEGORICAL_COLUMNS:
        if column not in df.columns:
            df[column] = "unknown"
        df[column] = df[column].astype(str)

    return df


def split_features_target(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = engineer_features(raw)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Training data must include target column: {TARGET_COLUMN}")
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN].astype(float)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, BASE_NUMERIC_COLUMNS + DERIVED_NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ]
    )


def make_prediction_frame(records: Iterable[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(list(records))
    if frame.empty:
        raise ValueError("At least one prediction record is required.")
    return engineer_features(frame)[FEATURE_COLUMNS]


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_true - y_pred
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    denominator = max(float(np.sum(np.abs(y_true))), 1.0)
    wape = float(np.sum(np.abs(errors)) / denominator)
    return {"mae": mae, "rmse": rmse, "wape": wape}

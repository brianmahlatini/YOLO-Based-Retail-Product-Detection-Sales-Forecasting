from __future__ import annotations

import pandas as pd

from backend.app.ml.features import FEATURE_COLUMNS, engineer_features, split_features_target


def test_engineer_features_adds_calendar_and_visual_features() -> None:
    raw = pd.DataFrame(
        [
            {
                "date": "2026-10-23",
                "store_id": "store_01",
                "product_id": "milk_1l",
                "category": "dairy",
                "unit_price": 2.49,
                "promo_flag": 1,
                "promotion_depth": 0.2,
                "stock_on_hand": 20,
                "shelf_count": 8,
                "checkout_count": 3,
                "competitor_price_index": 1.02,
                "temperature_c": 24,
                "holiday_flag": 0,
                "units_sold": 16,
            }
        ]
    )
    features, target = split_features_target(raw)
    assert set(FEATURE_COLUMNS).issubset(features.columns)
    assert target.iloc[0] == 16
    engineered = engineer_features(raw)
    assert engineered.loc[0, "visual_inventory_gap"] == 12
    assert engineered.loc[0, "promo_price"] < engineered.loc[0, "unit_price"]

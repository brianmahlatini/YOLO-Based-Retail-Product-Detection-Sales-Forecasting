from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_endpoint() -> None:
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_demand_endpoint_returns_shortage_signal() -> None:
    client = TestClient(app)
    payload = {
        "records": [
            {
                "date": "2026-10-23",
                "store_id": "store_01",
                "product_id": "milk_1l",
                "category": "dairy",
                "unit_price": 2.49,
                "promo_flag": 1,
                "promotion_depth": 0.15,
                "stock_on_hand": 5,
                "shelf_count": 3,
                "checkout_count": 4,
                "competitor_price_index": 1.01,
                "temperature_c": 24,
                "holiday_flag": 0,
            }
        ]
    }
    response = client.post("/predict-demand", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["predictions"][0]["predicted_units"] >= 0
    assert "metrics" in body["model"]

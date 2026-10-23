from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.ml.detection_service import ProductDetectionService
from backend.app.ml.prediction_model import DemandForecastingService
from backend.app.schemas import (
    DemandPredictionRequest,
    DemandPredictionResponse,
    DetectionRequest,
    DetectionResponse,
)

app = FastAPI(title="YOLO-Based Retail Product Detection & Sales Forecasting")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

demand_service = DemandForecastingService()
detection_service = ProductDetectionService()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/models/metadata")
def model_metadata() -> dict:
    return demand_service.describe()


@app.post("/predict-demand", response_model=DemandPredictionResponse)
def predict_demand(payload: DemandPredictionRequest) -> dict:
    records = [record.model_dump() for record in payload.records]
    return {"predictions": demand_service.predict(records), "model": demand_service.describe()}


@app.post("/detect-products", response_model=DetectionResponse)
def detect_products(payload: DetectionRequest) -> dict:
    return detection_service.detect_base64(payload.image_base64)


@app.get("/dashboard/sample")
def dashboard_sample() -> dict:
    sample_records = [
        {
            "date": "2026-10-23",
            "store_id": "store_01",
            "product_id": "milk_1l",
            "category": "dairy",
            "unit_price": 2.49,
            "promo_flag": 1,
            "promotion_depth": 0.15,
            "stock_on_hand": 18,
            "shelf_count": 9,
            "checkout_count": 6,
            "competitor_price_index": 1.03,
            "temperature_c": 24,
            "holiday_flag": 0,
        },
        {
            "date": "2026-10-23",
            "store_id": "store_02",
            "product_id": "cereal_honey",
            "category": "grocery",
            "unit_price": 4.99,
            "promo_flag": 0,
            "promotion_depth": 0,
            "stock_on_hand": 11,
            "shelf_count": 4,
            "checkout_count": 2,
            "competitor_price_index": 0.97,
            "temperature_c": 22,
            "holiday_flag": 0,
        },
    ]
    return {"predictions": demand_service.predict(sample_records), "model": demand_service.describe()}

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DemandRecord(BaseModel):
    date: str = Field(..., examples=["2026-10-23"])
    store_id: str = Field(..., examples=["store_01"])
    product_id: str = Field(..., examples=["milk_1l"])
    category: str = Field(..., examples=["dairy"])
    unit_price: float
    promo_flag: int
    promotion_depth: float
    stock_on_hand: int
    shelf_count: int
    checkout_count: int
    competitor_price_index: float
    temperature_c: float
    holiday_flag: int


class DemandPredictionRequest(BaseModel):
    records: list[DemandRecord]


class DemandPredictionResponse(BaseModel):
    predictions: list[dict[str, Any]]
    model: dict[str, Any]


class DetectionRequest(BaseModel):
    image_base64: str


class DetectionResponse(BaseModel):
    detections: list[dict[str, Any]]
    counts: dict[str, int]
    total_visible_products: int

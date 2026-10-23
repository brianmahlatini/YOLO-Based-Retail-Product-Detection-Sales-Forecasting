from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
DATA_DIR = BACKEND_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
IMAGE_DIR = DATA_DIR / "images"
LABEL_DIR = DATA_DIR / "labels"
ARTIFACT_DIR = BACKEND_DIR / "app" / "ml" / "artifacts"

PRODUCTS = [
    {"product_id": "milk_1l", "label": "Milk 1L", "category": "dairy", "price": 2.49, "rgb": [42, 128, 220]},
    {"product_id": "cereal_honey", "label": "Honey Cereal", "category": "grocery", "price": 4.99, "rgb": [238, 181, 55]},
    {"product_id": "soda_cola", "label": "Cola Soda", "category": "beverages", "price": 1.79, "rgb": [196, 45, 48]},
    {"product_id": "chips_salted", "label": "Salted Chips", "category": "snacks", "price": 2.99, "rgb": [72, 166, 93]},
]

STORES = ["store_01", "store_02", "store_03", "store_04"]


def main() -> None:
    rng = np.random.default_rng(42)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    transactions = _build_transactions(rng)
    transactions.to_csv(PROCESSED_DIR / "retail_sales_history.csv", index=False)
    _build_shelf_images(rng)
    (ARTIFACT_DIR / "product_catalog.json").write_text(json.dumps(PRODUCTS, indent=2), encoding="utf-8")
    _write_yolo_data_yaml()
    print(f"Generated {len(transactions)} sales rows and YOLO-format shelf images in {DATA_DIR}")


def _build_transactions(rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict] = []
    dates = pd.date_range("2025-01-01", periods=540, freq="D")
    store_effect = {"store_01": 1.18, "store_02": 0.92, "store_03": 1.04, "store_04": 0.82}
    product_effect = {"milk_1l": 32, "cereal_honey": 18, "soda_cola": 26, "chips_salted": 23}
    category_temp_effect = {"dairy": -0.05, "grocery": 0.02, "beverages": 0.42, "snacks": 0.12}

    for date in dates:
        day_of_week = date.dayofweek
        month = date.month
        weekend = int(day_of_week >= 5)
        seasonal = 1 + 0.12 * np.sin((month - 1) / 12 * 2 * np.pi)
        holiday_flag = int((month == 12 and date.day >= 15) or (month == 4 and date.day in [10, 11, 12]))
        temperature = 18 + 9 * np.sin((month - 1) / 12 * 2 * np.pi) + rng.normal(0, 2.5)
        for store_id in STORES:
            for product in PRODUCTS:
                promo_flag = int(rng.random() < 0.18)
                promotion_depth = float(rng.choice([0.1, 0.15, 0.2, 0.25])) if promo_flag else 0.0
                shelf_count = int(rng.integers(4, 35))
                checkout_count = int(max(0, rng.normal(4 + 3 * promo_flag + weekend, 2)))
                stock_on_hand = int(shelf_count + rng.integers(4, 45))
                competitor_price_index = float(np.clip(rng.normal(1.0, 0.07), 0.78, 1.22))
                demand = product_effect[product["product_id"]]
                demand *= store_effect[store_id]
                demand *= seasonal
                demand *= 1 + 0.12 * weekend + 0.22 * holiday_flag
                demand *= 1 + 1.4 * promotion_depth
                demand *= 1 + category_temp_effect[product["category"]] * ((temperature - 20) / 10)
                demand *= 1 + 0.03 * checkout_count
                demand *= 1 - 0.25 * max(0, competitor_price_index - 1)
                visual_signal = 0.34 * shelf_count + 0.12 * stock_on_hand
                noise = rng.normal(0, 4.0)
                units_sold = int(max(1, min(stock_on_hand, demand + visual_signal + noise)))
                rows.append(
                    {
                        "date": date.date().isoformat(),
                        "store_id": store_id,
                        "product_id": product["product_id"],
                        "category": product["category"],
                        "unit_price": product["price"],
                        "promo_flag": promo_flag,
                        "promotion_depth": promotion_depth,
                        "stock_on_hand": stock_on_hand,
                        "shelf_count": shelf_count,
                        "checkout_count": checkout_count,
                        "competitor_price_index": round(competitor_price_index, 3),
                        "temperature_c": round(float(temperature), 2),
                        "holiday_flag": holiday_flag,
                        "units_sold": units_sold,
                    }
                )
    return pd.DataFrame(rows)


def _build_shelf_images(rng: np.random.Generator) -> None:
    for image_index in range(16):
        width, height = 640, 384
        image = Image.new("RGB", (width, height), (244, 240, 232))
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 108, width, 118], fill=(92, 92, 92))
        draw.rectangle([0, 242, width, 252], fill=(92, 92, 92))
        labels: list[str] = []
        for shelf_y in [36, 170, 292]:
            x = 24
            while x < width - 80:
                product_idx = int(rng.integers(0, len(PRODUCTS)))
                product = PRODUCTS[product_idx]
                box_w = int(rng.integers(42, 62))
                box_h = int(rng.integers(68, 92))
                y = shelf_y + int(rng.integers(-8, 8))
                draw.rounded_rectangle([x, y, x + box_w, y + box_h], radius=4, fill=tuple(product["rgb"]), outline=(30, 30, 30), width=2)
                draw.rectangle([x + 8, y + 12, x + box_w - 8, y + 26], fill=(255, 255, 255))
                cx = (x + box_w / 2) / width
                cy = (y + box_h / 2) / height
                labels.append(f"{product_idx} {cx:.6f} {cy:.6f} {box_w / width:.6f} {box_h / height:.6f}")
                x += box_w + int(rng.integers(8, 22))
        image_name = f"shelf_{image_index:03d}.png"
        image.save(IMAGE_DIR / image_name)
        (LABEL_DIR / image_name.replace(".png", ".txt")).write_text("\n".join(labels), encoding="utf-8")


def _write_yolo_data_yaml() -> None:
    names = [product["label"] for product in PRODUCTS]
    lines = [
        f"path: {DATA_DIR.as_posix()}",
        "train: images",
        "val: images",
        f"nc: {len(names)}",
        "names:",
        *[f"  {index}: {name}" for index, name in enumerate(names)],
    ]
    (DATA_DIR / "data.yaml").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

# YOLO-Based Retail Product Detection Sales Forecasting

> **📌 Portfolio version:** this project is a portfolio version of the kind of system I build for companies. Client data is confidential and can't be shared publicly, so it is built on non-confidential data that mirrors a real business scenario — the data used is described in this README.

A senior-level full-stack machine learning project for retail inventory planning. The system detects visible products in shelf images, converts those visual counts into planning signals, and uses a separate supervised demand forecasting model to predict product-store sales and potential stock shortages.

YOLO detects visible products. The sales forecast is produced by a separate supervised ML model trained on historical transaction, inventory, promotion, seasonality, and visual-count features.

## Features

- Synthetic retail transaction dataset generation
- YOLO-compatible shelf image dataset with `images/`, `labels/`, and `data.yaml`
- Clear feature matrix `X` and target vector `y`
- Supervised ML target: next-period `units_sold`
- Baseline model: `RandomForestRegressor`
- Stronger model: `GradientBoostingRegressor`
- Evaluation with MAE, RMSE, and WAPE
- Saved model artifacts with `joblib`
- FastAPI runtime loading of trained model artifacts
- Runtime demand predictions returned to the frontend
- Product detection service for generated shelf images
- React TypeScript dashboard for demand, shelf counts, shortages, and model metrics
- Backend tests for feature engineering, training, and API prediction

## Tech Stack

### Machine Learning

- Python
- pandas
- NumPy
- scikit-learn
- joblib
- Pillow
- YOLO-format annotations for product detection datasets

### Backend

- FastAPI
- Pydantic
- Uvicorn
- pytest

### Frontend

- React
- TypeScript
- Vite
- CSS

## Project Structure

```text
backend/
  app/
    main.py
    schemas.py
    ml/
      detection_service.py
      features.py
      prediction_model.py
      artifacts/
        demand_model.joblib
        metadata.json
        metrics.json
        product_catalog.json
  data/
    images/
    labels/
    processed/
    data.yaml
  scripts/
    generate_dataset.py
    train_model.py
  tests/
frontend/
  src/
    components/
    services/
    types/
    App.tsx
README.md
```

## Dataset

The project generates a compact synthetic retail dataset so the full ML workflow can run locally and be reviewed without private retail data.

The generator creates:

- Daily product-store sales rows
- Product shelf counts and checkout counts
- Stock-on-hand levels
- Promotions and promotion depth
- Competitor price index
- Weather-like temperature signal
- Holiday and calendar seasonality
- Shelf images with YOLO-format bounding-box labels

Run dataset generation:

```bash
python backend/scripts/generate_dataset.py
```

## ML Problem Definition

### Input Features `X`

The supervised forecasting model uses:

- `store_id`
- `product_id`
- `category`
- `unit_price`
- `promo_flag`
- `promotion_depth`
- `stock_on_hand`
- `shelf_count`
- `checkout_count`
- `competitor_price_index`
- `temperature_c`
- `holiday_flag`
- Derived calendar features: day of week, month, week of year, weekend flag
- Derived inventory features: visual inventory gap, promo price, stock pressure

### Target `y`

```text
units_sold
```

The model predicts future product demand by store. It does not infer demand directly from an image. Image detections provide visible product counts that become part of the planning feature set.

## Trained Models

The training script trains and compares:

| Model | Purpose |
| --- | --- |
| `RandomForestRegressor` | Baseline supervised regression model |
| `GradientBoostingRegressor` | Stronger boosted-tree supervised model |

Current saved model selection is based on lowest WAPE on the holdout set.

## Current Metrics

| Model | MAE | RMSE | WAPE |
| --- | ---: | ---: | ---: |
| `RandomForestRegressor` | 1.9689 | 3.1400 | 0.0516 |
| `GradientBoostingRegressor` | 2.4337 | 3.3309 | 0.0638 |

Selected runtime model:

```text
RandomForestRegressor
```

## Retraining

```bash
python backend/scripts/train_model.py
```

This command:

1. Generates the dataset if missing.
2. Engineers model features.
3. Trains `RandomForestRegressor`.
4. Trains `GradientBoostingRegressor`.
5. Evaluates MAE, RMSE, and WAPE.
6. Saves the best pipeline to `backend/app/ml/artifacts/demand_model.joblib`.
7. Saves metrics and metadata to `backend/app/ml/artifacts/`.

## Backend

Install dependencies:

```bash
pip install -r backend/requirements.txt
```

Train the model:

```bash
python backend/scripts/train_model.py
```

Run the API:

```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8765 --reload
```

API endpoints:

- `GET /health`
- `GET /models/metadata`
- `POST /predict-demand`
- `POST /detect-products`
- `GET /dashboard/sample`

## Frontend

Install dependencies:

```bash
cd frontend
npm install
```

Run the dashboard:

```bash
npm run dev
```

Build the dashboard:

```bash
npm run build
```

## Testing

Run backend tests:

```bash
pytest
```

Run frontend build:

```bash
cd frontend
npm run build
```

## Retail Dashboard

The dashboard shows:

- Detected product counts from shelf images
- Predicted demand by product and store
- Stock-on-hand comparison
- Potential shortage units
- Model metrics
- Model features used for prediction

## Notes on YOLO

The repository includes a YOLO-compatible generated dataset under `backend/data/` with image files, label files, and `data.yaml`. The runtime detector is implemented behind `backend/app/ml/detection_service.py` so it can be replaced with Ultralytics YOLO weights in a production deployment without changing the API contract.

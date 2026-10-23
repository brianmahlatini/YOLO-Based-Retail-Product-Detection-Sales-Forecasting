export type DemandRecord = {
  date: string;
  store_id: string;
  product_id: string;
  category: string;
  unit_price: number;
  promo_flag: number;
  promotion_depth: number;
  stock_on_hand: number;
  shelf_count: number;
  checkout_count: number;
  competitor_price_index: number;
  temperature_c: number;
  holiday_flag: number;
};

export type Prediction = {
  store_id: string;
  product_id: string;
  predicted_units: number;
  stock_on_hand: number;
  shortage_units: number;
  shortage_risk: boolean;
};

export type ModelMetadata = {
  selected_model?: string;
  trained_models?: string[];
  metrics?: Record<string, { mae: number; rmse: number; wape: number }>;
  features?: string[];
  target?: string;
};

export type DashboardResponse = {
  predictions: Prediction[];
  model: ModelMetadata;
};

export type DetectionResult = {
  detections: Array<{
    product_id: string;
    label: string;
    confidence: number;
    bbox: number[];
  }>;
  counts: Record<string, number>;
  total_visible_products: number;
};

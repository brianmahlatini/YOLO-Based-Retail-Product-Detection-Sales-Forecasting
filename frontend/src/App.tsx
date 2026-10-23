import { useEffect, useMemo, useState } from "react";
import { DetectionPanel } from "./components/DetectionPanel";
import { ModelMetrics } from "./components/ModelMetrics";
import { PredictionTable } from "./components/PredictionTable";
import { fetchDashboardSample, predictDemand } from "./services/api";
import type { DemandRecord, ModelMetadata, Prediction } from "./types/models";
import "./styles.css";

const initialScenario: DemandRecord = {
  date: "2026-10-23",
  store_id: "store_01",
  product_id: "milk_1l",
  category: "dairy",
  unit_price: 2.49,
  promo_flag: 1,
  promotion_depth: 0.15,
  stock_on_hand: 12,
  shelf_count: 6,
  checkout_count: 5,
  competitor_price_index: 1.03,
  temperature_c: 24,
  holiday_flag: 0
};

function App() {
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [model, setModel] = useState<ModelMetadata | null>(null);
  const [scenario, setScenario] = useState<DemandRecord>(initialScenario);
  const [error, setError] = useState("");

  useEffect(() => {
    fetchDashboardSample()
      .then((response) => {
        setPredictions(response.predictions);
        setModel(response.model);
      })
      .catch((requestError) => setError(requestError instanceof Error ? requestError.message : "API unavailable"));
  }, []);

  const totalShortage = useMemo(
    () => predictions.reduce((total, prediction) => total + prediction.shortage_units, 0),
    [predictions]
  );

  async function runScenario() {
    setError("");
    try {
      const response = await predictDemand([scenario]);
      setPredictions(response.predictions);
      setModel(response.model);
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Prediction failed");
    }
  }

  function updateScenario(key: keyof DemandRecord, value: string) {
    const numericFields = new Set<keyof DemandRecord>([
      "unit_price",
      "promo_flag",
      "promotion_depth",
      "stock_on_hand",
      "shelf_count",
      "checkout_count",
      "competitor_price_index",
      "temperature_c",
      "holiday_flag"
    ]);
    setScenario((current) => ({ ...current, [key]: numericFields.has(key) ? Number(value) : value }));
  }

  return (
    <main>
      <header className="app-header">
        <div>
          <p className="eyebrow">YOLO-based retail planning</p>
          <h1>Retail product detection and sales forecasting</h1>
          <p>
            Visible product counts inform a separate supervised ML demand model, turning shelf and checkout signals into
            store-level restock decisions.
          </p>
        </div>
        <div className="summary-panel">
          <span>Potential shortage</span>
          <strong>{totalShortage.toFixed(1)}</strong>
          <small>units across current forecast</small>
        </div>
      </header>

      {error && <p className="error-text">{error}</p>}

      <ModelMetrics model={model} />

      <section className="band controls-grid">
        <div>
          <p className="eyebrow">Prediction scenario</p>
          <h2>Runtime model input</h2>
        </div>
        <div className="form-grid">
          <label>
            Store
            <select value={scenario.store_id} onChange={(event) => updateScenario("store_id", event.target.value)}>
              <option value="store_01">store_01</option>
              <option value="store_02">store_02</option>
              <option value="store_03">store_03</option>
              <option value="store_04">store_04</option>
            </select>
          </label>
          <label>
            Product
            <select value={scenario.product_id} onChange={(event) => updateScenario("product_id", event.target.value)}>
              <option value="milk_1l">milk_1l</option>
              <option value="cereal_honey">cereal_honey</option>
              <option value="soda_cola">soda_cola</option>
              <option value="chips_salted">chips_salted</option>
            </select>
          </label>
          <label>
            Stock
            <input value={scenario.stock_on_hand} type="number" onChange={(event) => updateScenario("stock_on_hand", event.target.value)} />
          </label>
          <label>
            Shelf count
            <input value={scenario.shelf_count} type="number" onChange={(event) => updateScenario("shelf_count", event.target.value)} />
          </label>
          <label>
            Promotion depth
            <input value={scenario.promotion_depth} type="number" step="0.01" onChange={(event) => updateScenario("promotion_depth", event.target.value)} />
          </label>
          <button onClick={runScenario}>Run forecast</button>
        </div>
      </section>

      <PredictionTable predictions={predictions} />
      <DetectionPanel />
    </main>
  );
}

export default App;

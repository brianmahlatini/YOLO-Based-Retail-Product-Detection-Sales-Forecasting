import type { ModelMetadata } from "../types/models";
import { MetricCard } from "./MetricCard";

type ModelMetricsProps = {
  model: ModelMetadata | null;
};

export function ModelMetrics({ model }: ModelMetricsProps) {
  const selectedModel = model?.selected_model ?? "Training artifact pending";
  const selectedMetrics = selectedModel && model?.metrics ? model.metrics[selectedModel] : undefined;

  return (
    <section className="band">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Supervised demand forecasting</p>
          <h2>{selectedModel}</h2>
        </div>
        <p>Target: {model?.target ?? "units_sold"}</p>
      </div>
      <div className="metrics-grid">
        <MetricCard label="MAE" value={selectedMetrics ? selectedMetrics.mae.toFixed(2) : "--"} detail="Mean absolute error" />
        <MetricCard label="RMSE" value={selectedMetrics ? selectedMetrics.rmse.toFixed(2) : "--"} detail="Root mean squared error" />
        <MetricCard label="WAPE" value={selectedMetrics ? `${(selectedMetrics.wape * 100).toFixed(1)}%` : "--"} detail="Weighted absolute percentage error" />
      </div>
      <div className="feature-strip">
        {(model?.features ?? []).slice(0, 14).map((feature) => (
          <span key={feature}>{feature}</span>
        ))}
      </div>
    </section>
  );
}

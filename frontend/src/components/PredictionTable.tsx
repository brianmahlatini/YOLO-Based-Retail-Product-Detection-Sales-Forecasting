import type { Prediction } from "../types/models";

type PredictionTableProps = {
  predictions: Prediction[];
};

export function PredictionTable({ predictions }: PredictionTableProps) {
  return (
    <section className="band table-band">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Store planning</p>
          <h2>Demand and shortage forecast</h2>
        </div>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Store</th>
              <th>Product</th>
              <th>Predicted Demand</th>
              <th>Stock</th>
              <th>Shortage</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {predictions.map((prediction) => (
              <tr key={`${prediction.store_id}-${prediction.product_id}`}>
                <td>{prediction.store_id}</td>
                <td>{prediction.product_id}</td>
                <td>{prediction.predicted_units}</td>
                <td>{prediction.stock_on_hand}</td>
                <td>{prediction.shortage_units}</td>
                <td>
                  <span className={prediction.shortage_risk ? "risk-pill high" : "risk-pill ok"}>
                    {prediction.shortage_risk ? "Restock" : "Covered"}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

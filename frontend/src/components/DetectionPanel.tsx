import { useState } from "react";
import { detectProducts } from "../services/api";
import type { DetectionResult } from "../types/models";

export function DetectionPanel() {
  const [preview, setPreview] = useState<string>("");
  const [result, setResult] = useState<DetectionResult | null>(null);
  const [error, setError] = useState<string>("");

  async function handleFile(file: File | undefined) {
    if (!file) {
      return;
    }
    setError("");
    const reader = new FileReader();
    reader.onload = async () => {
      const value = String(reader.result);
      setPreview(value);
      try {
        setResult(await detectProducts(value));
      } catch (requestError) {
        setError(requestError instanceof Error ? requestError.message : "Detection failed");
      }
    };
    reader.readAsDataURL(file);
  }

  return (
    <section className="band detection-layout">
      <div>
        <p className="eyebrow">Visual inventory</p>
        <h2>Product detection counts</h2>
        <label className="upload-control">
          <input type="file" accept="image/*" onChange={(event) => handleFile(event.target.files?.[0])} />
          Select shelf image
        </label>
        {error && <p className="error-text">{error}</p>}
        <div className="count-list">
          {Object.entries(result?.counts ?? {}).map(([product, count]) => (
            <div key={product}>
              <span>{product}</span>
              <strong>{count}</strong>
            </div>
          ))}
          {result && Object.keys(result.counts).length === 0 && <p>No generated-product packages detected.</p>}
        </div>
      </div>
      <div className="image-frame">
        {preview ? <img src={preview} alt="Uploaded shelf" /> : <div className="empty-preview">Shelf image preview</div>}
      </div>
    </section>
  );
}

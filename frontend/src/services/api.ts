import type { DashboardResponse, DemandRecord, DetectionResult, ModelMetadata } from "../types/models";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8765";

async function parseResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw new Error(`Request failed with ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export async function fetchDashboardSample(): Promise<DashboardResponse> {
  return parseResponse<DashboardResponse>(await fetch(`${API_BASE}/dashboard/sample`));
}

export async function fetchModelMetadata(): Promise<ModelMetadata> {
  return parseResponse<ModelMetadata>(await fetch(`${API_BASE}/models/metadata`));
}

export async function predictDemand(records: DemandRecord[]): Promise<DashboardResponse> {
  return parseResponse<DashboardResponse>(
    await fetch(`${API_BASE}/predict-demand`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ records })
    })
  );
}

export async function detectProducts(imageBase64: string): Promise<DetectionResult> {
  return parseResponse<DetectionResult>(
    await fetch(`${API_BASE}/detect-products`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_base64: imageBase64 })
    })
  );
}

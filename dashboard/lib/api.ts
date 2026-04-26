// Thin wrappers around the FastAPI backend. All paths are routed through
// next.config.js's rewrite() to http://127.0.0.1:8000.

export type MetricRow = {
  model: string;
  rmse: number;
  mae: number;
  r2: number;
  mape: number;
  train_seconds: number;
};

export type PredictionRow = {
  datetime: string;
  actual: number;
  [model: string]: number | string;
};

export type ImportanceRow = { feature: string; importance: number };
export type ImportanceResponse = { source_model: string; importances: ImportanceRow[] };

export type FeatureCols = { features: string[]; defaults: Record<string, number> };

export type ForecastPoint = { datetime: string; forecast_kw: number };

export type HistoricalPoint = { datetime: string; value: number };

async function get<T>(path: string): Promise<T> {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path} -> ${r.status}`);
  return r.json();
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    cache: "no-store",
  });
  if (!r.ok) throw new Error(`${path} -> ${r.status} ${await r.text()}`);
  return r.json();
}

export const api = {
  metrics: () => get<MetricRow[]>("/api/metrics"),
  predictions: (limit = 24 * 14) => get<PredictionRow[]>(`/api/predictions?limit=${limit}`),
  featureImportance: () => get<ImportanceResponse>("/api/feature-importance"),
  featureCols: () => get<FeatureCols>("/api/feature-cols"),
  historical: (hours = 24 * 14) => get<HistoricalPoint[]>(`/api/historical?hours=${hours}`),
  models: () => get<{ models: string[] }>("/api/models"),
  forecast: (model: string, hours: number) =>
    post<ForecastPoint[]>("/api/forecast", { model, hours }),
  predict: (model: string, features: Record<string, number>) =>
    post<{ model: string; prediction_kw: number }>("/api/predict", { model, features }),
};

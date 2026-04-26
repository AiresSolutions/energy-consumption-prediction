"use client";
import { useEffect, useMemo, useState } from "react";
import { api, FeatureCols, MetricRow } from "../lib/api";

const FEATURE_GROUPS: { title: string; match: (name: string) => boolean }[] = [
  { title: "Calendar", match: (n) => ["hour", "dayofweek", "day", "month", "is_weekend"].includes(n) },
  { title: "Cyclic encodings", match: (n) => n.endsWith("_sin") || n.endsWith("_cos") },
  { title: "Synthetic weather", match: (n) => n.endsWith("_synth") },
  { title: "Target lags & rolling", match: (n) => /^lag_\d/.test(n) || n.startsWith("roll_") },
  { title: "Yesterday-same-hour exogenous", match: (n) => n.endsWith("_lag24h") },
];

export default function InstancePredictor() {
  const [meta, setMeta] = useState<FeatureCols | null>(null);
  const [models, setModels] = useState<string[]>([]);
  const [model, setModel] = useState("gradient_boosting");
  const [values, setValues] = useState<Record<string, string>>({});
  const [result, setResult] = useState<{ model: string; prediction_kw: number } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.featureCols().then((fc) => {
      setMeta(fc);
      const init: Record<string, string> = {};
      Object.entries(fc.defaults).forEach(([k, v]) => (init[k] = String(Number(v).toFixed(4))));
      setValues(init);
    });
    api.metrics().then((m: MetricRow[]) => setModels(m.map((r) => r.model)));
  }, []);

  const groups = useMemo(() => {
    if (!meta) return [];
    const seen = new Set<string>();
    const out = FEATURE_GROUPS.map((g) => ({
      title: g.title,
      features: meta.features.filter((f) => g.match(f) && !seen.has(f) && (seen.add(f), true)),
    }));
    const remaining = meta.features.filter((f) => !seen.has(f));
    if (remaining.length) out.push({ title: "Other", features: remaining });
    return out.filter((g) => g.features.length);
  }, [meta]);

  const submit = async () => {
    if (!meta) return;
    setBusy(true);
    setErr(null);
    setResult(null);
    try {
      const numeric: Record<string, number> = {};
      for (const f of meta.features) {
        const v = parseFloat(values[f]);
        if (Number.isNaN(v)) {
          throw new Error(`invalid value for ${f}`);
        }
        numeric[f] = v;
      }
      const r = await api.predict(model, numeric);
      setResult(r);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const reset = () => {
    if (!meta) return;
    const init: Record<string, string> = {};
    Object.entries(meta.defaults).forEach(([k, v]) => (init[k] = String(Number(v).toFixed(4))));
    setValues(init);
    setResult(null);
    setErr(null);
  };

  if (!meta) return <div className="card subtle">Loading feature schema...</div>;

  return (
    <div className="card">
      <div className="flex flex-wrap items-end gap-3 mb-4">
        <div>
          <div className="subtle mb-1">Model</div>
          <select className="select" value={model} onChange={(e) => setModel(e.target.value)}>
            {models.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </div>
        <button className="btn" onClick={submit} disabled={busy}>
          {busy ? "Predicting..." : "Predict 1-hour-ahead kW"}
        </button>
        <button className="btn secondary" onClick={reset}>
          Reset to defaults
        </button>
        {err && <span style={{ color: "#fb7185" }}>{err}</span>}
      </div>

      <p className="subtle" style={{ marginBottom: 12 }}>
        Defaults are pre-filled with the median of the most recent week of data. Change any
        feature and re-run to explore how the model responds.
      </p>

      {result && (
        <div className="card" style={{ background: "rgba(94, 234, 212, 0.08)", borderColor: "rgba(94, 234, 212, 0.4)", marginBottom: 16 }}>
          <h2 style={{ color: "#5eead4" }}>Prediction</h2>
          <div className="metric" style={{ color: "#5eead4" }}>
            {result.prediction_kw.toFixed(4)} kW
          </div>
          <div className="subtle">model: {result.model}</div>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {groups.map((g) => (
          <div key={g.title} className="card" style={{ background: "#1a2240" }}>
            <h2>{g.title}</h2>
            <div className="grid grid-cols-2 gap-2">
              {g.features.map((f) => (
                <label key={f} className="text-xs">
                  <div className="subtle" style={{ marginBottom: 2 }}>{f}</div>
                  <input
                    className="input"
                    type="number"
                    step="any"
                    value={values[f] ?? ""}
                    onChange={(e) => setValues({ ...values, [f]: e.target.value })}
                  />
                </label>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

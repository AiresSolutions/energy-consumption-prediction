"use client";
import { useEffect, useMemo, useState } from "react";
import { api, MetricRow, PredictionRow } from "../lib/api";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const MODEL_COLORS: Record<string, string> = {
  actual: "#ffffff",
  gradient_boosting: "#5eead4",
  adaboost: "#22d3ee",
  voting_dt_knn_mlp: "#a78bfa",
  decision_tree: "#6ea8fe",
  knn: "#fb7185",
  mlp_backprop: "#f59e0b",
};

export default function ForecastView() {
  const [rows, setRows] = useState<PredictionRow[]>([]);
  const [models, setModels] = useState<MetricRow[]>([]);
  const [hours, setHours] = useState(24 * 7);
  const [enabled, setEnabled] = useState<Record<string, boolean>>({});
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.predictions(24 * 30), api.metrics()])
      .then(([p, m]) => {
        setRows(p);
        setModels(m);
        const en: Record<string, boolean> = { actual: true };
        // default to top 3 models by RMSE
        m.slice(0, 3).forEach((mm) => (en[mm.model] = true));
        m.slice(3).forEach((mm) => (en[mm.model] = false));
        setEnabled(en);
      })
      .catch((e) => setErr(String(e)));
  }, []);

  const slice = useMemo(() => rows.slice(0, hours), [rows, hours]);
  const formatTs = (s: string) => s.slice(5, 16); // "MM-DD HH:MM"

  if (err) return <div className="card text-red-300">Failed to load: {err}</div>;
  if (!rows.length) return <div className="card subtle">Loading predictions...</div>;

  return (
    <div className="space-y-4">
      <div className="card">
        <div className="flex flex-wrap items-center gap-3 justify-between">
          <h2 style={{ margin: 0 }}>Test-set: actual vs predicted</h2>
          <div className="flex items-center gap-2">
            <label className="subtle">Window:</label>
            <select
              className="select"
              style={{ width: "auto" }}
              value={hours}
              onChange={(e) => setHours(Number(e.target.value))}
            >
              <option value={24}>1 day</option>
              <option value={24 * 3}>3 days</option>
              <option value={24 * 7}>1 week</option>
              <option value={24 * 14}>2 weeks</option>
              <option value={24 * 30}>30 days</option>
            </select>
          </div>
        </div>

        <div className="flex flex-wrap gap-2 my-3">
          {Object.keys(enabled).map((m) => (
            <label key={m} className="flex items-center gap-1 text-sm cursor-pointer">
              <input
                type="checkbox"
                checked={enabled[m]}
                onChange={(e) => setEnabled({ ...enabled, [m]: e.target.checked })}
              />
              <span style={{ color: MODEL_COLORS[m] || "#e6eaf6" }}>{m}</span>
            </label>
          ))}
        </div>

        <ResponsiveContainer width="100%" height={400}>
          <LineChart data={slice} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
            <CartesianGrid stroke="#29325a" strokeDasharray="3 3" />
            <XAxis dataKey="datetime" tick={{ fill: "#8a93b0", fontSize: 10 }} tickFormatter={formatTs} minTickGap={40} />
            <YAxis tick={{ fill: "#8a93b0", fontSize: 11 }} label={{ value: "kW", angle: -90, position: "insideLeft", fill: "#8a93b0" }} />
            <Tooltip
              contentStyle={{ background: "#131a30", border: "1px solid #29325a", borderRadius: 8 }}
              labelFormatter={(l) => String(l).slice(0, 16)}
              formatter={(v: number) => Number(v).toFixed(3)}
            />
            <Legend wrapperStyle={{ paddingTop: 8 }} />
            {Object.entries(enabled)
              .filter(([, v]) => v)
              .map(([m]) => (
                <Line
                  key={m}
                  type="monotone"
                  dataKey={m}
                  stroke={MODEL_COLORS[m] || "#9ca3af"}
                  dot={false}
                  strokeWidth={m === "actual" ? 2 : 1.4}
                  isAnimationActive={false}
                />
              ))}
          </LineChart>
        </ResponsiveContainer>
        <div className="subtle">Held-out test data ({models.length ? `${models.length} models` : ""}). Toggle series above.</div>
      </div>
    </div>
  );
}

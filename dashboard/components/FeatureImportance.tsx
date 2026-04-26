"use client";
import { useEffect, useState } from "react";
import { api, ImportanceResponse } from "../lib/api";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function FeatureImportance() {
  const [data, setData] = useState<ImportanceResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.featureImportance().then(setData).catch((e) => setErr(String(e)));
  }, []);

  if (err) return <div className="card text-red-300">Failed: {err}</div>;
  if (!data) return <div className="card subtle">Loading feature importance...</div>;

  // top 15
  const top = data.importances.slice(0, 15).reverse();

  return (
    <div className="card">
      <h2>Feature importance — {data.source_model} (top 15)</h2>
      <ResponsiveContainer width="100%" height={420}>
        <BarChart data={top} layout="vertical" margin={{ top: 8, right: 16, bottom: 8, left: 30 }}>
          <CartesianGrid stroke="#29325a" strokeDasharray="3 3" horizontal={false} />
          <XAxis type="number" tick={{ fill: "#8a93b0", fontSize: 11 }} />
          <YAxis dataKey="feature" type="category" tick={{ fill: "#e6eaf6", fontSize: 11 }} width={150} />
          <Tooltip
            contentStyle={{ background: "#131a30", border: "1px solid #29325a", borderRadius: 8 }}
            formatter={(v: number) => v.toFixed(4)}
          />
          <Bar dataKey="importance" fill="#5eead4" />
        </BarChart>
      </ResponsiveContainer>
      <div className="subtle">
        Computed from {data.source_model}.feature_importances_. Lag-based and calendar features
        dominate — the model has learned to forecast from temporal structure rather than memorising
        same-hour sensor readings.
      </div>
    </div>
  );
}

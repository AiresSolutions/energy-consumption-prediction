"use client";
import { useEffect, useState } from "react";
import { api, MetricRow } from "../lib/api";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Cell,
} from "recharts";

const COLORS = ["#5eead4", "#6ea8fe", "#a78bfa", "#f59e0b", "#fb7185", "#94a3b8"];

export default function Leaderboard() {
  const [rows, setRows] = useState<MetricRow[]>([]);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.metrics().then(setRows).catch((e) => setErr(String(e)));
  }, []);

  if (err) return <div className="card text-red-300">Failed to load metrics: {err}</div>;
  if (!rows.length) return <div className="card subtle">Loading metrics...</div>;

  const best = rows[0]?.model;
  const typeOf = (m: string): "boosting" | "voting" | "single" => {
    if (m === "adaboost" || m === "gradient_boosting") return "boosting";
    if (m.startsWith("voting_")) return "voting";
    return "single";
  };
  const colorOf = (m: string) => {
    const t = typeOf(m);
    return t === "boosting" ? "#5eead4" : t === "voting" ? "#a78bfa" : "#6ea8fe";
  };

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="card">
          <h2>Best model</h2>
          <div className="metric">{best}</div>
          <div className="subtle">lowest RMSE</div>
        </div>
        <div className="card">
          <h2>Best RMSE</h2>
          <div className="metric">{rows[0].rmse.toFixed(4)}</div>
          <div className="subtle">kW (lower is better)</div>
        </div>
        <div className="card">
          <h2>Best R²</h2>
          <div className="metric">{rows[0].r2.toFixed(3)}</div>
          <div className="subtle">explained variance</div>
        </div>
        <div className="card">
          <h2>Models trained</h2>
          <div className="metric">{rows.length}</div>
          <div className="subtle">
            {rows.filter((r) => typeOf(r.model) === "boosting").length} boosting,{" "}
            {rows.filter((r) => typeOf(r.model) === "voting").length} voting,{" "}
            {rows.filter((r) => typeOf(r.model) === "single").length} single
          </div>
        </div>
      </div>

      <div className="card">
        <h2>RMSE comparison (lower is better)</h2>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={rows} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
            <CartesianGrid stroke="#29325a" strokeDasharray="3 3" />
            <XAxis dataKey="model" tick={{ fill: "#8a93b0", fontSize: 11 }} angle={-15} dy={6} />
            <YAxis tick={{ fill: "#8a93b0", fontSize: 11 }} />
            <Tooltip
              contentStyle={{ background: "#131a30", border: "1px solid #29325a", borderRadius: 8 }}
              formatter={(v: number) => v.toFixed(4)}
            />
            <Bar dataKey="rmse">
              {rows.map((row, i) => (
                <Cell key={i} fill={colorOf(row.model)} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <div className="subtle" style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
          <span><span style={{ display: "inline-block", width: 10, height: 10, background: "#5eead4", borderRadius: 2, marginRight: 6 }}/>boosting (AdaBoost / Gradient Boosting)</span>
          <span><span style={{ display: "inline-block", width: 10, height: 10, background: "#a78bfa", borderRadius: 2, marginRight: 6 }}/>parallel voting (DT + KNN + MLP)</span>
          <span><span style={{ display: "inline-block", width: 10, height: 10, background: "#6ea8fe", borderRadius: 2, marginRight: 6 }}/>single baseline</span>
        </div>
      </div>

      <div className="card">
        <h2>Detailed leaderboard</h2>
        <table className="table">
          <thead>
            <tr>
              <th>Rank</th>
              <th>Model</th>
              <th>Type</th>
              <th>RMSE</th>
              <th>MAE</th>
              <th>R²</th>
              <th>MAPE</th>
              <th>Train (s)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={r.model} className={i === 0 ? "best" : ""}>
                <td>#{i + 1}</td>
                <td>
                  <strong>{r.model}</strong>
                </td>
                <td>
                  {(() => {
                    const t = typeOf(r.model);
                    if (t === "boosting") return <span className="badge best">boosting</span>;
                    if (t === "voting") return <span className="badge" style={{ background: "rgba(167,139,250,0.15)", color: "#a78bfa", borderColor: "rgba(167,139,250,0.3)" }}>voting</span>;
                    return <span className="badge">single</span>;
                  })()}
                </td>
                <td>{r.rmse.toFixed(4)}</td>
                <td>{r.mae.toFixed(4)}</td>
                <td>{r.r2.toFixed(4)}</td>
                <td>{r.mape.toFixed(2)}%</td>
                <td>{r.train_seconds.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

"use client";
import { useEffect, useState } from "react";
import { api, ForecastPoint, HistoricalPoint, MetricRow } from "../lib/api";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

type ChartRow = { datetime: string; history?: number; forecast?: number };

export default function LiveForecast() {
  const [models, setModels] = useState<string[]>([]);
  const [model, setModel] = useState("gradient_boosting");
  const [hours, setHours] = useState(24);
  const [history, setHistory] = useState<HistoricalPoint[]>([]);
  const [forecast, setForecast] = useState<ForecastPoint[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.metrics().then((m: MetricRow[]) => setModels(m.map((r) => r.model))).catch(() => {});
    api.historical(48).then(setHistory).catch(() => {});
  }, []);

  const run = async () => {
    setBusy(true);
    setErr(null);
    try {
      const [hist, fc] = await Promise.all([api.historical(48), api.forecast(model, hours)]);
      setHistory(hist);
      setForecast(fc);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const chart: ChartRow[] = [
    ...history.map((h) => ({ datetime: h.datetime, history: h.value })),
    ...forecast.map((f) => ({ datetime: f.datetime, forecast: f.forecast_kw })),
  ];
  const splitAt = history.length > 0 ? history[history.length - 1].datetime : null;
  const formatTs = (s: string) => s.slice(5, 16);

  return (
    <div className="card">
      <h2>Recursive Forecast</h2>
      <p className="subtle" style={{ marginBottom: 12 }}>
        Predict the next N hours by recursively appending each prediction to the input window
        and re-deriving lag/rolling features. The dashed line marks where measured data ends and
        forecast begins.
      </p>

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
        <div>
          <div className="subtle mb-1">Horizon (hours)</div>
          <select className="select" value={hours} onChange={(e) => setHours(Number(e.target.value))}>
            {[6, 12, 24, 48, 72, 168].map((h) => (
              <option key={h} value={h}>
                {h}
              </option>
            ))}
          </select>
        </div>
        <button className="btn" onClick={run} disabled={busy}>
          {busy ? "Forecasting..." : "Run forecast"}
        </button>
        {err && <span style={{ color: "#fb7185" }}>{err}</span>}
      </div>

      <ResponsiveContainer width="100%" height={360}>
        <LineChart data={chart} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
          <CartesianGrid stroke="#29325a" strokeDasharray="3 3" />
          <XAxis dataKey="datetime" tick={{ fill: "#8a93b0", fontSize: 10 }} tickFormatter={formatTs} minTickGap={40} />
          <YAxis tick={{ fill: "#8a93b0", fontSize: 11 }} label={{ value: "kW", angle: -90, position: "insideLeft", fill: "#8a93b0" }} />
          <Tooltip
            contentStyle={{ background: "#131a30", border: "1px solid #29325a", borderRadius: 8 }}
            formatter={(v: number) => Number(v).toFixed(3)}
            labelFormatter={(l) => String(l).slice(0, 16)}
          />
          <Legend />
          {splitAt && <ReferenceLine x={splitAt} stroke="#f59e0b" strokeDasharray="4 4" label={{ value: "now", fill: "#f59e0b", fontSize: 11 }} />}
          <Line type="monotone" dataKey="history" stroke="#6ea8fe" dot={false} strokeWidth={1.6} isAnimationActive={false} />
          <Line type="monotone" dataKey="forecast" stroke="#5eead4" dot={false} strokeWidth={1.8} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>

      {forecast.length > 0 && (
        <details className="mt-3">
          <summary className="subtle cursor-pointer">Forecast values ({forecast.length} rows)</summary>
          <table className="table mt-2">
            <thead>
              <tr>
                <th>Datetime</th>
                <th>Forecast (kW)</th>
              </tr>
            </thead>
            <tbody>
              {forecast.map((f) => (
                <tr key={f.datetime}>
                  <td>{f.datetime}</td>
                  <td>{f.forecast_kw.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </div>
  );
}

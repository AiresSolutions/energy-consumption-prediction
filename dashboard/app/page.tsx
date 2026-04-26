"use client";
import { useEffect, useState } from "react";
import Leaderboard from "../components/Leaderboard";
import ForecastView from "../components/ForecastView";
import FeatureImportance from "../components/FeatureImportance";
import LiveForecast from "../components/LiveForecast";
import InstancePredictor from "../components/InstancePredictor";

const TABS = [
  { id: "leaderboard", label: "Leaderboard" },
  { id: "forecast", label: "Test-set Forecasts" },
  { id: "importance", label: "Feature Importance" },
  { id: "live", label: "Live Forecast" },
  { id: "predict", label: "Predict Single Instance" },
];

export default function Page() {
  const [tab, setTab] = useState("leaderboard");
  const [healthy, setHealthy] = useState<boolean | null>(null);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((d) => setHealthy(Boolean(d?.ok)))
      .catch(() => setHealthy(false));
  }, []);

  return (
    <main className="min-h-screen">
      <header className="px-6 py-4 border-b" style={{ borderColor: "#29325a" }}>
        <div className="flex items-center justify-between max-w-7xl mx-auto">
          <div>
            <h1 className="text-xl font-semibold">⚡ Energy Consumption Forecasting</h1>
            <div className="subtle">UCI Household Power dataset · Boosting + parallel voting ensemble</div>
          </div>
          <div className="flex items-center gap-2">
            {healthy === null && <span className="badge">checking…</span>}
            {healthy === true && <span className="badge best">API online</span>}
            {healthy === false && (
              <span className="badge" style={{ color: "#fb7185", borderColor: "#fb7185" }}>
                API offline — start: <code>python -m uvicorn api.server:app --port 8000</code>
              </span>
            )}
          </div>
        </div>
      </header>

      <nav className="px-6 border-b" style={{ borderColor: "#29325a" }}>
        <div className="flex gap-1 max-w-7xl mx-auto">
          {TABS.map((t) => (
            <div
              key={t.id}
              className={`tab ${tab === t.id ? "active" : ""}`}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </div>
          ))}
        </div>
      </nav>

      <section className="p-6 max-w-7xl mx-auto">
        {tab === "leaderboard" && <Leaderboard />}
        {tab === "forecast" && <ForecastView />}
        {tab === "importance" && <FeatureImportance />}
        {tab === "live" && <LiveForecast />}
        {tab === "predict" && <InstancePredictor />}
      </section>

      <footer className="px-6 py-6 max-w-7xl mx-auto subtle text-center">
        Models trained in <code>src/train.py</code> · Backend: FastAPI on :8000 · Frontend: Next.js on :3000
      </footer>
    </main>
  );
}

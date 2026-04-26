"""FastAPI backend that exposes the trained forecasting models to the Next.js dashboard.

Endpoints
---------
GET  /api/health
GET  /api/metrics                  -> leaderboard from outputs/metrics.csv
GET  /api/predictions?limit=N      -> test-set actual + per-model predictions
GET  /api/feature-importance       -> RandomForest feature importance
GET  /api/feature-cols             -> feature names + sensible default values
GET  /api/historical?hours=N       -> tail of processed dataset for charts
GET  /api/models                   -> list of available model names
POST /api/forecast                 -> recursive N-hour forecast from current tail
POST /api/predict                  -> single-instance prediction from feature dict
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
MODELS_DIR = ROOT / "models"
DATA_PARQUET = ROOT / "data" / "processed.parquet"
DATA_CSV = ROOT / "data" / "processed.csv"

TARGET = "Global_active_power"

app = FastAPI(title="Energy Consumption Forecasting API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Lazy-loaded singletons. Models + dataframe are large; load once at startup.
# --------------------------------------------------------------------------
_models: dict[str, Any] = {}
_feature_cols: list[str] = []
_df: pd.DataFrame | None = None


def load_data() -> pd.DataFrame:
    global _df
    if _df is not None:
        return _df
    if DATA_PARQUET.exists():
        _df = pd.read_parquet(DATA_PARQUET)
    elif DATA_CSV.exists():
        _df = pd.read_csv(DATA_CSV, index_col=0, parse_dates=True)
    else:
        raise HTTPException(500, "processed dataset missing — run preprocess.py")
    return _df


def load_models() -> dict[str, Any]:
    global _models, _feature_cols
    if _models:
        return _models
    fc_path = OUTPUTS / "feature_cols.json"
    if not fc_path.exists():
        raise HTTPException(500, "feature_cols.json missing — run train.py")
    _feature_cols = json.loads(fc_path.read_text())
    for p in sorted(MODELS_DIR.glob("*.joblib")):
        _models[p.stem] = joblib.load(p)
    if not _models:
        raise HTTPException(500, "no trained models found — run train.py")
    return _models


@app.on_event("startup")
def _warmup():
    try:
        load_models()
        load_data()
        print(f"[startup] loaded {len(_models)} models, {len(_df)} rows")
    except Exception as e:
        print(f"[startup] warmup skipped: {e}")


# --------------------------------------------------------------------------
# Read endpoints
# --------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"ok": True, "models": list(load_models().keys())}


@app.get("/api/models")
def list_models():
    return {"models": list(load_models().keys())}


@app.get("/api/metrics")
def get_metrics():
    p = OUTPUTS / "metrics.csv"
    if not p.exists():
        raise HTTPException(500, "metrics.csv missing — run train.py")
    df = pd.read_csv(p).sort_values("rmse")
    return df.to_dict(orient="records")


@app.get("/api/predictions")
def get_predictions(limit: int = 24 * 14):
    """Return actual + per-model predictions on the test set, capped at `limit`."""
    p = OUTPUTS / "predictions.json"
    if not p.exists():
        raise HTTPException(500, "predictions.json missing — run train.py")
    raw = json.loads(p.read_text())
    n = min(limit, len(raw["actual"]))
    out: list[dict[str, Any]] = []
    for i in range(n):
        row = {"datetime": raw["datetime"][i], "actual": raw["actual"][i]}
        for k, v in raw.items():
            if k in ("datetime", "actual"):
                continue
            row[k] = v[i]
        out.append(row)
    return out


@app.get("/api/feature-importance")
def get_feature_importance():
    """Returns tree-based feature_importances_ from the boosting model.
    Falls back to AdaBoost, then any other model that exposes the attribute."""
    load_models()
    candidates = ["gradient_boosting", "adaboost"]
    chosen = None
    for name in candidates:
        if name in _models and hasattr(_models[name], "feature_importances_"):
            chosen = name
            break
    if chosen is None:
        for name, m in _models.items():
            if hasattr(m, "feature_importances_"):
                chosen = name
                break
    if chosen is None:
        raise HTTPException(404, "no model exposes feature_importances_")
    importances = sorted(
        [{"feature": c, "importance": float(v)}
         for c, v in zip(_feature_cols, _models[chosen].feature_importances_)],
        key=lambda r: r["importance"],
        reverse=True,
    )
    return {"source_model": chosen, "importances": importances}


@app.get("/api/feature-cols")
def get_feature_cols():
    """Feature names along with a reasonable default value (median over training tail)."""
    load_models()
    df = load_data()
    tail = df.tail(24 * 7)  # last week
    defaults = {}
    for c in _feature_cols:
        if c in df.columns:
            defaults[c] = float(tail[c].median())
        else:
            defaults[c] = 0.0
    return {"features": _feature_cols, "defaults": defaults}


@app.get("/api/historical")
def get_historical(hours: int = 24 * 7):
    df = load_data()
    tail = df.tail(hours)
    return [
        {"datetime": str(idx), "value": float(v)}
        for idx, v in tail[TARGET].items()
    ]


# --------------------------------------------------------------------------
# Prediction endpoints
# --------------------------------------------------------------------------
class ForecastRequest(BaseModel):
    model: str = Field("bagging_decision_tree", description="model name")
    hours: int = Field(24, ge=1, le=168, description="forecast horizon (hours)")


class ForecastPoint(BaseModel):
    datetime: str
    forecast_kw: float


@app.post("/api/forecast", response_model=list[ForecastPoint])
def forecast(req: ForecastRequest):
    models = load_models()
    if req.model not in models:
        raise HTTPException(400, f"unknown model {req.model!r}")
    model = models[req.model]
    df = load_data()
    history = df.copy()
    out: list[ForecastPoint] = []

    for step in range(req.hours):
        next_ts = history.index[-1] + pd.Timedelta(hours=1)
        ref_24 = history.iloc[-24]
        row: dict[str, float] = {}

        # lag-24h exogenous lookups
        for col in _feature_cols:
            if col.endswith("_lag24h"):
                base = col[: -len("_lag24h")]
                row[col] = float(ref_24[base]) if base in ref_24.index else float(ref_24[col])

        # calendar
        row["hour"] = float(next_ts.hour)
        row["dayofweek"] = float(next_ts.dayofweek)
        row["day"] = float(next_ts.day)
        row["month"] = float(next_ts.month)
        row["is_weekend"] = float(next_ts.dayofweek >= 5)
        row["hour_sin"] = float(np.sin(2 * np.pi * next_ts.hour / 24))
        row["hour_cos"] = float(np.cos(2 * np.pi * next_ts.hour / 24))
        row["month_sin"] = float(np.sin(2 * np.pi * next_ts.month / 12))
        row["month_cos"] = float(np.cos(2 * np.pi * next_ts.month / 12))

        # synthetic weather (mirror preprocess.py)
        rng = np.random.default_rng(42 + step)
        doy = next_ts.dayofyear
        seasonal = 11.0 + 11.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
        diurnal = 4.0 * np.sin(2 * np.pi * (next_ts.hour - 9) / 24)
        temp = float(seasonal + diurnal + rng.normal(0, 1.5))
        row["temp_c_synth"] = temp
        row["humidity_pct_synth"] = float(np.clip(85 - 1.4 * (temp - 12) + rng.normal(0, 4), 20, 100))

        # target lags
        ser = history[TARGET]
        row["lag_1h"] = float(ser.iloc[-1])
        row["lag_2h"] = float(ser.iloc[-2])
        row["lag_3h"] = float(ser.iloc[-3])
        row["lag_24h"] = float(ser.iloc[-24])
        row["lag_168h"] = float(ser.iloc[-168])
        row["roll_24h_mean"] = float(ser.iloc[-24:].mean())
        row["roll_24h_std"] = float(ser.iloc[-24:].std())

        x = np.asarray([[row[c] for c in _feature_cols]], dtype=float)
        y_hat = float(model.predict(x)[0])

        # write back to history so subsequent steps can use lag_*h
        new_record = {**row, TARGET: y_hat}
        for col in history.columns:
            if col not in new_record:
                v = ref_24[col]
                new_record[col] = float(v) if pd.notna(v) else 0.0
        history.loc[next_ts] = new_record

        out.append(ForecastPoint(datetime=str(next_ts), forecast_kw=y_hat))

    return out


class PredictRequest(BaseModel):
    model: str = Field("bagging_decision_tree")
    features: dict[str, float]


@app.post("/api/predict")
def predict(req: PredictRequest):
    models = load_models()
    if req.model not in models:
        raise HTTPException(400, f"unknown model {req.model!r}")
    load_models()  # ensures _feature_cols is populated
    missing = [c for c in _feature_cols if c not in req.features]
    if missing:
        raise HTTPException(400, f"missing features: {missing}")
    x = np.asarray([[req.features[c] for c in _feature_cols]], dtype=float)
    y_hat = float(models[req.model].predict(x)[0])
    return {"model": req.model, "prediction_kw": y_hat}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)

"""
Demo script: load the best (lowest-RMSE) trained model and forecast the next
24 hours of household power consumption from the tail of the processed dataset.

Usage:
    python src/predict.py
    python src/predict.py --model bagging_decision_tree
    python src/predict.py --hours 48
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
TARGET = "Global_active_power"


def load_processed() -> pd.DataFrame:
    p = ROOT / "data" / "processed.parquet"
    c = ROOT / "data" / "processed.csv"
    if p.exists():
        return pd.read_parquet(p)
    if c.exists():
        return pd.read_csv(c, index_col=0, parse_dates=True)
    raise SystemExit("processed dataset missing — run preprocess.py first")


def pick_model(name: str | None) -> tuple[str, object]:
    metrics = pd.read_csv(OUTPUTS / "metrics.csv").sort_values("rmse")
    if name is None:
        name = metrics.iloc[0]["model"]
        print(f"[pick] best model by RMSE: {name}")
    path = MODELS / f"{name}.joblib"
    if not path.exists():
        raise SystemExit(f"unknown model {name!r}; available: {[p.stem for p in MODELS.glob('*.joblib')]}")
    return name, joblib.load(path)


def recursive_forecast(model, df: pd.DataFrame, feature_cols: list[str], hours: int) -> pd.DataFrame:
    """One-step-ahead recursive forecast: predict the next hour, append it,
    rebuild lag/rolling features, repeat.

    Synthetic weather and calendar features are deterministic from the timestamp,
    so they're regenerated for each future step. Exogenous columns (Voltage,
    Global_intensity, sub-meterings) are unknown for the future — we carry the
    last observed values forward as a naive proxy. A real deployment would
    forecast those separately or get them from sensors."""
    history = df.copy()
    out_rows = []

    for step in range(hours):
        next_ts = history.index[-1] + pd.Timedelta(hours=1)
        # The lag-24h exogenous columns are looked up from history; for the first
        # 24 forecast steps these are real measurements, after that they're
        # values we already wrote (which is fine — we just propagate the last
        # known weekly cycle).
        row = {}
        ref_24 = history.iloc[-24] if len(history) >= 24 else history.iloc[-1]
        for col in feature_cols:
            if col.endswith("_lag24h"):
                base = col[: -len("_lag24h")]
                # ref_24 is the row 24 hours ago; its same-hour value is exactly
                # what lag24h means at the new timestamp.
                row[col] = float(ref_24[base]) if base in ref_24.index else float(ref_24[col])

        # calendar
        row["hour"] = next_ts.hour
        row["dayofweek"] = next_ts.dayofweek
        row["day"] = next_ts.day
        row["month"] = next_ts.month
        row["is_weekend"] = int(next_ts.dayofweek >= 5)
        row["hour_sin"] = float(np.sin(2 * np.pi * next_ts.hour / 24))
        row["hour_cos"] = float(np.cos(2 * np.pi * next_ts.hour / 24))
        row["month_sin"] = float(np.sin(2 * np.pi * next_ts.month / 12))
        row["month_cos"] = float(np.cos(2 * np.pi * next_ts.month / 12))

        # synthetic weather (must mirror preprocess.py)
        rng = np.random.default_rng(42 + step)
        doy = next_ts.dayofyear
        seasonal = 11.0 + 11.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
        diurnal = 4.0 * np.sin(2 * np.pi * (next_ts.hour - 9) / 24)
        temp = float(seasonal + diurnal + rng.normal(0, 1.5))
        row["temp_c_synth"] = temp
        row["humidity_pct_synth"] = float(np.clip(85 - 1.4 * (temp - 12) + rng.normal(0, 4), 20, 100))

        # lags
        ser = history[TARGET]
        row["lag_1h"] = ser.iloc[-1]
        row["lag_2h"] = ser.iloc[-2] if len(ser) >= 2 else ser.iloc[-1]
        row["lag_3h"] = ser.iloc[-3] if len(ser) >= 3 else ser.iloc[-1]
        row["lag_24h"] = ser.iloc[-24] if len(ser) >= 24 else ser.iloc[-1]
        row["lag_168h"] = ser.iloc[-168] if len(ser) >= 168 else ser.iloc[-1]
        row["roll_24h_mean"] = ser.iloc[-24:].mean()
        row["roll_24h_std"] = ser.iloc[-24:].std()

        x = np.asarray([[row[c] for c in feature_cols]], dtype=float)
        y_hat = float(model.predict(x)[0])

        new_record = {**row, TARGET: y_hat}
        # Also propagate yesterday's exogenous same-hour values into the new row
        # so that forecasts beyond 24h still find a value for *_lag24h lookups.
        for col in history.columns:
            if col not in new_record:
                new_record[col] = float(ref_24[col]) if pd.notna(ref_24[col]) else 0.0
        history.loc[next_ts] = new_record
        out_rows.append({"datetime": next_ts, "forecast_kw": y_hat})

    return pd.DataFrame(out_rows).set_index("datetime")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="model name, e.g. bagging_decision_tree")
    parser.add_argument("--hours", type=int, default=24, help="forecast horizon in hours")
    args = parser.parse_args()

    df = load_processed()
    with (OUTPUTS / "feature_cols.json").open() as f:
        feature_cols = json.load(f)

    name, model = pick_model(args.model)
    print(f"[forecast] using {name}, last observation at {df.index.max()}")
    forecast = recursive_forecast(model, df, feature_cols, args.hours)

    out_path = OUTPUTS / f"forecast_{name}_{args.hours}h.csv"
    forecast.to_csv(out_path)
    print(f"\nNext {args.hours} hour forecast (kW):")
    print(forecast.to_string())
    print(f"\n[save] {out_path}")


if __name__ == "__main__":
    main()

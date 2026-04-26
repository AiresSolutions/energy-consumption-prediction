"""
Cleaning + feature engineering for the household power consumption data.

Steps:
  1. Load the raw `;`-separated text file. Missing values are encoded as `?`.
  2. Combine Date + Time into a DatetimeIndex.
  3. Coerce numeric columns; replace `?` with NaN.
  4. Resample minute-level readings to hourly means (target = mean Global_active_power).
     The raw 2M-row dataset is too granular for forecasting and adds noise.
  5. Impute remaining gaps via time-aware interpolation, then forward/back fill the edges.
  6. Engineer features:
       - calendar: hour, dayofweek, day, month, is_weekend
       - cyclic encodings (sin/cos) for hour and month
       - lag features: t-1h, t-2h, t-3h, t-24h, t-168h (last week, same hour)
       - rolling stats: 24h mean, 24h std
       - synthetic weather (the UCI dataset has none): a deterministic seasonal
         temperature curve + small daily oscillation + reproducible noise, plus
         a humidity series that anti-correlates with temperature. These are
         clearly synthetic and labelled as such; they exist so the project
         demonstrates how exogenous regressors plug in.
  7. Drop rows with NaN created by lag/rolling windows.
  8. Save to data/processed.parquet (falls back to .csv if pyarrow is missing).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "household_power_consumption.txt"
OUT_PARQUET = ROOT / "data" / "processed.parquet"
OUT_CSV = ROOT / "data" / "processed.csv"

NUMERIC_COLS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]


def load_raw() -> pd.DataFrame:
    print(f"[load] reading {RAW.name} ({RAW.stat().st_size/1e6:.1f} MB)")
    df = pd.read_csv(
        RAW,
        sep=";",
        na_values=["?"],
        low_memory=False,
        dtype={c: "float32" for c in NUMERIC_COLS},
        parse_dates={"datetime": ["Date", "Time"]},
        dayfirst=True,
    )
    df = df.set_index("datetime").sort_index()
    print(f"[load] {len(df):,} minute-level rows from {df.index.min()} to {df.index.max()}")
    print(f"[load] missing values per column:\n{df.isna().sum()}")
    return df


def to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    print("[resample] aggregating to hourly means")
    hourly = df.resample("1h").mean()
    # Sub-meterings are watt-hours of energy in that minute, so summing per hour
    # is more meaningful than averaging. Recompute them.
    sub_hourly = df[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].resample("1h").sum(min_count=1)
    hourly[sub_hourly.columns] = sub_hourly
    print(f"[resample] {len(hourly):,} hourly rows; missing after resample:\n{hourly.isna().sum()}")
    hourly = hourly.interpolate(method="time", limit_direction="both")
    return hourly


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index
    df["hour"] = idx.hour.astype("int16")
    df["dayofweek"] = idx.dayofweek.astype("int16")
    df["day"] = idx.day.astype("int16")
    df["month"] = idx.month.astype("int16")
    df["is_weekend"] = (idx.dayofweek >= 5).astype("int8")
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24).astype("float32")
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24).astype("float32")
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12).astype("float32")
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12).astype("float32")
    return df


def add_lag_features(df: pd.DataFrame, target: str) -> pd.DataFrame:
    for lag in (1, 2, 3, 24, 168):
        df[f"lag_{lag}h"] = df[target].shift(lag).astype("float32")
    df["roll_24h_mean"] = df[target].shift(1).rolling(24).mean().astype("float32")
    df["roll_24h_std"] = df[target].shift(1).rolling(24).std().astype("float32")

    # Yesterday's same-hour values for exogenous columns. The same-hour values
    # are kept in the file (they're useful for lookups during recursive
    # forecasting), but they will be EXCLUDED from the model's feature set in
    # train.py. Reason: P = V*I, so giving the model same-hour Global_intensity
    # and Voltage is a leak that produces an unrealistic 0.999 R^2.
    # Lag-24h is a legitimate forecasting feature.
    for col in ["Global_intensity", "Voltage", "Global_reactive_power",
                "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]:
        df[f"{col}_lag24h"] = df[col].shift(24).astype("float32")
    return df


def add_synthetic_weather(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """The UCI dataset has no weather columns. We add a deterministic synthetic
    temperature (degC) and humidity (%) series so the model has a plausible
    exogenous feature. NOT real measurements — labelled accordingly."""
    rng = np.random.default_rng(seed)
    doy = df.index.dayofyear.to_numpy()
    hour = df.index.hour.to_numpy()
    # Annual cycle: peak in July (doy ~ 200), trough in January for a French
    # household (the original dataset is from Sceaux, France).
    seasonal = 11.0 + 11.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    diurnal = 4.0 * np.sin(2 * np.pi * (hour - 9) / 24)
    noise = rng.normal(0, 1.5, size=len(df))
    temp = (seasonal + diurnal + noise).astype("float32")
    # Humidity loosely anti-correlates with temperature
    humidity = np.clip(85 - 1.4 * (temp - 12) + rng.normal(0, 4, size=len(df)), 20, 100).astype("float32")
    df["temp_c_synth"] = temp
    df["humidity_pct_synth"] = humidity
    return df


def main():
    if not RAW.exists():
        raise SystemExit(f"raw file missing: {RAW}\nrun: python src/download_data.py")

    df = load_raw()
    df = to_hourly(df)
    df = add_calendar_features(df)
    df = add_synthetic_weather(df)
    df = add_lag_features(df, target="Global_active_power")

    before = len(df)
    df = df.dropna()
    print(f"[clean] dropped {before-len(df):,} rows with NaN from lag/rolling windows -> {len(df):,} rows")

    print(f"[clean] final columns: {list(df.columns)}")
    print(df.head(3))

    try:
        df.to_parquet(OUT_PARQUET)
        print(f"[save] wrote {OUT_PARQUET}")
    except Exception as e:
        print(f"[save] parquet failed ({e}); falling back to CSV")
        df.to_csv(OUT_CSV)
        print(f"[save] wrote {OUT_CSV}")


if __name__ == "__main__":
    main()

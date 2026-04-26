"""
Trains forecasting models on the engineered features and saves them.

Models trained
--------------
Single (baselines):
  * DecisionTreeRegressor   — non-linear tree, captures interactions, high variance
  * KNeighborsRegressor     — instance-based, scaled inputs
  * MLPRegressor            — feed-forward neural net trained with backprop (Adam)

Boosting ensembles (the focus of this project):
  * AdaBoostRegressor[DT]   — sequentially fits decision trees, each new tree
                              focusing on the residuals/errors of the previous
                              ensemble. Variant: AdaBoost.R2 (Drucker, 1997).
  * GradientBoostingRegressor — sequentially adds trees that fit the gradient
                              of the squared loss; standard tabular workhorse.

Heterogeneous parallel ensemble:
  * VotingRegressor(DT + KNN + MLP) — three different learners run IN PARALLEL,
                              each producing its own prediction; the final
                              output is the mean of the three. The three base
                              learners disagree in different ways, so averaging
                              cancels their independent errors.

Why both styles?
----------------
- Boosting attacks bias: each new model corrects the previous ensemble's
  residuals, building a stronger predictor sequentially. Best when individual
  learners are simple and underfit.
- Voting (parallel heterogeneous) attacks variance the same way bagging does,
  but with DIFFERENT base algorithms instead of bootstrap samples of the same
  algorithm. This works because DT, KNN and MLP make qualitatively different
  errors.

Train/test split is chronological (no shuffling) — for time-series forecasting
random splits leak the future into the past.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    VotingRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_PARQUET = ROOT / "data" / "processed.parquet"
DATA_CSV = ROOT / "data" / "processed.csv"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

TARGET = "Global_active_power"
TEST_FRACTION = 0.2  # last 20% of the timeline is the held-out test set
RANDOM_STATE = 42

# Same-hour readings of these are perfectly correlated with the target through
# P = V * I and the meter physics; including them as features inflates R^2 to
# ~0.999 in a way that disappears the moment you actually forecast. The
# lag-24h versions of the same columns are kept (legitimate signal).
LEAKY_SAME_HOUR_COLS = [
    "Global_reactive_power", "Voltage", "Global_intensity",
    "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
]


def load_data() -> pd.DataFrame:
    if DATA_PARQUET.exists():
        return pd.read_parquet(DATA_PARQUET)
    if DATA_CSV.exists():
        return pd.read_csv(DATA_CSV, index_col=0, parse_dates=True)
    raise SystemExit(
        "no processed dataset found.\nrun: python src/preprocess.py"
    )


def chronological_split(df: pd.DataFrame):
    n = len(df)
    cut = int(n * (1 - TEST_FRACTION))
    train = df.iloc[:cut]
    test = df.iloc[cut:]
    print(f"[split] train: {train.index.min()}  ->  {train.index.max()}  ({len(train):,} rows)")
    print(f"[split]  test: {test.index.min()}  ->  {test.index.max()}  ({len(test):,} rows)")
    return train, test


def get_models():
    """Build the model dict. Models that are sensitive to feature scale
    (KNN, MLP) are wrapped in a pipeline with StandardScaler."""
    # Single base learners, also reused inside the VotingRegressor.
    base_dt = DecisionTreeRegressor(
        max_depth=12, min_samples_leaf=20, random_state=RANDOM_STATE
    )
    base_knn = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsRegressor(n_neighbors=15, weights="distance", n_jobs=-1)),
    ])
    base_mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",            # backprop with Adam
            learning_rate_init=1e-3,
            max_iter=80,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=8,
            random_state=RANDOM_STATE,
        )),
    ])

    return {
        # ---- single baselines ----
        "decision_tree": base_dt,
        "knn": base_knn,
        "mlp_backprop": base_mlp,

        # ---- boosting ensembles ----
        "adaboost": AdaBoostRegressor(
            # Linear loss is more robust to the heavy-tailed residuals we see
            # on household power; square loss amplifies the rare big-spike misses.
            estimator=DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
            n_estimators=200,
            learning_rate=0.05,
            loss="linear",
            random_state=RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=RANDOM_STATE,
        ),

        # ---- heterogeneous parallel voting ensemble ----
        # DT, KNN and MLP run independently (n_jobs=-1 fits them in parallel)
        # and the VotingRegressor averages their predictions at inference time.
        "voting_dt_knn_mlp": VotingRegressor(
            estimators=[
                ("dt", DecisionTreeRegressor(max_depth=12, min_samples_leaf=20,
                                             random_state=RANDOM_STATE)),
                ("knn", Pipeline([
                    ("scaler", StandardScaler()),
                    ("knn", KNeighborsRegressor(n_neighbors=15, weights="distance",
                                                n_jobs=1)),
                ])),
                ("mlp", Pipeline([
                    ("scaler", StandardScaler()),
                    ("mlp", MLPRegressor(
                        hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                        learning_rate_init=1e-3, max_iter=80, early_stopping=True,
                        validation_fraction=0.1, n_iter_no_change=8,
                        random_state=RANDOM_STATE,
                    )),
                ])),
            ],
            n_jobs=-1,
        ),
    }


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    # Mean Absolute Percentage Error — guard against tiny denominators
    denom = np.where(np.abs(y_true) < 1e-3, 1e-3, np.abs(y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)
    print(f"  {name:>24s}  RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}  MAPE={mape:.2f}%")
    return {"model": name, "rmse": rmse, "mae": mae, "r2": r2, "mape": mape}


def main():
    MODELS_DIR.mkdir(exist_ok=True, parents=True)
    OUTPUTS_DIR.mkdir(exist_ok=True, parents=True)

    df = load_data()
    train, test = chronological_split(df)

    feature_cols = [c for c in df.columns if c != TARGET and c not in LEAKY_SAME_HOUR_COLS]
    X_train, y_train = train[feature_cols].to_numpy(), train[TARGET].to_numpy()
    X_test, y_test = test[feature_cols].to_numpy(), test[TARGET].to_numpy()

    print(f"[features] {len(feature_cols)} features: {feature_cols}")

    results = []
    predictions = {"datetime": test.index.astype(str).tolist(),
                   "actual": y_test.tolist()}

    for name, model in get_models().items():
        print(f"\n[train] {name}")
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_secs = time.perf_counter() - t0

        y_pred = model.predict(X_test)
        metrics = evaluate(name, y_test, y_pred)
        metrics["train_seconds"] = round(train_secs, 2)
        results.append(metrics)

        joblib.dump(model, MODELS_DIR / f"{name}.joblib")
        predictions[name] = y_pred.tolist()

    # Drop any stale models from previous runs (e.g. bagging_*.joblib)
    keep = {f"{n}.joblib" for n in get_models().keys()}
    for stale in MODELS_DIR.glob("*.joblib"):
        if stale.name not in keep:
            stale.unlink()
            print(f"[clean] removed stale {stale.name}")

    # Persist artefacts
    pd.DataFrame(results).sort_values("rmse").to_csv(OUTPUTS_DIR / "metrics.csv", index=False)
    with (OUTPUTS_DIR / "predictions.json").open("w") as f:
        json.dump(predictions, f)
    with (OUTPUTS_DIR / "feature_cols.json").open("w") as f:
        json.dump(feature_cols, f)
    print(f"\n[save] metrics    -> {OUTPUTS_DIR/'metrics.csv'}")
    print(f"[save] predictions -> {OUTPUTS_DIR/'predictions.json'}")
    print(f"[save] models      -> {MODELS_DIR}")


if __name__ == "__main__":
    main()

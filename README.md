# Energy Consumption Forecasting — Boosting + Parallel Voting Ensemble

Forecasts hourly household electricity demand using the **UCI Individual
Household Electric Power Consumption** dataset (the same data published on
Kaggle as `uciml/electric-power-consumption-data-set`). The focus is on
**boosting ensembles** (AdaBoost, Gradient Boosting) and a **parallel
heterogeneous voting ensemble** that runs a Decision Tree, a KNN and an MLP
side by side and averages their predictions. Single-model versions of all
three base learners are included as baselines for comparison.

## Dataset

- **Source:** UCI ML Repository (mirror of the Kaggle dataset)
- **Period:** Dec 2006 – Nov 2010
- **Granularity:** 1-minute readings, ~2,075,260 rows
- **Original columns:** `Date`, `Time`, `Global_active_power` (kW),
  `Global_reactive_power` (kW), `Voltage` (V), `Global_intensity` (A),
  `Sub_metering_1`, `Sub_metering_2`, `Sub_metering_3` (Wh)
- **Missing values:** encoded as `?`

The dataset has **no weather data**, so we synthesise plausible
`temp_c_synth` and `humidity_pct_synth` columns from a deterministic seasonal
+ diurnal model. They are clearly labelled `_synth` so they aren't mistaken
for real measurements; in production you would swap in actual weather
observations.

## Pipeline

```
data/raw.zip ─► household_power_consumption.txt
                ├── load + parse                   (preprocess.py)
                ├── resample to hourly
                ├── interpolate missing
                ├── add calendar / lag / rolling features
                ├── add synthetic weather
                └── data/processed.parquet
                      └── chronological 80/20 split   (train.py)
                          ├── Decision Tree            (single)
                          ├── KNN                      (single)
                          ├── MLP (backprop)           (single)
                          ├── AdaBoost                 ◄── boosting
                          ├── Gradient Boosting        ◄── boosting
                          └── Voting (DT + KNN + MLP)  ◄── parallel ensemble
                                └── outputs/{metrics.csv, predictions.json}
                                      ├── plots                (evaluate.py)
                                      └── 24h forecast demo    (predict.py)
```

## Why Boosting (and Voting)?

A single decision tree underfits or overfits depending on its depth, and KNN
and MLP plateau at similar accuracy levels.

**Boosting** (AdaBoost, Gradient Boosting) builds many *weak* learners
sequentially. Each new tree is trained to correct the errors made by the
running ensemble — AdaBoost reweights the samples by residual size, Gradient
Boosting fits the gradient of the squared loss directly. The result is a
strong learner that reduces both bias and variance.

**Voting** runs three different model families (DT, KNN, MLP) **in parallel**
and averages their predictions at inference time. Because the three families
make qualitatively different mistakes, the average cancels their independent
errors. This corresponds exactly to the "models running in parallel and doing
their thing" pattern.

## Models

| Model | Type | Key hyperparams |
|---|---|---|
| `decision_tree` | single | depth=12, leaf=20 |
| `knn` | single (scaled) | k=15, distance-weighted |
| `mlp_backprop` | single (scaled) | 64-32 ReLU, Adam, early stop |
| `adaboost` | **boosting** | 200 trees, depth=8, lr=0.05, linear loss |
| `gradient_boosting` | **boosting** | 300 trees, depth=4, lr=0.05, subsample=0.8 |
| `voting_dt_knn_mlp` | **parallel voting** | DT + KNN + MLP fit on `n_jobs=-1`, mean of outputs |

## Avoiding the obvious data leak

A first naive run gives every model R² ≈ 0.999 — too good to be real. The
reason: `Global_intensity` and `Voltage` measured *at the same hour* as the
target satisfy P = V × I almost exactly, so the model just inverts the
physics relationship. To make this an actual forecast (where future-hour
intensity isn't available), `train.py` drops same-hour `Global_intensity`,
`Voltage`, `Global_reactive_power`, and the three sub-meterings from the
feature set, keeping only their **24-hour-lagged** versions plus calendar /
target lags / synthetic weather.

After fixing the leak, R² drops to ~0.58 — a realistic number for honest
hour-ahead household forecasting, and the leaderboard ordering becomes
informative:

| Rank | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| 1 | **gradient_boosting** | 0.473 | 0.328 | 0.577 |
| 2 | **voting_dt_knn_mlp** | 0.484 | 0.337 | 0.557 |
| 3 | mlp_backprop | 0.491 | 0.347 | 0.544 |
| 4 | **adaboost** | 0.499 | 0.366 | 0.530 |
| 5 | decision_tree | 0.526 | 0.360 | 0.477 |
| 6 | knn | 0.531 | 0.376 | 0.466 |

Boosting and voting both beat the corresponding single base estimators (the
central claim of the project). Top GB feature importances after the fix:
`lag_1h` (74%), `lag_168h`, `hour_cos`, `hour_sin`, `hour`.

## Evaluation

Chronological 80/20 split (last ~7 months are held-out).
Metrics: **RMSE**, **MAE**, **R²**, **MAPE**.

Generated plots in `outputs/`:

- `metrics_bar.png` — RMSE / MAE / R² per model
- `forecast_zoom.png` — actual vs predicted for the first 2 weeks of test data
- `scatter_best.png`, `residuals_best.png` — diagnostic plots for the leader
- `feature_importance.png` — Gradient Boosting feature importances

## Quick start

```bash
pip install -r requirements.txt
python main.py
```

Or run each step manually:

```bash
python src/download_data.py
python src/preprocess.py
python src/train.py
python src/evaluate.py
python src/predict.py --hours 24
```

`predict.py` does **recursive** one-step-ahead forecasting: it predicts
hour `t+1`, appends the prediction to history, regenerates lag/rolling
features, and predicts hour `t+2`, and so on.

## Project layout

```
ml/
├── main.py                 # runs the full Python pipeline
├── run_dashboard.py        # launches the FastAPI backend on :8000
├── requirements.txt
├── README.md
├── explain.txt             # presentation cheat-sheet (project explanation)
├── feat.txt                # dashboard feature guide
├── src/
│   ├── download_data.py    # fetch + extract UCI zip
│   ├── preprocess.py       # clean, resample, feature-engineer
│   ├── train.py            # train all 6 models, save metrics
│   ├── evaluate.py         # generate diagnostic plots
│   └── predict.py          # 24-hour recursive forecast demo
├── api/
│   └── server.py           # FastAPI: /metrics /predictions /forecast /predict
├── dashboard/              # Next.js 14 + TypeScript + Tailwind + Recharts
│   ├── app/                # routes (App Router)
│   ├── components/         # Leaderboard / ForecastView / LiveForecast / ...
│   └── lib/api.ts
├── data/                   # raw + processed (gitignored in practice)
├── models/                 # *.joblib trained estimators
└── outputs/                # metrics.csv, plots, predictions.json
```

## Dashboard (Next.js)

A web dashboard sits in [dashboard/](dashboard/) and talks to a FastAPI
service ([api/server.py](api/server.py)) that wraps the trained `joblib`
models.

**Tabs**

1. **Leaderboard** — KPI cards + RMSE bar chart + sortable metrics table.
   Bars are colour-coded: teal = boosting, purple = parallel voting,
   blue = single baseline.
2. **Test-set Forecasts** — actual vs predicted line chart over the held-out
   test data. Toggle individual model series on/off. Window: 1 day → 30 days.
3. **Feature Importance** — top-15 features from Gradient Boosting as a
   horizontal bar chart.
4. **Live Forecast** — pick a model, pick a horizon (6 / 12 / 24 / 48 / 72 /
   168 hours), hit *Run forecast*. Shows the last 48h of measured data + the
   recursive forecast on a single chart, with a "now" reference line.
5. **Predict Single Instance** — every feature is rendered as a numeric input
   pre-filled with sensible defaults (median of last week). Edit any subset
   and the form returns the model's 1-hour-ahead kW prediction.

**Run it:**

```bash
# terminal 1 — backend
pip install fastapi "uvicorn[standard]" pydantic
python run_dashboard.py     # FastAPI on http://127.0.0.1:8000

# terminal 2 — frontend
cd dashboard
npm install
npm run dev                 # Next.js on http://localhost:3000
```

Then open http://localhost:3000. The Next.js dev server proxies `/api/*` to
the FastAPI backend (see [next.config.js](dashboard/next.config.js)), so
there are no CORS issues.

**API endpoints** (also documented at http://127.0.0.1:8000/docs):

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | liveness + list of loaded models |
| `GET /api/metrics` | leaderboard from `outputs/metrics.csv` |
| `GET /api/predictions?limit=N` | actual + per-model predictions on the test set |
| `GET /api/feature-importance` | tree-based importances `{source_model, importances}` |
| `GET /api/feature-cols` | feature names + median defaults |
| `GET /api/historical?hours=N` | tail of measured data |
| `POST /api/forecast` | recursive N-hour forecast `{model, hours}` |
| `POST /api/predict` | single-instance prediction `{model, features}` |

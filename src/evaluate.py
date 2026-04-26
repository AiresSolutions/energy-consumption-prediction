"""
Reads outputs/predictions.json + outputs/metrics.csv and produces:
  * outputs/metrics_bar.png      — RMSE / MAE / R2 by model
  * outputs/forecast_zoom.png    — actual vs predicted, zoomed to ~2 weeks
  * outputs/scatter_best.png     — predicted vs actual scatter for the best model
  * outputs/residuals_best.png   — residual histogram for the best model
  * outputs/feature_importance.png — for the random forest
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"


def main():
    metrics = pd.read_csv(OUTPUTS / "metrics.csv")
    with (OUTPUTS / "predictions.json").open() as f:
        preds = json.load(f)
    with (OUTPUTS / "feature_cols.json").open() as f:
        feature_cols = json.load(f)

    print("=" * 70)
    print("Model leaderboard (sorted by RMSE):")
    print(metrics.to_string(index=False))
    print("=" * 70)

    # 1) Metrics bar chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    order = metrics.sort_values("rmse")["model"].tolist()
    df_plot = metrics.set_index("model").loc[order]
    df_plot["rmse"].plot.bar(ax=axes[0], color="steelblue")
    axes[0].set_title("RMSE (lower is better)")
    axes[0].set_ylabel("kW")
    df_plot["mae"].plot.bar(ax=axes[1], color="seagreen")
    axes[1].set_title("MAE (lower is better)")
    axes[1].set_ylabel("kW")
    df_plot["r2"].plot.bar(ax=axes[2], color="darkorange")
    axes[2].set_title("R² (higher is better)")
    for ax in axes:
        ax.set_xlabel("")
        for label in ax.get_xticklabels():
            label.set_rotation(30)
            label.set_ha("right")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "metrics_bar.png", dpi=130)
    plt.close()

    # 2) Forecast zoom: 2 weeks of test data, overlaying every model
    dt = pd.to_datetime(preds["datetime"])
    actual = np.asarray(preds["actual"])
    n_zoom = min(24 * 14, len(actual))   # two weeks of hourly data
    sl = slice(0, n_zoom)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dt[sl], actual[sl], label="actual", color="black", linewidth=1.6)
    palette = plt.get_cmap("tab10")
    for i, name in enumerate(order):
        if name not in preds:
            continue
        ax.plot(dt[sl], np.asarray(preds[name])[sl],
                label=name, alpha=0.75, linewidth=1.0, color=palette(i % 10))
    ax.set_title("Hourly Global Active Power — first 2 weeks of test set")
    ax.set_ylabel("kW")
    ax.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUTS / "forecast_zoom.png", dpi=130)
    plt.close()

    # 3) Scatter + residuals for the best model
    best = order[0]
    y_pred = np.asarray(preds[best])
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(actual, y_pred, s=4, alpha=0.25, color="steelblue")
    lim = max(actual.max(), y_pred.max())
    ax.plot([0, lim], [0, lim], "r--", linewidth=1)
    ax.set_xlabel("actual (kW)")
    ax.set_ylabel("predicted (kW)")
    ax.set_title(f"Predicted vs Actual — {best}")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "scatter_best.png", dpi=130)
    plt.close()

    residuals = actual - y_pred
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(residuals, bins=80, color="slategray", edgecolor="white")
    ax.axvline(0, color="red", linewidth=1)
    ax.set_xlabel("residual (kW)")
    ax.set_title(f"Residual distribution — {best}  (mean={residuals.mean():.3f}, std={residuals.std():.3f})")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "residuals_best.png", dpi=130)
    plt.close()

    # 4) Feature importance from gradient boosting (tree-based feature_importances_)
    gb_path = MODELS / "gradient_boosting.joblib"
    if gb_path.exists():
        gb = joblib.load(gb_path)
        imp = pd.Series(gb.feature_importances_, index=feature_cols).sort_values()
        fig, ax = plt.subplots(figsize=(8, 6))
        imp.plot.barh(ax=ax, color="teal")
        ax.set_title("Gradient Boosting — feature importance")
        plt.tight_layout()
        plt.savefig(OUTPUTS / "feature_importance.png", dpi=130)
        plt.close()
        print("Top 5 features (GradientBoosting):")
        print(imp.sort_values(ascending=False).head().to_string())

    print(f"\n[plots] saved to {OUTPUTS}")


if __name__ == "__main__":
    main()

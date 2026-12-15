"""
Phase 5 — Master evaluation script.

Loads all prediction CSVs, computes:
  A. Predictive metrics: RMSE, MAE, sMAPE, Outbreak F1/Precision/Recall
  B. Statistical tests: Diebold-Mariano (best GBDT vs best DL, per horizon)
  C. Climate ablation placeholder (populated after ablation runs)
  D. Resource profiles merged from all training scripts

Saves:
  results/metrics_summary.csv
  results/resource_profile.csv
  results/figures/fig1_forecast_trajectories.png
  results/figures/fig2_accuracy_vs_cost_pareto.png
  results/figures/fig3_shap_climate_lags.png  (requires SHAP — called from 08_shap.py)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
FIGS.mkdir(exist_ok=True)

FEAT_PATH = ROOT / "data" / "processed" / "kenya_malaria_features.csv"
BASE_PATH = ROOT / "data" / "processed" / "kenya_malaria_base.csv"

HORIZONS = [1, 2, 3]
TEST_FRACTION = 0.20

PREDICTION_FILES = {
    "Naive":          "predictions_naive.csv",
    "SeasonalNaive":  "predictions_seasonal_naive.csv",
    "SARIMAX":        "predictions_sarimax.csv",
    "LightGBM":       "predictions_lightgbm.csv",
    "XGBoost":        "predictions_xgboost.csv",
    "CatBoost":       "predictions_catboost.csv",
    "LSTM":           "predictions_lstm.csv",
    "TCN":            "predictions_tcn.csv",
    "Transformer":    "predictions_transformer.csv",
}

RESOURCE_FILES = [
    "resource_baselines.csv",
    "resource_gbdt.csv",
    "resource_dl.csv",
]

TIER_MAP = {
    "Naive": "Baseline", "SeasonalNaive": "Baseline", "SARIMAX": "Baseline",
    "LightGBM": "GBDT", "XGBoost": "GBDT", "CatBoost": "GBDT",
    "LSTM": "DeepLearning", "TCN": "DeepLearning", "Transformer": "DeepLearning",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_predictions() -> dict[str, pd.DataFrame]:
    preds = {}
    for model, fname in PREDICTION_FILES.items():
        p = RESULTS / fname
        if p.exists():
            df = pd.read_csv(p, parse_dates=["date"])
            preds[model] = df
        else:
            print(f"  [MISSING] {fname}")
    return preds


def build_outbreak_thresholds(feat: pd.DataFrame) -> pd.DataFrame:
    """
    Per-county per-month-of-year outbreak threshold = 75th percentile
    of training-set incidence values. Fitted on train+val (data before test cutoff).
    Protocol: WHO/MoH standard dynamic baseline.
    """
    dates = np.sort(feat["date"].unique())
    cutoff_idx = int(len(dates) * (1 - TEST_FRACTION))
    cutoff = pd.Timestamp(dates[cutoff_idx])

    train = feat[feat["date"] < cutoff].copy()
    train["month"] = pd.to_datetime(train["date"]).dt.month

    # Pool ±2 months around each calendar month (smoothed threshold, WHO practice)
    rows = []
    for county in train["county"].unique():
        ctrain = train[train["county"] == county]
        for m in range(1, 13):
            # 5-month window around m
            months_in_window = [(m + d - 1) % 12 + 1 for d in range(-2, 3)]
            window_vals = ctrain[ctrain["month"].isin(months_in_window)]["incidence_per_1000"]
            if len(window_vals) >= 5:
                threshold = window_vals.quantile(0.75)
            else:
                threshold = ctrain["incidence_per_1000"].quantile(0.75)
            rows.append({"county": county, "month": m, "outbreak_threshold": threshold})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def rmse(yt, yp):
    return float(np.sqrt(np.mean((yt - yp) ** 2)))

def mae(yt, yp):
    return float(np.mean(np.abs(yt - yp)))

def smape(yt, yp):
    return float(np.mean(2 * np.abs(yt - yp) / (np.abs(yt) + np.abs(yp) + 1e-8)) * 100)

def outbreak_metrics(yt, yp, threshold):
    y_true_bin = (yt >= threshold).astype(int)
    y_pred_bin = (yp >= threshold).astype(int)
    tp = int(np.sum((y_true_bin == 1) & (y_pred_bin == 1)))
    fp = int(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    fn = int(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return round(f1, 4), round(precision, 4), round(recall, 4)


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1) -> float:
    """
    Two-sided Diebold-Mariano test.
    H0: equal predictive accuracy. Returns p-value.
    d = e1^2 - e2^2 (squared error differential).
    """
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    if n < 10:
        return np.nan
    d_bar = np.mean(d)
    # Newey-West variance with lag = h-1
    gamma0 = np.var(d, ddof=1)
    nw_var = gamma0
    for lag in range(1, h):
        gamma_l = np.mean((d[lag:] - d_bar) * (d[:-lag] - d_bar))
        nw_var += 2 * (1 - lag / (h + 1)) * gamma_l
    nw_var = max(nw_var, 1e-12)
    dm_stat = d_bar / np.sqrt(nw_var / n)
    p_val = float(2 * (1 - stats.norm.cdf(abs(dm_stat))))
    return round(p_val, 4)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def compute_all_metrics(preds: dict, thresholds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, df in preds.items():
        for h in HORIZONS:
            sub = df[df["horizon"] == h].dropna(subset=["y_true", "y_pred"])
            if len(sub) == 0:
                continue
            # Merge outbreak thresholds
            sub = sub.copy()
            sub["month"] = sub["date"].dt.month
            sub = sub.merge(thresholds, on=["county", "month"], how="left")
            sub["outbreak_threshold"] = sub["outbreak_threshold"].fillna(
                sub["y_true"].quantile(0.75))

            yt = sub["y_true"].values
            yp = sub["y_pred"].values
            thr = sub["outbreak_threshold"].values

            f1, prec, rec = outbreak_metrics(yt, yp, thr)
            rows.append({
                "Model": model,
                "Tier": TIER_MAP.get(model, "Unknown"),
                "Horizon": h,
                "N": len(sub),
                "RMSE": round(rmse(yt, yp), 4),
                "MAE": round(mae(yt, yp), 4),
                "sMAPE": round(smape(yt, yp), 4),
                "Outbreak_F1": f1,
                "Sensitivity": rec,
                "Precision": prec,
            })
    return pd.DataFrame(rows)


def add_dm_tests(metrics: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """Add DM test p-values comparing best GBDT vs best DL per horizon."""
    gbdt_models = [m for m in preds if TIER_MAP.get(m) == "GBDT"]
    dl_models   = [m for m in preds if TIER_MAP.get(m) == "DeepLearning"]

    if not gbdt_models or not dl_models:
        metrics["DM_Test_p_value"] = np.nan
        return metrics

    dm_rows = []
    for h in HORIZONS:
        # Best GBDT = lowest RMSE at this horizon
        gbdt_rmse = {m: metrics[(metrics["Model"] == m) & (metrics["Horizon"] == h)]["RMSE"].values
                     for m in gbdt_models}
        gbdt_rmse = {m: v[0] for m, v in gbdt_rmse.items() if len(v) > 0}
        if not gbdt_rmse:
            continue
        best_gbdt = min(gbdt_rmse, key=gbdt_rmse.get)

        dl_rmse = {m: metrics[(metrics["Model"] == m) & (metrics["Horizon"] == h)]["RMSE"].values
                   for m in dl_models}
        dl_rmse = {m: v[0] for m, v in dl_rmse.items() if len(v) > 0}
        if not dl_rmse:
            continue
        best_dl = min(dl_rmse, key=dl_rmse.get)

        # Align predictions on common (county, date) keys
        g_df = preds[best_gbdt][preds[best_gbdt]["horizon"] == h].dropna()
        d_df = preds[best_dl][preds[best_dl]["horizon"] == h].dropna()
        merged = g_df.merge(d_df, on=["county", "date", "horizon"],
                            suffixes=("_gbdt", "_dl"))
        if len(merged) < 10:
            p = np.nan
        else:
            e_gbdt = merged["y_true_gbdt"].values - merged["y_pred_gbdt"].values
            e_dl   = merged["y_true_dl"].values   - merged["y_pred_dl"].values
            p = diebold_mariano(e_gbdt, e_dl, h=h)

        dm_rows.append({"Model": best_gbdt, "Horizon": h,
                        "DM_vs": best_dl, "DM_Test_p_value": p})
        dm_rows.append({"Model": best_dl,   "Horizon": h,
                        "DM_vs": best_gbdt, "DM_Test_p_value": p})

    if dm_rows:
        dm_df = pd.DataFrame(dm_rows)
        metrics = metrics.merge(dm_df[["Model","Horizon","DM_Test_p_value"]],
                                on=["Model","Horizon"], how="left")
    else:
        metrics["DM_Test_p_value"] = np.nan
    return metrics


def load_resource_profiles() -> pd.DataFrame:
    dfs = []
    for fname in RESOURCE_FILES:
        p = RESULTS / fname
        if p.exists():
            dfs.append(pd.read_csv(p))
    if not dfs:
        return pd.DataFrame()
    combined = pd.concat(dfs, ignore_index=True)
    # Aggregate per model (across horizons) — take mean for timing, sum for size
    return combined


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig1_forecast_trajectories(preds: dict, base: pd.DataFrame) -> None:
    """Actual vs predicted for best GBDT and best baseline, one sample county."""
    gbdt_models = [m for m in preds if TIER_MAP.get(m) == "GBDT"]
    if not gbdt_models:
        print("  fig1: no GBDT predictions available yet")
        return

    # Pick county with highest mean incidence (most outbreak events)
    county = base.groupby("county")["incidence_per_1000"].mean().idxmax()
    h = 1

    fig, ax = plt.subplots(figsize=(12, 4))
    # Plot actuals
    actual = (base[base["county"] == county]
              .sort_values("date")
              [["date", "incidence_per_1000"]])
    ax.plot(actual["date"], actual["incidence_per_1000"],
            color="black", linewidth=1.5, label="Actual", zorder=5)

    colors = {"LightGBM": "#2196F3", "XGBoost": "#4CAF50", "CatBoost": "#FF9800",
              "SeasonalNaive": "#9C27B0", "SARIMAX": "#F44336",
              "LSTM": "#795548", "TCN": "#607D8B", "Transformer": "#E91E63"}

    for model in list(gbdt_models) + ["SeasonalNaive", "SARIMAX"]:
        if model not in preds:
            continue
        sub = preds[model][(preds[model]["county"] == county) &
                           (preds[model]["horizon"] == h)].sort_values("date")
        if len(sub) == 0:
            continue
        ax.plot(sub["date"], sub["y_pred"],
                color=colors.get(model, "gray"), linewidth=1,
                linestyle="--" if model in ("SeasonalNaive", "SARIMAX") else "-",
                alpha=0.85, label=model)

    # Mark test period start
    dates_all = np.sort(base["date"].unique())
    cutoff = pd.Timestamp(dates_all[int(len(dates_all) * (1 - TEST_FRACTION))])
    ax.axvline(cutoff, color="red", linestyle=":", linewidth=1.2, label="Test start")

    ax.set_title(f"Fig 1 — Forecast Trajectories: {county} County (h=1 month)", fontsize=11)
    ax.set_xlabel("Date")
    ax.set_ylabel("Malaria Incidence per 1,000")
    ax.legend(fontsize=7, ncol=4)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGS / "fig1_forecast_trajectories.png", dpi=150)
    plt.close()
    print(f"  Saved fig1 ({county} county)")


def fig2_pareto(metrics: pd.DataFrame, resource: pd.DataFrame) -> None:
    """Pareto frontier: RMSE (h=1) vs Training Time per model."""
    if resource.empty:
        print("  fig2: no resource data available yet")
        return

    h1 = metrics[metrics["Horizon"] == 1][["Model","Tier","RMSE"]].copy()

    # Aggregate resource: mean train time per base model name
    resource["base_model"] = resource["model"].str.replace(r"_h\d", "", regex=True)
    res_agg = (resource.groupby("base_model")
               [["train_time_sec","peak_ram_mb"]]
               .mean().reset_index()
               .rename(columns={"base_model": "Model"}))

    plot_df = h1.merge(res_agg, on="Model", how="left").dropna()
    if plot_df.empty:
        print("  fig2: no merged data")
        return

    tier_colors = {"Baseline": "#9E9E9E", "GBDT": "#2196F3", "DeepLearning": "#F44336"}
    tier_markers = {"Baseline": "s", "GBDT": "o", "DeepLearning": "^"}

    fig, ax = plt.subplots(figsize=(8, 5))
    for _, row in plot_df.iterrows():
        color = tier_colors.get(row["Tier"], "gray")
        marker = tier_markers.get(row["Tier"], "o")
        ax.scatter(row["train_time_sec"] + 0.01, row["RMSE"],
                   c=color, marker=marker, s=100, zorder=4,
                   label=row["Tier"] if row["Tier"] not in
                   [l.get_label() for l in ax.get_children()] else "")
        ax.annotate(row["Model"], (row["train_time_sec"] + 0.01, row["RMSE"]),
                    fontsize=7, ha="left", va="bottom")

    ax.set_xscale("log")
    ax.set_xlabel("Training Time (seconds, log scale)")
    ax.set_ylabel("RMSE — h=1 month")
    ax.set_title("Fig 2 — Accuracy vs Compute Cost: Frugal AI Pareto Frontier", fontsize=11)

    from matplotlib.patches import Patch
    legend_els = [Patch(color=c, label=t) for t, c in tier_colors.items()]
    ax.legend(handles=legend_els, fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGS / "fig2_accuracy_vs_cost_pareto.png", dpi=150)
    plt.close()
    print("  Saved fig2")


def fig3_shap_placeholder() -> None:
    """Placeholder — real SHAP plot generated by 08_shap.py after GBDT training."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.text(0.5, 0.5, "SHAP feature importance\n(run 08_shap.py after GBDT training)",
            ha="center", va="center", fontsize=12, transform=ax.transAxes)
    ax.set_title("Fig 3 — SHAP Climate Lag Importance (placeholder)")
    plt.tight_layout()
    plt.savefig(FIGS / "fig3_shap_climate_lags.png", dpi=150)
    plt.close()
    print("  Saved fig3 (placeholder — run 08_shap.py for real SHAP)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== 07_evaluate.py ===\n")

    feat = pd.read_csv(FEAT_PATH, parse_dates=["date"])
    base = pd.read_csv(BASE_PATH, parse_dates=["date"])

    print("Loading predictions...")
    preds = load_predictions()
    print(f"  Loaded: {list(preds.keys())}")

    print("\nBuilding outbreak thresholds (75th percentile, 5-month window)...")
    thresholds = build_outbreak_thresholds(feat)

    print("\nComputing metrics...")
    metrics = compute_all_metrics(preds, thresholds)

    print("\nRunning Diebold-Mariano tests...")
    metrics = add_dm_tests(metrics, preds)

    out_metrics = RESULTS / "metrics_summary.csv"
    metrics.to_csv(out_metrics, index=False)
    print(f"\nSaved: {out_metrics}")
    print("\n" + metrics.to_string(index=False))

    print("\nLoading resource profiles...")
    resource = load_resource_profiles()
    if not resource.empty:
        out_res = RESULTS / "resource_profile.csv"
        resource.to_csv(out_res, index=False)
        print(f"Saved: {out_res}")
        print(resource[["model","train_time_sec","inference_latency_ms",
                         "peak_ram_mb","model_size_mb"]].to_string(index=False))

    print("\nGenerating figures...")
    fig1_forecast_trajectories(preds, base)
    fig2_pareto(metrics, resource)
    fig3_shap_placeholder()

    print("\nDone.")


if __name__ == "__main__":
    main()

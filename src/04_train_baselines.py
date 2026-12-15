"""
Phase 4a — Statistical & Naive Baselines.

Models:
  - Naive:         predict y_{t+h} = y_t  (last observed value, all horizons)
  - SeasonalNaive: predict y_{t+h} = y_{t+h-12} (same month prior year)
  - SARIMAX:       per-county SARIMA(1,0,1)(0,1,0,12) + climate exogenous
                   (precipitation_lag2, temperature_lag2 — 2-month biological delay)

SARIMAX multi-step forecasting uses actual future exogenous values (oracle assumption,
standard in retrospective benchmarking — noted as limitation).

Outputs:
  results/predictions_naive.csv
  results/predictions_seasonal_naive.csv
  results/predictions_sarimax.csv
  results/resource_baselines.csv
"""

import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "data" / "processed" / "kenya_malaria_base.csv"
FEAT_PATH = ROOT / "data" / "processed" / "kenya_malaria_features.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

HORIZONS = [1, 2, 3]
TEST_FRACTION = 0.20
TARGET = "incidence_per_1000"
EXOG_COLS = ["precipitation_lag2", "temperature_lag2"]
SARIMAX_ORDER = (1, 0, 1)
SARIMAX_SEASONAL = (0, 1, 0, 12)


def get_test_cutoff(df: pd.DataFrame) -> pd.Timestamp:
    dates = np.sort(df["date"].unique())
    idx = int(len(dates) * (1 - TEST_FRACTION))
    return pd.Timestamp(dates[idx])


def load_data():
    base = pd.read_csv(BASE_PATH, parse_dates=["date"]).sort_values(["county", "date"])
    feat = pd.read_csv(FEAT_PATH, parse_dates=["date"]).sort_values(["county", "date"])
    return base, feat


def _ram_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2


# ---------------------------------------------------------------------------
# Naive baseline
# ---------------------------------------------------------------------------

def run_naive(feat: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    cutoff = get_test_cutoff(feat)
    test = feat[feat["date"] >= cutoff].copy()
    rows = []
    for h in HORIZONS:
        sub = test.dropna(subset=[f"target_h{h}"]).copy()
        sub["y_pred"] = sub[TARGET]          # predict current value for all horizons
        sub["y_true"] = sub[f"target_h{h}"]
        sub["horizon"] = h
        rows.append(sub[["county", "date", "horizon", "y_true", "y_pred"]])
    preds = pd.concat(rows, ignore_index=True)

    t0 = time.perf_counter()
    _ = test[TARGET].values        # inference = trivial lookup
    lat_ms = (time.perf_counter() - t0) * 1000 / max(len(test), 1)

    resource = {"model": "Naive", "train_time_sec": 0.0,
                "inference_latency_ms": round(lat_ms, 4),
                "peak_ram_mb": 0.0, "model_size_mb": 0.0}
    return preds, resource


# ---------------------------------------------------------------------------
# SeasonalNaive baseline
# ---------------------------------------------------------------------------

def run_seasonal_naive(base: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    # Build lookup: (county, date) -> incidence value
    lookup = base.set_index(["county", "date"])[TARGET].to_dict()

    cutoff = get_test_cutoff(base)
    # Reconstruct multi-horizon test rows from base (need rows where date >= cutoff)
    # and their h-step-ahead targets
    base_sorted = base.sort_values(["county", "date"]).copy()
    # Build target columns
    for h in HORIZONS:
        base_sorted[f"target_h{h}"] = base_sorted.groupby("county")[TARGET].shift(-h)

    test = base_sorted[base_sorted["date"] >= cutoff].copy()

    rows = []
    for h in HORIZONS:
        sub = test.dropna(subset=[f"target_h{h}"]).copy()
        # Seasonal naive: predict y_{t+h} = y_{t+h-12}
        # target date = date + h months; seasonal naive = target_date - 12 months
        from dateutil.relativedelta import relativedelta
        sub["pred_date"] = sub["date"].apply(
            lambda d: d + relativedelta(months=h) - relativedelta(years=1)
        )
        sub["y_pred"] = sub.apply(
            lambda r: lookup.get((r["county"], r["pred_date"]), np.nan), axis=1
        )
        sub["y_true"] = sub[f"target_h{h}"]
        sub["horizon"] = h
        rows.append(sub[["county", "date", "horizon", "y_true", "y_pred"]])

    preds = pd.concat(rows, ignore_index=True)
    preds = preds.dropna(subset=["y_pred"])

    resource = {"model": "SeasonalNaive", "train_time_sec": 0.0,
                "inference_latency_ms": 0.001, "peak_ram_mb": 0.0,
                "model_size_mb": 0.0}
    return preds, resource


# ---------------------------------------------------------------------------
# SARIMAX per-county
# ---------------------------------------------------------------------------

def run_sarimax(base: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    One-shot SARIMAX per county: fit on train+val, produce N+h step forecasts.
    For test date at position i from train end:
      h=1 prediction -> forecasts[i]
      h=2 prediction -> forecasts[i+1]
      h=3 prediction -> forecasts[i+2]
    Fixed-origin forecast; does not update with new observations. Documented
    as conservative assumption (understates GBDT advantage vs rolling SARIMAX).
    Uses oracle exogenous values for future climate steps (retrospective benchmark).
    """
    base = base.sort_values(["county", "date"]).copy()
    for lag, src in [(2, "precipitation"), (2, "temperature")]:
        col = f"{src}_lag{lag}"
        if col not in base.columns:
            base[col] = base.groupby("county")[src].shift(lag)

    cutoff = get_test_cutoff(base)
    rows = []
    ram_before = _ram_mb()
    t0 = time.perf_counter()

    for county in base["county"].unique():
        cdf = (base[base["county"] == county]
               .sort_values("date")
               .set_index("date"))
        train_df = cdf[cdf.index < cutoff]
        test_df  = cdf[cdf.index >= cutoff]
        if len(train_df) < 24 or len(test_df) == 0:
            continue

        has_exog = all(c in cdf.columns for c in EXOG_COLS)
        endog_tr = train_df[TARGET].values
        exog_tr  = train_df[EXOG_COLS].values if has_exog else None

        # Future exog: all test dates + 3 extra months (oracle)
        # Use cdf's natural split position, not post-dropna train length
        test_start_iloc = len(cdf) - len(test_df)
        n_forecast = len(test_df) + max(HORIZONS)
        if has_exog:
            test_plus = cdf.iloc[test_start_iloc: test_start_iloc + n_forecast]
            if len(test_plus) < n_forecast:
                # pad with last row
                pad = n_forecast - len(test_plus)
                pad_rows = pd.concat([test_plus.iloc[[-1]]] * pad)
                test_plus = pd.concat([test_plus, pad_rows])
            future_exog = test_plus[EXOG_COLS].values[:n_forecast]
        else:
            future_exog = None

        # Drop leading NaN rows from exog lags
        train_df = train_df.dropna(subset=EXOG_COLS) if has_exog else train_df
        endog_tr = train_df[TARGET].values
        exog_tr  = train_df[EXOG_COLS].values if has_exog else None

        try:
            mod = SARIMAX(endog_tr, exog=exog_tr,
                          order=SARIMAX_ORDER,
                          seasonal_order=SARIMAX_SEASONAL,
                          enforce_stationarity=False,
                          enforce_invertibility=False)
            fit = mod.fit(disp=False, maxiter=100)
            fc = fit.forecast(steps=n_forecast, exog=future_exog)
            fc = np.clip(fc, 0, None)
        except Exception as e:
            print(f"  SARIMAX fit failed for {county}: {e}")
            continue

        test_dates = list(test_df.index)
        test_vals  = test_df[TARGET].values

        for i, (td, yval) in enumerate(zip(test_dates, test_vals)):
            for h in HORIZONS:
                fc_idx = i + h - 1          # h=1 -> fc[i], h=2 -> fc[i+1], h=3 -> fc[i+2]
                if fc_idx >= len(fc):
                    continue
                # y_true = actual value h months after td
                true_idx = i + h
                if true_idx >= len(test_vals):
                    continue
                rows.append({
                    "county": county,
                    "date": td,
                    "horizon": h,
                    "y_true": float(test_vals[true_idx]),
                    "y_pred": float(fc[fc_idx]),
                })

    elapsed = time.perf_counter() - t0
    ram_after = _ram_mb()

    preds = (pd.DataFrame(rows).dropna(subset=["y_pred"])
             if rows else
             pd.DataFrame(columns=["county","date","horizon","y_true","y_pred"]))

    resource = {
        "model": "SARIMAX",
        "train_time_sec": round(elapsed, 2),
        "inference_latency_ms": round(elapsed * 1000 / max(len(rows), 1), 4),
        "peak_ram_mb": round(max(ram_after - ram_before, 0), 2),
        "model_size_mb": 0.0,
    }
    return preds, resource


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def compute_metrics(preds: pd.DataFrame, model_name: str) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        sub = preds[preds["horizon"] == h].dropna(subset=["y_true", "y_pred"])
        if len(sub) == 0:
            continue
        yt, yp = sub["y_true"].values, sub["y_pred"].values
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        mae = float(np.mean(np.abs(yt - yp)))
        smape = float(np.mean(2 * np.abs(yt - yp) / (np.abs(yt) + np.abs(yp) + 1e-8)) * 100)
        rows.append({"model": model_name, "horizon": h, "n": len(sub),
                     "RMSE": round(rmse, 4), "MAE": round(mae, 4),
                     "sMAPE": round(smape, 4)})
    return pd.DataFrame(rows)


def main():
    print("=== 04_train_baselines.py ===\n")
    base, feat = load_data()

    print("Running Naive...")
    naive_preds, naive_res = run_naive(feat)
    naive_preds.to_csv(RESULTS / "predictions_naive.csv", index=False)
    print(compute_metrics(naive_preds, "Naive").to_string(index=False))

    print("\nRunning SeasonalNaive...")
    sn_preds, sn_res = run_seasonal_naive(base)
    sn_preds.to_csv(RESULTS / "predictions_seasonal_naive.csv", index=False)
    print(compute_metrics(sn_preds, "SeasonalNaive").to_string(index=False))

    print("\nRunning SARIMAX (per county — slow, ~2-5 min)...")
    sx_preds, sx_res = run_sarimax(base)
    sx_preds.to_csv(RESULTS / "predictions_sarimax.csv", index=False)
    print(compute_metrics(sx_preds, "SARIMAX").to_string(index=False))
    print(f"\nSARIMAX train time: {sx_res['train_time_sec']}s  "
          f"RAM delta: {sx_res['peak_ram_mb']} MB")

    resource_df = pd.DataFrame([naive_res, sn_res, sx_res])
    resource_df.to_csv(RESULTS / "resource_baselines.csv", index=False)
    print("\nResource profile:")
    print(resource_df.to_string(index=False))
    print("\nDone.")


if __name__ == "__main__":
    main()

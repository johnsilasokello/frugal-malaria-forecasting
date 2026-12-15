"""
Phase 4b — Frugal ML Models (Tier 2 Hero Candidates).

Models trained CPU-only (n_jobs/thread_count=4):
  - LightGBM  (leaf-wise, Poisson objective)
  - XGBoost   (hist tree method, Poisson objective)
  - CatBoost  (symmetric trees, Poisson objective)

Each model trained for each horizon h in {1, 2, 3}.
Final model trained on full train+val set (last walk-forward fold used for early stopping).
Hyperparameters: sensible defaults + early stopping (n_estimators up to 1000).

Resource profiling: train wall-clock, single-county inference latency,
peak RAM delta, serialized model disk size.

Outputs:
  results/predictions_{model}.csv        (county, date, horizon, y_true, y_pred)
  results/resource_gbdt.csv
  models/{model}_h{horizon}.joblib/cbm
"""

import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import psutil
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error

from validation import (
    load_features, get_test_split, walk_forward_splits,
    prepare_fold, FEATURE_COLS,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS_DIR = ROOT / "models"
RESULTS.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

HORIZONS = [1, 2, 3]
SEED = 42
N_THREADS = 4
N_ESTIMATORS = 1000
LR = 0.05


def _ram_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2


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


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

def train_lgb(X_train, y_train, X_val, y_val):
    params = {
        "objective": "poisson",
        "metric": "rmse",
        "n_estimators": N_ESTIMATORS,
        "learning_rate": LR,
        "num_leaves": 31,
        "n_jobs": N_THREADS,
        "device": "cpu",
        "random_state": SEED,
        "verbose": -1,
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False),
                   lgb.log_evaluation(period=-1)],
    )
    return model


def run_lgb(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    train_val, test = get_test_split(df)
    # Get last fold val set for early stopping
    last_fold = list(walk_forward_splits(df))[-1]
    _, last_val = last_fold

    all_preds = []
    resource_rows = []

    for h in HORIZONS:
        X_tr, y_tr, X_es, y_es, scaler, encoder = prepare_fold(train_val, last_val, h)

        ram_before = _ram_mb()
        t0 = time.perf_counter()
        model = train_lgb(X_tr, y_tr, X_es, y_es)
        train_time = time.perf_counter() - t0
        ram_after = _ram_mb()

        # Predict on test
        from validation import apply_county_te
        test_h = test.dropna(subset=[f"target_h{h}"]).copy()
        test_h = apply_county_te(test_h, encoder)
        X_test = scaler.transform(test_h[FEATURE_COLS].values)

        t_inf = time.perf_counter()
        y_pred = np.clip(model.predict(X_test), 0, None)
        inf_lat = (time.perf_counter() - t_inf) * 1000 / max(len(X_test), 1)

        all_preds.append(pd.DataFrame({
            "county": test_h["county"].values,
            "date": test_h["date"].values,
            "horizon": h,
            "y_true": test_h[f"target_h{h}"].values,
            "y_pred": y_pred,
        }))

        # Save model
        model_path = MODELS_DIR / f"lgb_h{h}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        model_size = model_path.stat().st_size / 1024 ** 2

        resource_rows.append({
            "model": f"LightGBM_h{h}",
            "train_time_sec": round(train_time, 2),
            "inference_latency_ms": round(inf_lat, 4),
            "peak_ram_mb": round(max(ram_after - ram_before, 0), 2),
            "model_size_mb": round(model_size, 4),
            "best_iter": model.best_iteration_,
        })

    preds = pd.concat(all_preds, ignore_index=True)
    return preds, pd.DataFrame(resource_rows)


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

def train_xgb(X_train, y_train, X_val, y_val):
    model = xgb.XGBRegressor(
        objective="count:poisson",
        n_estimators=N_ESTIMATORS,
        learning_rate=LR,
        max_depth=6,
        tree_method="hist",
        device="cpu",
        n_jobs=N_THREADS,
        random_state=SEED,
        verbosity=0,
        early_stopping_rounds=50,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def run_xgb(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    train_val, test = get_test_split(df)
    last_fold = list(walk_forward_splits(df))[-1]
    _, last_val = last_fold

    all_preds = []
    resource_rows = []

    for h in HORIZONS:
        X_tr, y_tr, X_es, y_es, scaler, encoder = prepare_fold(train_val, last_val, h)

        ram_before = _ram_mb()
        t0 = time.perf_counter()
        model = train_xgb(X_tr, y_tr, X_es, y_es)
        train_time = time.perf_counter() - t0
        ram_after = _ram_mb()

        from validation import apply_county_te
        test_h = test.dropna(subset=[f"target_h{h}"]).copy()
        test_h = apply_county_te(test_h, encoder)
        X_test = scaler.transform(test_h[FEATURE_COLS].values)

        t_inf = time.perf_counter()
        y_pred = np.clip(model.predict(X_test), 0, None)
        inf_lat = (time.perf_counter() - t_inf) * 1000 / max(len(X_test), 1)

        all_preds.append(pd.DataFrame({
            "county": test_h["county"].values,
            "date": test_h["date"].values,
            "horizon": h,
            "y_true": test_h[f"target_h{h}"].values,
            "y_pred": y_pred,
        }))

        model_path = MODELS_DIR / f"xgb_h{h}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        model_size = model_path.stat().st_size / 1024 ** 2

        resource_rows.append({
            "model": f"XGBoost_h{h}",
            "train_time_sec": round(train_time, 2),
            "inference_latency_ms": round(inf_lat, 4),
            "peak_ram_mb": round(max(ram_after - ram_before, 0), 2),
            "model_size_mb": round(model_size, 4),
            "best_iter": model.best_iteration,
        })

    preds = pd.concat(all_preds, ignore_index=True)
    return preds, pd.DataFrame(resource_rows)


# ---------------------------------------------------------------------------
# CatBoost
# ---------------------------------------------------------------------------

def train_cat(X_train, y_train, X_val, y_val):
    model = CatBoostRegressor(
        loss_function="Poisson",
        iterations=N_ESTIMATORS,
        learning_rate=LR,
        depth=6,
        thread_count=N_THREADS,
        random_seed=SEED,
        early_stopping_rounds=50,
        verbose=False,
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val))
    return model


def run_cat(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    train_val, test = get_test_split(df)
    last_fold = list(walk_forward_splits(df))[-1]
    _, last_val = last_fold

    all_preds = []
    resource_rows = []

    for h in HORIZONS:
        X_tr, y_tr, X_es, y_es, scaler, encoder = prepare_fold(train_val, last_val, h)

        ram_before = _ram_mb()
        t0 = time.perf_counter()
        model = train_cat(X_tr, y_tr, X_es, y_es)
        train_time = time.perf_counter() - t0
        ram_after = _ram_mb()

        from validation import apply_county_te
        test_h = test.dropna(subset=[f"target_h{h}"]).copy()
        test_h = apply_county_te(test_h, encoder)
        X_test = scaler.transform(test_h[FEATURE_COLS].values)

        t_inf = time.perf_counter()
        y_pred = np.clip(model.predict(X_test), 0, None)
        inf_lat = (time.perf_counter() - t_inf) * 1000 / max(len(X_test), 1)

        all_preds.append(pd.DataFrame({
            "county": test_h["county"].values,
            "date": test_h["date"].values,
            "horizon": h,
            "y_true": test_h[f"target_h{h}"].values,
            "y_pred": y_pred,
        }))

        model_path = MODELS_DIR / f"cat_h{h}.cbm"
        model.save_model(str(model_path))
        model_size = model_path.stat().st_size / 1024 ** 2

        resource_rows.append({
            "model": f"CatBoost_h{h}",
            "train_time_sec": round(train_time, 2),
            "inference_latency_ms": round(inf_lat, 4),
            "peak_ram_mb": round(max(ram_after - ram_before, 0), 2),
            "model_size_mb": round(model_size, 4),
            "best_iter": model.best_iteration_,
        })

    preds = pd.concat(all_preds, ignore_index=True)
    return preds, pd.DataFrame(resource_rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== 05_train_gbdt.py ===\n")
    import sys
    sys.path.insert(0, str(ROOT / "src"))

    df = load_features()

    print("--- LightGBM ---")
    lgb_preds, lgb_res = run_lgb(df)
    lgb_preds.to_csv(RESULTS / "predictions_lightgbm.csv", index=False)
    print(compute_metrics(lgb_preds, "LightGBM").to_string(index=False))
    print(lgb_res[["model","train_time_sec","inference_latency_ms",
                    "peak_ram_mb","model_size_mb"]].to_string(index=False))

    print("\n--- XGBoost ---")
    xgb_preds, xgb_res = run_xgb(df)
    xgb_preds.to_csv(RESULTS / "predictions_xgboost.csv", index=False)
    print(compute_metrics(xgb_preds, "XGBoost").to_string(index=False))
    print(xgb_res[["model","train_time_sec","inference_latency_ms",
                    "peak_ram_mb","model_size_mb"]].to_string(index=False))

    print("\n--- CatBoost ---")
    cat_preds, cat_res = run_cat(df)
    cat_preds.to_csv(RESULTS / "predictions_catboost.csv", index=False)
    print(compute_metrics(cat_preds, "CatBoost").to_string(index=False))
    print(cat_res[["model","train_time_sec","inference_latency_ms",
                    "peak_ram_mb","model_size_mb"]].to_string(index=False))

    resource_all = pd.concat([lgb_res, xgb_res, cat_res], ignore_index=True)
    resource_all.to_csv(RESULTS / "resource_gbdt.csv", index=False)
    print("\nAll GBDT resource profiles saved.")


if __name__ == "__main__":
    main()

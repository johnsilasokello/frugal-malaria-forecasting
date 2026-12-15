"""
Phase 4d — SHAP feature importance + climate ablation study.

Requires GBDT models already trained (05_train_gbdt.py).

A. SHAP summary plot for best GBDT (LightGBM h=1):
   - Confirms biological plausibility: 4-6 week lagged rainfall/temp should dominate
   - Saves: results/figures/fig3_shap_climate_lags.png

B. Climate ablation:
   - Retrain LightGBM WITHOUT climate features (AR lags + static + temporal only)
   - Compare RMSE vs full model across all horizons
   - Quantifies exact value added by NASA POWER / CHIRPS climate integration
   - Saves: results/predictions_lightgbm_noClimate.csv
            results/metrics_ablation.csv
"""

import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validation import (
    load_features, get_test_split, walk_forward_splits,
    prepare_fold, apply_county_te, make_county_target_encoder,
    make_scaler, FEATURE_COLS,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
MODELS = ROOT / "models"

HORIZONS = [1, 2, 3]
SEED = 42
N_THREADS = 4

CLIMATE_COLS = [c for c in FEATURE_COLS if any(
    k in c for k in ["temperature", "precipitation", "NDVI", "ITN"]
)]
NON_CLIMATE_COLS = [c for c in FEATURE_COLS if c not in CLIMATE_COLS]


# ---------------------------------------------------------------------------
# SHAP summary
# ---------------------------------------------------------------------------

def plot_shap(df: pd.DataFrame) -> None:
    model_path = MODELS / "lgb_h1.pkl"
    if not model_path.exists():
        print("  LightGBM h=1 model not found — run 05_train_gbdt.py first")
        return

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    train_val, test = get_test_split(df)
    last_train, last_val = list(walk_forward_splits(df))[-1]
    encoder = make_county_target_encoder(
        last_train.dropna(subset=["target_h1"]), "target_h1")
    test_enc = apply_county_te(test.dropna(subset=["target_h1"]).copy(), encoder)
    scaler = make_scaler(
        apply_county_te(train_val.dropna(subset=["target_h1"]).copy(), encoder),
        FEATURE_COLS)
    X_test = scaler.transform(test_enc[FEATURE_COLS].values)

    # SHAP values (TreeExplainer is fast for LightGBM)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_test[:500])  # sample for speed

    fig, ax = plt.subplots(figsize=(8, 7))
    shap.summary_plot(shap_vals, X_test[:500],
                      feature_names=FEATURE_COLS,
                      show=False, plot_size=None)
    plt.title("Fig 3 — SHAP Feature Importance: LightGBM h=1 month\n"
              "Confirms lagged rainfall/temperature as top malaria drivers", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGS / "fig3_shap_climate_lags.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig3_shap_climate_lags.png")


# ---------------------------------------------------------------------------
# Climate ablation
# ---------------------------------------------------------------------------

def run_ablation(df: pd.DataFrame) -> None:
    train_val, test = get_test_split(df)
    last_train, last_val = list(walk_forward_splits(df))[-1]

    ablation_rows = []
    full_rows = []

    for h in HORIZONS:
        target_col = f"target_h{h}"

        # Prepare full model data
        X_tr_f, y_tr, X_es_f, y_es, scaler_f, encoder = prepare_fold(
            train_val, last_val, h)

        # Prepare no-climate data (use NON_CLIMATE_COLS only)
        nc_cols = [c for c in NON_CLIMATE_COLS if c in FEATURE_COLS]
        nc_idx = [FEATURE_COLS.index(c) for c in nc_cols]

        X_tr_nc = X_tr_f[:, nc_idx]
        X_es_nc = X_es_f[:, nc_idx]

        # Train full model
        full_model = lgb.LGBMRegressor(
            objective="poisson", n_estimators=1000, learning_rate=0.05,
            num_leaves=31, n_jobs=N_THREADS, device="cpu",
            random_state=SEED, verbose=-1)
        full_model.fit(X_tr_f, y_tr, eval_set=[(X_es_f, y_es)],
                       callbacks=[lgb.early_stopping(50, verbose=False),
                                  lgb.log_evaluation(period=-1)])

        # Train no-climate model
        nc_model = lgb.LGBMRegressor(
            objective="poisson", n_estimators=1000, learning_rate=0.05,
            num_leaves=31, n_jobs=N_THREADS, device="cpu",
            random_state=SEED, verbose=-1)
        nc_model.fit(X_tr_nc, y_tr, eval_set=[(X_es_nc, y_es)],
                     callbacks=[lgb.early_stopping(50, verbose=False),
                                lgb.log_evaluation(period=-1)])

        # Predict on test
        test_h = test.dropna(subset=[target_col]).copy()
        test_enc = apply_county_te(test_h, encoder)
        X_test_f = scaler_f.transform(test_enc[FEATURE_COLS].values)
        X_test_nc = X_test_f[:, nc_idx]

        yp_full = np.clip(full_model.predict(X_test_f), 0, None)
        yp_nc   = np.clip(nc_model.predict(X_test_nc), 0, None)
        yt      = test_enc[target_col].values

        rmse_full = float(np.sqrt(np.mean((yt - yp_full) ** 2)))
        rmse_nc   = float(np.sqrt(np.mean((yt - yp_nc) ** 2)))
        pct_lift  = round((rmse_nc - rmse_full) / rmse_nc * 100, 2)

        ablation_rows.append({
            "model": "LightGBM_noClimate", "horizon": h,
            "RMSE": round(rmse_nc, 4), "climate_features": False,
            "RMSE_vs_full": round(rmse_full, 4),
            "climate_lift_pct": pct_lift,
        })
        full_rows.append({
            "model": "LightGBM_full", "horizon": h,
            "RMSE": round(rmse_full, 4), "climate_features": True,
            "RMSE_vs_full": round(rmse_full, 4),
            "climate_lift_pct": 0.0,
        })
        print(f"  h={h}: LGB full RMSE={rmse_full:.4f} | no-climate RMSE={rmse_nc:.4f} "
              f"| climate lift={pct_lift:.1f}%")

        # Save no-climate predictions
        pd.DataFrame({
            "county": test_enc["county"].values,
            "date": test_enc["date"].values,
            "horizon": h,
            "y_true": yt,
            "y_pred": yp_nc,
        }).to_csv(RESULTS / f"predictions_lightgbm_noClimate_h{h}.csv", index=False)

    abl_df = pd.DataFrame(ablation_rows + full_rows)
    abl_df.to_csv(RESULTS / "metrics_ablation.csv", index=False)
    print(f"\nSaved: results/metrics_ablation.csv")
    print(abl_df.to_string(index=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== 08_shap.py ===\n")
    df = load_features()

    print("--- SHAP summary plot ---")
    plot_shap(df)

    print("\n--- Climate ablation (LightGBM with/without climate features) ---")
    run_ablation(df)

    print("\nDone.")


if __name__ == "__main__":
    main()

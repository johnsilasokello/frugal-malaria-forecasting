# Agent Reproduction Guide — frugal-malaria-forecasting

> This file is written for an AI coding agent (e.g. Claude Code, Codex, Aider).
> Follow each step in order. Verify every checkpoint before proceeding.
> All commands are PowerShell (Windows) or Bash (Linux/Mac) — adapt as needed.

---

## Context

This pipeline benchmarks LightGBM / XGBoost / CatBoost (GBDT) vs LSTM / TCN / Transformer (DL)
for sub-national malaria incidence forecasting across 47 Kenya counties (2015-2025).
Target: reproduce all numbers in `results/metrics_summary.csv` and all figures in `results/figures/`.

**Expected total runtime:** ~45-60 min CPU (DL training dominates). No GPU needed.
**Minimum hardware:** 4-core CPU, 2 GB RAM, 500 MB disk.
**OS tested:** Windows 11, Ubuntu 22.04.

---

## Step 0 — Clone and environment setup

```bash
git clone https://github.com/johnsilasokello/frugal-malaria-forecasting.git
cd frugal-malaria-forecasting
pip install -r requirements.txt
```

**Verify:**
```python
import lightgbm, xgboost, catboost, torch, shap, statsmodels
print("All imports OK")
```
If any import fails, install individually: `pip install <package>`.

---

## Step 1 — Download data

Download `malaria_kenya.xlsx` from Zenodo:

```python
import requests, pathlib
url = "https://zenodo.org/api/records/20051237/files/malaria_kenya.xlsx/content"
pathlib.Path("data/raw").mkdir(parents=True, exist_ok=True)
r = requests.get(url, timeout=120)
with open("data/raw/malaria_kenya.xlsx", "wb") as f:
    f.write(r.content)
print(f"Downloaded: {len(r.content):,} bytes")
```

**Checkpoint:** File size must be ~1,072,714 bytes. If download fails, go to
https://doi.org/10.5281/zenodo.20051237 and download manually.

**DO NOT** use the pre-computed `*_lag1` / `*_lag2` columns in the xlsx.
They are dropped in Step 2 — this is intentional (leakage prevention).

---

## Step 2 — Data ingestion

```bash
python src/01_data_ingestion.py
```

**Expected output:**
```
Shape: (6110, 22)
Counties: 47
Missing values: 0
Target range: 1.635 -- 51.993
Saved: data/processed/kenya_malaria_base.csv
```

**Checkpoint:** `data/processed/kenya_malaria_base.csv` exists, 6110 rows.
If county count != 47 or missing values > 0, the xlsx downloaded incorrectly — re-download.

---

## Step 3 — Feature engineering

```bash
python src/02_preprocessing.py
```

**Expected output:**
```
Features shape: (5499, 40+)
Feature columns: 34
Targets: target_h1, target_h2, target_h3
Saved: data/processed/kenya_malaria_features.csv
```

**Checkpoint:** 5499 rows (dropped 611 lag-incomplete rows). 34 feature columns.
Key columns must exist: `incidence_lag1`, `precipitation_lag2`, `month_sin`, `county_id`, `target_h1`.

---

## Step 4 — Validation framework (smoke test)

```bash
python src/03_validation.py
```

**Expected output:**
```
Test cutoff: 2023-11-01
Test months: 24
Walk-forward folds: 5
  Fold 1: train=24mo, val=12mo
  Fold 5: train=76mo, val=12mo
```

**Checkpoint:** Test cutoff = 2023-11-01 exactly. 5 folds. No errors.
If test cutoff differs, the date range of the dataset has changed — verify Step 1.

---

## Step 5 — Baseline models

```bash
python src/04_train_baselines.py
```

**Expected output (approximate):**
```
Naive h=1 RMSE: 4.476
SeasonalNaive h=1 RMSE: 4.187
SARIMAX h=1 RMSE: 4.525
Saved: results/predictions_naive.csv
Saved: results/predictions_seasonal_naive.csv
Saved: results/predictions_sarimax.csv
```

**Runtime:** ~5-10 min (SARIMAX fits 47 county models).

**Checkpoint:** SeasonalNaive RMSE must be LOWER than SARIMAX. If SARIMAX is better,
the exog lag columns may be leaking future information — re-check Step 3.

**Known issue:** SARIMAX may print convergence warnings for sparse counties. These are
expected and handled by fallback to SeasonalNaive for failed fits.

---

## Step 6 — GBDT training

```bash
python src/05_train_gbdt.py
```

**Expected output:**
```
LightGBM h=1 RMSE: ~3.11
XGBoost  h=1 RMSE: ~3.17
CatBoost h=1 RMSE: ~3.13
LightGBM train time: ~2s
Saved: models/lgb_h1.pkl, lgb_h2.pkl, lgb_h3.pkl
Saved: models/xgb_h1.pkl, xgb_h2.pkl, xgb_h3.pkl
Saved: models/cat_h1.cbm, cat_h2.cbm, cat_h3.cbm
```

**Runtime:** ~25-30 seconds total.

**Checkpoint:** All 9 model files exist in `models/`. LightGBM h=1 RMSE < 3.5.
If RMSE > 4.0, county target encoding may not be fitted correctly — check `validation.py` import.

**Known issue:** LightGBM prints deprecation warning about `eval_set`. This is cosmetic only.

---

## Step 7 — Deep learning training

```bash
python src/06_train_dl.py
```

**Expected output:**
```
PyTorch X.X | Train device: cpu
LSTM   h=1 RMSE: ~3.38  train: ~62s
TCN    h=1 RMSE: ~3.17  train: ~74s
Transformer h=1 RMSE: ~3.12  train: ~149s
Saved: models/lstm_h{1,2,3}.pt
Saved: models/tcn_h{1,2,3}.pt
Saved: models/transformer_h{1,2,3}.pt
Saved: results/dl_convergence_log.txt
```

**Runtime:** ~40-50 min on 4-core CPU. On GPU, ~3-5 min.

**Checkpoint:** All 9 `.pt` files exist. `dl_convergence_log.txt` should show no
"DID NOT CONVERGE" entries. If Transformer h=1 RMSE > 3.5, increase max_epochs to 150.

**GPU acceleration (optional):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```
Script auto-detects CUDA. No code change needed.

---

## Step 8 — Evaluation

```bash
python src/07_evaluate.py
```

**Expected output:**
```
Loaded: ['Naive', 'SeasonalNaive', 'SARIMAX', 'LightGBM', 'XGBoost', 'CatBoost',
         'LSTM', 'TCN', 'Transformer']
Saved: results/metrics_summary.csv
Saved: results/resource_profile.csv
Saved: results/figures/fig1_forecast_trajectories.png
Saved: results/figures/fig2_accuracy_vs_cost_pareto.png
```

**Checkpoint — key numbers to verify:**

| Check | Expected | Tolerance |
|-------|----------|-----------|
| LightGBM h=1 RMSE | 3.114 | +/- 0.05 |
| CatBoost h=3 RMSE | 3.117 | +/- 0.05 |
| Transformer h=3 RMSE | 3.409 | +/- 0.10 |
| DM p-value h=3 | < 0.001 | must be significant |
| SeasonalNaive h=1 RMSE | 4.187 | +/- 0.05 |

**If DM p-values are all NaN:** DL predictions not loaded — verify Step 7 completed.
**If GBDT RMSE matches DL exactly:** County TE leaking — re-check `prepare_fold()` in `validation.py`.

---

## Step 9 — SHAP and climate ablation

```bash
python src/08_shap.py
```

**Expected output:**
```
SHAP values computed (500 samples)
Top feature: precipitation_lag2 or incidence_lag1
Climate ablation h=1: ~+8% RMSE
Climate ablation h=3: ~+11% RMSE
Saved: results/figures/fig3_shap_climate_lags.png
Saved: results/metrics_ablation.csv
```

**Runtime:** ~2-5 min.

**Checkpoint:** `fig3_shap_climate_lags.png` exists and is non-zero bytes.
Top 3 SHAP features should include at least one climate lag (precipitation or temperature).
If top features are only AR lags, climate features were not engineered correctly in Step 3.

---

## Final verification

Run this after all steps to confirm full reproduction:

```python
import pandas as pd

metrics = pd.read_csv("results/metrics_summary.csv")
ablation = pd.read_csv("results/metrics_ablation.csv")

checks = [
    ("LightGBM h=1 RMSE < 3.20",
     metrics.query("Model=='LightGBM' and Horizon==1")["RMSE"].values[0] < 3.20),
    ("CatBoost h=3 RMSE < 3.20",
     metrics.query("Model=='CatBoost' and Horizon==3")["RMSE"].values[0] < 3.20),
    ("Transformer h=3 RMSE > CatBoost h=3",
     metrics.query("Model=='Transformer' and Horizon==3")["RMSE"].values[0] >
     metrics.query("Model=='CatBoost' and Horizon==3")["RMSE"].values[0]),
    ("GBDT beats baseline at h=1",
     metrics.query("Model=='LightGBM' and Horizon==1")["RMSE"].values[0] <
     metrics.query("Model=='SeasonalNaive' and Horizon==1")["RMSE"].values[0]),
    ("Climate ablation h=3 > 10%",
     ablation.query("model=='LightGBM_noClimate' and horizon==3")["RMSE_vs_full"].values[0] /
     ablation.query("model=='LightGBM_full' and horizon==3")["RMSE_vs_full"].values[0] - 1 > 0.10),
]

for desc, passed in checks:
    print(f"{'PASS' if passed else 'FAIL'}  {desc}")
```

**All 5 checks must pass for successful reproduction.**

---

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError: validation` | `sys.path` not set | Run from repo root; check `src/validation.py` exists |
| `KeyError: county_te` | TE not fitted | Ensure `prepare_fold()` called before `predict()` |
| SARIMAX empty predictions | NaN in exog | `dropna(subset=EXOG_COLS)` before fit — already in script |
| DL loss NaN after epoch 1 | lr too high | Reduce Adam lr from 1e-3 to 3e-4 |
| `UnicodeEncodeError` on Windows | cp1252 terminal | Set `PYTHONIOENCODING=utf-8` before running |
| All DM p-values NaN | DL CSVs missing | Re-run Step 7 |

---

## What was built by an AI agent

This pipeline was designed and implemented collaboratively using **Claude Sonnet 4.6** (Anthropic)
via Claude Code CLI. The agent:
- Searched and evaluated 12 candidate datasets
- Wrote all 8 pipeline scripts
- Debugged 7 runtime errors (SARIMAX empty predictions, Unicode encoding, module import path)
- Ran all training jobs as background tasks
- Interpreted results and wrote the full conference paper

The research question, domain framing (frugal AI, EAC context), and all scientific decisions
were made by the human researcher. The agent served as implementation partner.

**Reproduce the agent workflow:**
```bash
# Install Claude Code
npm install -g @anthropic-ai/claude-code

# From the repo root, an agent can re-run the full pipeline with:
claude "run all scripts in order from 01 to 08, fix any errors, verify results match AGENT_REPRODUCTION_GUIDE.md checkpoints"
```

---

## File manifest (expected after full run)

```
results/
  predictions_naive.csv
  predictions_seasonal_naive.csv
  predictions_sarimax.csv
  predictions_lightgbm.csv
  predictions_xgboost.csv
  predictions_catboost.csv
  predictions_lstm.csv
  predictions_tcn.csv
  predictions_transformer.csv
  predictions_lightgbm_noClimate_h1.csv
  predictions_lightgbm_noClimate_h2.csv
  predictions_lightgbm_noClimate_h3.csv
  metrics_summary.csv
  metrics_ablation.csv
  resource_profile.csv
  dl_convergence_log.txt
  figures/
    fig1_forecast_trajectories.png
    fig2_accuracy_vs_cost_pareto.png
    fig3_shap_climate_lags.png
```

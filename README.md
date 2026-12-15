# frugal-malaria-forecasting

> **Do lightweight gradient-boosted trees match deep learning for climate-driven malaria forecasting in East Africa — at a fraction of the compute cost?**

Submitted to the **11th East African Health and Scientific Conference (EAHSC), Track 1: Digital Health & AI** | Deadline: 15 Jan 2027

---

## Motivation

District health offices across the East African Community (EAC) run on standard laptops with no cloud GPU access. Deep learning outbreak forecasting models require expensive infrastructure most national programmes cannot sustain. This study asks: can CPU-native gradient-boosted trees (LightGBM, XGBoost, CatBoost) match or exceed LSTM/TCN/Transformer accuracy on sub-national malaria surveillance data, while fitting on a district laptop in seconds?

## Study design

| Component | Choice |
|-----------|--------|
| Data | 47 Kenya counties, monthly incidence/1000, 2015-2025, Zenodo DOI [10.5281/zenodo.20051237](https://doi.org/10.5281/zenodo.20051237) |
| Target | `incidence_per_1000`, horizons h = 1, 2, 3 months ahead |
| Climate | ERA5 temperature, CHIRPS precipitation, MODIS NDVI, ITN coverage -- lagged 1-4 months |
| Validation | Expanding walk-forward CV (5 folds) + 24-month prospective hold-out |
| Objective | Poisson (count-like incidence rate) |

## Pipeline

```
src/
+-- 01_data_ingestion.py      # load, validate, EDA
+-- 02_preprocessing.py       # lag features, rolling stats, multi-horizon targets
+-- 03_validation.py          # walk-forward splitter, fold generator
+-- 04_train_baselines.py     # Naive, SeasonalNaive, SARIMAX
+-- 05_train_gbdt.py          # LightGBM, XGBoost, CatBoost
+-- 06_train_dl.py            # LSTM, TCN, Transformer
+-- 07_evaluate.py            # metrics, Diebold-Mariano tests, figures
+-- 08_shap.py                # SHAP interpretability + climate ablation
```

## Status

| Step | Status |
|------|--------|
| Project scaffold | done |
| Data acquisition | done -- Kenya 47 counties, 2015-2025, Zenodo |
| Ingestion & EDA | done -- 6,110 rows x 22 cols, 0% missing, 47 counties validated |
| Feature engineering | done -- 34 features, 5,499 rows after lag trimming |
| Validation framework | done -- 5-fold expanding walk-forward, 24-month prospective hold-out |
| Baseline models | done -- see results below |
| GBDT training | done -- LightGBM / XGBoost / CatBoost, Poisson objective, CPU |
| Deep learning training | done -- LSTM / TCN / Transformer, Poisson NLL, CPU parity |
| Evaluation & figures | done -- Diebold-Mariano tests, outbreak F1, Pareto figure |
| SHAP & ablation | done -- climate features add 8-12% RMSE, biologically plausible SHAP |
| Paper | pending |

## Baseline results (prospective test, Dec 2023 - Nov 2025)

| Model | h=1 RMSE | h=1 sMAPE | h=3 RMSE | h=3 F1 |
|-------|----------|-----------|----------|--------|
| Naive | 4.476 | 36.7% | 5.822 | 0.052 |
| Seasonal Naive | 4.187 | 33.9% | 4.300 | 0.430 |
| SARIMAX | 4.525 | 38.8% | 4.614 | 0.305 |

## GBDT results

| Model | h=1 RMSE | h=1 sMAPE | h=3 RMSE | h=3 F1 | Train time (s) |
|-------|----------|-----------|----------|--------|---------------|
| LightGBM | 3.114 | 25.5% | 3.178 | 0.530 | 2.17 |
| XGBoost | 3.168 | 26.1% | 3.283 | 0.546 | 6.05 |
| CatBoost | 3.127 | 26.1% | 3.117 | 0.536 | 8.02 |

## Deep learning results

| Model | h=1 RMSE | h=1 sMAPE | h=3 RMSE | h=3 F1 | Train time (s) |
|-------|----------|-----------|----------|--------|---------------|
| LSTM | 3.384 | 27.9% | 3.703 | 0.540 | 62.4 |
| TCN | 3.173 | 27.1% | 3.614 | 0.476 | 74.0 |
| Transformer | 3.117 | 28.1% | 3.409 | 0.469 | 148.5 |

## Full evaluation -- Diebold-Mariano tests

| Horizon | Best GBDT | RMSE | Best DL | RMSE | Improvement | DM p-value |
|---------|-----------|------|---------|------|-------------|------------|
| h = 1 | LightGBM | 3.114 | Transformer | 3.117 | tied | 0.0003 |
| h = 2 | CatBoost | 3.107 | Transformer | 3.261 | +4.7% | 0.011 |
| h = 3 | CatBoost | 3.117 | Transformer | 3.409 | +8.6% | <0.0001 |

## Climate ablation

| Horizon | Full model RMSE | No-climate RMSE | Climate lift |
|---------|----------------|-----------------|-------------|
| h = 1 | 3.114 | 3.386 | +8.0% |
| h = 2 | 3.144 | 3.439 | +9.4% |
| h = 3 | 3.178 | 3.549 | +11.7% |

Climate value grows with horizon -- consistent with Plasmodium falciparum vector biology (precipitation lag 2-3 months dominates SHAP).

Figures: `results/figures/`
- `fig1_forecast_trajectories.png` -- h=1,2,3 forecasts vs actuals (Homa Bay county)
- `fig2_accuracy_vs_cost_pareto.png` -- RMSE vs training time, all models
- `fig3_shap_climate_lags.png` -- SHAP beeswarm (top features: precipitation_lag2, temperature_lag2)

## Setup

```bash
pip install -r requirements.txt
python src/01_data_ingestion.py    # download data from Zenodo first
python src/02_preprocessing.py
python src/03_validation.py
python src/04_train_baselines.py
python src/05_train_gbdt.py
python src/06_train_dl.py
python src/07_evaluate.py
python src/08_shap.py
```

**Minimum hardware:** 4-core CPU, 500 MB RAM, no GPU required.

## Data

Raw data not versioned (CC BY 4.0, Zenodo DOI above). Download and place at `data/raw/malaria_kenya.xlsx`. See `data/raw/README_provenance.md` for full provenance and gate verification.

## License

Code: MIT. Data: CC BY 4.0 (cite Wanyonyi, 2026, Zenodo DOI 10.5281/zenodo.20051237).

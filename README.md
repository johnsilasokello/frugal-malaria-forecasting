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
| Baseline models | done |
| GBDT training | done -- LightGBM / XGBoost / CatBoost, Poisson objective, CPU |
| Deep learning training | done -- LSTM / TCN / Transformer, Poisson NLL, CPU parity |
| Evaluation & figures | done -- Diebold-Mariano tests, outbreak F1, Pareto figure |
| SHAP & ablation | done -- climate features add 8-12% RMSE, biologically plausible SHAP |
| Paper | done -- submitted to EAHSC 2027 Track 1 |

## Key results

### Diebold-Mariano tests (best GBDT vs best DL per horizon)

| Horizon | Best GBDT | RMSE | Best DL | RMSE | Improvement | DM p-value |
|---------|-----------|------|---------|------|-------------|------------|
| h = 1 | LightGBM | 3.114 | Transformer | 3.117 | tied | 0.0003 |
| h = 2 | CatBoost | 3.107 | Transformer | 3.261 | +4.7% | 0.011 |
| h = 3 | CatBoost | 3.117 | Transformer | 3.409 | +8.6% | <0.0001 |

### Compute profile (h=1 model)

| Model | Train time (s) | Inference (ms) | Peak RAM (MB) | Model size (MB) |
|-------|---------------|----------------|---------------|----------------|
| LightGBM | 2.17 | 0.028 | 6.8 | 3.37 |
| XGBoost | 6.05 | 0.012 | 13.7 | 3.85 |
| CatBoost | 8.02 | 0.002 | 17.5 | 1.11 |
| LSTM | 62.4 | 0.029 | 105.3 | 0.23 |
| TCN | 74.0 | 0.029 | 9.6 | 0.13 |
| Transformer | 148.5 | 0.040 | 1.9 | 0.27 |

### Climate ablation (LightGBM)

Removing climate features: +8.0% RMSE at h=1, +9.4% at h=2, +11.7% at h=3.

### Figures

- `results/figures/fig1_forecast_trajectories.png` -- h=1,2,3 forecasts vs actuals (Homa Bay county)
- `results/figures/fig2_accuracy_vs_cost_pareto.png` -- RMSE vs training time, all models
- `results/figures/fig3_shap_climate_lags.png` -- SHAP beeswarm (top: precipitation_lag2, temperature_lag2)

## Reproducibility

```bash
pip install -r requirements.txt
# Download malaria_kenya.xlsx from https://doi.org/10.5281/zenodo.20051237
# Place at data/raw/malaria_kenya.xlsx
python src/01_data_ingestion.py
python src/02_preprocessing.py
python src/03_validation.py
python src/04_train_baselines.py
python src/05_train_gbdt.py
python src/06_train_dl.py     # ~40 min CPU; ~5 min GPU
python src/07_evaluate.py
python src/08_shap.py
```

All results seeded (seed=42). Minimum hardware: 4-core CPU, 500 MB RAM. No GPU required.

## Paper

Full manuscript: [paper/EAHSC_2027_Full_Paper.md](paper/EAHSC_2027_Full_Paper.md)
Submission abstract: [abstract/EAHSC_Abstract.md](abstract/EAHSC_Abstract.md)

## Citation

```
Okello JS. Frugal AI for Epidemic Preparedness: Gradient-Boosted Trees Match or Exceed
Deep Learning for Climate-Driven Malaria Forecasting in Kenya at a Fraction of Compute Cost.
11th East African Health and Scientific Conference (EAHSC), 2027.
```

Data: Wanyonyi (2026), Zenodo DOI [10.5281/zenodo.20051237](https://doi.org/10.5281/zenodo.20051237), CC BY 4.0.

## License

Code: MIT. Data: CC BY 4.0 (cite Wanyonyi, 2026).

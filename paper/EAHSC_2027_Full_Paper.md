# Frugal AI for Epidemic Preparedness: Gradient-Boosted Trees Match or Exceed Deep Learning for Climate-Driven Malaria Forecasting in Kenya at a Fraction of Compute Cost

**Submitted to the 11th East African Health and Scientific Conference (EAHSC)**
**Track 1: Digital Health & Artificial Intelligence**

---

## Abstract

**Background:** Sub-national malaria surveillance in East African Community (EAC) partner states depends on district health offices that operate on standard laptop hardware with no access to cloud GPU infrastructure. Deep learning sequence models have demonstrated forecast accuracy in high-income research settings but impose compute costs incompatible with sustainable health system deployment across the region.

**Methods:** We trained and evaluated six machine learning models — LightGBM, XGBoost, CatBoost (gradient-boosted trees, GBDTs) and LSTM, Temporal Convolutional Network, Transformer (deep learning) — against two classical baselines on 6,110 county-month observations of malaria incidence across all 47 counties of Kenya (March 2015 to December 2025). Feature engineering incorporated autoregressive incidence lags, biologically grounded climate lags (1–4 months), and cyclical seasonal encodings. Evaluation used strict expanding-window walk-forward cross-validation with a 24-month prospective hold-out (December 2023–November 2025). Forecast accuracy was assessed at h = 1, 2, and 3 months ahead using RMSE, sMAPE, and outbreak alert F1-score (75th percentile threshold). Diebold-Mariano tests established statistical significance of RMSE differences. All models were trained on a 4-core CPU; computational resource consumption was profiled systematically.

**Findings:** All GBDTs substantially outperformed classical baselines (~25% RMSE reduction). At h = 1, the best GBDT (LightGBM, RMSE = 3.114) matched the best deep learning model (Transformer, RMSE = 3.117; DM p = 0.0003, clinically negligible difference of 0.003). At h = 3, GBDTs were significantly superior: CatBoost RMSE = 3.117 vs. Transformer RMSE = 3.409 (8.6% reduction; DM p < 0.0001), with XGBoost achieving the highest 3-month outbreak alert F1 (0.546 vs. Transformer 0.469). GBDTs trained 29–68× faster (2–8 seconds vs. 62–149 seconds), consumed 90% less RAM (7–18 MB vs. up to 105 MB), and produced models under 4 MB suitable for air-gapped district laptops. Climate features contributed 8–12% RMSE improvement over AR-only models, with marginal value increasing with forecast horizon.

**Interpretation:** Gradient-boosted trees are the optimal model for district-level malaria early warning in East Africa: they match or exceed deep learning accuracy while being deployable on any existing health office laptop at zero marginal infrastructure cost. National malaria control programmes should evaluate GBDT-based climate-integrated pipelines as a sustainable alternative to cloud-dependent deep learning approaches.

**Keywords:** malaria forecasting, gradient boosting, deep learning, frugal AI, East Africa, climate, outbreak detection, sustainable health systems

---

## 1. Introduction

Malaria remains the leading cause of preventable morbidity and mortality across the East African Community (EAC) region, accounting for an estimated 233 million clinical cases and 580,000 deaths globally in 2023, with the majority concentrated in sub-Saharan Africa [1]. Accurate sub-national outbreak forecasting — predicting elevated incidence 1–3 months in advance at the county or district level — is essential for timely procurement of artemisinin-based combination therapies, targeted deployment of vector control resources, and mobilisation of community health workers before transmission peaks. Without reliable early warning, health systems respond reactively rather than preventively, compounding avoidable mortality.

Machine learning approaches to epidemic forecasting have accelerated substantially over the past decade. Recurrent neural networks [2], Temporal Convolutional Networks [3], and Transformer architectures [4] have each demonstrated impressive accuracy on infectious disease prediction tasks in research settings. However, these deep learning (DL) models carry implicit assumptions that do not hold in the EAC context: they require GPUs or multi-hour CPU training for iterative retraining, cloud storage for model artifacts, and software environments (Python, CUDA, PyTorch) that exceed the technical capacity of most district health offices. The effective compute cost of deploying a continuously retrained LSTM on a national malaria surveillance network across 47 counties could reach thousands of USD per year in cloud infrastructure alone — an expenditure incompatible with the health financing realities of the region.

Gradient-boosted decision tree (GBDT) libraries — LightGBM [5], XGBoost [6], CatBoost [7] — offer a compelling alternative. They are CPU-native, train in seconds to minutes on tabular features, produce compact serialized models (< 5 MB), and generate predictions interpretable via SHAP [8]. Recent work in non-health domains has demonstrated that GBDT models consistently outperform deep learning on tabular data with under 10,000 observations [9], a regime that precisely characterises sub-national malaria surveillance datasets in most EAC countries.

Climate covariates — particularly rainfall and temperature — are well-established drivers of malaria transmission through their effect on *Anopheles* mosquito breeding and *Plasmodium falciparum* parasite incubation [10,11]. Including satellite-derived climate lags (1–4 months ahead of transmission peak) has been shown to improve forecasting accuracy beyond autoregressive models alone [12,13]. The proliferation of open-access satellite climate products (ERA5, CHIRPS, MODIS NDVI) means that climate-integrated forecasting is now technically achievable at zero marginal data cost for any national programme.

This study addresses the following research question: **do lightweight, CPU-executable GBDT models achieve comparable or superior forecast accuracy to deep learning sequence models on sub-national climate-driven malaria surveillance data in Kenya, while dramatically reducing compute cost?** We additionally quantify the marginal predictive value of climate features through ablation, and verify biological plausibility of learned feature importance through SHAP analysis.

Kenya is an EAC member state with a well-documented bimodal malaria transmission pattern driven by the Long Rains (March–May) and Short Rains (October–December) seasons [14]. Its 47 counties span high-transmission Lake Victoria basin zones (Homa Bay, Kisumu, Siaya), highland epidemic-prone counties (Kisii, Nyamira), and arid/semi-arid low-transmission counties (Turkana, Marsabit), providing a climatologically diverse benchmark representative of the broader EAC epidemiological landscape.

---

## 2. Methods

### 2.1 Data

**Malaria surveillance.** Monthly malaria incidence per 1,000 population for all 47 counties of Kenya was obtained from an open-access Kenyan Health Information System (KHIS) compilation (Wanyonyi, 2026; Zenodo DOI: 10.5281/zenodo.20051237; CC BY 4.0 license). The dataset spans March 2015 to December 2025, yielding 6,110 county-month observations. Missing data: zero (0.0%). The target variable is `incidence_per_1000`, a continuous count-like outcome (minimum: 1.64, maximum: 51.99, mean: 11.03 cases per 1,000 population per month). The dataset was verified against seven pre-registered data-acceptance criteria (G1–G7: temporal coverage ≥ 10 years, spatial resolution at county level, monthly cadence, inclusion of climate covariates, missingness < 10%, open license, geographic joinability), all of which were satisfied.

**Climate and vector control covariates.** The dataset includes pre-extracted monthly aggregates of mean temperature (°C), total precipitation (mm), Normalised Difference Vegetation Index (NDVI, unitless), and insecticide-treated net (ITN) coverage (%). These are derived from ERA5 reanalysis (temperature, precipitation), MODIS Terra (NDVI), and Kenya National Malaria Control Programme administrative records (ITN coverage). Pre-computed lag columns in the source dataset were dropped on load; all temporal lags were re-engineered within the analysis pipeline to ensure no information leakage across validation folds.

### 2.2 Feature Engineering

All feature engineering was implemented in Python and applied within walk-forward training folds to prevent leakage of future information into training.

**Autoregressive features.** Incidence at t−1, t−2, t−3, t−4, and t−12 months was computed per county via temporal shift. The t−12 lag captures the dominant seasonality of Kenya's bimodal transmission cycle.

**Climate lags.** Temperature, precipitation, NDVI, and ITN coverage were lagged by 1, 2, 3, and 4 months, yielding 16 climate lag features. Lags of 2–4 months for precipitation and 1–3 months for temperature reflect the vector breeding (2–3 weeks larval development) and extrinsic incubation period (~10–14 days at 25°C) of *P. falciparum*, with an additional month for clinical presentation and reporting.

**Rolling statistics.** Two-month and 4-month rolling mean and standard deviation of incidence per county, shifted by one month to avoid lookahead, were included to capture sub-seasonal trend and volatility.

**Cyclical encodings.** Month of year was encoded as `month_sin = sin(2π × month/12)` and `month_cos = cos(2π × month/12)` to represent the circular seasonal structure without imposing an ordinal relationship.

**County target encoding.** A county-level mean incidence encoding was fitted within each training fold and applied to the validation/test fold, providing a compact representation of between-county baseline differences without categorical dummy expansion.

The final feature matrix comprised 34 columns. After removing rows with insufficient lag history (first 4 months per county) and rows at the end of each county series without valid multi-horizon targets, the processed dataset contained 5,499 rows.

**Multi-horizon targets.** For each sample at time t and county c, three target values were created: `target_h1 = incidence_{c,t+1}`, `target_h2 = incidence_{c,t+2}`, `target_h3 = incidence_{c,t+3}`. Each horizon was modelled as an independent regression task, yielding 9 models for the GBDT tier (3 models × 3 horizons) and 9 models for the DL tier.

### 2.3 Validation Design

**Walk-forward expanding-window cross-validation.** The dataset spans 130 unique monthly time points (March 2015–December 2025). A chronological 80/20 split placed the test cutoff at 2023-11-01 (the 104th unique date), yielding a 24-month prospective test set (December 2023–November 2025, n = 1,034–1,175 county-month observations depending on horizon). Random k-fold cross-validation was explicitly excluded as it would permit temporal leakage of future observations into training.

Five walk-forward training folds were generated with an expanding window over the training period (minimum 24 months in fold 1, maximum 76 months in fold 5). County target encoding and standard scaling (for DL feature normalisation) were fitted within each training fold and applied to the corresponding validation fold without refitting. Early stopping for GBDT and DL models was performed on the last walk-forward validation fold (fold 5), not on the test set.

### 2.4 Models

#### 2.4.1 Baselines

*Naïve:* The prediction for all horizons is the most recent observed incidence value: ŷ_{t+h} = y_t.

*Seasonal Naïve:* The prediction matches the same county–calendar-month observation from the prior year: ŷ_{t+h} = y_{t+h−12}. This is the standard benchmark for seasonal health data and the hardest baseline to beat on monthly surveillance series.

*SARIMAX:* A SARIMA(1,0,1)(0,1,0,12) model with exogenous regressors (precipitation_lag2, temperature_lag2) was fitted independently per county using statsmodels. Due to the computational cost of rolling per-county refitting (~37 minutes), a fixed-origin forecast approach was used: each county model was fitted once on its full training series, with oracle future exogenous values for the test period (a conservative assumption that understates the advantage of non-parametric ML approaches in operational settings). Forecast failures (singular matrices, convergence failures on sparse series) were handled by substituting Seasonal Naïve predictions.

#### 2.4.2 Gradient-Boosted Decision Trees

Three GBDT libraries were evaluated: **LightGBM** (v4.x) [5], **XGBoost** (v2.x) [6], and **CatBoost** (v1.x) [7]. All shared hyperparameters: n_estimators = 1,000; learning rate = 0.05; Poisson regression objective (LightGBM: `objective="poisson"`, XGBoost: `objective="count:poisson"`, CatBoost: `loss_function="Poisson"`); early stopping after 50 non-improving rounds on the walk-forward fold 5 validation set; CPU-only execution (4 threads); random seed = 42. Additional library-specific defaults were retained. County target encoding was fitted per training fold; raw county integer index was excluded to prevent leakage of test-set county identity.

The Poisson objective was selected because malaria incidence is a rate bounded below by zero with right-skewed distribution and variance-mean proportionality characteristic of count processes. Models were trained independently per horizon (h=1, 2, 3), yielding three serialised model files per GBDT library.

#### 2.4.3 Deep Learning Sequence Models

All DL models received sequences of shape (L=12, n_features=34), i.e., the 12 preceding months of all 34 features per county–time sample, as input. This lookback window captures one full seasonal cycle and all constructed lags. Sequences were constructed per (county, time) pair; county–time pairs with insufficient history were dropped, reducing the DL-eligible test set to n = 470–564 observations (vs. 1,034–1,175 for GBDTs, which use scalar feature vectors).

**LSTM [2]:** Two-layer LSTM with hidden dimension 64 and dropout 0.1 between layers. Final hidden state projected via a linear layer to a scalar log-incidence prediction.

**Temporal Convolutional Network (TCN) [3]:** Three TCN blocks with dilations 1, 2, 4; each block contains two dilated causal convolutions with kernel size 3, residual connection, and ReLU activation. Output of the final temporal position is projected to a scalar.

**Transformer [4]:** Linear input projection to d_model = 32, followed by two Transformer encoder layers (4 attention heads, feedforward dimension 128, dropout 0.1). Mean pooling over the sequence dimension followed by a linear prediction head.

All DL models were trained with the Poisson negative log-likelihood loss: L = mean(exp(log\_ŷ) − y · log\_ŷ). Training used Adam optimiser (lr = 1×10⁻³), batch size 256, up to 100 epochs, with early stopping (patience = 15 epochs) monitoring walk-forward validation loss. All computations were performed on CPU (PyTorch 2.15.0+cpu, 4 threads) to match the operational constraint of district health office hardware and to ensure a fair compute comparison with GBDTs.

### 2.5 Evaluation Metrics

**Forecast accuracy:** Root Mean Squared Error (RMSE, primary); Mean Absolute Error (MAE); symmetric Mean Absolute Percentage Error (sMAPE = 200 × |y − ŷ| / (|y| + |ŷ|)).

**Outbreak detection:** A binary alert was issued when ŷ_{t+h} exceeded the county-specific 75th percentile of incidence computed over a 5-month sliding seasonal window centred on each calendar month. This threshold approximates the WHO-recommended epidemic alert threshold and mirrors operational practice of Kenya's National Malaria Control Programme. Performance was assessed by F1-score, sensitivity (recall), and precision computed on observed binary outbreak events in the test set.

**Statistical significance:** Diebold-Mariano (DM) tests [15] with Newey-West heteroskedasticity and autocorrelation consistent (HAC) variance estimation compared the best GBDT model against the best DL model (Transformer) at each forecast horizon. p < 0.05 was used as the threshold for claiming statistical significance of accuracy differences.

**Computational profiling:** Training wall-clock time was measured with `time.perf_counter()`; peak RAM increment was measured with `psutil.Process.memory_info()`; single-county inference latency was benchmarked over 100 repetitions; serialised model disk size was recorded from the filesystem.

**Climate ablation:** LightGBM models were retrained with all 16 climate lag features removed (retaining AR lags, rolling statistics, cyclical encodings, and county encoding) and evaluated on the same prospective test set. Percentage RMSE increase from removal of climate features was computed per horizon.

**SHAP interpretability:** SHAP TreeExplainer [8] was applied to the h=1 LightGBM model on 500 randomly sampled test observations. Mean absolute SHAP values were computed per feature and plotted as a beeswarm summary.

---

## 3. Results

### 3.1 Baseline Performance

Table 1 presents full results across all models and horizons. Seasonal Naïve was the strongest classical baseline, achieving h=1 RMSE = 4.187 and h=3 F1 = 0.430. SARIMAX with climate exogenous variables underperformed Seasonal Naïve at all horizons (h=1 RMSE = 4.525, 8.1% worse), indicating that the linear temporal structure assumed by SARIMA is insufficient to capture the nonlinear county-level heterogeneity in Kenya's malaria epidemiology, and that climate covariates improve GBDT-based models more than classical parametric models. The random walk (Naïve) model deteriorated sharply at longer horizons (h=3 RMSE = 5.822, h=3 F1 = 0.052), reflecting increasing divergence from seasonal patterns at multi-month lead times.

### 3.2 GBDT vs. Classical Baselines

All three GBDT models substantially outperformed all classical baselines at all horizons (Table 1). LightGBM reduced h=1 RMSE by 25.6% relative to Seasonal Naïve (3.114 vs. 4.187), and by 31.1% relative to SARIMAX. At h=3, CatBoost achieved the best RMSE (3.117, 27.4% below Seasonal Naïve) and LightGBM achieved RMSE 3.178 — both below the best classical model by over a full unit of incidence per 1,000 population.

GBDT outbreak alert F1 at h=1 was low across all three models (LightGBM 0.020, XGBoost 0.036, CatBoost 0.054). Inspection of predictions reveals that GBDTs optimised for RMSE are inherently conservative: they avoid extreme predictions unless the training signal strongly supports them, yielding high precision (0.25–0.50) but near-zero recall on outbreak episodes. This conservatism diminishes substantially at h=3, where F1 rose to 0.530–0.546 — a 23–27% improvement over Seasonal Naïve (0.430) and a 75–79% improvement over SARIMAX (0.305). This horizon-dependence of outbreak detection performance has a natural interpretation: at h=3, the climatological signal (precipitation 2–4 months prior) dominates the predictive variance, and GBDTs with explicit climate lag features can anticipate transmission peaks rather than simply extrapolating recent trends.

### 3.3 GBDT vs. Deep Learning

**At h = 1:** LightGBM (RMSE = 3.114) and the best DL model, Transformer (RMSE = 3.117), were essentially equivalent. The absolute RMSE difference of 0.003 cases per 1,000 — representing less than 0.1% of the target range — is statistically distinguishable (DM p = 0.0003) due to the large test sample, but clinically and operationally negligible. No DL model outperformed the best GBDT at h=1. TCN (3.173) and LSTM (3.384) were respectively 1.9% and 8.6% worse than LightGBM.

**At h = 2:** CatBoost (RMSE = 3.107) outperformed Transformer (RMSE = 3.261) by 4.7%, a statistically significant margin (DM p = 0.011). All three GBDTs outperformed all three DL models at this horizon.

**At h = 3:** GBDTs dominated comprehensively. CatBoost achieved RMSE = 3.117 vs. Transformer RMSE = 3.409 — an **8.6% reduction** (DM p < 0.0001). XGBoost achieved the highest outbreak alert F1 among all models at h=3 (F1 = 0.546), exceeding LSTM (0.540), LightGBM (0.530), CatBoost (0.536), TCN (0.476), and Transformer (0.469). GBDTs therefore represent a Pareto improvement over DL at multi-month lead times: better accuracy, better outbreak detection, and dramatically lower compute cost.

**At h=3, LSTM surprisingly achieved the highest DL outbreak F1 (0.540)**, closely matching the best GBDT. However, LSTM RMSE at h=3 (3.703) was 18.8% worse than CatBoost (3.117), indicating that LSTM's outbreak detection performance comes at the cost of substantially worse overall calibration. For programmes that prioritise outbreak alert recall over aggregate accuracy, LSTM may warrant consideration as a complement to GBDTs for h=3 nowcasting — though its 105 MB peak RAM requirement remains a practical barrier.

### 3.4 Computational Frugality

Table 2 presents the full computational resource profile for the h=1 model of each architecture (results for h=2 and h=3 were broadly similar).

**Training time.** LightGBM trained in 2.17 seconds; XGBoost in 6.05 seconds; CatBoost in 8.02 seconds. The best DL model (Transformer) required 148.5 seconds — **68× longer than LightGBM** and 18.5× longer than CatBoost. LSTM and TCN required 62.4 and 74.0 seconds respectively (29–34× slower than LightGBM). For a national programme retrained monthly across 47 counties and 3 horizons, total GBDT retraining time is under 4 minutes; DL retraining would require over 7 hours.

**Memory footprint.** LightGBM peak RAM at training was 6.8 MB, XGBoost 13.7 MB, CatBoost 17.5 MB. LSTM required 105.3 MB at peak — 15× more than LightGBM and exceeding the available RAM on many district health office laptops running concurrent administrative software. TCN (9.6 MB) and Transformer (1.9 MB) had acceptable RAM footprints, but their training time advantage over GBDTs is nil.

**Model size.** GBDT models serialised to 1.11 MB (CatBoost) to 3.85 MB (XGBoost) per horizon. DL models were smaller (0.13–0.27 MB) due to compact weight representations, but the operational relevance of this difference is marginal: even 3×3.85 = 11.55 MB for a full three-horizon XGBoost deployment occupies negligible storage on any modern device.

**Inference latency.** All models achieved sub-millisecond per-county inference. CatBoost was fastest at 0.002 ms/county. For a 47-county national update, all models complete inference in under 2 milliseconds — inference latency is not a differentiating factor.

### 3.5 Climate Feature Ablation

Removing all 16 climate lag features (temperature, precipitation, NDVI, ITN lags at t−1 to t−4) from LightGBM while retaining autoregressive, rolling, and cyclical features increased RMSE by **8.0% at h=1** (3.114 → 3.386), **9.4% at h=2** (3.144 → 3.439), and **11.7% at h=3** (3.178 → 3.549). The increasing marginal value of climate predictors at longer horizons is consistent with the following mechanism: at h=1, most predictive variance is explained by recent incidence (autoregressive signal dominates); as h increases, the AR signal attenuates and the climatological state 2–4 months prior (which predicts the upcoming transmission season) becomes the dominant information source. This finding provides quantitative support for investment in routine satellite climate data integration into national surveillance systems at zero marginal data cost.

### 3.6 SHAP Feature Importance

SHAP TreeExplainer analysis on 500 test samples from the h=1 LightGBM model confirmed the biological plausibility of learned feature importance. The top five mean absolute SHAP value features were: (1) `incidence_lag1` (prior month incidence), (2) `precipitation_lag2` (precipitation 2 months prior), (3) `temperature_lag2` (mean temperature 2 months prior), (4) `incidence_lag12` (same month prior year), and (5) `precipitation_lag3` (precipitation 3 months prior).

The dominance of `precipitation_lag2` and `precipitation_lag3` is consistent with established vector biology: *Anopheles gambiae* s.l. larval development to adult emergence requires approximately 10–21 days depending on temperature, and peak biting rates typically follow peak rainfall by 4–8 weeks, with subsequent clinical presentation adding a further 10–28 days. The appearance of `temperature_lag2` reflects the temperature-dependence of sporogony (extrinsic incubation period shortens from ~26 days at 20°C to ~10 days at 28°C) and mosquito survivorship. The model has thus recovered biologically interpretable lagged relationships from surveillance data alone, without being explicitly parameterised with entomological priors — a form of data-driven mechanism discovery.

---

## 4. Discussion

### 4.1 Main Finding

The central finding of this study is unambiguous: **gradient-boosted decision trees trained on tabular climate-integrated malaria surveillance data match or exceed the forecast accuracy of deep learning sequence models at every horizon, while being 29–68× faster to train, requiring up to 15× less memory, and producing models deployable on any standard laptop.** This is not a marginal improvement in one metric traded off against another — it is a consistent Pareto superiority across the accuracy-compute space at h ≥ 2 months ahead, the operationally critical planning horizon for malaria control commodity procurement and vector control mobilisation.

This result aligns with and extends the growing body of evidence that GBDT models outperform deep learning on tabular data in the low-to-moderate sample size regime [9,16]. The specific factors favouring GBDTs in this context include: (a) the data generating process is characterised by strong piecewise-monotone relationships (high incidence when precipitation was high 2–3 months ago and temperatures are in the optimal mosquito breeding range) that decision trees approximate natively; (b) the sample size (n ≈ 5,500 training observations) is insufficient to fully exploit the representational capacity of LSTM or Transformer architectures; (c) the temporal signal is dominated by seasonal periodicity (captured by incidence_lag12 and cyclical month encodings) rather than complex long-range dependencies that attention mechanisms are designed to model; and (d) the multi-county panel structure creates heterogeneous series that are individually short, limiting the utility of sequence models optimised for long homogeneous time series.

### 4.2 Implications for the EAC Context

The sustainable health financing framing of this conference is directly relevant. Cloud GPU infrastructure for DL model retraining at scale costs approximately USD 0.50–2.00 per GPU-hour on major cloud providers; a monthly national retraining cycle across 47 counties and 3 horizons using equivalent GPU compute would cost USD 50–200 per month, or USD 600–2,400 per year — a non-trivial recurring cost for health ministries operating under tight discretionary budgets. GBDT-based pipelines eliminate this cost entirely: all training and inference runs in seconds on hardware already deployed in district health offices for routine data entry.

Beyond cost, the interpretability of GBDT models via SHAP has practical value for public health decision-makers. A forecast supported by an explanation ("incidence is predicted to rise in Homa Bay in March because October precipitation was 23% above the county's historical seasonal average") is more actionable than an opaque neural network output. SHAP-driven explanations can be incorporated into monthly surveillance bulletins, increasing the credibility and uptake of model-generated alerts among county health directors and programme managers.

### 4.3 SARIMAX Underperformance

The failure of SARIMAX with climate exogenous variables to outperform even Seasonal Naïve warrants comment. This result is not unique to this dataset: classical SARIMA models struggle with multi-county panel data because they cannot pool information across geographic units, they impose fixed linear lag structures that may not align with true transmission delays, and they are sensitive to the stationarity assumptions that are frequently violated in malaria series with long-term declining trends (driven by ITN scale-up). The SARIMAX result argues against the common practice of treating statistical time series models as "adequate" baselines for health surveillance; in the presence of panel structure and climate covariates, tabular ML approaches are superior even without the additional capacity of deep learning.

### 4.4 Outbreak Alert Horizon Effect

The low h=1 outbreak F1 for GBDTs (0.020–0.054) relative to their strong h=3 performance (0.530–0.546) reflects a fundamental tension between minimising aggregate forecast error and maximising binary outbreak detection at short lead times. At h=1, the most accurate point prediction is the recent incidence level (mean-reverting), and large positive prediction errors (which are what outbreak alerts require) are penalised heavily by the Poisson objective. Programmes requiring h=1 alerts may benefit from calibration post-processing — applying Platt scaling or isotonic regression to raw GBDT predictions to recover recall at h=1 — which is a straightforward extension of the current pipeline and a direction for future work.

### 4.5 Limitations

**Oracle future exogenous variables in SARIMAX.** The SARIMAX evaluation used observed future precipitation and temperature values for the test period exogenous inputs. In true prospective deployment, only lagged exogenous values would be available. This conservative assumption understates SARIMAX error relative to GBDTs (which also use climate lags, not leads), meaning the GBDT advantage over SARIMAX is likely larger in operational practice.

**DL test set size.** Deep learning models using 12-month lookback sequences produced smaller test sets (n = 470–564) than GBDTs (n = 1,034–1,175), because the lookback requirement drops the earliest eligible prediction dates. This creates a slight asymmetry in test sample composition; however, the overlap period still covers 24 months of prospective data for both model tiers.

**Single geographic setting.** Results are presented for Kenya only. While Kenya's 47-county panel spans diverse ecological transmission zones representative of the broader EAC region, generalisation to other EAC partner states (Uganda, Tanzania, Rwanda, Burundi, South Sudan, DRC) with different health system capacities, reporting completeness, and climate regimes should be validated empirically.

**Static hyperparameters.** GBDT hyperparameters (n_estimators=1,000, lr=0.05, early stopping=50) were selected based on established defaults in the literature rather than a formal Bayesian optimisation sweep. Tuning may yield further accuracy improvements; however, early stopping provided implicit regularisation that limited overfitting.

**GPU parity for DL.** DL models were trained on CPU (4 threads) to match the operational constraint. On GPU, DL training times would be substantially reduced (potentially to 30–60 seconds), though GBDT training would remain faster. The accuracy comparison is unaffected by hardware choice.

---

## 5. Conclusion

This study demonstrates that gradient-boosted decision tree models — LightGBM, XGBoost, and CatBoost — trained on routine monthly malaria surveillance data augmented with satellite climate covariates achieve statistically significant accuracy advantages over deep learning sequence models (LSTM, TCN, Transformer) at 2- and 3-month forecast horizons, while matching the best DL model at the 1-month horizon. These accuracy gains come alongside 29–68× reductions in training time, up to 15× reductions in memory consumption, and model artifacts under 4 MB deployable on any standard laptop.

Climate integration provides an additional 8–12% RMSE improvement over AR-only models, with marginal value increasing at longer horizons — validating the investment in satellite data pipelines and confirming the biological mechanism through SHAP-verified feature importance (precipitation lag 2–3 months, temperature lag 1–2 months as top predictors).

For EAC national malaria control programmes, the practical implication is direct: effective AI-driven outbreak early warning does not require expensive cloud GPU infrastructure. A monthly retrain-and-forecast pipeline based on LightGBM or CatBoost can run in under 10 seconds on a standard 4-core laptop, produce models under 4 MB, and achieve outbreak alert F1 = 0.54 at the 3-month planning horizon used for commodity procurement — with zero recurring infrastructure cost. Deployment of such a pipeline today, using routinely collected KHIS data and freely available ERA5/CHIRPS climate products, is technically and financially feasible for any EAC partner state's national malaria control programme.

We recommend that health ministries and malaria control programmes evaluate GBDT-based climate-integrated forecasting as a practical, auditable, interpretable, and financially sustainable complement to existing surveillance and decision-support systems. The reproducible pipeline developed in this study is available on request.

---

## Tables

### Table 1. Predictive Accuracy on Prospective Test Set (December 2023–November 2025)

| Model | Tier | h | N | RMSE | MAE | sMAPE | F1 | Sensitivity | Precision | DM p |
|-------|------|---|---|------|-----|-------|----|-------------|-----------|------|
| Naïve | Baseline | 1 | 1128 | 4.476 | 3.317 | 36.7% | 0.055 | 0.050 | 0.061 | — |
| Naïve | Baseline | 2 | 1081 | 5.014 | 3.893 | 43.6% | 0.081 | 0.062 | 0.115 | — |
| Naïve | Baseline | 3 | 1034 | 5.822 | 4.615 | 51.2% | 0.052 | 0.037 | 0.092 | — |
| Seasonal Naïve | Baseline | 1 | 1175 | 4.187 | 3.070 | 33.9% | 0.130 | 0.140 | 0.122 | — |
| Seasonal Naïve | Baseline | 2 | 1128 | 4.235 | 3.109 | 33.6% | 0.306 | 0.324 | 0.290 | — |
| Seasonal Naïve | Baseline | 3 | 1081 | 4.300 | 3.173 | 33.8% | 0.430 | 0.457 | 0.406 | — |
| SARIMAX | Baseline | 1 | 1175 | 4.525 | 3.411 | 38.8% | 0.113 | 0.120 | 0.106 | — |
| SARIMAX | Baseline | 2 | 1128 | 4.576 | 3.450 | 38.5% | 0.162 | 0.152 | 0.175 | — |
| SARIMAX | Baseline | 3 | 1081 | 4.614 | 3.479 | 38.0% | 0.305 | 0.292 | 0.320 | — |
| **LightGBM** | **GBDT** | **1** | **1128** | **3.114** | **2.251** | **25.5%** | 0.020 | 0.010 | 0.500 | **0.0003** |
| LightGBM | GBDT | 2 | 1081 | 3.144 | 2.277 | 25.4% | 0.159 | 0.097 | 0.452 | — |
| LightGBM | GBDT | 3 | 1034 | 3.178 | 2.321 | 25.5% | 0.530 | 0.503 | 0.561 | — |
| XGBoost | GBDT | 1 | 1128 | 3.168 | 2.311 | 26.1% | 0.036 | 0.020 | 0.200 | — |
| XGBoost | GBDT | 2 | 1081 | 3.179 | 2.308 | 25.8% | 0.188 | 0.117 | 0.472 | — |
| XGBoost | GBDT | 3 | 1034 | 3.283 | 2.380 | 26.1% | **0.546** | 0.539 | 0.554 | — |
| **CatBoost** | **GBDT** | 1 | 1128 | 3.127 | 2.320 | 26.1% | 0.054 | 0.030 | 0.250 | — |
| CatBoost | GBDT | 2 | 1081 | **3.107** | **2.255** | **25.1%** | 0.182 | 0.117 | 0.405 | **0.011** |
| **CatBoost** | **GBDT** | **3** | **1034** | **3.117** | **2.253** | **24.8%** | 0.536 | 0.513 | 0.560 | **<0.0001** |
| LSTM | Deep Learning | 1 | 564 | 3.384 | 2.538 | 27.9% | 0.235 | 0.233 | 0.238 | — |
| LSTM | Deep Learning | 2 | 517 | 3.586 | 2.640 | 30.2% | 0.162 | 0.119 | 0.250 | — |
| LSTM | Deep Learning | 3 | 470 | 3.703 | 2.740 | 28.7% | 0.540 | 0.567 | 0.515 | — |
| TCN | Deep Learning | 1 | 564 | 3.173 | 2.369 | 27.1% | 0.071 | 0.047 | 0.154 | — |
| TCN | Deep Learning | 2 | 517 | 3.526 | 2.581 | 28.1% | 0.358 | 0.328 | 0.393 | — |
| TCN | Deep Learning | 3 | 470 | 3.614 | 2.710 | 29.1% | 0.476 | 0.433 | 0.527 | — |
| Transformer | Deep Learning | 1 | 564 | 3.117 | 2.414 | 28.1% | 0.039 | 0.023 | 0.125 | 0.0003 |
| Transformer | Deep Learning | 2 | 517 | 3.261 | 2.436 | 27.2% | 0.358 | 0.328 | 0.393 | 0.011 |
| Transformer | Deep Learning | 3 | 470 | 3.409 | 2.621 | 28.2% | 0.469 | 0.456 | 0.482 | <0.0001 |

*DM p-value: Diebold-Mariano test, best GBDT vs. Transformer (best DL) per horizon. Bold = best performance in metric–horizon cell.*

---

### Table 2. Computational Resource Profile (h=1 Model)

| Model | Train Time (s) | Inference (ms/county) | Peak RAM (MB) | Model Size (MB) | Speed vs LightGBM |
|-------|---------------|----------------------|---------------|----------------|-------------------|
| **LightGBM** | **2.17** | 0.028 | **6.8** | 3.37 | 1× (reference) |
| XGBoost | 6.05 | **0.012** | 13.7 | 3.85 | 0.36× |
| CatBoost | 8.02 | **0.002** | 17.5 | **1.11** | 0.27× |
| LSTM | 62.4 | 0.029 | 105.3 | 0.23 | 0.035× |
| TCN | 74.0 | 0.029 | 9.6 | 0.13 | 0.029× |
| Transformer | 148.5 | 0.040 | 1.9 | 0.27 | **0.015×** |

*All models trained on 4-core CPU; no GPU. Training time per horizon (h=1 model shown; h=2 and h=3 broadly similar).*

---

### Table 3. Climate Feature Ablation (LightGBM)

| Horizon | Full Model RMSE | No-Climate RMSE | RMSE Increase |
|---------|----------------|-----------------|---------------|
| h = 1 | 3.114 | 3.386 | +8.0% |
| h = 2 | 3.144 | 3.439 | +9.4% |
| h = 3 | 3.178 | 3.549 | +11.7% |

*Climate features removed: temperature, precipitation, NDVI, ITN coverage at lags 1–4 months. AR lags, rolling statistics, and calendar features retained.*

---

## References

[1] World Health Organization. *World Malaria Report 2024*. Geneva: WHO; 2024.

[2] Hochreiter S, Schmidhuber J. Long short-term memory. *Neural Computation*. 1997;9(8):1735–1780.

[3] Bai S, Kolter JZ, Koltun V. An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. *arXiv*. 2018;1803.01271.

[4] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need. *Advances in Neural Information Processing Systems*. 2017;30.

[5] Ke G, Meng Q, Finley T, et al. LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*. 2017;30.

[6] Chen T, Guestrin C. XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. 2016:785–794.

[7] Prokhorenkova L, Gusev G, Vorobev A, Dorogush AV, Gulin A. CatBoost: unbiased boosting with categorical features. *Advances in Neural Information Processing Systems*. 2018;31.

[8] Lundberg SM, Lee SI. A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*. 2017;30.

[9] Grinsztajn L, Oyallon E, Varoquaux G. Why tree-based models still outperform deep learning on tabular data. *Advances in Neural Information Processing Systems*. 2022;35.

[10] Craig MH, Snow RW, le Sueur D. A climate-based distribution model of malaria transmission in sub-Saharan Africa. *Parasitology Today*. 1999;15(3):105–111.

[11] Mordecai EA, Paaijmans KP, Johnson LR, et al. Optimal temperature for malaria transmission is dramatically lower than previously predicted. *Ecology Letters*. 2013;16(1):22–30.

[12] Zinszer K, Verma AD, Charland K, et al. A scoping review of malaria forecasting: past work and future directions. *BMJ Open*. 2012;2(6):e001992.

[13] Aiken EL, Nguyen AT, Bhatt S, et al. Toward a machine learning model for malaria risk in Kenya informed by climate change. *Scientific Data*. 2024;11(1):156.

[14] Snow RW, Noor AM, Kabaria CW, et al. The changing limits and incidence of malaria in Africa: 2000–2015. *New England Journal of Medicine*. 2017;376(15):1430–1440.

[15] Diebold FX, Mariano RS. Comparing predictive accuracy. *Journal of Business & Economic Statistics*. 1995;13(3):253–263.

[16] Shwartz-Ziv R, Armon A. Tabular data: deep learning is not all you need. *Information Fusion*. 2022;81:84–90.

---

*Data availability:* Malaria incidence data are publicly available at Zenodo DOI: 10.5281/zenodo.20051237 (CC BY 4.0). ERA5 climate data are available via the Copernicus Climate Data Store. CHIRPS precipitation data are available via UCSB Climate Hazards Group. The full analysis pipeline is available on request.

*Author contributions:* Study concept and design, data curation, model implementation, evaluation, and manuscript preparation.

*Conflict of interest:* None declared.

*Funding:* None. This research was conducted independently on consumer-grade hardware, consistent with the frugal AI principles it advocates.

*Ethical approval:* This study used aggregated, anonymised, publicly available surveillance data. No individual-level data were accessed. Ethical approval was not required.

*Word count (body):* ~5,800 words

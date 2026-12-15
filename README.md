# Frugal AI for Health in East Africa

Three independent studies submitted to the **11th East African Health and Scientific Conference (EAHSC) 2027**
**Track 1: Digital Health & Artificial Intelligence**

> **Unified thesis:** Effective AI for public health in EAC does not require cloud GPUs, API keys,
> or expensive infrastructure. Every model in this repository runs on a standard district-office
> laptop at zero marginal cost.

---

## Papers

### Paper 1 — Malaria Outbreak Forecasting with GBDTs
**[paper1_malaria_forecasting/](paper1_malaria_forecasting/)**

> Do lightweight gradient-boosted trees match deep learning for climate-driven malaria
> forecasting across 47 Kenya counties — at a fraction of compute cost?

| | Result |
|-|--------|
| Best model | CatBoost / LightGBM |
| vs best DL (Transformer) | tied at h=1, +8.6% better at h=3 (p<0.0001) |
| Training time | 2 seconds vs 149 seconds (68x faster) |
| RAM | 7 MB vs 105 MB |
| Status | **complete -- paper written** |

---

### Paper 2 — Open-Source LLM for Health Bulletins
**[paper2_llm_digital_health/](paper2_llm_digital_health/)**

> Can Phi-3 Mini (3.8B) running locally via Ollama auto-generate plain-language malaria
> surveillance bulletins from structured forecast data -- no API key, Swahili output?

| | Plan |
|-|------|
| Model | Phi-3 Mini 3.8B (MIT) / Llama 3.2 3B |
| Deployment | Ollama -- one installer, fully offline |
| Input | Paper 1 forecast CSVs |
| Status | **design complete -- implementation pending** |

---

### Paper 3 — Computer Vision for Malaria Parasite Detection
**[paper3_cv_malaria_detection/](paper3_cv_malaria_detection/)**

> Can EfficientNet-B0 or YOLOv8n detect P. falciparum in blood smear images at WHO-grade
> sensitivity -- downloadable weights, offline inference, no API key?

| | Plan |
|-|------|
| Model | EfficientNet-B0 (20 MB) / YOLOv8n (6 MB) |
| Data | NIH Malaria Cell Images, 27,558 images, CC0 |
| Target | Sensitivity >= 95%, Specificity >= 90% |
| Status | **design complete -- implementation pending** |

---

## Combined story

```
Forecast it        (Paper 1)  LightGBM on KHIS data   -- 2s train, 3 MB model
Detect it          (Paper 3)  EfficientNet on smears  -- 30min train, 20 MB model
Communicate it     (Paper 2)  Phi-3 Mini bulletins    -- 4 GB RAM, offline
```

All three: zero API keys. Zero recurring cost. Runs on existing district health office hardware.

---

## Reproducibility

Each paper folder contains its own `AGENT_REPRODUCTION_GUIDE.md` (Paper 1 complete;
Papers 2 and 3 pending implementation).

Paper 1 can be fully reproduced by an AI coding agent:
```bash
claude "follow paper1_malaria_forecasting/AGENT_REPRODUCTION_GUIDE.md exactly"
```

---

## Repository structure

```
paper1_malaria_forecasting/
  src/                    # 8 pipeline scripts (01-08)
  results/                # all predictions, metrics, figures
  data/raw/               # provenance only (data via Zenodo DOI)
  abstract/               # EAHSC submission abstract
  paper/                  # full IMRAD manuscript
  requirements.txt
  DATA_SEARCH.md
  AGENT_REPRODUCTION_GUIDE.md

paper2_llm_digital_health/
  README.md               # research design + model selection
  src/                    # (pending)

paper3_cv_malaria_detection/
  README.md               # research design + dataset + targets
  src/                    # (pending)
```

---

## Citation

If using Paper 1 results:
```
Okello JS. Frugal AI for Epidemic Preparedness: Gradient-Boosted Trees Match or Exceed
Deep Learning for Climate-Driven Malaria Forecasting in Kenya at a Fraction of Compute Cost.
11th EAHSC, 2027.
```

Data (Paper 1): Wanyonyi (2026), Zenodo [10.5281/zenodo.20051237](https://doi.org/10.5281/zenodo.20051237), CC BY 4.0.
Data (Paper 3): NIH Malaria Cell Images, CC0.

## License

Code: MIT. See individual paper folders for data licenses.

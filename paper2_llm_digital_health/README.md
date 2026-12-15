# Paper 2 — LLM-Powered Health Bulletins for East Africa

> **Can a lightweight open-source LLM generate actionable malaria surveillance bulletins
> from structured forecast data — with no API key, no cloud cost, running on any laptop?**

EAHSC 2027 Track 1: Digital Health & Artificial Intelligence

---

## Research question

District health officers in EAC receive tables of numbers but lack capacity to convert
forecast outputs into plain-language reports for community health workers and decision-makers.
This study asks: can Phi-3 Mini (3.8B) or Llama 3.2 3B, running fully locally via Ollama,
auto-generate county-level malaria surveillance bulletins from structured forecast CSVs,
and do these bulletins meet clinical communication standards?

## Frugal AI philosophy

- Model weights downloaded once from Hugging Face (no account required)
- Inference via Ollama -- one installer, works offline after first download
- Zero API keys, zero recurring cost
- Runs on 4 GB RAM laptop (Phi-3 Mini) or 8 GB RAM (Llama 3.2 3B)
- Swahili output supported

## Planned models

| Model | Size | RAM needed | License | Swahili |
|-------|------|------------|---------|---------|
| Phi-3 Mini 3.8B | 2.4 GB | 4 GB | MIT | partial |
| Llama 3.2 3B | 2.0 GB | 4 GB | Llama 3.2 Community | yes |
| Gemma 2 2B | 1.6 GB | 3 GB | Gemma ToU (free) | partial |

## Input (from Paper 1)

- `../paper1_malaria_forecasting/results/metrics_summary.csv`
- `../paper1_malaria_forecasting/results/predictions_lightgbm.csv`
- County metadata (population, region, transmission zone)

## Pipeline (planned)

```
src/
+-- 01_setup_ollama.py       # pull model, verify inference
+-- 02_prompt_engineering.py # design + evaluate prompt templates
+-- 03_generate_bulletins.py # batch generate county bulletins
+-- 04_evaluate_quality.py   # readability, factual accuracy, clinician rating
```

## Status

| Step | Status |
|------|--------|
| Research design | done -- see above |
| Model selection | done -- Phi-3 Mini primary, Llama 3.2 3B secondary |
| Data pipeline | pending |
| Prompt engineering | pending |
| Bulletin generation | pending |
| Quality evaluation | pending |
| Paper | pending |

## Setup (when ready)

```bash
# Install Ollama (Windows/Mac/Linux)
# https://ollama.com/download  -- no account needed

ollama pull phi3:mini
pip install -r requirements.txt
python src/01_setup_ollama.py
```

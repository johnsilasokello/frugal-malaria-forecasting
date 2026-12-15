# Paper 3 — Computer Vision for Malaria Parasite Detection

> **Can a lightweight downloadable CV model detect P. falciparum in blood smear images
> at district-lab accuracy — no API key, offline-capable, running on a standard laptop?**

EAHSC 2027 Track 1: Digital Health & Artificial Intelligence

---

## Research question

WHO microscopy is the gold standard for malaria diagnosis but requires trained microscopists
unavailable in many EAC district labs. This study asks: can YOLOv8n or EfficientNet-B0,
fine-tuned on the NIH Malaria Cell Image Dataset and running fully offline, achieve
sensitivity >= 95% and specificity >= 90% for P. falciparum detection from thin blood smears --
at zero recurring infrastructure cost?

## Frugal AI philosophy

- Pre-trained weights from Hugging Face / Ultralytics (no account required)
- Fine-tune once on district laptop (CPU, ~30 min)
- Inference: < 5ms per cell image on CPU
- Model size: < 10 MB (deployable on Android via ONNX)
- Zero API keys, zero cloud dependency after download

## Dataset

**NIH Malaria Cell Images Dataset**
- Source: https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria
- Also: https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-screener.html
- 27,558 cell images (13,779 parasitized / 13,779 uninfected)
- License: CC0 (public domain)
- No download account required

## Planned models

| Model | Size | Inference (CPU) | License | ONNX export |
|-------|------|-----------------|---------|-------------|
| YOLOv8n (Ultralytics) | 6 MB | ~5ms/img | AGPL-3.0 | yes |
| EfficientNet-B0 (torchvision) | 20 MB | ~15ms/img | BSD | yes |
| MobileNetV3-Small | 5 MB | ~3ms/img | BSD | yes |

## Pipeline (planned)

```
src/
+-- 01_download_data.py      # fetch NIH dataset, split train/val/test
+-- 02_explore.py            # EDA: class balance, image quality, augmentation preview
+-- 03_train_efficientnet.py # fine-tune EfficientNet-B0 on CPU
+-- 04_train_yolo.py         # fine-tune YOLOv8n (cell detection + classification)
+-- 05_evaluate.py           # sensitivity, specificity, AUC, confusion matrix
+-- 06_export_onnx.py        # export to ONNX for offline/Android deployment
+-- 07_gradcam.py            # Grad-CAM visualisation for clinical interpretability
```

## Target metrics

| Metric | Target | Clinical threshold (WHO) |
|--------|--------|--------------------------|
| Sensitivity | >= 95% | >= 95% |
| Specificity | >= 90% | >= 70% |
| AUC | >= 0.97 | -- |
| Inference (CPU) | < 10ms/cell | -- |
| Model size | < 25 MB | -- |

## Status

| Step | Status |
|------|--------|
| Research design | done -- see above |
| Model selection | done -- EfficientNet-B0 primary, YOLOv8n secondary |
| Dataset | pending download |
| EDA | pending |
| Training | pending |
| Evaluation | pending |
| ONNX export | pending |
| Paper | pending |

## Setup (when ready)

```bash
pip install -r requirements.txt
python src/01_download_data.py
python src/03_train_efficientnet.py
python src/05_evaluate.py
```

**Minimum hardware:** 4-core CPU, 4 GB RAM. No GPU required (GPU reduces training from ~30 min to ~3 min).

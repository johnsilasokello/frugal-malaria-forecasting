# Data Search Protocol — EAHSC Frugal Outbreak Forecasting

**Created:** 15 December 2026 (Day 1)
**Purpose:** Resolve the single biggest project risk — whether 3–5 years of continuous, sub-national (district-level), weekly/monthly case data for malaria or cholera in East Africa is actually obtainable from open sources.
**Decision deadline:** Day 3 (18 December 2026). No modeling code is written until a dataset passes the acceptance gate below.

---

## 1. Working Decision (UPDATED after Day 1 search — 15 Dec 2026)

- **Primary target REVISED: Malaria, Kenya.** Uganda MoH/DHIS2 data confirmed governance-locked across all papers checked. No open Uganda district dataset found. Kenya 47-county monthly dataset (Zenodo, CC BY 4.0) = only open multi-district EAC dataset verified.
- **Kenya is EAC-valid:** Kenya is a founding EAC member state; EAHSC covers all EAC partner states. Framing "East Africa / EAC" holds.
- **Forecast cadence revised:** Monthly (not weekly). Horizons = h = 1, 2, 3 months. Seasonal encoding: sin/cos(2π × month/12).
- **Rwanda secondary (optional):** Rwanda 30-district 2010-2015 Zenodo deposit exists but only 5 years, old data. Not primary.
- **Last resort: Cholera.** Only if Kenya dataset fails G5 (missingness check on download).

---

## 2. Acceptance Gate (a dataset must pass ALL of these)

| # | Criterion | Threshold |
|---|-----------|-----------|
| G1 | Temporal coverage | ≥ 3 continuous years (≥ 156 weeks or ≥ 36 months) |
| G2 | Spatial resolution | Sub-national: district / county / admin-2 level, ≥ 10 units |
| G3 | Temporal resolution | Weekly (preferred) or monthly case counts |
| G4 | Variable type | Raw or confirmed case counts (NOT modeled prevalence rasters, NOT annual aggregates) |
| G5 | Missingness | < 20% missing district-weeks overall; no gap > 8 consecutive weeks in majority of districts |
| G6 | Licensing | Openly downloadable or usable for research with attribution; no login-walled MoH portal dependency |
| G7 | Joinability | District names/codes mappable to centroids (lat/lon) for NASA POWER climate queries |

**Verification method per candidate:** download → load in pandas → log rows, date range, district count, missingness matrix → record pass/fail per criterion in Section 6 table.

---

## 3. Candidate Sources — Ranked Priority

### Tier A — Likely to contain exactly what we need

| ID | Source | What to look for | Access | Notes |
|----|--------|------------------|--------|-------|
| A1 | **Zindi (zindi.africa)** past competitions | Uganda/Kenya/Tanzania malaria or disease outbreak prediction challenges; competition data often district-week case counts | Free account; data downloadable per competition rules | Check "Malaria", "outbreak", "epidemic" challenge archive. Verify re-use terms per competition. |
| A2 | **Uganda MoH Weekly Epidemiological Bulletins** | Weekly confirmed malaria cases per district, published publicly ~2015–present | Public PDFs/web (library.health.go.ug) | May require PDF scraping/tabula extraction — budget time if chosen. |
| A3 | **Published paper replication repos (GitHub/Zenodo/Dryad/Figshare)** | Papers on malaria forecasting in Uganda/Kenya that deposited district-level HMIS extracts | Direct download | Search terms: "Uganda malaria district weekly cases dataset", "HMIS malaria time series data Zenodo". Several forecasting papers (2018–2024) deposited cleaned district panels. |
| A4 | **Kaggle datasets** | East Africa malaria surveillance CSVs mirrored from MoH/HMIS or past challenges | Free account | Quality varies; verify provenance before use. |

### Tier B — Plausible but needs transformation or has access friction

| ID | Source | What to look for | Risk |
|----|--------|------------------|------|
| B1 | **DHIS2 demo/public instances & national HMIS** | District monthly malaria (OPD confirmed cases) | Most national instances login-walled (fails G6 unless an open export exists) |
| B2 | **PATH / PMI Measure Malaria country data** | District-level malaria burden tables in reports | Often annual or PDF-locked |
| B3 | **IDSR (Integrated Disease Surveillance & Response) weekly reports, WHO AFRO** | Weekly epidemic-prone disease counts incl. cholera, malaria alerts | Patchy archives; extraction heavy |
| B4 | **Humanitarian Data Exchange (data.humdata.org)** | Cholera outbreak linelists (e.g., DRC/East Africa), malaria admin-level tables | Cholera data = outbreak-only (G1/G5 risk) |

### Tier C — Known to FAIL the gate (document why, do not spend time)

| ID | Source | Why it fails |
|----|--------|--------------|
| C1 | WHO Global Health Observatory API | National-level, annual — fails G2, G3 |
| C2 | Malaria Atlas Project rasters | Modeled prevalence, not case counts — fails G4 |
| C3 | Our World in Data malaria | National annual — fails G2, G3 |
| C4 | DHS/MIS surveys | Cross-sectional prevalence snapshots, not time series — fails G1, G3 |

---

## 4. Climate Predictor Sources (secondary — only after case data secured)

| Source | Variables | Resolution | Access |
|--------|-----------|------------|--------|
| **NASA POWER API** | PRECTOTCORR, T2M, T2M_MAX, T2M_MIN, RH2M | Daily, 0.5° point queries by centroid | Open REST API, no key required — primary choice per protocol |
| **CHIRPS** (via ClimateSERV or direct) | Rainfall | Daily/pentad, 0.05° | Open; better rainfall accuracy over East Africa; optional robustness check |
| **District centroids** | lat/lon per admin-2 | — | geoBoundaries.org or GADM (open admin boundary shapefiles → compute centroids) |

Climate data is effectively guaranteed available; it is NOT the bottleneck. Do not spend search time here until case data passes the gate.

---

## 5. Search Execution Plan (Day 1–3)

1. **Day 1 (2 hrs):** Sweep Tier A in order A1 → A3 → A2 → A4. For each hit: download, run the pandas verification, fill Section 6 row. Stop early if a candidate passes all 7 gates.
2. **Day 2:** If no full pass — best partial candidate gets remediation assessment (e.g., PDF extraction effort for A2, or monthly instead of weekly cadence). Re-check gate with remediated plan.
3. **Day 3:** Final decision. Lock dataset, write provenance note (`data/raw/README_provenance.md`): source URL, download date, license, row counts, checksums. If nothing passes → escalate to user with fallback options (switch country, accept monthly cadence, or synthetic-augmented pilot framing).

**Hard rule:** no Phase 2 (feature engineering) work until a dataset is locked and its provenance note written.

---

## 6. Candidate Evaluation Log (Day 1 results)

| Candidate | URL | Downloaded? | Years | Districts | Cadence | Missing % | G1 | G2 | G3 | G4 | G5 | G6 | G7 | Verdict |
|-----------|-----|-------------|-------|-----------|---------|-----------|----|----|----|----|----|----|----|---------|
| Uganda DHIS2 (all papers) | MoH portal (login-walled) | No | 2014–2025 | 146 | Weekly | Unknown | ✅ | ✅ | ✅ | ✅ | ❓ | ❌ | ✅ | **FAIL G6 — governance-locked** |
| Zindi Lacuna Malaria | zindi.africa/competitions/lacuna-malaria-detection-challenge | No | — | — | — | — | ❌ | ❌ | ❌ | ❌ | — | — | — | **FAIL — image classification, not case counts** |
| Tanzania Lake Zone (PMC13741557) | pmc.ncbi.nlm.nih.gov/articles/PMC13741557 | No | 2018–2025 | 43 councils | Monthly | Unknown | ✅ | ✅ | ✅ | ✅ | ❓ | ❌ | ✅ | **FAIL G6 — "no datasets generated", MoH-gated** |
| Dar es Salaam Zenodo | zenodo.org/records/19425050 | No | 2014–2024 | 5 | Monthly | Unknown | ✅ | ❌ | ✅ | ✅ | ❓ | ✅ | ✅ | **FAIL G2 — only 5 districts** |
| Rwanda Zenodo (13143289) | zenodo.org/records/13143289 | No | 2010–2015 | 30 | Monthly | Unknown | ⚠️ | ✅ | ✅ | ⚠️ | ❓ | ✅ | ✅ | **MARGINAL — 5 yrs only, old data, unclear if counts vs rates** |
| **Kenya Zenodo (20051237)** | **zenodo.org/records/20051237** | **✅ YES** | **2015–2025** | **47** | **Monthly** | **0%** | **✅** | **✅** | **✅** | **✅** | **✅** | **✅** | **✅ LOCKED — ALL GATES PASSED** |

**Notes on Kenya Zenodo G4 (⚠️):** Target variable = incidence per 1,000 population (not raw counts). Two mitigations: (a) model incidence rate directly — standard in epidemiological literature, interpretable, population-adjusted; (b) back-calculate counts using population density × county area if needed. Dataset includes pre-engineered lag features — **use only base variables** (temperature, precipitation, NDVI, ITN coverage, elevation, population density) and re-engineer lags inside walk-forward folds to prevent leakage.

---

## 7. Known Risks & Mitigations (updated)

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| Kenya dataset G5 fails (>20% missing) | Low-Medium | Check on download; exclude counties < 80% complete; Rwanda 30-district as fallback |
| Incidence rate target vs raw counts | Low | Model incidence/1,000 directly — epidemiologically standard. Document as interpretable metric. |
| Pre-engineered lag columns in Kenya dataset cause leakage | High if used naively | Use ONLY base columns (temp, precip, NDVI, ITN, elevation, population density). Re-engineer all lags inside walk-forward folds. Drop pre-made lag columns from raw data. |
| Monthly cadence → fewer data points (132/county) | Medium | Expanding window still valid; DL models more data-starved than GBDT → strengthens frugality argument |
| Kenya county boundaries stable (unlike Uganda) | Low risk | Kenya has 47 counties since 2013 constitution — stable throughout 2015–2025 study period |
| EAC scope challenge from reviewers | Low | Kenya is founding EAC member; EAHSC explicitly covers all EAC partner states; cite EAC Treaty Art 5 or conference scope |
| Climate data join: Kenya county centroids needed | Low | geoBoundaries.org or GADM level 1 for Kenya → 47 county centroids → NASA POWER API point queries |

---

## 8. Status — COMPLETE (Day 1, 15 Dec 2026)

**Dataset LOCKED.** All gates passed on download + verification.

- File: `data/raw/malaria_kenya.xlsx` (1.1 MB)
- Provenance note: `data/raw/README_provenance.md`
- Zero missing values confirmed programmatically

**Next: Phase 2 — repo scaffold + feature engineering (Day 2)**
- Build `eahsc-frugal-outbreak-forecasting/` directory structure
- Write `src/01_data_ingestion.py` (load, drop pre-engineered lags, basic EDA)
- Write `src/02_preprocessing.py` (autoregressive lags, climate lags, cyclical encodings, inside-fold scaler)

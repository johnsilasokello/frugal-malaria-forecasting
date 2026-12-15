# Data Provenance — malaria_kenya.xlsx

**Dataset locked:** 15 December 2026 (Day 1)
**Verification status:** ALL 7 ACCEPTANCE GATES PASSED

---

## Source

| Field | Value |
|-------|-------|
| Title | Monthly malaria surveillance data for 47 counties in Kenya, 2015–2025 |
| Creator | Maurice Wanyonyi, University of Embu |
| DOI | 10.5281/zenodo.20051237 |
| URL | https://zenodo.org/records/20051237 |
| Download URL | https://zenodo.org/api/records/20051237/files/malaria_kenya.xlsx/content |
| Download date | 15 December 2026 |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| File | malaria_kenya.xlsx |
| Size | 1,072,714 bytes (1.1 MB) |
| Format | Excel (.xlsx) |

## Data Characteristics

| Property | Value |
|----------|-------|
| Rows | 6,110 |
| Columns | 22 |
| Counties | 47 (all Kenya counties) |
| Date range | 2015-03-01 to 2025-12-01 |
| Cadence | Monthly (130 months per county) |
| Missing values | **Zero** (complete panel) |

## Columns

| Column | Type | Role | Notes |
|--------|------|------|-------|
| county | str | ID | 47 unique county names |
| year | int64 | Time | 2015–2025 |
| month | int64 | Time | 1–12 |
| date | datetime64 | Time | First day of each month |
| temperature | float64 | Base feature | Monthly mean temp (°C) — ERA5 |
| precipitation | float64 | Base feature | Monthly precip (mm) — CHIRPS |
| NDVI | float64 | Base feature | Vegetation index — MODIS |
| ITN_coverage | float64 | Base feature | Insecticide-treated net coverage (0–1) |
| elevation | float64 | Static feature | County elevation (m) — SRTM, time-invariant |
| population_density | float64 | Static feature | Pop/km² — WorldPop, time-invariant |
| **incidence_per_1000** | **float64** | **TARGET** | **Monthly malaria incidence per 1,000 pop** |
| transmission_state | int64 | Alt. target | Ordered classification 0–3 |
| temperature_lag1 | float64 | PRE-ENGINEERED | **DROP — re-engineer inside folds** |
| temperature_lag2 | float64 | PRE-ENGINEERED | **DROP** |
| precipitation_lag1 | float64 | PRE-ENGINEERED | **DROP** |
| precipitation_lag2 | float64 | PRE-ENGINEERED | **DROP** |
| NDVI_lag1 | float64 | PRE-ENGINEERED | **DROP** |
| NDVI_lag2 | float64 | PRE-ENGINEERED | **DROP** |
| ITN_coverage_lag1 | float64 | PRE-ENGINEERED | **DROP** |
| ITN_coverage_lag2 | float64 | PRE-ENGINEERED | **DROP** |
| transmission_state_lag1 | int64 | PRE-ENGINEERED | **DROP** |
| transmission_state_lag2 | int64 | PRE-ENGINEERED | **DROP** |

## Target Variable Stats

`incidence_per_1000`: min=1.635, max=51.993, mean=11.029, std=5.624, null=0

## Downstream Data Sources (embedded in this dataset)

- **Malaria incidence:** Kenya Health Information System (KHIS) + National Malaria Control Programme (NMCP) routine surveillance
- **Temperature:** ERA5 reanalysis
- **Precipitation:** CHIRPS v2.0
- **NDVI:** MODIS
- **Elevation:** SRTM
- **Population density:** WorldPop

## Usage Rules for This Project

1. **Drop all `*_lag*` columns** when loading. Lags must be re-engineered strictly within each training fold to prevent leakage.
2. **Target = `incidence_per_1000`** (monthly malaria incidence per 1,000 population). Model this directly — epidemiologically standard, population-adjusted.
3. **`transmission_state` (0–3):** May be used as a secondary binary outbreak classification target (threshold ≥ 2 = elevated transmission) but do NOT use as a predictor feature.
4. **`elevation` and `population_density`** are static (same value across all months per county). Include as county-level features.
5. **Cite as:** Wanyonyi M. (2026). Monthly malaria surveillance data for 47 counties in Kenya, 2015–2025. Zenodo. https://doi.org/10.5281/zenodo.20051237

## Gate Verification Log

| Gate | Criterion | Result | Evidence |
|------|-----------|--------|----------|
| G1 | ≥3 continuous years | ✅ PASS | 2015-03 to 2025-12 = 130 months |
| G2 | ≥10 sub-national units | ✅ PASS | 47 counties |
| G3 | Weekly or monthly | ✅ PASS | Monthly |
| G4 | Case counts or rates | ✅ PASS | incidence_per_1000, continuous, complete |
| G5 | <20% missing | ✅ PASS | Zero missing values |
| G6 | Open license | ✅ PASS | CC BY 4.0 |
| G7 | Centroid-joinable | ✅ PASS | 47 county names → GADM Kenya admin-1 |

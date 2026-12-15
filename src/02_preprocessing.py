"""
Phase 2 — Feature engineering.
Pre-computes all lag, rolling, and cyclical features on the full panel.
Lag features are inherently causal (use only past values) so can be
computed once here; scalers/target-encoders are fitted inside walk-forward
folds in 03_validation.py.

Saves kenya_malaria_features.csv with multi-horizon targets h=1,2,3 months.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "data" / "processed" / "kenya_malaria_base.csv"
OUT = ROOT / "data" / "processed" / "kenya_malaria_features.csv"

TARGET = "incidence_per_1000"
CLIMATE_VARS = ["temperature", "precipitation", "NDVI", "ITN_coverage"]
STATIC_VARS = ["elevation", "population_density"]
HORIZONS = [1, 2, 3]

# Lags for autoregressive case features (months prior)
AR_LAGS = [1, 2, 3, 4, 12]

# Climate lags: 1–4 months (malaria: vector breeding + ~2-4wk incubation → ~1-3 months lagged effect)
CLIMATE_LAGS = [1, 2, 3, 4]

# Rolling windows (months) ending at t-1
ROLLING_WINDOWS = [2, 4]


def add_ar_lags(df: pd.DataFrame) -> pd.DataFrame:
    for lag in AR_LAGS:
        col = f"incidence_lag{lag}"
        df[col] = df.groupby("county")[TARGET].shift(lag)
    return df


def add_climate_lags(df: pd.DataFrame) -> pd.DataFrame:
    for var in CLIMATE_VARS:
        for lag in CLIMATE_LAGS:
            col = f"{var}_lag{lag}"
            df[col] = df.groupby("county")[var].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    for window in ROLLING_WINDOWS:
        # shift(1) so window ends at t-1, no lookahead
        rolled = (df.groupby("county")[TARGET]
                  .shift(1)
                  .groupby(df["county"])
                  .transform(lambda x: x.rolling(window, min_periods=window).mean()))
        df[f"incidence_roll{window}_mean"] = rolled

        rolled_std = (df.groupby("county")[TARGET]
                      .shift(1)
                      .groupby(df["county"])
                      .transform(lambda x: x.rolling(window, min_periods=window).std()))
        df[f"incidence_roll{window}_std"] = rolled_std

    return df


def add_cyclical_encodings(df: pd.DataFrame) -> pd.DataFrame:
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def add_county_id(df: pd.DataFrame) -> pd.DataFrame:
    county_map = {c: i for i, c in enumerate(sorted(df["county"].unique()))}
    df["county_id"] = df["county"].map(county_map)
    return df


def add_horizon_targets(df: pd.DataFrame) -> pd.DataFrame:
    for h in HORIZONS:
        df[f"target_h{h}"] = df.groupby("county")[TARGET].shift(-h)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["county", "date"]).reset_index(drop=True)
    df = add_ar_lags(df)
    df = add_climate_lags(df)
    df = add_rolling_features(df)
    df = add_cyclical_encodings(df)
    df = add_county_id(df)
    df = add_horizon_targets(df)
    return df


def drop_incomplete_rows(df: pd.DataFrame) -> pd.DataFrame:
    # Rows with NaN in any lag feature or target_h1 are unusable
    lag_cols = [c for c in df.columns if "_lag" in c or "_roll" in c]
    target_cols = [f"target_h{h}" for h in HORIZONS]
    # Drop if any lag col is NaN (insufficient history) or if h=1 target is NaN (last rows)
    before = len(df)
    df = df.dropna(subset=lag_cols + ["target_h1"]).reset_index(drop=True)
    after = len(df)
    print(f"  Rows dropped (insufficient lag history or end-of-series): {before - after}")
    print(f"  Rows retained: {after}")
    return df


def summarize(df: pd.DataFrame) -> None:
    feature_cols = [c for c in df.columns
                    if c not in ["county", "date", "year", "month",
                                 TARGET, "transmission_state"]
                    and not c.startswith("target_")]
    print(f"\nFeature matrix summary:")
    print(f"  Rows: {len(df)}")
    print(f"  Feature columns ({len(feature_cols)}): {feature_cols}")
    print(f"\nTarget columns:")
    for h in HORIZONS:
        col = f"target_h{h}"
        s = df[col]
        print(f"  {col}: min={s.min():.3f}  max={s.max():.3f}  mean={s.mean():.3f}  null={s.isna().sum()}")
    print(f"\nDate range after feature creation: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"Counties retained: {df['county'].nunique()}")


def main() -> None:
    print("=== 02_preprocessing.py ===\n")
    df = pd.read_csv(IN, parse_dates=["date"])
    print(f"Loaded base: {df.shape}")

    df = engineer_features(df)
    print("Feature engineering done.")

    df = drop_incomplete_rows(df)
    summarize(df)

    df.to_csv(OUT, index=False)
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()

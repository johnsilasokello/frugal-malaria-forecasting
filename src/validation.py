"""
Phase 3 — Walk-forward (expanding-window) cross-validation splitter.

Rules (per protocol):
- NEVER random K-fold
- Final 20% of timeline = strictly held-out prospective test set (no tuning on it)
- Expanding window over earlier data for hyperparameter tuning folds
- Scalers, imputers, target encoders fitted on TRAIN folds only, applied to val/test

Provides:
  - WalkForwardSplitter: yields (train_idx, val_idx) for tuning
  - get_test_split(): returns (train+val df, test df) for final evaluation
  - make_county_target_encoder(): fits mean-incidence county encoding on train only
  - make_scaler(): StandardScaler fitted on train features only
"""

from pathlib import Path
from typing import Generator, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "data" / "processed" / "kenya_malaria_features.csv"

FEATURE_COLS = [
    "temperature", "precipitation", "NDVI", "ITN_coverage",
    "elevation", "population_density",
    "incidence_lag1", "incidence_lag2", "incidence_lag3",
    "incidence_lag4", "incidence_lag12",
    "temperature_lag1", "temperature_lag2", "temperature_lag3", "temperature_lag4",
    "precipitation_lag1", "precipitation_lag2", "precipitation_lag3", "precipitation_lag4",
    "NDVI_lag1", "NDVI_lag2", "NDVI_lag3", "NDVI_lag4",
    "ITN_coverage_lag1", "ITN_coverage_lag2", "ITN_coverage_lag3", "ITN_coverage_lag4",
    "incidence_roll2_mean", "incidence_roll2_std",
    "incidence_roll4_mean", "incidence_roll4_std",
    "month_sin", "month_cos",
    "county_te",   # target-encoded county (fitted per fold)
]

TEST_FRACTION = 0.20
MIN_TRAIN_MONTHS = 24   # minimum months in first expanding window


def load_features() -> pd.DataFrame:
    df = pd.read_csv(FEATURES_PATH, parse_dates=["date"])
    df = df.sort_values(["date", "county"]).reset_index(drop=True)
    return df


def get_unique_dates(df: pd.DataFrame) -> np.ndarray:
    return np.sort(df["date"].unique())


def get_test_cutoff(df: pd.DataFrame) -> pd.Timestamp:
    dates = get_unique_dates(df)
    cutoff_idx = int(len(dates) * (1 - TEST_FRACTION))
    return pd.Timestamp(dates[cutoff_idx])


def get_test_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = get_test_cutoff(df)
    train_val = df[df["date"] < cutoff].copy()
    test = df[df["date"] >= cutoff].copy()
    return train_val, test


def walk_forward_splits(
    df: pd.DataFrame,
    n_folds: int = 5,
) -> Generator[Tuple[pd.DataFrame, pd.DataFrame], None, None]:
    """Yields (train_df, val_df) expanding-window folds on the train+val portion."""
    train_val, _ = get_test_split(df)
    dates = get_unique_dates(train_val)
    total = len(dates)

    if total < MIN_TRAIN_MONTHS + 1:
        raise ValueError(f"Not enough months for walk-forward: {total}")

    fold_size = max(1, (total - MIN_TRAIN_MONTHS) // n_folds)

    for fold in range(n_folds):
        train_end_idx = MIN_TRAIN_MONTHS + fold * fold_size
        val_end_idx = min(train_end_idx + fold_size, total)

        if train_end_idx >= total:
            break

        train_cutoff = pd.Timestamp(dates[train_end_idx - 1])
        val_cutoff = pd.Timestamp(dates[val_end_idx - 1])

        train_df = train_val[train_val["date"] <= train_cutoff].copy()
        val_df = train_val[
            (train_val["date"] > train_cutoff) &
            (train_val["date"] <= val_cutoff)
        ].copy()

        yield train_df, val_df


def make_county_target_encoder(
    train_df: pd.DataFrame,
    target_col: str = "target_h1",
) -> dict:
    """Mean-incidence encoding fitted on train only. Returns county -> encoded value map."""
    global_mean = train_df[target_col].mean()
    county_means = train_df.groupby("county")[target_col].mean()
    return {"map": county_means.to_dict(), "global_mean": global_mean}


def apply_county_te(df: pd.DataFrame, encoder: dict) -> pd.DataFrame:
    df = df.copy()
    df["county_te"] = df["county"].map(encoder["map"]).fillna(encoder["global_mean"])
    return df


def make_scaler(
    train_df: pd.DataFrame,
    feature_cols: list,
) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols].values)
    return scaler


def prepare_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    horizon: int = 1,
) -> Tuple:
    """
    Given raw train/val DFs, fits county TE + scaler on train,
    returns (X_train, y_train, X_val, y_val) as numpy arrays.
    """
    target_col = f"target_h{horizon}"

    # Drop rows where this horizon's target is NaN
    train_df = train_df.dropna(subset=[target_col]).copy()
    val_df = val_df.dropna(subset=[target_col]).copy()

    # Fit + apply county target encoding
    encoder = make_county_target_encoder(train_df, target_col)
    train_df = apply_county_te(train_df, encoder)
    val_df = apply_county_te(val_df, encoder)

    # Fit + apply scaler
    scaler = make_scaler(train_df, FEATURE_COLS)
    X_train = scaler.transform(train_df[FEATURE_COLS].values)
    X_val = scaler.transform(val_df[FEATURE_COLS].values)

    y_train = train_df[target_col].values
    y_val = val_df[target_col].values

    return X_train, y_train, X_val, y_val, scaler, encoder


def summarize_splits(df: pd.DataFrame, n_folds: int = 5) -> None:
    train_val, test = get_test_split(df)
    cutoff = get_test_cutoff(df)

    print(f"Total rows:        {len(df)}")
    print(f"Test cutoff date:  {cutoff.date()}")
    print(f"Train+val rows:    {len(train_val)}")
    print(f"Test rows:         {len(test)}")
    print(f"Test months:       {test['date'].nunique()}")
    print(f"\nWalk-forward folds (n={n_folds}):")
    for i, (tr, vl) in enumerate(walk_forward_splits(df, n_folds)):
        print(f"  Fold {i+1}: train {tr['date'].min().date()} to {tr['date'].max().date()}"
              f" ({tr['date'].nunique()} mo) | "
              f"val {vl['date'].min().date()} to {vl['date'].max().date()}"
              f" ({vl['date'].nunique()} mo)")


def main() -> None:
    print("=== 03_validation.py ===\n")
    df = load_features()
    summarize_splits(df)


if __name__ == "__main__":
    main()

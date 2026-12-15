"""
Phase 1 — Data ingestion.
Loads raw Kenya malaria XLSX, drops pre-engineered lag columns,
validates schema, saves clean base panel to data/processed/.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "malaria_kenya.xlsx"
OUT = ROOT / "data" / "processed" / "kenya_malaria_base.csv"

PRE_ENGINEERED = [
    "temperature_lag1", "temperature_lag2",
    "precipitation_lag1", "precipitation_lag2",
    "NDVI_lag1", "NDVI_lag2",
    "ITN_coverage_lag1", "ITN_coverage_lag2",
    "transmission_state_lag1", "transmission_state_lag2",
]

BASE_FEATURES = ["temperature", "precipitation", "NDVI", "ITN_coverage",
                 "elevation", "population_density"]
TARGET = "incidence_per_1000"
ALT_TARGET = "transmission_state"
ID_COLS = ["county", "year", "month", "date"]


def load_and_clean() -> pd.DataFrame:
    df = pd.read_excel(RAW, parse_dates=["date"])
    df = df.drop(columns=PRE_ENGINEERED, errors="ignore")
    df = df.sort_values(["county", "date"]).reset_index(drop=True)
    return df


def validate(df: pd.DataFrame) -> None:
    assert df[TARGET].isna().sum() == 0, "Target has missing values"
    assert df["county"].nunique() == 47, f"Expected 47 counties, got {df['county'].nunique()}"
    assert df[TARGET].min() > 0, "Target has zero/negative values"
    for col in BASE_FEATURES + [TARGET]:
        assert col in df.columns, f"Missing column: {col}"


def eda(df: pd.DataFrame) -> None:
    print(f"Shape:        {df.shape}")
    print(f"Counties:     {df['county'].nunique()}")
    print(f"Date range:   {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Months/county:{df.groupby('county').size().unique().tolist()}")
    print(f"\nTarget ({TARGET}):")
    print(f"  min={df[TARGET].min():.3f}  max={df[TARGET].max():.3f}"
          f"  mean={df[TARGET].mean():.3f}  std={df[TARGET].std():.3f}")
    print(f"\nMissing values per column:")
    miss = df.isna().sum()
    if miss.sum() == 0:
        print("  None")
    else:
        print(miss[miss > 0].to_string())
    print(f"\nTransmission state distribution:")
    print(df[ALT_TARGET].value_counts().sort_index().to_string())
    print(f"\nTop 5 highest-burden counties (mean incidence):")
    print(df.groupby("county")[TARGET].mean().nlargest(5).round(2).to_string())
    print(f"\nBase feature ranges:")
    print(df[BASE_FEATURES].describe().loc[["min","max","mean"]].round(3).to_string())


def main() -> None:
    print("=== 01_data_ingestion.py ===\n")
    df = load_and_clean()
    validate(df)
    eda(df)
    df.to_csv(OUT, index=False)
    print(f"\nSaved: {OUT}  ({len(df)} rows, {len(df.columns)} cols)")


if __name__ == "__main__":
    main()

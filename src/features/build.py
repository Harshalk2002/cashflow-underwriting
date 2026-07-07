"""Build the modeling table: Set A + Set B features, one row per loan.

Usage:
    python -m src.features.build

Writes ``data/processed/features.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.data.load import load_all
from src.features.cashflow import build_cashflow_features
from src.features.traditional import build_traditional_features

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

ID_COLUMNS = ("loan_id", "account_id", "grant_date", "default")


def build_feature_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Assemble the full modeling table (Set A + Set B) keyed by loan_id."""
    traditional = build_traditional_features(tables)
    cashflow = build_cashflow_features(tables["loan"], tables["trans"])
    return traditional.merge(cashflow, on="loan_id", how="left")


def feature_sets(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (Set A columns, Set B columns) from a built feature table."""
    set_a = [c for c in df.columns if c.startswith("app_")]
    set_b = [c for c in df.columns if c.startswith("cf_")]
    return set_a, set_b


def main() -> int:
    tables = load_all()
    df = build_feature_table(tables)
    set_a, set_b = feature_sets(df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "features.csv"
    df.to_csv(out, index=False)

    print(f"Wrote {out}")
    print(f"  loans: {len(df)}  bad rate: {df['default'].mean():.4f}")
    print(f"  Set A (traditional): {len(set_a)} features")
    print(f"  Set B (cash-flow):   {len(set_b)} features")
    return 0


if __name__ == "__main__":
    sys.exit(main())

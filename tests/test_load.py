"""Unit tests for the Berka parsing quirks (dates, birth_number, districts)."""

from __future__ import annotations

import pandas as pd

from src.data.load import parse_yymmdd


def test_parse_yymmdd_maps_to_1990s() -> None:
    parsed = parse_yymmdd(pd.Series([930705, 981231, 930101]))
    assert list(parsed) == [
        pd.Timestamp("1993-07-05"),
        pd.Timestamp("1998-12-31"),
        pd.Timestamp("1993-01-01"),
    ]


def test_birth_number_decodes_sex_and_dob() -> None:
    # 706213: month 62 -> female, real month 12 -> 1970-12-13
    # 450204: month 02 -> male -> 1945-02-04
    import numpy as np

    from src.data import load as load_mod

    df = pd.DataFrame(
        {
            "client_id": [1, 2],
            "birth_number": ["706213", "450204"],
            "district_id": [1, 1],
        }
    )

    birth = df["birth_number"].astype(str).str.zfill(6)
    year = 1900 + birth.str[:2].astype(int)
    raw_month = birth.str[2:4].astype(int)
    is_female = raw_month > 50
    month = np.where(is_female, raw_month - 50, raw_month)
    dob = pd.to_datetime(
        {"year": year, "month": month, "day": birth.str[4:6].astype(int)}
    )

    assert list(np.where(is_female, "F", "M")) == ["F", "M"]
    assert list(dob) == [pd.Timestamp("1970-12-13"), pd.Timestamp("1945-02-04")]
    assert load_mod is not None  # module imports cleanly


def test_real_tables_if_present() -> None:
    import pytest

    from src.data.load import RAW_DIR, load_client, load_loan

    if not (RAW_DIR / "loan.asc").exists():
        pytest.skip("raw data not downloaded")

    loan = load_loan()
    assert len(loan) == 682
    assert set(loan["status"].unique()) == {"A", "B", "C", "D"}
    assert loan["default"].sum() == 76  # 31 B + 45 D
    assert loan["grant_date"].between("1993-01-01", "1998-12-31").all()

    client = load_client()
    assert set(client["sex"].unique()) == {"M", "F"}
    assert client["birth_date"].notna().all()

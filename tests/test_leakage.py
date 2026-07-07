"""Leakage guards: no feature may use data on or after the loan grant date.

Leakage is disqualifying in credit modeling — a model scored on
post-decision behavior is worthless at decision time. Two guards:

1. Poisoning test: inject extreme transactions ON and AFTER the grant date;
   every cash-flow feature must be bit-identical.
2. Truncation test: recomputing features from a ledger hard-truncated before
   the grant date must match features computed from the full ledger.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.cashflow import compute_loan_cashflow_features

GRANT_DATE = pd.Timestamp("1996-06-15")


def _make_ledger(dates: list[str], amounts: list[float]) -> pd.DataFrame:
    signed = np.array(amounts, dtype=float)
    balance = signed.cumsum()
    return pd.DataFrame(
        {
            "trans_id": range(1, len(dates) + 1),
            "account_id": 1,
            "trans_date": pd.to_datetime(dates),
            "type": np.where(signed > 0, "PRIJEM", "VYDAJ"),
            "amount": np.abs(signed),
            "signed_amount": signed,
            "balance": balance,
            "k_symbol": [""] * len(dates),
        }
    )


@pytest.fixture()
def pre_loan_ledger() -> pd.DataFrame:
    dates = ["1995-07-10", "1995-10-05", "1996-01-20", "1996-03-03", "1996-06-01"]
    amounts = [20000.0, -5000.0, 15000.0, -8000.0, 12000.0]
    return _make_ledger(dates, amounts)


def test_post_grant_transactions_do_not_change_any_feature(
    pre_loan_ledger: pd.DataFrame,
) -> None:
    clean = compute_loan_cashflow_features(pre_loan_ledger, GRANT_DATE)

    # Poison pills: a huge credit ON the grant date and a catastrophic
    # overdraft after it. If any feature moves, post-decision data leaked.
    poison = _make_ledger(
        ["1996-06-15", "1996-07-01", "1997-01-01"],
        [1_000_000.0, -2_000_000.0, -999_999.0],
    ).assign(k_symbol=["", "SANKC. UROK", "SANKC. UROK"])
    poisoned_ledger = pd.concat([pre_loan_ledger, poison], ignore_index=True)

    poisoned = compute_loan_cashflow_features(poisoned_ledger, GRANT_DATE)

    assert clean.keys() == poisoned.keys()
    for name in clean:
        np.testing.assert_equal(
            poisoned[name],
            clean[name],
            err_msg=f"Feature '{name}' leaked post-grant-date data",
        )


def test_features_match_hard_truncated_ledger(pre_loan_ledger: pd.DataFrame) -> None:
    extended = pd.concat(
        [
            pre_loan_ledger,
            _make_ledger(["1996-06-15", "1996-08-15"], [777.0, -777.0]),
        ],
        ignore_index=True,
    )
    truncated = extended[extended["trans_date"] < GRANT_DATE]

    from_full = compute_loan_cashflow_features(extended, GRANT_DATE)
    from_truncated = compute_loan_cashflow_features(truncated, GRANT_DATE)

    assert from_full == from_truncated


def test_grant_date_itself_is_excluded() -> None:
    """A transaction dated exactly at the observation point must be invisible."""
    ledger = _make_ledger(["1996-06-14", "1996-06-15"], [1000.0, 500_000.0])
    features = compute_loan_cashflow_features(ledger, GRANT_DATE)
    assert features["cf_3m_income_monthly"] == pytest.approx(1000.0 / 3)
    assert features["cf_3m_txn_per_month"] == pytest.approx(1 / 3)


def test_full_pipeline_has_no_future_window(tmp_path: object) -> None:
    """End-to-end: rebuild Set B on real data with the ledger truncated at each
    loan's grant date and require identical output to the standard build."""
    pytest.importorskip("pandas")
    from pathlib import Path

    raw = Path(__file__).resolve().parents[1] / "data" / "raw"
    if not (raw / "trans.asc").exists():
        pytest.skip("raw data not downloaded")

    from src.data.load import load_loan, load_trans
    from src.features.cashflow import build_cashflow_features

    loans = load_loan().sample(40, random_state=7)
    trans = load_trans()
    trans = trans[trans["account_id"].isin(set(loans["account_id"]))]

    standard = build_cashflow_features(loans, trans)

    cutoff = loans.set_index("account_id")["grant_date"]
    truncated_trans = trans[
        trans["trans_date"] < trans["account_id"].map(cutoff)
    ]
    truncated = build_cashflow_features(loans, truncated_trans)

    pd.testing.assert_frame_equal(
        standard.sort_values("loan_id").reset_index(drop=True),
        truncated.sort_values("loan_id").reset_index(drop=True),
    )

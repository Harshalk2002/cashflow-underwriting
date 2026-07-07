"""Set B — "cash-flow / open banking proxy" features.

Treats the Berka transaction ledger as if it were open-banking data pulled
at application time (US Section 1033 style). For each loan, features are
computed over 3/6/12-month windows ending the day BEFORE the grant date —
only pre-application behavior is visible.

k_symbol taxonomy used for spend categorization:
    essential:      SIPO (household/utilities), POJISTNE (insurance),
                    UVER (loan installment)
    bank charges:   SLUZBY (statement fees), SANKC. UROK (overdraft penalty)
    income-side:    DUCHOD (pension), UROK (interest credited)
    discretionary:  uncategorized debits (empty k_symbol)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS_MONTHS = (3, 6, 12)
DAYS_PER_MONTH = 30.44

ESSENTIAL_SYMBOLS = ("SIPO", "POJISTNE", "UVER")
PENALTY_SYMBOL = "SANKC. UROK"


def _slope(values: np.ndarray) -> float:
    """OLS slope of a sequence vs. its index; 0 for fewer than 2 points."""
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    return float(np.polyfit(x, values, 1)[0])


def _daily_balance(window: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Reconstruct the end-of-day balance series over [start, end]."""
    eod = (
        window.sort_values(["trans_date", "trans_id"])
        .groupby("trans_date")["balance"]
        .last()
    )
    idx = pd.date_range(start, end, freq="D")
    return eod.reindex(idx).ffill()


def _window_features(
    window: pd.DataFrame, months: int, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, float]:
    """Cash-flow features for one loan over one pre-application window."""
    p = f"cf_{months}m"
    if window.empty:
        return {}

    credits = window[window["signed_amount"] > 0]
    debits = window[window["signed_amount"] < 0]
    total_in = float(credits["amount"].sum())
    total_out = float(debits["amount"].sum())

    monthly_in = (
        credits.groupby(credits["trans_date"].dt.to_period("M"))["amount"].sum()
    )
    monthly_net = (
        window.groupby(window["trans_date"].dt.to_period("M"))["signed_amount"].sum()
    )
    income_mean = float(monthly_in.mean()) if len(monthly_in) else 0.0

    balance = _daily_balance(window, start, end)
    month_end_balance = balance.groupby(balance.index.to_period("M")).last().dropna()

    essential_out = float(
        debits.loc[debits["k_symbol"].isin(ESSENTIAL_SYMBOLS), "amount"].sum()
    )
    discretionary_out = float(
        debits.loc[debits["k_symbol"] == "", "amount"].sum()
    )
    max_withdrawal = float(debits["amount"].max()) if len(debits) else 0.0

    return {
        f"{p}_income_monthly": total_in / months,
        f"{p}_income_regularity_cv": (
            float(monthly_in.std(ddof=0) / monthly_in.mean())
            if len(monthly_in) >= 2 and monthly_in.mean() > 0
            else np.nan
        ),
        f"{p}_avg_balance": float(balance.mean()),
        f"{p}_min_balance": float(balance.min()),
        f"{p}_balance_volatility": float(balance.std(ddof=0)),
        f"{p}_days_negative_balance": int((balance < 0).sum()),
        f"{p}_sanction_txn_count": int((window["k_symbol"] == PENALTY_SYMBOL).sum()),
        f"{p}_spend_to_income": total_out / total_in if total_in > 0 else np.nan,
        f"{p}_essential_spend_ratio": (
            essential_out / total_out if total_out > 0 else np.nan
        ),
        f"{p}_discretionary_spend_ratio": (
            discretionary_out / total_out if total_out > 0 else np.nan
        ),
        f"{p}_net_cashflow_monthly": float(window["signed_amount"].sum()) / months,
        f"{p}_net_cashflow_trend": _slope(monthly_net.to_numpy(dtype=float)),
        f"{p}_txn_per_month": len(window) / months,
        f"{p}_max_withdrawal_to_income": (
            max_withdrawal / income_mean if income_mean > 0 else np.nan
        ),
        f"{p}_end_balance_trend": _slope(month_end_balance.to_numpy(dtype=float)),
    }


def compute_loan_cashflow_features(
    account_trans: pd.DataFrame, grant_date: pd.Timestamp
) -> dict[str, float]:
    """All windowed cash-flow features for one loan.

    ``account_trans`` must contain only this account's transactions; rows on
    or after ``grant_date`` are excluded here (and again by the leakage test).
    """
    pre = account_trans[account_trans["trans_date"] < grant_date]
    features: dict[str, float] = {
        "cf_history_months": (
            (grant_date - pre["trans_date"].min()).days / DAYS_PER_MONTH
            if len(pre)
            else 0.0
        )
    }
    end = grant_date - pd.Timedelta(days=1)
    for months in WINDOWS_MONTHS:
        start = grant_date - pd.DateOffset(months=months)
        window = pre[pre["trans_date"] >= start]
        features |= _window_features(window, months, start, end)
    return features


def build_cashflow_features(
    loans: pd.DataFrame, trans: pd.DataFrame
) -> pd.DataFrame:
    """Return one row per loan with Set B features (keyed by loan_id)."""
    trans_by_account = {
        account_id: group
        for account_id, group in trans.groupby("account_id", sort=False)
        if account_id in set(loans["account_id"])
    }
    rows = []
    for loan_id, account_id, grant_date in zip(
        loans["loan_id"], loans["account_id"], loans["grant_date"]
    ):
        account_trans = trans_by_account.get(account_id, trans.iloc[0:0])
        row = {"loan_id": loan_id}
        row |= compute_loan_cashflow_features(account_trans, grant_date)
        rows.append(row)
    return pd.DataFrame(rows)

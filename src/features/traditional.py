"""Set A — "traditional application" features.

Mimics what a card issuer sees on a paper application at decision time:
loan terms, applicant demographics, account tenure, and bureau-style
regional economics. No transaction behavior is used.

All features are computed as of the loan grant date (the observation point)
using only information available strictly before it.
"""

from __future__ import annotations

import pandas as pd


def build_traditional_features(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return one row per loan with Set A features and the default target."""
    loan = tables["loan"]
    account = tables["account"]
    disp = tables["disp"]
    client = tables["client"]
    card = tables["card"]
    district = tables["district"]

    owners = disp[disp["type"] == "OWNER"][["disp_id", "client_id", "account_id"]]

    df = (
        loan.merge(account[["account_id", "district_id", "open_date"]], on="account_id")
        .merge(owners, on="account_id")
        .merge(client[["client_id", "birth_date", "sex"]], on="client_id")
        .merge(
            district[
                [
                    "district_id",
                    "avg_salary",
                    "unemployment_96",
                    "urban_ratio",
                    "entrepreneurs_per_1000",
                ]
            ],
            on="district_id",
        )
    )

    # Card held at application time: issued strictly before the grant date.
    with_card = df.merge(
        card[["disp_id", "issue_date"]], on="disp_id", how="left"
    )
    has_card = (
        with_card["issue_date"].notna()
        & (with_card["issue_date"] < with_card["grant_date"])
    ).astype(int)

    features = pd.DataFrame(
        {
            "loan_id": df["loan_id"],
            "account_id": df["account_id"],
            "grant_date": df["grant_date"],
            "default": df["default"],
            "app_loan_amount": df["amount"],
            "app_duration_months": df["duration"],
            "app_monthly_payment": df["payments"],
            # No stated income exists in Berka; district average salary is the
            # standard income proxy for a payment-burden ratio.
            "app_payment_to_income": df["payments"] / df["avg_salary"],
            "app_account_tenure_days": (
                df["grant_date"] - df["open_date"]
            ).dt.days,
            "app_owner_age": (
                (df["grant_date"] - df["birth_date"]).dt.days / 365.25
            ),
            "app_owner_is_female": (df["sex"] == "F").astype(int),
            "app_district_avg_salary": df["avg_salary"],
            "app_district_unemployment": df["unemployment_96"],
            "app_district_urban_ratio": df["urban_ratio"],
            "app_district_entrepreneurs": df["entrepreneurs_per_1000"],
            "app_has_card": has_card,
        }
    )
    return features

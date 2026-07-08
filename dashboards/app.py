"""Streamlit dashboard — cash-flow underwriting champion vs challenger.

Run from the repo root (artifacts must exist — see README pipeline steps):
    streamlit run dashboards/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

CHAMPION = "prob_champion_logistic"
CHALLENGER = "prob_challenger_lgbm"

st.set_page_config(page_title="Cash-Flow Underwriting", layout="wide")


@st.cache_data
def load_artifacts() -> dict:
    return {
        "metrics": pd.read_csv(REPORTS / "cv_metrics.csv"),
        "oof": pd.read_csv(PROCESSED / "oof_predictions.csv"),
        "features": pd.read_csv(PROCESSED / "features.csv"),
        "shap": pd.read_csv(PROCESSED / "shap_importance.csv"),
        "swap": json.loads((REPORTS / "swap_set.json").read_text()),
    }


def approve_lowest_risk(prob: pd.Series, rate: float) -> pd.Series:
    return prob.rank(method="first") <= int(round(rate * len(prob)))


def decile_lift(y: np.ndarray, prob: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "p": prob})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), 10, labels=False) + 1
    overall = df["y"].mean()
    grouped = df.groupby("decile")["y"].agg(["mean", "sum", "count"])
    return grouped.assign(lift=grouped["mean"] / overall).reset_index()


def page_model_comparison(art: dict) -> None:
    st.header("Model comparison")
    st.caption(
        "Stratified 5-fold CV repeated 5x (25 folds), 682 loans, 11.1% bad rate. "
        "Curves below use out-of-fold probabilities."
    )
    metrics = art["metrics"].copy()
    metrics["AUC"] = metrics.apply(
        lambda r: f"{r.auc_mean:.3f} ± {r.auc_std:.3f}", axis=1
    )
    metrics["Gini"] = metrics.apply(
        lambda r: f"{r.gini_mean:.3f} ± {r.gini_std:.3f}", axis=1
    )
    metrics["KS"] = metrics.apply(lambda r: f"{r.ks_mean:.3f} ± {r.ks_std:.3f}", axis=1)
    st.dataframe(
        metrics[["model", "AUC", "Gini", "KS"]], hide_index=True, width="stretch"
    )

    oof = art["oof"]
    y = oof["default"].to_numpy()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("ROC (out-of-fold)")
        chart = pd.DataFrame()
        for label, col in [("Champion", CHAMPION), ("Challenger", CHALLENGER)]:
            fpr, tpr, _ = roc_curve(y, oof[col])
            auc = roc_auc_score(y, oof[col])
            chart = pd.concat(
                [
                    chart,
                    pd.DataFrame(
                        {"FPR": fpr, "TPR": tpr, "model": f"{label} ({auc:.3f})"}
                    ),
                ]
            )
        st.line_chart(chart, x="FPR", y="TPR", color="model", height=380)
    with col2:
        st.subheader("Decile lift — challenger")
        lift = decile_lift(y, oof[CHALLENGER].to_numpy())
        st.bar_chart(lift, x="decile", y="lift", height=380)
        st.caption("Bad-rate lift vs portfolio average by challenger score decile.")

    st.subheader("Calibration (challenger)")
    st.image(str(REPORTS / "figures" / "calibration_challenger.png"), width=520)


def page_shap(art: dict) -> None:
    st.header("What drives the lift — SHAP importance")
    top = art["shap"].head(20).iloc[::-1]
    top = top.assign(
        source=np.where(
            top["feature"].str.startswith("cf_"),
            "Cash-flow (Set B)",
            "Traditional (Set A)",
        )
    )
    st.bar_chart(
        top, x="mean_abs_shap", y="feature", color="source", height=550, horizontal=True
    )
    n_cf = (art["shap"].head(20)["feature"].str.startswith("cf_")).sum()
    st.caption(
        f"{n_cf} of the top 20 features are cash-flow attributes. "
        "Minimum balance, income regularity, and withdrawal shocks dominate."
    )
    st.image(str(REPORTS / "figures" / "shap_summary.png"), width=760)


def page_swap_set(art: dict) -> None:
    st.header("Swap-set explorer")
    oof = art["oof"]
    rate = st.slider("Approval rate", 0.50, 0.95, 0.80, 0.05)

    champ_app = approve_lowest_risk(oof[CHAMPION], rate)
    chall_app = approve_lowest_risk(oof[CHALLENGER], rate)
    swap_in = oof[chall_app & ~champ_app]
    swap_out = oof[champ_app & ~chall_app]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Champion approved bad rate", f"{oof.loc[champ_app, 'default'].mean():.2%}"
    )
    c2.metric(
        "Challenger approved bad rate", f"{oof.loc[chall_app, 'default'].mean():.2%}"
    )
    c3.metric(f"Swap-ins (n={len(swap_in)})", f"{swap_in['default'].mean():.2%} bad")
    c4.metric(f"Swap-outs (n={len(swap_out)})", f"{swap_out['default'].mean():.2%} bad")

    st.caption(
        "Swap-ins: approved only once cash-flow data is added. "
        "Swap-outs: approved on traditional data, declined with cash-flow visibility."
    )

    feats = art["features"]
    show_cols = [
        "loan_id",
        "default",
        "app_loan_amount",
        "app_payment_to_income",
        "cf_12m_min_balance",
        "cf_12m_income_regularity_cv",
        "cf_12m_sanction_txn_count",
        "cf_12m_days_negative_balance",
        "cf_6m_net_cashflow_trend",
    ]
    tab_in, tab_out = st.tabs(["Swap-ins", "Swap-outs"])
    with tab_in:
        st.dataframe(
            feats[feats["loan_id"].isin(swap_in["loan_id"])][show_cols],
            hide_index=True,
            width="stretch",
        )
    with tab_out:
        st.dataframe(
            feats[feats["loan_id"].isin(swap_out["loan_id"])][show_cols],
            hide_index=True,
            width="stretch",
        )


def page_applicant(art: dict) -> None:
    st.header("Single-applicant view")
    oof = art["oof"]
    feats = art["features"]
    merged = oof.merge(
        feats.drop(columns=["default", "account_id", "grant_date"]), on="loan_id"
    )

    pick = st.selectbox(
        "Loan",
        merged["loan_id"],
        format_func=lambda i: (
            f"Loan {i} — {'DEFAULTED' if int(merged.set_index('loan_id').loc[i, 'default']) else 'repaid'}"
        ),
    )
    row = merged.set_index("loan_id").loc[pick]

    c1, c2, c3 = st.columns(3)
    c1.metric("Champion score (PD, OOF)", f"{row[CHAMPION]:.3f}")
    c2.metric("Challenger score (PD, OOF)", f"{row[CHALLENGER]:.3f}")
    c3.metric("Actual outcome", "DEFAULT" if row["default"] else "REPAID")

    left, right = st.columns(2)
    with left:
        st.subheader("Traditional application view")
        trad = {
            "Loan amount (CZK)": f"{row['app_loan_amount']:,.0f}",
            "Term (months)": f"{row['app_duration_months']:.0f}",
            "Monthly payment": f"{row['app_monthly_payment']:,.0f}",
            "Payment-to-income proxy": f"{row['app_payment_to_income']:.2f}",
            "Account tenure (days)": f"{row['app_account_tenure_days']:.0f}",
            "Owner age": f"{row['app_owner_age']:.0f}",
            "District avg salary": f"{row['app_district_avg_salary']:,.0f}",
            "District unemployment": f"{row['app_district_unemployment']:.1f}%",
            "Has card": "yes" if row["app_has_card"] else "no",
        }
        st.table(pd.Series(trad, name="value"))
    with right:
        st.subheader("Cash-flow view (12m pre-application)")
        cf = {
            "Monthly income proxy": f"{row['cf_12m_income_monthly']:,.0f}",
            "Income regularity (CV)": f"{row['cf_12m_income_regularity_cv']:.2f}",
            "Average balance": f"{row['cf_12m_avg_balance']:,.0f}",
            "Minimum balance": f"{row['cf_12m_min_balance']:,.0f}",
            "Days negative": f"{row['cf_12m_days_negative_balance']:.0f}",
            "Overdraft penalties": f"{row['cf_12m_sanction_txn_count']:.0f}",
            "Spend-to-income": f"{row['cf_12m_spend_to_income']:.2f}",
            "Net cash-flow / month": f"{row['cf_12m_net_cashflow_monthly']:,.0f}",
            "Net cash-flow trend (6m)": f"{row['cf_6m_net_cashflow_trend']:,.0f}/mo",
        }
        st.table(pd.Series(cf, name="value"))


def main() -> None:
    st.title("Cash-Flow Underwriting — Quantifying the Open Banking Lift")
    missing = [
        p
        for p in [PROCESSED / "oof_predictions.csv", REPORTS / "cv_metrics.csv"]
        if not p.exists()
    ]
    if missing:
        st.error(
            "Artifacts missing — run the pipeline first:\n\n"
            "`python -m src.data.download && python -m src.features.build && "
            "python -m src.models.train && python -m src.analysis.swap_set`"
        )
        return

    art = load_artifacts()
    page = st.sidebar.radio(
        "View",
        [
            "Model comparison",
            "SHAP importance",
            "Swap-set explorer",
            "Single applicant",
        ],
    )
    if page == "Model comparison":
        page_model_comparison(art)
    elif page == "SHAP importance":
        page_shap(art)
    elif page == "Swap-set explorer":
        page_swap_set(art)
    else:
        page_applicant(art)


main()

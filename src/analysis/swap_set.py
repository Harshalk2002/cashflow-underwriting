"""Business analysis: swap sets and approval-rate vs bad-rate tradeoffs.

Uses out-of-fold probabilities so every applicant is scored by a model that
never saw them in training. The champion is the best traditional model
(logistic); the challenger is the best cash-flow model (LightGBM) — the
comparison is policy-vs-policy, not algorithm-vs-algorithm alone, mirroring
how an issuer would actually deploy each data stack.

Usage:
    python -m src.analysis.swap_set
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CHAMPION_COL = "prob_champion_logistic"
CHALLENGER_COL = "prob_challenger_lgbm"
TARGET_APPROVAL_RATE = 0.80


def approve_lowest_risk(prob: pd.Series, approval_rate: float) -> pd.Series:
    """Approve the ``approval_rate`` share of applicants with lowest risk."""
    n_approve = int(round(approval_rate * len(prob)))
    threshold_rank = prob.rank(method="first")
    return threshold_rank <= n_approve


def swap_set_analysis(df: pd.DataFrame, approval_rate: float) -> dict:
    """Who changes decision when cash-flow data is added, and how do they perform?"""
    champ_approve = approve_lowest_risk(df[CHAMPION_COL], approval_rate)
    chall_approve = approve_lowest_risk(df[CHALLENGER_COL], approval_rate)

    swap_in = df[chall_approve & ~champ_approve]  # newly approved
    swap_out = df[champ_approve & ~chall_approve]  # newly declined
    both = df[champ_approve & chall_approve]

    def bad_rate(frame: pd.DataFrame) -> float:
        return float(frame["default"].mean()) if len(frame) else float("nan")

    return {
        "approval_rate": approval_rate,
        "n_applicants": int(len(df)),
        "n_approved": int(chall_approve.sum()),
        "champion_approved_bad_rate": bad_rate(df[champ_approve]),
        "challenger_approved_bad_rate": bad_rate(df[chall_approve]),
        "n_swap_in": int(len(swap_in)),
        "n_swap_out": int(len(swap_out)),
        "n_unchanged_approved": int(len(both)),
        "swap_in_bad_rate": bad_rate(swap_in),
        "swap_out_bad_rate": bad_rate(swap_out),
        "swap_in_loan_ids": swap_in["loan_id"].tolist(),
        "swap_out_loan_ids": swap_out["loan_id"].tolist(),
    }


def tradeoff_curve(df: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    """Bad rate among approved applicants across approval rates."""
    rows = []
    for rate in np.arange(0.50, 0.99, 0.025):
        approved = df[approve_lowest_risk(df[prob_col], rate)]
        rows.append(
            {
                "approval_rate": round(float(rate), 3),
                "approved_bad_rate": float(approved["default"].mean()),
                "bads_approved": int(approved["default"].sum()),
            }
        )
    return pd.DataFrame(rows)


def plot_tradeoff(champ: pd.DataFrame, chall: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot(
        champ["approval_rate"] * 100,
        champ["approved_bad_rate"] * 100,
        "o-",
        lw=2,
        ms=4,
        label="Champion (traditional only)",
    )
    ax.plot(
        chall["approval_rate"] * 100,
        chall["approved_bad_rate"] * 100,
        "o-",
        lw=2,
        ms=4,
        label="Challenger (+ cash-flow)",
    )
    ax.axvline(TARGET_APPROVAL_RATE * 100, color="gray", ls=":", lw=1.5)
    ax.text(
        TARGET_APPROVAL_RATE * 100 + 0.5,
        ax.get_ylim()[1] * 0.05,
        "target 80%",
        color="gray",
        fontsize=9,
    )
    ax.set_xlabel("Approval rate (%)")
    ax.set_ylabel("Bad rate among approved (%)")
    ax.set_title("Approval-rate vs bad-rate tradeoff (out-of-fold)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    df = pd.read_csv(PROCESSED_DIR / "oof_predictions.csv")

    swap = swap_set_analysis(df, TARGET_APPROVAL_RATE)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "swap_set.json").write_text(json.dumps(swap, indent=2))

    champ_curve = tradeoff_curve(df, CHAMPION_COL)
    chall_curve = tradeoff_curve(df, CHALLENGER_COL)
    champ_curve.assign(model="champion").pipe(
        lambda a: pd.concat([a, chall_curve.assign(model="challenger")])
    ).to_csv(REPORTS_DIR / "tradeoff_curves.csv", index=False)
    plot_tradeoff(
        champ_curve, chall_curve, FIGURES_DIR / "approval_badrate_tradeoff.png"
    )

    print(f"At {TARGET_APPROVAL_RATE:.0%} approval:")
    print(f"  champion approved bad rate:   {swap['champion_approved_bad_rate']:.3%}")
    print(f"  challenger approved bad rate: {swap['challenger_approved_bad_rate']:.3%}")
    print(
        f"  swap-ins  n={swap['n_swap_in']:3d}  bad rate {swap['swap_in_bad_rate']:.3%}"
    )
    print(
        f"  swap-outs n={swap['n_swap_out']:3d}  bad rate {swap['swap_out_bad_rate']:.3%}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

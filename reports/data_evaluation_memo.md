# Internal Memo — Cash-Flow Data Evaluation for Underwriting

**To:** Credit Policy Committee
**From:** Data Strategy — New Data Sources Evaluation
**Re:** Go/no-go on incorporating open-banking cash-flow attributes into consumer lending underwriting
**Date:** July 2026

## Objective

Quantify the incremental underwriting value of transaction-level cash-flow
data (the class of data available via US Open Banking / Section 1033
permissioned sharing) over traditional application data alone, using a
public benchmark portfolio.

## Data evaluated

Czech "Berka" retail banking dataset (PKDD'99): 682 installment loans with
known repayment outcomes (11.1% bad rate; bad = status B/D), linked to ~1M
account transactions. Traditional set = loan terms, applicant demographics,
account tenure, district economics (12 attributes). Cash-flow set = 46
attributes over 3/6/12-month pre-application windows: income level and
regularity, balance levels/volatility, days negative, overdraft-penalty
events, spend composition, cash-flow trends.

## Methodology

Observation point = loan grant date; features use only strictly-prior data,
enforced by automated leakage tests (poisoned-ledger and truncation-
equivalence). Champion = best model on traditional data; challenger adds
cash-flow attributes. Logistic regression (scorecard-style) and LightGBM,
both class-weighted; stratified 5-fold CV repeated 5 times (n=682 is small —
all metrics reported as mean ± std over 25 folds; decisions use out-of-fold
scores only).

## Results — incremental lift

| Model | AUC | Gini | KS |
|---|---|---|---|
| Champion — logistic (traditional) | 0.676 ± 0.064 | 0.352 | 0.352 |
| Champion — LightGBM (traditional) | 0.635 ± 0.046 | 0.269 | 0.317 |
| Challenger — logistic (+ cash-flow) | 0.864 ± 0.045 | 0.729 | 0.618 |
| **Challenger — LightGBM (+ cash-flow)** | **0.908 ± 0.037** | **0.816** | **0.719** |

Cash-flow attributes add **+0.23 AUC** over the best traditional model — far
outside fold noise. Top drivers (SHAP): minimum balance (3/6/12m), income
regularity (CV of monthly inflows), max withdrawal-to-income, balance
volatility, and prior overdraft-penalty events. Pre-application overdraft
penalties alone separate 89% vs 7.8% bad rates.

## Swap-set analysis (fixed 80% approval rate)

| | Champion | Challenger |
|---|---|---|
| Approved bad rate | 8.97% | **2.93%** |

Adding cash-flow data swaps 90 applicants in each direction (16.5% of
volume). **Swap-ins default at 1.1%; swap-outs at 37.8%.** The data does not
merely re-rank the margin — it identifies a materially different, and
materially better, book at the same approval rate: a ~67% reduction in
approved-book bad rate with zero volume given up. Equivalently, the issuer
could hold today's loss rate and expand approvals into thin-file applicants
whose cash flows are healthy.

## Limitations

- **Small sample:** 682 loans, 76 bads. CIs are wide; point estimates should
  not be treated as production expectations.
- **Vintage/geography:** 1993–1998 Czech bank data. Product terms, spending
  categories, and macro conditions differ from a modern US card portfolio.
- **Single institution, approved-only population:** no reject inference;
  swap-in performance is estimated on booked loans only.
- **Income proxy:** no stated income exists; district salary stands in for
  the application DTI, which likely understates the champion's ceiling
  somewhat.
- Findings are directional evidence of mechanism (liquidity buffers and
  income stability predict default), consistent with published US
  cash-flow-underwriting research (e.g., FinRegLab).

## Recommendation — GO (pilot)

Proceed to a pilot with a production open-banking data provider: run
challenger scores in shadow mode on 2–3 recent application vintages,
validate the swap-set on mature outcomes, and pressure-test attribute
stability and coverage rates. The magnitude of lift observed here — and its
concentration in liquidity and income-stability attributes that map directly
to Section 1033 data — justifies the pilot cost even if production lift is a
fraction of the benchmark result.

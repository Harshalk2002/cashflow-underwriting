# Cash-Flow Underwriting — Quantifying the Lift from Open Banking Data

US consumer lending is entering the open banking era: CFPB **Section 1033**
rulemaking gives consumers the right to share their bank transaction data,
and issuers are racing to decide whether permissioned cash-flow data should
sit alongside the bureau in underwriting. This project answers the question
the way a credit strategy team would: build a **champion model on
traditional application data**, a **challenger that adds cash-flow
attributes**, and measure the difference where it matters — **ranking power,
and the swap set at a fixed approval rate**. The testbed is the public Czech
"Berka" dataset (PKDD'99): 682 installment loans with outcomes linked to ~1M
account transactions, treated as a stand-in for the account feed an
aggregator would deliver at application time.

**Result: cash-flow attributes add +0.23 AUC over the best traditional
model, and at a fixed 80% approval rate they cut the approved-book bad rate
from 9.0% to 2.9% — a 67% loss reduction with zero volume given up.**

## Architecture

```mermaid
flowchart LR
    A[Berka raw tables<br/>account, client, disp, card,<br/>district, loan, order, trans] --> B[src/data/load.py<br/>YYMMDD dates, birth_number<br/>sex decoding, k_symbol taxonomy]
    B --> C[src/features/traditional.py<br/>Set A - 12 application features]
    B --> D[src/features/cashflow.py<br/>Set B - 46 cash-flow features<br/>3/6/12-month pre-loan windows]
    C --> E[src/features/build.py<br/>features.csv - 682 loans]
    D --> E
    T[tests/test_leakage.py<br/>poisoned-ledger + truncation guards] -.enforces observation point.-> D
    E --> F[src/models/train.py<br/>champion vs challenger<br/>LR + LightGBM, 5x5 stratified CV]
    F --> G[src/analysis/swap_set.py<br/>swap sets, approval/bad-rate curves]
    F --> H[reports/ - metrics, SHAP, memo]
    G --> H
    H --> I[dashboards/app.py<br/>Streamlit]
```

## Results

Stratified 5-fold CV repeated 5× (25 folds), 682 loans, 11.1% bad rate
(default = loan status B or D). Mean ± std across folds:

| Model | Features | AUC | Gini | KS |
|---|---|---|---|---|
| Champion — Logistic | traditional (12) | 0.676 ± 0.064 | 0.352 ± 0.129 | 0.352 ± 0.098 |
| Champion — LightGBM | traditional (12) | 0.635 ± 0.046 | 0.269 ± 0.091 | 0.317 ± 0.069 |
| Challenger — Logistic | + cash-flow (58) | 0.864 ± 0.045 | 0.729 ± 0.091 | 0.618 ± 0.082 |
| **Challenger — LightGBM** | + cash-flow (58) | **0.908 ± 0.037** | **0.816 ± 0.074** | **0.719 ± 0.087** |

### Swap-set analysis (fixed 80% approval rate, out-of-fold scores)

| | Champion | Challenger |
|---|---|---|
| Approved bad rate | 8.97% | **2.93%** |

Adding cash-flow data swaps **90 applicants in and 90 out** (16.5% of
volume). The swap-ins default at **1.1%**; the swap-outs at **37.8%**. Top
SHAP drivers of the lift: 3/6/12-month **minimum balance**, **income
regularity** (CV of monthly inflows), **max withdrawal-to-income**, balance
volatility, and prior **overdraft-penalty events** (which alone separate 89%
vs 7.8% bad rates).

![ROC curves](reports/figures/roc_curves.png)
![Approval vs bad rate](reports/figures/approval_badrate_tradeoff.png)

The full one-page vendor-evaluation write-up — methodology, swap-set
findings, limitations, go/no-go — is in
[`reports/data_evaluation_memo.md`](reports/data_evaluation_memo.md).
Feature definitions: [`docs/feature_dictionary.md`](docs/feature_dictionary.md).

## Leakage discipline

The observation point is the **loan grant date**; every feature uses only
strictly-prior data. This is enforced, not assumed —
[`tests/test_leakage.py`](tests/test_leakage.py) injects poison transactions
on/after the grant date and requires bit-identical features, and rebuilds
Set B from a hard-truncated ledger on real data requiring identical output.

## Setup & run

```bash
git clone https://github.com/Harshalk2002/cashflow-underwriting.git
cd cashflow-underwriting
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Full pipeline (≈90 seconds end to end)
python -m src.data.download      # Kaggle if configured, else GitHub mirror
python -m src.features.build     # 58 features for 682 loans
python -m src.models.train       # 5x5 CV, ROC/calibration/SHAP artifacts
python -m src.analysis.swap_set  # swap sets + tradeoff curves

pytest                            # leakage guards + parsing tests
streamlit run dashboards/app.py   # dashboard at localhost:8501
```

Data download is reproducible via `src/data/download.py` (Kaggle CLI first —
`kaggle datasets list -s berka` — falling back to a GitHub mirror of the
original PKDD'99 `.asc` files). Manual fallback: place the eight Berka
tables (`account, card, client, disp, district, loan, order, trans` as
`.asc`) in `data/raw/`.

## Dashboard

| | |
|---|---|
| ![Model comparison](docs/img/dashboard_model_comparison.png) | ![Swap-set explorer](docs/img/dashboard_swap_set.png) |
| ![SHAP importance](docs/img/dashboard_shap.png) | ![Single applicant](docs/img/dashboard_applicant.png) |

Four views: champion/challenger metrics with OOF ROC and decile lift, SHAP
importance split by data source, an interactive swap-set explorer with an
approval-rate slider, and a single-applicant screen showing the traditional
application next to the cash-flow view — the "why was this decision
different" screen.

## Limitations & next steps

- **Small sample** — 682 loans / 76 bads: metrics carry wide intervals
  (reported ± std); the headline lift should be read as directional, which
  is why the memo leans on the swap-set mechanism rather than the point
  estimate.
- **1990s Czech data** — different product, economy, and payment rails than
  a modern US card portfolio; category taxonomy (`k_symbol`) is coarser
  than aggregator categorization.
- **Booked-loans-only** — no reject inference; swap-in performance is
  observed on approved loans.
- **Next steps**: probability calibration for pricing use, reject
  inference sensitivity, attribute-stability (PSI) monitoring design, fair
  lending review of cash-flow attributes, and a repeat on a modern
  cash-flow dataset (e.g., aggregator sandbox data).

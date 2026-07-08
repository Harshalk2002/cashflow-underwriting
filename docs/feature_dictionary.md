# Feature Dictionary

Observation point: the **loan grant date**. Every feature uses only data
strictly before that date (enforced by `tests/test_leakage.py`).

Amounts are in CZK (1990s Czech koruna). Cash-flow features are computed over
3-, 6-, and 12-month windows ending the day before the grant date; the window
length appears in the feature name (`cf_3m_*`, `cf_6m_*`, `cf_12m_*`).

## Set A — Traditional application features (prefix `app_`)

| Feature | Definition |
|---|---|
| `app_loan_amount` | Requested loan principal. |
| `app_duration_months` | Loan term in months. |
| `app_monthly_payment` | Contractual monthly installment. |
| `app_payment_to_income` | Monthly installment divided by the average gross monthly salary in the account's district. Berka has no stated income, so district salary is the income proxy — the same role a stated-income DTI plays on a card application. |
| `app_account_tenure_days` | Days between account opening and the loan grant date. |
| `app_owner_age` | Account owner's age in years at grant date (decoded from `birth_number`). |
| `app_owner_is_female` | 1 if the owner is female (birth month encoded +50). |
| `app_district_avg_salary` | Average gross monthly salary in the account's district. |
| `app_district_unemployment` | District unemployment rate, 1996. |
| `app_district_urban_ratio` | Share of district population living in urban areas. |
| `app_district_entrepreneurs` | Entrepreneurs per 1,000 inhabitants in the district. |
| `app_has_card` | 1 if a bank card was issued to the owner before the grant date. |

## Set B — Cash-flow / open-banking proxy features (prefix `cf_`)

One global feature:

| Feature | Definition |
|---|---|
| `cf_history_months` | Months of transaction history available before the grant date. |

The following 15 features are computed **per window** (3m / 6m / 12m),
giving 45 windowed features:

| Feature (per window) | Definition |
|---|---|
| `income_monthly` | Total credits into the account divided by window length — a monthly income proxy from observed inflows. |
| `income_regularity_cv` | Coefficient of variation (std/mean) of calendar-month inflow totals. Low = steady salary-like income; high = lumpy, irregular income. |
| `avg_balance` | Mean of the reconstructed end-of-day balance series. |
| `min_balance` | Lowest end-of-day balance reached in the window. |
| `balance_volatility` | Standard deviation of the daily balance series. |
| `days_negative_balance` | Count of days the end-of-day balance was below zero. |
| `sanction_txn_count` | Number of `SANKC. UROK` (sanction interest) transactions — the bank's penalty for a negative balance; an overdraft-fee proxy. |
| `spend_to_income` | Total debits divided by total credits. Above 1 means the account is being drawn down. |
| `essential_spend_ratio` | Share of spend with essential k_symbols: `SIPO` (household/utilities), `POJISTNE` (insurance), `UVER` (loan installments). |
| `discretionary_spend_ratio` | Share of spend with no k_symbol category — uncategorized, mostly discretionary outflows. |
| `net_cashflow_monthly` | (Credits − debits) per month — average monthly savings or dissaving. |
| `net_cashflow_trend` | OLS slope of monthly net cash-flow across the window. Negative = finances deteriorating into the application. |
| `txn_per_month` | Transaction count per month — account activity/velocity. |
| `max_withdrawal_to_income` | Largest single withdrawal divided by average monthly inflows — a shock/lumpiness indicator. |
| `end_balance_trend` | OLS slope of month-end balances — is the account balance building or eroding? |

### k_symbol taxonomy used

| k_symbol | Meaning | Treatment |
|---|---|---|
| `SIPO` | Household/utility payment | Essential spend |
| `POJISTNE` | Insurance payment | Essential spend |
| `UVER` | Loan installment | Essential spend |
| `SLUZBY` | Statement/service fee | Bank charge |
| `SANKC. UROK` | Sanction interest (negative balance penalty) | Distress marker |
| `UROK` | Interest credited | Income side |
| `DUCHOD` | Pension credit | Income side |
| (empty) | Uncategorized | Discretionary spend |

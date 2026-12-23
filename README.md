# Customer Churn & Value-Aware Retention Analytics

**Python · SQL (SQLite) · Power BI · Scikit-learn**

An end-to-end telecom churn analytics project that connects descriptive business reporting, reliable probability estimation, and illustrative retention decision-making under budget constraints.

[Customer analytics](#customer-analytics) | [Predictive evaluation](#predictive-evaluation) | [Retention strategy](#retention-strategy) | [Reproducibility](#reproducibility)

## Project at a glance

| Business analytics | Machine learning |
|---|---|
| 1,894 training-cohort customer records | Validated group-aware split of 3,150 observations |
| Eight SQL queries and two Power BI report pages | Logistic Regression and sigmoid recalibration |
| Risk, customer volume, and segment comparison | Held-out evaluation and retention policy simulation |

## Customer analytics

**Business question:** Which customer segments show elevated churn, and which segments contribute the most churn cases?

![Customer churn overview](dashboard/churn_overview.png)

| KPI | Training cohort |
|---|---:|
| Customers | 1,894 |
| Churn cases | 299 |
| Retained customers | 1,595 |
| Observed churn rate | 15.79% |

### Key findings

- Complaint-related churn rates were 81.63% (120/147) versus 10.25% (179/1,747) without complaints. Despite lower risk, the larger non-complaint segment contributed more churn cases.
- Pay-as-you-go customers accounted for 295 of 299 observed churn cases.
- Customers without recorded calls had a 52.50% observed churn rate. Low usage and shorter subscription tenure warrant investigation, rather than causal conclusions.

![Retention opportunities](dashboard/retention_opportunities.png)

**Analytics files:** [business findings](docs/customer_churn_analytics.md) · [SQL queries](sql/) · [Power BI project](dashboard/Customer_Churn_Analysis.pbip) · [reproducible export](scripts/build_analytics.py)

## Predictive evaluation

The approved Logistic Regression pipeline uses leakage-aware preprocessing and a frozen group-aware split: 1,894 Train, 628 Calibration, and 628 Test observations. The base model is fitted only on Train, while the sigmoid calibrator is fitted on Calibration. Final Test is not used for model selection.

| Held-out metric | Raw | Sigmoid |
|---|---:|---:|
| ROC-AUC | 0.9311 | 0.9311 |
| Average precision | 0.7492 | 0.7492 |
| Brier score | 0.0709 | 0.0709 |
| Log loss | 0.2241 | 0.2227 |
| Precision at 0.5 | 0.7963 | 0.8077 |
| Recall at 0.5 | 0.4388 | 0.4286 |

![Reliability diagram](docs/results/reliability_diagram.svg)

Sigmoid recalibration produced a small log-loss improvement, while ranking metrics remained unchanged. This does not establish a substantial calibration improvement.

See the [feature governance](docs/feature_governance.md), [frozen split](docs/split_protocol.md), [robustness analysis](docs/robustness_summary.md), and [evaluation protocol](docs/calibration_protocol.md).

## Retention strategy

Risk-only and value-aware targeting are compared at fixed outreach quotas. At a 20% quota (125 contacts):

| Policy | Observed churn cases captured | Captured relative-value proxy |
|---|---:|---:|
| Risk-only | 75 | 26.48 |
| Value-aware | 52 | 33.70 |

![Risk and value trade-offs](docs/results/retention_tradeoffs.svg)

Value-aware targeting captured approximately 27% more relative value but fewer observed churn cases. Both fixed-quota strategies had negative simulated net utility under the assumed costs and intervention success rate.

A separate, post-hoc budget-cap scenario selected 22 eligible customers with positive expected utility. It was explored after observing Test results and needs independent validation. No real-world profitability or causal uplift is claimed.

**Technical files:** [final evaluation](docs/final_evaluation.md) · [aggregate results](docs/results/) · [experiments](experiments/)

## Reproducibility

Reference environment: Python 3.13.2 on Windows. The [environment documentation](docs/environment.md) records dependency and reproducibility details. Obtain the original UCI snapshot as described in [data provenance](data/README.md) at `data/raw/iranian_churn.csv`.

    py -3.13 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m experiments.validate_split_manifest
    .\.venv\Scripts\python.exe scripts/build_analytics.py

Open the Power BI project and update the local CSV input path if required. The generated database, CSV and Power BI cache are ignored by Git.

The full reproducible predictive and decision analysis commands are in the [final evaluation](docs/final_evaluation.md).

**Validation:** all 30 automated tests passed, including a test verifying that changes to Test rows do not affect base-model or calibrator fitting.

    .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

## Limitations

The dataset is historical and has no verified customer identifiers or observed retention intervention outcomes. Churn associations are descriptive, not causal. Customer Value is a relative proxy, not verified currency, and utility results depend on illustrative assumptions. Deployment requires independent, prospective evaluation and credible intervention-effect estimates.

## Data source

[UCI Iranian Churn Dataset](https://doi.org/10.24432/C5JW3Z), dataset ID 563, CC BY 4.0. Predictors summarize the first nine months; churn is measured at the end of month twelve. The original dataset is excluded from Git.

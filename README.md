# Reliable Value-Aware Churn Decisions

A reproducible machine learning portfolio project investigating how
churn predictions can support reliable customer retention decisions.

## Research focus

- Data integrity and feature governance
- Leakage-aware model evaluation
- Probability calibration
- Value-aware retention targeting under limited budgets
- Decision stability and sensitivity analysis

## Dataset

UCI Iranian Churn Dataset, ID 563.
DOI: https://doi.org/10.24432/C5JW3Z

## Customer churn analytics

A descriptive customer analytics module built with Python, SQLite, and Power BI. It uses only the validated training cohort (1,894 customers), preserving the calibration and test partitions for model evaluation.

**Key result:** overall observed churn was 15.79%. Customers with complaints had an 81.63% churn rate, compared with 10.25% without complaints. Risk and churn volume are considered separately to support retention planning.

![Executive dashboard](dashboard/churn_overview.png)

![Retention opportunities](dashboard/retention_opportunities.png)

- [SQL analysis](sql/)
- [Reproducible export](scripts/build_analytics.py)
- [Power BI project](dashboard/Customer_Churn_Analysis.pbip)
- [Findings and limitations](docs/customer_churn_analytics.md)

## Current status

The project now includes reproducible customer analytics, a two-page Power BI report, group-aware model development, sigmoid calibration, held-out test evaluation, and illustrative value-aware retention policy analysis. All 30 automated tests passed.

## Final evaluation highlights

- Held-out test ROC-AUC: **0.9311**; average precision: **0.7492**.
- Sigmoid recalibration reduced log loss from **0.2241 to 0.2227**, with comparable Brier scores and unchanged ranking metrics.
- At a 20% outreach quota, value-aware targeting captured approximately **27% more relative customer value** than risk-only targeting, but fewer churn cases.
- Fixed-quota policies were negative under the illustrative cost and success assumptions. A separate post-hoc positive-utility scenario selected 22 eligible customers with positive expected utility. This requires independent validation.

![Reliability diagram](docs/results/reliability_diagram.svg)

![Retention trade-offs](docs/results/retention_tradeoffs.svg)

See the [final evaluation and decision analysis](docs/final_evaluation.md), the [frozen protocol](docs/calibration_protocol.md), and [aggregate results](docs/results/).

## Reproducing the initial audits

Run these commands from the repository root after installing pandas:

python experiments/data_integrity_audit.py
python experiments/feature_semantics_audit.py

## Important limitations

The dataset does not provide observed retention-intervention outcomes.
Any future intervention utility calculations will therefore rely on
explicit simulation assumptions, not causal effect estimates.

## Environment and validation

Reference environment: Windows, Python 3.13.2.

Direct dependencies are listed in `requirements.txt`.
The recorded environment snapshot is in `requirements-lock.txt`.

For setup and reproducibility limitations, see [Environment](docs/environment.md).

### Install dependencies

From the repository root:

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

### Validate the frozen split

The original dataset must be available at `data/raw/iranian_churn.csv`.

    .\.venv\Scripts\python.exe -m experiments.validate_split_manifest

For the split design and limitations, see [Split Protocol](docs/split_protocol.md).

### Run automated tests

    .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

The tests use temporary synthetic data and do not modify the frozen v1 split.

### Check installed dependencies

    .\.venv\Scripts\python.exe -m pip check

## Robustness and sensitivity analyses

Four Train-only sensitivity analyses have been completed:

- Complains ablation: removing Complains substantially reduced predictive performance.
- Charge Amount encoding: numeric and one-hot representations produced similar results; numeric encoding is retained provisionally.
- Age Group encoding: one-hot encoding performed modestly better than ordinal encoding.
- Regularization sensitivity: C = 1.0 and C = 10.0 produced similar results; C = 1.0 is retained provisionally.

All comparisons use group-aware cross-validation within Train.

These findings support provisional modeling decisions. They do not establish causal relationships or statistical significance.

The reserved Calibration and Test partitions have not been used.

See [Robustness and Sensitivity Summary](docs/robustness_summary.md) for the consolidated findings and links to individual experiments.

## Next steps

- Validate predictive performance on an independent, prospective customer cohort.
- Verify the economic meaning of Customer Value and actual intervention costs.
- Estimate retention intervention effects from appropriately designed experiments before deployment.

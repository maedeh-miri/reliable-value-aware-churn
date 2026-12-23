# Customer Churn Analytics

## Business objective
Identify customer segments with elevated observed churn and distinguish churn risk from customer volume to support retention planning.

## Data and methodology
- Source: [UCI Iranian Churn Dataset](https://doi.org/10.24432/C5JW3Z), CC BY 4.0.
- Analysis cohort: 1,894 training records from the validated, frozen group-aware split.
- Predictors describe the first nine months; churn is observed at the end of month twelve.
- Calibration and test partitions are excluded from target-linked exploratory analysis.
- SQLite queries, reproducible Python export, and a two-page Power BI report support the analysis.

## Key findings
- Overall churn: 299 of 1,894 customers (15.79%).
- Complaint churn rates: 81.63% (120/147) versus 10.25% (179/1,747) without complaints.
- Pay-as-you-go customers account for 295 of 299 observed churn cases.
- Customers with fewer than 12 months of subscription show a 40.58% churn rate (28/69).
- Customers with no recorded calls show a 52.50% churn rate (42/80).
- Pay-as-you-go customers with complaints have high observed risk (116/135), while those without complaints have greater churn volume (179 cases).

## Limitations
These findings describe the training cohort and do not establish causal relationships, intervention effects, or future churn probabilities. Small customer segments require cautious interpretation. Calibration and final testing are documented separately in the [final evaluation](final_evaluation.md).

## Reproduction
From the repository root, run:

    .\.venv\Scripts\python.exe scripts/build_analytics.py

This validates the frozen split and generates the local SQLite database and dashboard CSV. Open the Power BI report and update its CSV source path if required.

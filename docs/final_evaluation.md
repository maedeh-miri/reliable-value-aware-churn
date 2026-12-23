# Final Evaluation and Value-Aware Retention

## Evaluation design
The frozen model and sigmoid recalibrator were specified before final test evaluation. The base model was fit on Train (1,894), recalibration on Calibration (628), and final evaluation on Test (628). See [protocol](calibration_protocol.md).

## Held-out test results

| Metric | Raw | Sigmoid |
|---|---:|---:|
| ROC-AUC | 0.9311 | 0.9311 |
| Average precision | 0.7492 | 0.7492 |
| Brier score | 0.0709 | 0.0709 |
| Log loss | 0.2241 | 0.2227 |
| Precision at 0.5 | 0.7963 | 0.8077 |
| Recall at 0.5 | 0.4388 | 0.4286 |
| F1 at 0.5 | 0.5658 | 0.5600 |

Sigmoid recalibration produced a small log-loss improvement, with unchanged ranking metrics and slightly lower recall at the fixed 0.5 threshold. Brier scores agree to four decimal places. This is not evidence of a large calibration improvement.

![Reliability diagram](results/reliability_diagram.svg)

## Fixed-quota retention policies
At 20% quota (125 contacts), risk-only targeting captured 75 observed churn cases and 26.48 relative-value units; value-aware targeting captured 52 cases and 33.70 units. The latter captured approximately 27% more relative value at the cost of fewer churn cases.

All fixed-quota policies had negative simulated net utility under the assumed 20% success probability and 0.1 contact cost. No profitability claim is made.

![Risk and value trade-off](results/retention_tradeoffs.svg)

## Sensitivity and targeting stability
At 20% quota the expected break-even contact cost was 0.0458 for risk-only and 0.0560 for value-aware targeting. Risk-only selections were unchanged by monotonic recalibration; value-aware selections retained 93.55%, 96.00%, and 97.34% overlap across the three quotas.

## Post-hoc exploratory positive-utility policy
Treating budget as a cap rather than a fixed spending quota selected 22 eligible customers with positive expected utility. Expected net utility was +1.2457 relative units, compared with zero for no contact. The retrospective scenario proxy was +1.9744 units. These exploratory results were obtained after test results were observed; they are not independently validated and do not establish causal uplift or actual profit.

## Reproduction
From the repository root:

    .\.venv\Scripts\python.exe -m experiments.probability_calibration
    .\.venv\Scripts\python.exe -m experiments.final_test_evaluation
    .\.venv\Scripts\python.exe -m experiments.retention_policy
    .\.venv\Scripts\python.exe -m experiments.retention_sensitivity
    .\.venv\Scripts\python.exe -m experiments.exploratory_positive_utility
    .\.venv\Scripts\python.exe scripts/plot_final_results.py

All 30 automated tests passed. Aggregate outputs are in [results](results/).

## Limitations
The split is not chronological and verified customer identifiers are unavailable. Customer Value is a relative proxy, not verified currency. Intervention success and contact cost are explicitly simulated assumptions. Future deployment requires independent prospective validation and observed intervention outcomes.

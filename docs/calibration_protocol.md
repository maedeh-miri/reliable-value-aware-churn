# Probability Calibration and Evaluation Protocol

## Frozen configuration
- Base model: existing Logistic Regression pipeline, C=1, with its approved features and preprocessing.
- Base fitting: Train only (1,894 records).
- Sigmoid recalibration: Calibration only (628 records), logistic regression on raw decision scores with C=1e6.
- Final comparison: untouched Test partition (628 records).
- Both raw and calibrated probabilities will be reported. No recalibration or model selection based on test results.

## Evaluation metrics
Brier score, log loss, ROC-AUC, average precision, and a reliability diagram with eight quantile bins. Precision, recall and F1 will be reported at the fixed 0.5 threshold.

## Retention decision scenario
Compare probability-only and value-aware targeting at fixed outreach quotas of 10%, 20%, and 30% of the test cohort. Customer Value is a relative proxy, not verified currency. Normalize by the median positive value in Train. Simulate a 20% conditional retention success probability and a contact cost of 0.1 normalized value units. These are illustrative assumptions, not estimated causal effects or actual business costs.

The value-aware score is calibrated probability multiplied by normalized customer value. Compare observed churn capture, captured value proxy, and simulated net utility. Do not select or tune policies using test labels.

"""Evaluate frozen raw and calibrated probabilities on Test."""
import json
from pathlib import Path
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss, log_loss, roc_auc_score,
    average_precision_score, precision_score, recall_score, f1_score
)
from experiments.probability_calibration import fit_models
from experiments.validate_split_manifest import main as validate_frozen_split


def load_final_evaluation():
    validate_frozen_split()
    data = pd.read_csv('data/raw/iranian_churn.csv')
    manifest = pd.read_csv('data/splits/v1_manifest.csv')
    features = json.loads(Path('data/splits/v1_metadata.json').read_text(encoding='utf-8'))['grouping_columns']
    model, calibrator = fit_models(data, manifest, features)
    test = data.iloc[manifest.loc[manifest['split'] == 'test', 'row_index']].copy()
    raw = model.predict_proba(test[features])[:, 1]
    scores = model.decision_function(test[features]).reshape(-1, 1)
    calibrated = calibrator.predict_proba(scores)[:, 1]
    return data, manifest, test, raw, calibrated


def evaluate(y, probabilities):
    predicted = (probabilities >= 0.5).astype(int)
    return {
        'brier': brier_score_loss(y, probabilities),
        'log_loss': log_loss(y, probabilities),
        'roc_auc': roc_auc_score(y, probabilities),
        'average_precision': average_precision_score(y, probabilities),
        'precision': precision_score(y, predicted, zero_division=0),
        'recall': recall_score(y, predicted, zero_division=0),
        'f1': f1_score(y, predicted, zero_division=0)
    }


def main():
    _, _, test, raw, calibrated = load_final_evaluation()
    y = test['Churn']
    results = pd.DataFrame([
        {'model': name, **evaluate(y, p)}
        for name, p in [('raw', raw), ('sigmoid', calibrated)]
    ])
    curves = []
    for name, p in [('raw', raw), ('sigmoid', calibrated)]:
        observed, predicted = calibration_curve(y, p, n_bins=8, strategy='quantile')
        curves.append(pd.DataFrame({'model': name, 'mean_predicted': predicted, 'observed_rate': observed}))

    output = Path('docs/results')
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / 'final_test_metrics.csv', index=False)
    pd.concat(curves, ignore_index=True).to_csv(output / 'reliability_curve.csv', index=False)
    print('Test rows:', len(test))
    print(results.round(4).to_string(index=False))


if __name__ == '__main__':
    main()

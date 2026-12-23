"""Fit frozen Logistic Regression and sigmoid recalibration."""
import json
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from experiments.logistic_baseline_cv import build_logistic_pipeline
from experiments.validate_split_manifest import main as validate_frozen_split


def fit_models(data, manifest, features):
    train = data.iloc[manifest.loc[manifest['split'] == 'train', 'row_index']]
    calibration = data.iloc[manifest.loc[manifest['split'] == 'calibration', 'row_index']]

    model = build_logistic_pipeline()
    model.fit(train[features], train['Churn'])

    scores = model.decision_function(calibration[features]).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
    calibrator.fit(scores, calibration['Churn'])

    return model, calibrator


def main():
    validate_frozen_split()
    data = pd.read_csv('data/raw/iranian_churn.csv')
    manifest = pd.read_csv('data/splits/v1_manifest.csv')
    features = json.loads(Path('data/splits/v1_metadata.json').read_text(encoding='utf-8'))['grouping_columns']
    model, calibrator = fit_models(data, manifest, features)
    print('Base model: Train only')
    print('Sigmoid: Calibration only')
    print('Calibration slope:', round(calibrator.coef_[0, 0], 4))
    print('Calibration intercept:', round(calibrator.intercept_[0], 4))
    print('Test evaluation not performed.')


if __name__ == '__main__':
    main()

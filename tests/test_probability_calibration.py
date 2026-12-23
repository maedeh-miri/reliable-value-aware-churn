import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from experiments.probability_calibration import fit_models
from experiments.final_test_evaluation import evaluate


class TestCalibration(unittest.TestCase):
    def test_test_rows_do_not_affect_fitted_models(self):
        data = pd.DataFrame({'x': list(range(12)), 'Churn': [0,0,1,1,0,1,0,1,0,1,0,1]})
        manifest = pd.DataFrame({'row_index': list(range(12)),
                                 'split': ['train']*6 + ['calibration']*4 + ['test']*2})
        changed = data.copy()
        changed.loc[10:, 'x'] = 9999
        changed.loc[10:, 'Churn'] = 1 - changed.loc[10:, 'Churn']
        with patch('experiments.probability_calibration.build_logistic_pipeline',
                   side_effect=lambda: LogisticRegression(max_iter=1000)):
            first, cal1 = fit_models(data, manifest, ['x'])
            second, cal2 = fit_models(changed, manifest, ['x'])
        np.testing.assert_allclose(first.coef_, second.coef_)
        np.testing.assert_allclose(first.intercept_, second.intercept_)
        np.testing.assert_allclose(cal1.coef_, cal2.coef_)
        np.testing.assert_allclose(cal1.intercept_, cal2.intercept_)

    def test_evaluation_metrics(self):
        result = evaluate(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertAlmostEqual(result['roc_auc'], 1.0)
        self.assertAlmostEqual(result['brier'], 0.025)
        self.assertAlmostEqual(result['f1'], 1.0)


if __name__ == '__main__':
    unittest.main()

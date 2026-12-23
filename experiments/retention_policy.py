"""Compare pre-specified retention policies under fixed outreach quotas."""
from pathlib import Path
import pandas as pd
import numpy as np
from experiments.final_test_evaluation import load_final_evaluation


def main():
    data, manifest, test, _, probabilities = load_final_evaluation()
    train = data.iloc[manifest.loc[manifest['split'] == 'train', 'row_index']]
    scale = train.loc[train['Customer Value'] > 0, 'Customer Value'].median()
    values = test['Customer Value'].to_numpy() / scale
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid customer value proxy.')

    scored = pd.DataFrame({
        'row_index': test.index,
        'risk': probabilities,
        'value': values,
        'churn': test['Churn'].to_numpy()
    })
    scored['risk_value'] = scored['risk'] * scored['value']
    results = []
    for budget in (0.10, 0.20, 0.30):
        k = int(budget * len(scored))
        for policy, col in [('risk_only', 'risk'), ('value_aware', 'risk_value')]:
            selected = scored.sort_values([col, 'row_index'], ascending=[False, True]).head(k)
            captured = selected['churn'].sum()
            captured_value = (selected['churn'] * selected['value']).sum()
            expected_net = 0.20 * selected['risk_value'].sum() - 0.10 * k
            scenario_net = 0.20 * captured_value - 0.10 * k
            results.append({
                'budget': budget, 'policy': policy, 'contacts': k,
                'churn_captured': captured,
                'capture_rate': captured / scored['churn'].sum(),
                'captured_value_proxy': captured_value,
                'expected_net_proxy': expected_net,
                'scenario_net_proxy': scenario_net
            })
    result = pd.DataFrame(results)
    Path('docs/results').mkdir(parents=True, exist_ok=True)
    result.to_csv('docs/results/retention_policy_comparison.csv', index=False)
    print(result.round(4).to_string(index=False))
    print('All utilities are illustrative relative-value units.')


if __name__ == '__main__':
    main()

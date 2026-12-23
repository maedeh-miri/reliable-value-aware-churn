"""Post-hoc exploratory policy: outreach cap with positive expected utility."""
from pathlib import Path
import pandas as pd
from experiments.final_test_evaluation import load_final_evaluation


def main():
    data, manifest, test, _, p = load_final_evaluation()
    train = data.iloc[manifest.loc[manifest['split'] == 'train', 'row_index']]
    scale = train.loc[train['Customer Value'] > 0, 'Customer Value'].median()
    result = pd.DataFrame({'row_index': test.index, 'risk': p,
                           'value': test['Customer Value'].to_numpy() / scale,
                           'churn': test['Churn'].to_numpy()})
    result['expected_utility'] = 0.2 * result['risk'] * result['value'] - 0.1
    eligible = result[result['expected_utility'] > 0].sort_values(
        ['expected_utility', 'row_index'], ascending=[False, True])
    rows = []
    for budget in (0.10, 0.20, 0.30):
        cap = int(budget * len(result))
        selected = eligible.head(cap)
        rows.append({'budget_cap': budget, 'policy': 'no_contact', 'contacts': 0,
                     'expected_net_proxy': 0.0, 'scenario_net_proxy': 0.0})
        rows.append({'budget_cap': budget, 'policy': 'positive_utility',
                     'contacts': len(selected),
                     'expected_net_proxy': selected['expected_utility'].sum(),
                     'scenario_net_proxy': (0.2 * selected['churn'] * selected['value'] - 0.1).sum()})
    output = pd.DataFrame(rows)
    Path('docs/results').mkdir(parents=True, exist_ok=True)
    output.to_csv('docs/results/exploratory_positive_utility_policy.csv', index=False)
    print('Eligible customers:', len(eligible))
    print(output.round(4).to_string(index=False))
    print('Exploratory scenario, not independently validated.')


if __name__ == '__main__':
    main()

"""Illustrative utility sensitivity and targeting stability."""
from pathlib import Path
import pandas as pd
from experiments.final_test_evaluation import load_final_evaluation


def main():
    out = Path('docs/results')
    base = pd.read_csv(out / 'retention_policy_comparison.csv')
    rows = []
    for r in base.itertuples(index=False):
        expected_value = (r.expected_net_proxy + 0.1 * r.contacts) / 0.2
        for success in (0.1, 0.2, 0.3):
            for cost in (0.05, 0.10, 0.15):
                rows.append({
                    'budget': r.budget, 'policy': r.policy,
                    'success_assumption': success, 'contact_cost': cost,
                    'expected_net_proxy': success * expected_value - cost * r.contacts,
                    'scenario_net_proxy': success * r.captured_value_proxy - cost * r.contacts,
                    'expected_break_even_cost': success * expected_value / r.contacts
                })
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(out / 'utility_sensitivity.csv', index=False)
    print('Break-even contact cost at 20% assumed success:')
    print(sensitivity.query('success_assumption == 0.2 and contact_cost == 0.1')[['budget','policy','expected_break_even_cost']].round(4).to_string(index=False))

    data, manifest, test, raw, calibrated = load_final_evaluation()
    train = data.iloc[manifest.loc[manifest['split'] == 'train', 'row_index']]
    scale = train.loc[train['Customer Value'] > 0, 'Customer Value'].median()
    value = test['Customer Value'].to_numpy() / scale
    scores = pd.DataFrame({'row_index': test.index, 'raw': raw, 'calibrated': calibrated,
                           'raw_value': raw * value, 'calibrated_value': calibrated * value})
    stability = []
    for budget in (0.10, 0.20, 0.30):
        k = int(budget * len(scores))
        for name, a, b in [('risk_only','raw','calibrated'), ('value_aware','raw_value','calibrated_value')]:
            left = set(scores.sort_values([a,'row_index'], ascending=[False,True]).head(k)['row_index'])
            right = set(scores.sort_values([b,'row_index'], ascending=[False,True]).head(k)['row_index'])
            stability.append({'budget':budget,'policy':name,'overlap_rate':len(left & right)/k,'jaccard':len(left & right)/len(left | right)})
    stability = pd.DataFrame(stability)
    stability.to_csv(out / 'targeting_stability.csv', index=False)
    print('\nSelection stability:')
    print(stability.round(4).to_string(index=False))


if __name__ == '__main__':
    main()

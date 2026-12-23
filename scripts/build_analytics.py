from pathlib import Path
import subprocess
import sys
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
subprocess.run(
    [sys.executable, '-m', 'experiments.validate_split_manifest'],
    cwd=ROOT, check=True
)

df = pd.read_csv(ROOT / 'data/raw/iranian_churn.csv')
manifest = pd.read_csv(ROOT / 'data/splits/v1_manifest.csv')
train = df.iloc[manifest.loc[manifest['split'] == 'train', 'row_index']].copy()
train.columns = train.columns.str.strip().str.lower().str.replace(r'\s+', '_', regex=True)
train = train.rename(columns={'complains': 'complaint_flag'})

with sqlite3.connect(ROOT / 'churn_analytics.db') as conn:
    train.to_sql('customers', conn, if_exists='replace', index=False)
    query = (ROOT / 'sql/08_dashboard_data.sql').read_text(encoding='utf-8-sig')
    pd.read_sql_query(query, conn).to_csv(ROOT / 'churn_dashboard.csv', index=False)

print(f'Exported {len(train)} training rows.')

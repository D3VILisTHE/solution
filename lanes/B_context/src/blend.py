"""Average several runs' OOF/test probs into a new run dir. Usage: blend.py out run1 run2 ..."""
import sys, pandas as pd
from pathlib import Path
LANE = Path(__file__).resolve().parents[1]
out, runs = sys.argv[1], sys.argv[2:]
for k in ['oof', 'test']:
    ps = [pd.read_parquet(LANE / 'runs' / r / f'{k}.parquet') for r in runs]
    m = sum(ps) / len(ps)
    (LANE / 'runs' / out).mkdir(parents=True, exist_ok=True); m.to_parquet(LANE / 'runs' / out / f'{k}.parquet')

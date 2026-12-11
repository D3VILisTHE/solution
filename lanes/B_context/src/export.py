"""Export a run as the lane's official outputs (features, oof, test probs, submission)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; LANE = HERE.parent
sys.path.insert(0, str(LANE.parents[1] / 'shared'))
from common import LABELS, save_probs, save_submission
run = sys.argv[1]; score = sys.argv[2]
R = LANE / 'runs' / run
oof = pd.read_parquet(R / 'oof.parquet')[LABELS]; tp = pd.read_parquet(R / 'test.parquet')[LABELS]
save_probs(oof, LANE / 'oof.parquet'); save_probs(tp, LANE / 'test_probs.parquet')
w = pd.read_csv(R / 'class_w.csv', index_col=0).iloc[:, 0].reindex(LABELS).values
pred = np.array(LABELS)[(tp.values * w).argmax(1)]
save_submission(tp.index.values, pred, LANE.parents[1] / 'submissions' / f'B_{score}.csv')
for s in ['train', 'test', 'unlabelled']:
    f = pd.read_parquet(LANE / 'cache' / f'feat_{s}.parquet').drop(columns='owner_id')
    f.to_parquet(LANE / f'features_{s}.parquet')
print(pd.Series(pred).value_counts().to_string())

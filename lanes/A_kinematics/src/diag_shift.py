"""Per-template univariate train-vs-BoB AUC for each feature. python diag_shift.py feat_train feat_test_sc"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, '/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/A_kinematics/src')
from align import template, C
A = pd.read_parquet(f'{C}/{sys.argv[1]}.parquet').drop(columns=['tokens'], errors='ignore')
B = pd.read_parquet(f'{C}/{sys.argv[2]}.parquet').drop(columns=['tokens'], errors='ignore')
ta = template(pd.read_parquet(f'{C}/feat_train.parquet', columns=['sog_med', 'sog_std', 'ns7']).reindex(A.index))
tb = template(pd.read_parquet(f'{C}/feat_test.parquet', columns=['sog_med', 'sog_std', 'ns7']).reindex(B.index))
res = {}
for k in range(6):
    a = A[ta.values == k]; b = B[tb.values == k]
    r = {}
    for c in A.columns:
        if c not in B.columns: continue
        x = np.r_[a[c].values, b[c].values].astype(float); y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        ok = np.isfinite(x)
        if ok.sum() > 50 and len(np.unique(x[ok])) > 1 and 0 < y[ok].mean() < 1:
            r[c] = abs(roc_auc_score(y[ok], x[ok]) - 0.5) + 0.5
    res[k] = pd.Series(r)
R = pd.DataFrame(res)
R['max'] = R.max(1)
R = R.sort_values('max', ascending=False)
R.to_csv(f'{C}/../runs/shift_{sys.argv[1]}_{sys.argv[2]}.csv')
print(R.head(45).round(3).to_string())

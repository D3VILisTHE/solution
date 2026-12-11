"""Per-ship template speed scale factors for BoB ships (train ships get 1).
Ratio = median(sog_med | template, Arabian Sea train) / median(sog_med | template, BoB test+unlabelled),
for templates whose speed shifts (2 fishing-status, 3 mid-speed steady, 5 transit). Unsupervised.
"""
import numpy as np, pandas as pd, sys
sys.path.insert(0, '/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/A_kinematics/src')
from align import template, C
tr = pd.read_parquet(f'{C}/feat_train.parquet', columns=['sog_med', 'sog_std', 'ns7'])
te = pd.read_parquet(f'{C}/feat_test.parquet', columns=['sog_med', 'sog_std', 'ns7'])
un = pd.read_parquet(f'{C}/feat_unlabelled.parquet', columns=['sog_med', 'sog_std', 'ns7'])
b = pd.concat([te, un])
ttr, tb = template(tr), template(b)
ratios = {}
for k in range(6):
    r = tr.sog_med[ttr == k].median() / b.sog_med[tb == k].median()
    ratios[k] = float(r) if k in (2, 3, 5) else 1.0
    print(k, round(tr.sog_med[ttr == k].median(), 3), round(b.sog_med[tb == k].median(), 3), round(r, 3))
for name, X in (('test', te), ('unlabelled', un)):
    t = template(X)
    pd.DataFrame({'scale': t.map(ratios).values, 'tpl': t.values}, index=X.index).to_parquet(f'{C}/scale_{name}.parquet')
print(ratios)

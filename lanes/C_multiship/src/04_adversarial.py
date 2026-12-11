"""Adversarial validation: train (Arabian) vs test+unlabelled (BoB). Per-feature univariate AUC + model AUC."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from common_c import *
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
drop = [c for c in sys.argv[1].split(',')] if len(sys.argv) > 1 else []
Xtr, Xte, Xun = load_X()
feats = [c for c in Xtr.columns if c not in DROP + drop]
X = pd.concat([Xtr[feats], Xte[feats], Xun[feats]]); y = np.r_[np.zeros(len(Xtr)), np.ones(len(Xte) + len(Xun))]
uni = {}
for c in feats:
    v = X[c]
    if str(v.dtype) == 'category': v = v.cat.codes
    v = v.astype(float).fillna(-999)
    a = roc_auc_score(y, v); uni[c] = max(a, 1 - a)
uni = pd.Series(uni).sort_values(ascending=False)
p = np.zeros(len(y))
for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=3, verbose=-1).fit(X.iloc[tr], y[tr])
    p[va] = m.predict_proba(X.iloc[va])[:, 1]
imp = pd.Series(m.booster_.feature_importance('gain'), index=feats).sort_values(ascending=False)
print('model AUC', round(roc_auc_score(y, p), 4))
print(pd.DataFrame({'uniAUC': uni, 'gain': imp / imp.sum()}).sort_values('gain', ascending=False).head(30).round(3).to_string())
pd.Series(p[:len(Xtr)], index=Xtr.index).to_frame('p_bob').to_parquet(LANE / 'cache/adv_p_train.parquet')

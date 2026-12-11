"""Adversarial validation: train vs test on lane-B features. Prints AUC and top separating features."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
LANE = Path(__file__).resolve().parents[1]
tr = pd.read_parquet(LANE/'cache/feat_train.parquet').drop(columns='owner_id')
te = pd.read_parquet(LANE/'cache/feat_test.parquet').drop(columns='owner_id')
drop = [d for d in (sys.argv[1].split(',') if len(sys.argv) > 1 else []) if d]
X = pd.concat([tr, te]).drop(columns=drop); y = np.r_[np.zeros(len(tr)), np.ones(len(te))]
m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, verbose=-1, n_jobs=3)
p = cross_val_predict(m, X, y, cv=3, method='predict_proba')[:, 1]
print('ALL AUC', round(roc_auc_score(y, p), 4))
res = {}
for c in X.columns:
    v = X[c].fillna(-999).values
    a = roc_auc_score(y, v); res[c] = max(a, 1 - a)
print(pd.Series(res).sort_values(ascending=False).head(30).round(3).to_string())
m.fit(X, y)
imp = pd.Series(m.booster_.feature_importance('gain'), index=X.columns).sort_values(ascending=False)
print('model importance:', (imp / imp.sum()).head(20).round(3).to_dict())

"""Adversarial validation: train-feature file vs test-feature file. Prints AUC + top shifting features.
python adv.py feat_train feat_test [drop_file]
"""
import sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, '/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/A_kinematics/src')
from train import load_X, ROOT

a, b = sys.argv[1], sys.argv[2]
tr_ids = pd.read_csv(ROOT + '/train_labels.csv').ship_id.values
te_ids = pd.read_csv(ROOT + '/sample_submission.csv').id.values
A = load_X(a, tr_ids); B = load_X(b, te_ids)
if len(sys.argv) > 3:
    drop = [l.strip() for l in open(sys.argv[3]) if l.strip()]
    A = A.drop(columns=[c for c in drop if c in A.columns]); B = B[A.columns]
X = pd.concat([A, B]); y = np.r_[np.zeros(len(A)), np.ones(len(B))]
m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, verbose=-1, n_jobs=3, colsample_bytree=0.5)
p = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')[:, 1]
print('ADV AUC', round(roc_auc_score(y, p), 4))
m.fit(X, y)
imp = pd.Series(m.booster_.feature_importance('gain'), X.columns).sort_values(ascending=False)
# per-feature univariate AUC
uni = {}
for c in X.columns:
    z = X[c].astype(float); ok = z.notna().values
    if z[ok].nunique() > 1:
        uni[c] = abs(roc_auc_score(y[ok], z[ok]) - 0.5) + 0.5
uni = pd.Series(uni).sort_values(ascending=False)
print('top gain:', imp.head(20).round(0).to_dict())
print('top univariate AUC:', uni.head(30).round(3).to_dict())
uni.to_csv(f'/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/A_kinematics/runs/adv_{a}_vs_{b}.csv')

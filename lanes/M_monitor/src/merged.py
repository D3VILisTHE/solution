"""Monitor (c): one big GBM on the merged A+B+C feature parquets (join on ship_id), class-balanced.
Usage: OMP_NUM_THREADS=4 .venv/bin/python lanes/M_monitor/src/merged.py {lgb|cat|av} [threads]
Writes lanes/M_monitor/runs/merged_{algo}_{oof,test}.parquet."""
import sys, re, time
sys.path.insert(0, '/Users/medhanshbansal/comps/dark-fleet-round2/solution/shared')
import numpy as np, pandas as pd
from common import LABELS, load_labels, load_folds, macro_f1, SOL, save_probs
L = SOL / 'lanes'; OUT = SOL / 'lanes' / 'M_monitor' / 'runs'
algo = sys.argv[1]; TH = int(sys.argv[2]) if len(sys.argv) > 2 else 4
# shift-prone absolute reporting-rate / size / geo columns (as dropped by lanes themselves) + ids
DROP = {'C__lat', 'C__lon', 'C_partner_id',
        'C_length', 'C_gross_tonnage', 'C_dim_len', 'C_draught', 'C_p_o_len', 'C_gap_max_h', 'C_rate', 'C_n', 'C_dt_med', 'C_n_gap2h', 'C_crowd3_rate',
        'B_msg_per_h', 'B_n_msgs', 'B_gap_med_min', 'B_gap_max_h', 'B_n_gap_2h', 'B_depth_med'}
DROP_RE = re.compile(r'^A_(n|rate_ph|dt_med|dt_p90|dt_mean|dt_p50|dt_max|dt_std)$')

def load(split):
    parts = []
    for lane in ['A_kinematics', 'B_context', 'C_multiship']:
        X = pd.read_parquet(L / lane / f'features_{split}.parquet')
        if 'ship_id' in X.columns: X = X.set_index('ship_id')
        parts.append(X)
    X = parts[0].join(parts[1:], how='outer')
    X = X[[c for c in X.columns if c not in DROP and not DROP_RE.match(c)]]
    return X

lab = load_labels().set_index('ship_id')['label']
Xtr = load('train').reindex(lab.index); Xte = load('test')
test_ids = pd.read_parquet(L / 'A_kinematics' / 'test_probs.parquet').index
Xte = Xte.reindex(test_ids)
cats = [c for c in Xtr.columns if Xtr[c].dtype == object or str(Xtr[c].dtype) == 'category']
for c in cats:
    allc = sorted(set(Xtr[c].dropna().astype(str)) | set(Xte[c].dropna().astype(str)))
    Xtr[c] = pd.Categorical(Xtr[c].astype('object'), categories=allc); Xte[c] = pd.Categorical(Xte[c].astype('object'), categories=allc)
print('features', Xtr.shape[1], 'cats', cats, flush=True)
y = lab.map({l: i for i, l in enumerate(LABELS)}).values
folds = load_folds().set_index('ship_id')['fold'].reindex(lab.index).values
cw = len(y) / (len(LABELS) * np.bincount(y, minlength=len(LABELS)))
sw = cw[y]

if algo == 'av':  # adversarial validation train vs test on merged features
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    X = pd.concat([Xtr, Xte]); t = np.r_[np.zeros(len(Xtr)), np.ones(len(Xte))]
    p = np.zeros(len(t)); imp = np.zeros(X.shape[1])
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(X, t):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, num_threads=TH, verbose=-1, colsample_bytree=0.5)
        m.fit(X.iloc[tr], t[tr]); p[va] = m.predict_proba(X.iloc[va])[:, 1]; imp += m.booster_.feature_importance('gain')
    print('AV AUC', roc_auc_score(t, p))
    print(pd.Series(imp, X.columns).sort_values(ascending=False).head(25))
    sys.exit()

oof = np.zeros((len(y), len(LABELS))); tst = np.zeros((len(Xte), len(LABELS)))
for f in range(5):
    t0 = time.time(); tr, va = folds != f, folds == f
    if algo == 'lgb':
        import lightgbm as lgb
        m = lgb.LGBMClassifier(objective='multiclass', n_estimators=500, learning_rate=0.04, num_leaves=15, min_child_samples=50,
                               colsample_bytree=0.3, subsample=0.8, subsample_freq=1, reg_lambda=5, num_threads=TH, random_state=42, verbose=-1)
        m.fit(Xtr[tr], y[tr], sample_weight=sw[tr])
    else:
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(loss_function='MultiClass', iterations=900, learning_rate=0.08, depth=6, l2_leaf_reg=5, thread_count=TH,
                               random_seed=42, verbose=0, cat_features=cats, class_weights=list(cw))
        Xc_tr = Xtr[tr].copy(); Xc_va = Xtr[va].copy(); Xc_te = Xte.copy()
        for c in cats:
            for X in (Xc_tr, Xc_va, Xc_te): X[c] = X[c].astype(str)
        m.fit(Xc_tr, y[tr])
    Xv = Xtr[va] if algo == 'lgb' else Xc_va; Xt = Xte if algo == 'lgb' else Xc_te
    oof[va] = m.predict_proba(Xv); tst += m.predict_proba(Xt) / 5
    print(f'fold {f} argmaxF1 {macro_f1(lab.values[va], np.array(LABELS)[oof[va].argmax(1)]):.4f} {time.time()-t0:.0f}s', flush=True)
print('OOF argmax macro-F1', macro_f1(lab.values, np.array(LABELS)[oof.argmax(1)]))
save_probs(pd.DataFrame(oof, index=lab.index, columns=LABELS), OUT / f'merged_{algo}_oof.parquet')
save_probs(pd.DataFrame(tst, index=test_ids, columns=LABELS), OUT / f'merged_{algo}_test.parquet')

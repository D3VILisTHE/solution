"""Lane B model: LightGBM multiclass on lane-B features, 5 shared folds, OOF + test probs.
Usage: python train.py <tag> [--drop prefix,...] [--te] [--seeds N]
"""
import sys, argparse, json, numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
HERE = Path(__file__).resolve().parent; LANE = HERE.parent
sys.path.insert(0, str(LANE.parents[1] / 'shared'))
from common import LABELS, L2I, load_labels, load_folds, macro_f1
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser()
ap.add_argument('tag'); ap.add_argument('--drop', default=''); ap.add_argument('--te', action='store_true')
ap.add_argument('--seeds', type=int, default=1); ap.add_argument('--lr', type=float, default=0.05)
ap.add_argument('--rounds', type=int, default=600); ap.add_argument('--leaves', type=int, default=31)
ap.add_argument('--mcs', type=int, default=20); ap.add_argument('--ff', type=float, default=0.7); ap.add_argument('--cwpow', type=float, default=1.0)
ap.add_argument('--l2', type=float, default=1.0); ap.add_argument('--model', default='lgb')
ap.add_argument('--extra', default='', help='extra feature parquet prefix in cache (feat2_<split>)')
args = ap.parse_args()

def load(split):
    f = pd.read_parquet(LANE / 'cache' / f'feat_{split}.parquet')
    if args.extra:
        for e in args.extra.split(','):
            f = f.join(pd.read_parquet(LANE / 'cache' / f'{e}_{split}.parquet'))
    return f

tr = load('train'); te = load('test')
lab = load_labels().set_index('ship_id').label.reindex(tr.index)
folds = load_folds().set_index('ship_id').fold.reindex(tr.index).values
y = lab.map(L2I).values
owner_tr = tr.pop('owner_id'); owner_te = te.pop('owner_id')
drops = [d for d in args.drop.split(',') if d]
if args.drop == 'SHIFT': drops = ['B_msg_per_h','B_n_msgs','B_gap_med_min','B_gap_max_h','B_n_gap_2h','B_depth_med']
cols = [c for c in tr.columns if not any(c.startswith(d) for d in drops)]
Xtr = tr[cols].copy(); Xte = te[cols].copy()

def owner_te_feats(tr_idx, ap_owner, alpha=5.0):
    """Smoothed per-class rate among the owner's labelled ships (fit on tr_idx only)."""
    d = pd.DataFrame({'o': owner_tr.values[tr_idx], 'y': y[tr_idx]})
    prior = np.bincount(y[tr_idx], minlength=18) / len(tr_idx)
    cnt = pd.crosstab(d.o, d.y).reindex(columns=range(18), fill_value=0)
    n = cnt.sum(1).values[:, None]
    rate = (cnt.values + alpha * prior) / (n + alpha)
    rate = pd.DataFrame(rate, index=cnt.index)
    out = rate.reindex(ap_owner.values).values
    out = np.where(np.isnan(out), prior, out)
    return pd.DataFrame(out, columns=[f'B_ownTE_{l}' for l in LABELS])

cw = (len(y) / (18 * np.bincount(y, minlength=18))) ** args.cwpow
params = dict(objective='multiclass', num_class=18, learning_rate=args.lr, num_leaves=args.leaves,
              min_child_samples=args.mcs, feature_fraction=args.ff, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=args.l2, num_threads=3, verbose=-1)
oof = np.zeros((len(y), 18)); tp = np.zeros((len(Xte), 18))
for seed in range(args.seeds):
    params['seed'] = seed
    for k in range(5):
        tri = np.where(folds != k)[0]; vai = np.where(folds == k)[0]
        A = Xtr.iloc[tri].reset_index(drop=True); B = Xtr.iloc[vai].reset_index(drop=True)
        T = Xte.reset_index(drop=True)
        if args.te:
            # inner OOF for train part, to avoid leakage within the training fold
            inner = np.zeros((len(tri), 18))
            sub_f = folds[tri]
            for j in set(sub_f):
                ii = np.where(sub_f != j)[0]; oo = np.where(sub_f == j)[0]
                inner[oo] = owner_te_feats(tri[ii], owner_tr.iloc[tri[oo]]).values
            A = pd.concat([A, pd.DataFrame(inner, columns=[f'B_ownTE_{l}' for l in LABELS])], axis=1)
            B = pd.concat([B, owner_te_feats(tri, owner_tr.iloc[vai])], axis=1)
            T = pd.concat([T, owner_te_feats(tri, owner_te)], axis=1)
        w = cw[y[tri]]
        if args.model == 'cat':
            from catboost import CatBoostClassifier
            m = CatBoostClassifier(iterations=args.rounds, learning_rate=args.lr, depth=6, loss_function='MultiClass',
                                   thread_count=3, random_seed=seed, verbose=0, l2_leaf_reg=3)
            m.fit(A, y[tri], sample_weight=w)
            oof[vai] += m.predict_proba(B) / args.seeds; tp += m.predict_proba(T) / (5 * args.seeds)
        else:
            m = lgb.train(params, lgb.Dataset(A, y[tri], weight=w), num_boost_round=args.rounds)
            oof[vai] += m.predict(B) / args.seeds
            tp += m.predict(T) / (5 * args.seeds)
pred = oof.argmax(1)
score = macro_f1(lab.values, np.array(LABELS)[pred])
pcf = f1_score(y, pred, labels=range(18), average=None)
print(f'{args.tag}: OOF macro-F1 = {score:.4f}')
print(' '.join(f'{l[:10]}={s:.3f}' for l, s in zip(LABELS, pcf)))
imp = pd.Series(m.feature_importance('gain'), index=m.feature_name()).sort_values(ascending=False) if args.model == 'lgb' else pd.Series(m.get_feature_importance(), index=A.columns).sort_values(ascending=False)
print('top feats:', ', '.join(imp.index[:25]))
out = LANE / 'runs' / args.tag; out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(oof, index=tr.index, columns=LABELS).to_parquet(out / 'oof.parquet')
pd.DataFrame(tp, index=te.index, columns=LABELS).to_parquet(out / 'test.parquet')
json.dump({'score': score, 'per_class': dict(zip(LABELS, pcf.round(4).tolist())), 'args': vars(args)}, open(out / 'res.json', 'w'), indent=1)
imp.to_csv(out / 'imp.csv')

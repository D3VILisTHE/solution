"""LightGBM 5-fold (shared folds) + optional pair-grouped folds. Per-class weights tuned on OOF
(reported both in-sample and nested by fold). Usage: python 03_train.py TAG [--pairfolds] [--drop a,b] [--save]"""
import sys, argparse, json, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from common_c import *

ap = argparse.ArgumentParser()
ap.add_argument('tag'); ap.add_argument('--pairfolds', action='store_true'); ap.add_argument('--drop', default='')
ap.add_argument('--save', action='store_true'); ap.add_argument('--nest', type=int, default=600)
ap.add_argument('--lr', type=float, default=0.03); ap.add_argument('--mcs', type=int, default=20); ap.add_argument('--ff', type=float, default=0.7); ap.add_argument('--leaves', type=int, default=31)
ap.add_argument('--extra', default='')  # parquet prefix of extra feature files (train/test) to join
ap.add_argument('--plfold', default='')  # 'TAG,THR,FRAC': honest per-fold pseudo-labels (fold model only)
ap.add_argument('--pl', default='')  # pseudo-label parquet (ship_id,label,weight) from unlabelled
a = ap.parse_args()

Xtr, Xte, Xun = load_X()
if a.extra:
    for ln in a.extra.split(','):
        E = {f: pd.read_parquet(LANE.parent / ln / f'features_{f}.parquet') for f in ['train', 'test', 'unlabelled']}
        for f in E:
            if 'ship_id' in E[f].columns: E[f] = E[f].set_index('ship_id')
        for c in E['train'].columns:
            if E['train'][c].dtype == object or str(E['train'][c].dtype) == 'category':
                cats = sorted(set(E['train'][c].dropna().astype(str)) | set(E['test'][c].dropna().astype(str)))
                for f in E: E[f][c] = pd.Categorical(E[f][c].astype(str).where(E[f][c].notna()), categories=cats)
        Xtr = Xtr.join(E['train']); Xte = Xte.join(E['test']); Xun = Xun.join(E['unlabelled'])
lab = load_labels().set_index('ship_id').label.reindex(Xtr.index)
y = lab.map(L2I).values
folds = load_folds().set_index('ship_id').fold.reindex(Xtr.index).values
if a.pairfolds:
    grp = pair_groups(Xtr)
    gf = pd.Series(folds, index=Xtr.index).groupby(grp).transform('first')
    print('ships moved to pair-group fold:', int((gf.values != folds).sum()))
    folds = gf.values
drops = DROP + [c for c in a.drop.split(',') if c]
feats = [c for c in Xtr.columns if c not in drops and not any(c.startswith(p) for p in [d[:-1] for d in drops if d.endswith('*')])]
print('n feats', len(feats))
cw = pd.Series(y).value_counts(); cw = (len(y) / (len(cw) * cw)).reindex(range(18)).values
params = dict(objective='multiclass', num_class=18, learning_rate=a.lr, num_leaves=a.leaves, min_child_samples=a.mcs,
              feature_fraction=a.ff, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, n_jobs=3, verbose=-1, seed=42)

if a.pl:
    PL = pd.read_parquet(a.pl)
    Xpl = Xun.loc[PL.ship_id, feats]; ypl = PL.label.map(L2I).values; wpl = PL.weight.values

oof = np.zeros((len(y), 18)); tp = np.zeros((len(Xte), 18)); up = np.zeros((len(Xun), 18))
for k in range(5):
    tr, va = folds != k, folds == k
    Xa, ya = Xtr.loc[tr, feats], y[tr]; wa = cw[ya]
    if a.pl:
        Xa = pd.concat([Xa, Xpl]); ya = np.r_[ya, ypl]; wa = np.r_[wa, cw[ypl] * wpl]
    m = lgb.train(params, lgb.Dataset(Xa, ya, weight=wa), num_boost_round=a.nest)
    if a.plfold:
        import importlib.util
        spec = importlib.util.spec_from_file_location('shift', str(LANE / 'src/06_shift.py')); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
        ptag, THR, FRAC = a.plfold.split(','); THR = float(THR); FRAC = float(FRAC)
        th = np.load(LANE / f'runs/{ptag}_bcts.npy'); pri = pd.read_parquet(LANE / f'runs/{ptag}_priors.parquet')
        Q = sh.bcts_apply(m.predict(Xun[feats]), th) * (pri.pi_bob_em.values / pri.pi_train.values); Q /= Q.sum(1, keepdims=True)
        am, mx = Q.argmax(1), Q.max(1); sel = []
        for c in range(18):
            idx = np.flatnonzero((am == c) & (mx >= THR)); idx = idx[np.argsort(-mx[idx])][:int(FRAC * pri.pi_bob_em.values[c] * len(Xun))]
            sel.append(idx)
        sel = np.concatenate(sel); print('fold', k, 'PL n', len(sel), flush=True)
        Xa2 = pd.concat([Xa, Xun.iloc[sel][feats]]); ya2 = np.r_[ya, am[sel]]; wa2 = np.r_[wa, cw[am[sel]] * mx[sel]]
        m = lgb.train(params, lgb.Dataset(Xa2, ya2, weight=wa2), num_boost_round=a.nest)
    oof[va] = m.predict(Xtr.loc[va, feats]); tp += m.predict(Xte[feats]) / 5; up += m.predict(Xun[feats]) / 5
    print('fold', k, round(macro_f1(lab.values[va], np.array(LABELS)[oof[va].argmax(1)]), 4), flush=True)

base = macro_f1(lab.values, np.array(LABELS)[oof.argmax(1)])
w, tuned = tune_weights(oof, y)
# nested: tune on 4 folds' OOF, apply to the 5th
pn = np.zeros(len(y), int)
for k in range(5):
    wk, _ = tune_weights(oof[folds != k], y[folds != k], iters=2)
    pn[folds == k] = (oof[folds == k] * wk).argmax(1)
nested = macro_f1(lab.values, np.array(LABELS)[pn])
print(f'[{a.tag}] OOF argmax {base:.4f} | weights tuned in-sample {tuned:.4f} | nested {nested:.4f}')
pc = per_class(y, pn)
print(pc.round(3).to_string())
imp = pd.Series(m.feature_importance('gain'), index=feats).sort_values(ascending=False)
print(imp.head(25).round(0).to_string())
out = LANE / 'runs'; out.mkdir(exist_ok=True)
json.dump({'tag': a.tag, 'argmax': base, 'tuned': tuned, 'nested': nested, 'per_class': pc.round(4).to_dict(), 'w': w.tolist(),
           'pairfolds': a.pairfolds, 'drop': a.drop}, open(out / f'{a.tag}.json', 'w'), indent=1)
pd.DataFrame(oof, index=Xtr.index, columns=LABELS).to_parquet(out / f'{a.tag}_oof.parquet')
pd.DataFrame(tp, index=Xte.index, columns=LABELS).to_parquet(out / f'{a.tag}_test.parquet')
pd.DataFrame(up, index=Xun.index, columns=LABELS).to_parquet(out / f'{a.tag}_unl.parquet')

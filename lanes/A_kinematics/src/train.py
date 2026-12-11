"""Lane A training: LightGBM on kinematic features, 5 shared folds, OOF + test probs.

python train.py <tag> [--train-feat name] [--drop-adv] ...
"""
import sys, os, json, argparse, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import f1_score
sys.path.insert(0, '/Users/medhanshbansal/comps/dark-fleet-round2/solution/shared')
from common import LABELS, L2I, load_labels, load_folds, macro_f1

ROOT = '/Users/medhanshbansal/comps/dark-fleet-round2'
LANE = ROOT + '/solution/lanes/A_kinematics'
C = LANE + '/cache'


def vessel_feats(ids):
    v = pd.read_csv(ROOT + '/vessels.csv').set_index('ship_id').reindex(ids)
    out = pd.DataFrame(index=ids)
    for t in ['fishing', 'tanker', 'cargo', 'reefer', 'tug', 'research', 'bunker']:
        out[f'vt_{t}'] = (v.vessel_type == t).astype(float)
    out['vt_code'] = v.vessel_type.astype('category').cat.codes
    out['length_m'] = v.length_m
    out['gt_log'] = np.log1p(v.gross_tonnage)
    return out


def load_X(name, ids, extra=None):
    X = pd.read_parquet(f'{C}/{name}.parquet').reindex(ids)
    X = X.drop(columns=['tokens'], errors='ignore')
    V = vessel_feats(ids)
    X = X.join(V[[c for c in V.columns if c not in X.columns]])
    if extra is not None:
        for e in extra:
            X = X.join(pd.read_parquet(f'{C}/{e}').reindex(ids))
    return X


def tune_weights(P, y, iters=3, grid=np.exp(np.linspace(-1.5, 1.5, 25))):
    w = np.ones(P.shape[1])
    best = f1_score(y, (P * w).argmax(1), average='macro', labels=range(P.shape[1]))
    for _ in range(iters):
        for k in range(P.shape[1]):
            bw = w[k]
            for g in grid:
                w2 = w.copy(); w2[k] = bw * g
                s = f1_score(y, (P * w2).argmax(1), average='macro', labels=range(P.shape[1]))
                if s > best + 1e-6:
                    best = s; w[k] = w2[k]
            # keep best
    return w, best


def nested_weight_score(P, y, folds):
    """honest: weights tuned on other folds, applied to held-out fold."""
    pred = np.zeros(len(y), int)
    for k in np.unique(folds):
        tr = folds != k
        w, _ = tune_weights(P[tr], y[tr], iters=2)
        pred[~tr] = (P[~tr] * w).argmax(1)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--train-feat', default='feat_train')
    ap.add_argument('--test-feat', default='feat_test')
    ap.add_argument('--extra', nargs='*', default=None)  # extra parquet files (same prefix for train/test via {split})
    ap.add_argument('--drop', nargs='*', default=[])
    ap.add_argument('--drop-file', default=None)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--rounds', type=int, default=2000)
    ap.add_argument('--leaves', type=int, default=31)
    ap.add_argument('--no-test', action='store_true')
    ap.add_argument('--min-data', dest='min_data', type=int, default=20)
    ap.add_argument('--ff', type=float, default=0.5)
    ap.add_argument('--algo', default='lgb')
    ap.add_argument('--noise-from', default=None)
    ap.add_argument('--noise-thr', type=float, default=0.05)
    ap.add_argument('--noise-w', type=float, default=0.3)
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--save', action='store_true')
    a = ap.parse_args()

    lab = load_labels(); folds = load_folds()
    df = lab.merge(folds, on='ship_id')
    ids = df.ship_id.values
    y = df.label.map(L2I).values; fo = df.fold.values
    ex_tr = [e.format(split='train') for e in a.extra] if a.extra else None
    ex_te = [e.format(split='test') for e in a.extra] if a.extra else None
    X = load_X(a.train_feat, ids, ex_tr)
    drop = list(a.drop)
    if a.drop_file:
        drop += [l.strip() for l in open(a.drop_file) if l.strip()]
    X = X.drop(columns=[c for c in drop if c in X.columns])
    test_ids = pd.read_csv(ROOT + '/sample_submission.csv').id.values
    Xt = None if a.no_test else load_X(a.test_feat, test_ids, ex_te)[X.columns]
    print('X', X.shape, flush=True)

    cw = len(y) / (len(LABELS) * np.bincount(y, minlength=len(LABELS)))
    params = dict(objective='multiclass', num_class=len(LABELS), learning_rate=a.lr, num_leaves=a.leaves,
                  min_data_in_leaf=a.min_data, feature_fraction=a.ff, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, num_threads=3, verbose=-1, seed=42)
    sw = cw[y].copy()
    if a.noise_from:
        po = pd.read_parquet(f'{LANE}/runs/{a.noise_from}_oof.parquet').reindex(ids).values
        pg = po[np.arange(len(y)), y]
        sw[pg < a.noise_thr] *= a.noise_w
        print('down-weighted', int((pg < a.noise_thr).sum()), flush=True)
    oof = np.zeros((len(y), len(LABELS))); tp = np.zeros((len(test_ids), len(LABELS)))
    imp = pd.Series(0.0, index=X.columns); iters = []
    t0 = time.time()
    for k in range(5):
        tr = fo != k; va = fo == k
        if a.algo == 'cat':
            from catboost import CatBoostClassifier
            m = CatBoostClassifier(loss_function='MultiClass', iterations=a.rounds, learning_rate=a.lr, depth=6,
                                   l2_leaf_reg=5, thread_count=3, random_seed=42, verbose=0,
                                   early_stopping_rounds=100, class_weights=list(cw))
            m.fit(X[tr], y[tr], eval_set=(X[va], y[va]))
            oof[va] = m.predict_proba(X[va])
            if Xt is not None:
                tp += m.predict_proba(Xt) / 5
            imp += pd.Series(m.get_feature_importance(), index=X.columns)
            iters.append(m.get_best_iteration())
        else:
            dtr = lgb.Dataset(X[tr], y[tr], weight=sw[tr])
            dva = lgb.Dataset(X[va], y[va], weight=cw[y[va]])
            for sd in range(a.seeds):
                params['seed'] = 42 + sd
                m = lgb.train(params, dtr, a.rounds, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(100, verbose=False)])
                oof[va] += m.predict(X[va], num_iteration=m.best_iteration) / a.seeds
                if Xt is not None:
                    tp += m.predict(Xt, num_iteration=m.best_iteration) / 5 / a.seeds
                imp += pd.Series(m.feature_importance('gain'), index=X.columns)
                iters.append(m.best_iteration)
        print(f'fold {k} it {iters[-1]} f1 {f1_score(y[va], oof[va].argmax(1), average="macro"):.4f} {time.time()-t0:.0f}s', flush=True)
    raw = f1_score(y, oof.argmax(1), average='macro', labels=range(len(LABELS)))
    npred = nested_weight_score(oof, y, fo)
    nested = f1_score(y, npred, average='macro', labels=range(len(LABELS)))
    w, full = tune_weights(oof, y)
    pc = f1_score(y, npred, average=None, labels=range(len(LABELS)))
    res = dict(tag=a.tag, raw=round(raw, 4), nested_w=round(nested, 4), insample_w=round(full, 4), iters=iters,
               nfeat=X.shape[1], per_class={l: round(v, 3) for l, v in zip(LABELS, pc)}, weights=list(np.round(w, 3)))
    print(json.dumps(res, indent=1))
    os.makedirs(f'{LANE}/runs', exist_ok=True)
    with open(f'{LANE}/runs/{a.tag}.json', 'w') as fh:
        json.dump(res, fh)
    imp.sort_values(ascending=False).to_csv(f'{LANE}/runs/{a.tag}_imp.csv')
    pd.DataFrame(oof, index=ids, columns=LABELS).to_parquet(f'{LANE}/runs/{a.tag}_oof.parquet')
    if Xt is not None:
        pd.DataFrame(tp, index=test_ids, columns=LABELS).to_parquet(f'{LANE}/runs/{a.tag}_test.parquet')
    np.save(f'{LANE}/runs/{a.tag}_w.npy', w)


if __name__ == '__main__':
    main()

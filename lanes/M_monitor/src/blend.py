"""Monitor JOB 2: blend lane OOF probabilities honestly with the shared 5 folds.
Usage: .venv/bin/python lanes/M_monitor/src/blend.py
Writes lanes/M_monitor/blend_results.csv and blend_*.parquet (oof/test probs per method)."""
import sys, itertools, json
sys.path.insert(0, '/Users/medhanshbansal/comps/dark-fleet-round2/solution/shared')
import numpy as np, pandas as pd
from common import LABELS, load_labels, load_folds, macro_f1, SOL, save_probs
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

M = SOL / 'lanes' / 'M_monitor'
LANES = [l for l in ['A_kinematics', 'B_context', 'C_multiship'] if (SOL / 'lanes' / l / 'oof.parquet').exists()]
lab = load_labels().set_index('ship_id')['label']
folds = load_folds().set_index('ship_id')['fold'].reindex(lab.index).values
y = lab.map({l: i for i, l in enumerate(LABELS)}).values
K = len(LABELS)
oof = {l: pd.read_parquet(SOL / 'lanes' / l / 'oof.parquet').reindex(lab.index)[LABELS].values.astype(float) for l in LANES}
test_ids = pd.read_parquet(SOL / 'lanes' / LANES[0] / 'test_probs.parquet').index
tst = {l: pd.read_parquet(SOL / 'lanes' / l / 'test_probs.parquet').reindex(test_ids)[LABELS].values.astype(float) for l in LANES}

def norm(p):
    p = np.clip(p, 1e-9, None); return p / p.sum(1, keepdims=True)
def score(p): return macro_f1(lab.values, np.array(LABELS)[p.argmax(1)])
def perclass(p): return f1_score(lab.values, np.array(LABELS)[p.argmax(1)], labels=LABELS, average=None, zero_division=0)

def fast_f1(yy, pred):
    """macro-F1 over all K labels (identical to common.macro_f1 on label ints)."""
    tp = np.bincount(yy[yy == pred], minlength=K).astype(float)
    pc = np.bincount(pred, minlength=K); tc = np.bincount(yy, minlength=K)
    d = pc + tc
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean()

def tune_class_w(p, yy, iters=3, grid=np.exp(np.linspace(-1.2, 1.2, 25))):
    """coordinate ascent on per-class multiplicative weights for macro-F1."""
    w = np.ones(K)
    best = fast_f1(yy, (p * w).argmax(1))
    for _ in range(iters):
        for k in range(K):
            bk = w[k]
            for g in grid:
                w2 = w.copy(); w2[k] = g
                s = fast_f1(yy, (p * w2).argmax(1))
                if s > best + 1e-6: best, bk = s, g
            w[k] = bk
    return w

def nested_class_w(p):
    """honest estimate: tune weights on 4 folds, apply to held-out fold."""
    out = np.zeros_like(p)
    for f in range(5):
        tr, va = folds != f, folds == f
        w = tune_class_w(p[tr], y[tr])
        out[va] = p[va] * w
    return out

results = []
def rec(name, p, note=''):
    s = score(p); results.append((name, s, note)); print(f'{name:45s} {s:.4f} {note}', flush=True); return s

for l in LANES: rec(f'lane {l}', oof[l])

# (a) weighted average (geometric = log-avg and arithmetic), weights on simplex step 0.1
best_a = None
for kind in ['arith', 'geom']:
    for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=len(LANES)):
        if abs(sum(w) - 1) > 1e-6: continue
        if kind == 'arith': p = sum(wi * oof[l] for wi, l in zip(w, LANES))
        else: p = np.exp(sum(wi * np.log(norm(oof[l])) for wi, l in zip(w, LANES)))
        s = score(p)
        if best_a is None or s > best_a[0]: best_a = (s, kind, w)
print('best weighted avg', best_a)
s, kind, w = best_a
def comb(src, kind, w):
    if kind == 'arith': return norm(sum(wi * src[l] for wi, l in zip(w, LANES)))
    return norm(np.exp(sum(wi * np.log(norm(src[l])) for wi, l in zip(w, LANES))))
pa, ta = comb(oof, kind, w), comb(tst, kind, w)
rec('(a) weighted avg (weights tuned on full OOF)', pa, f'{kind} w={tuple(round(x,1) for x in w)}')
pe, te = comb(oof, 'arith', [1/len(LANES)]*len(LANES)), comb(tst, 'arith', [1/len(LANES)]*len(LANES))
rec('(a0) equal-weight arith avg', pe)

# (b) stacking LR on concatenated log-probs; OOF of meta via shared folds (base OOFs are already out-of-fold)
X = np.hstack([np.log(norm(oof[l])) for l in LANES]); Xt = np.hstack([np.log(norm(tst[l])) for l in LANES])
pb = np.zeros((len(y), K))
for f in range(5):
    tr, va = folds != f, folds == f
    m = LogisticRegression(C=0.1, max_iter=300, class_weight='balanced')
    m.fit(X[tr], y[tr]); pb[va] = m.predict_proba(X[va])
rec('(b) stack LR balanced C=0.1', pb)
mb = LogisticRegression(C=0.1, max_iter=300, class_weight='balanced').fit(X, y); tb = mb.predict_proba(Xt)

cands = {'a': (pa, ta), 'a0': (pe, te), 'b': (pb, tb)}
for l in LANES: cands['lane_' + l] = (norm(oof[l]), norm(tst[l]))
# per-class weights, nested (honest)
for name, (p, t) in list(cands.items()):
    pn = nested_class_w(p)
    rec(f'{name} + per-class weights (nested)', pn)
for name, (p, t) in cands.items():
    save_probs(pd.DataFrame(p, index=lab.index, columns=LABELS), M / f'blend_{name}_oof.parquet')
    save_probs(pd.DataFrame(t, index=test_ids, columns=LABELS), M / f'blend_{name}_test.parquet')
pd.DataFrame(results, columns=['method', 'oof_macro_f1', 'note']).to_csv(M / 'blend_results.csv', index=False)

import sys, numpy as np, pandas as pd
sys.path.insert(0, '/Users/medhanshbansal/comps/dark-fleet-round2/solution/shared')
from common import LABELS, L2I, load_labels, load_folds, macro_f1, save_probs, save_submission
from pathlib import Path
from sklearn.metrics import f1_score
LANE = Path('/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/C_multiship')
DROP = ['C__lat', 'C__lon', 'C_partner_id']
CATS = ['C_vessel_type', 'C_p_type']


def load_X():
    Xtr = pd.read_parquet(LANE / 'features_train.parquet')
    Xte = pd.read_parquet(LANE / 'features_test.parquet')
    Xun = pd.read_parquet(LANE / 'features_unlabelled.parquet')
    for c in CATS:
        cats = sorted(set(Xtr[c].dropna()) | set(Xte[c].dropna()) | set(Xun[c].dropna()))
        for X in (Xtr, Xte, Xun):
            X[c] = pd.Categorical(X[c], categories=cats)
    return Xtr, Xte, Xun


def tune_weights(P, y, iters=3, grid=np.exp(np.linspace(-2, 2, 41))):
    """coordinate ascent on per-class multiplicative weights to maximise macro-F1."""
    w = np.ones(P.shape[1])
    best = f1_score(y, (P * w).argmax(1), average='macro', labels=range(P.shape[1]))
    for _ in range(iters):
        for k in range(P.shape[1]):
            for g in grid:
                w2 = w.copy(); w2[k] = g
                s = f1_score(y, (P * w2).argmax(1), average='macro', labels=range(P.shape[1]))
                if s > best + 1e-6:
                    best, w = s, w2
    return w, best


def per_class(y, pred):
    return pd.Series(f1_score(y, pred, average=None, labels=range(len(LABELS))), index=LABELS)


def pair_groups(Xtr, min_run=3):
    """union-find groups of ships linked by a detected encounter (run05>=min_run)."""
    ids = Xtr.index
    par = {s: s for s in ids}
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    m = Xtr[(Xtr.C_run05_max >= min_run) & Xtr.C_partner_id.notna()]
    for s, o in zip(m.index, m.C_partner_id):
        if o in par:
            par[f(s)] = f(o)
    return pd.Series([f(s) for s in ids], index=ids)

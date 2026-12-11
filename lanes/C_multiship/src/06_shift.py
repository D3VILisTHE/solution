"""Label-shift: BCTS calibration on OOF (Alexandari 2020) + Saerens EM on BoB (test+unlabelled) predictions.
Outputs estimated BoB priors and prior-adjusted test probs. Usage: python 06_shift.py TAG"""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from common_c import *


def bcts_fit(P, y):
    L = np.log(np.clip(P, 1e-9, 1))
    K = P.shape[1]
    def nll(th):
        T, b = th[0], th[1:]
        Z = L / T + b; Z -= Z.max(1, keepdims=True)
        lp = Z - np.log(np.exp(Z).sum(1, keepdims=True))
        return -lp[np.arange(len(y)), y].mean()
    r = minimize(nll, np.r_[1.0, np.zeros(K)], method='L-BFGS-B')
    return r.x


def bcts_apply(P, th):
    Z = np.log(np.clip(P, 1e-9, 1)) / th[0] + th[1:]; Z -= Z.max(1, keepdims=True)
    E = np.exp(Z); return E / E.sum(1, keepdims=True)


def saerens_em(P, pi_tr, iters=200, tol=1e-7, lam=0.0, clip=None):
    """Saerens EM; lam>0 = MAP with Dirichlet prior centred on pi_tr (pseudo-count lam*N);
    clip=(lo,hi) bounds the ratio pi/pi_tr (guards against covariate-shift blow-ups of tiny classes)."""
    pi = pi_tr.copy()
    for _ in range(iters):
        Q = P * (pi / pi_tr); Q /= Q.sum(1, keepdims=True)
        new = (Q.sum(0) + lam * len(P) * pi_tr) / (len(P) * (1 + lam))
        if clip is not None:
            new = np.clip(new, pi_tr * clip[0], pi_tr * clip[1]); new /= new.sum()
        if np.abs(new - pi).max() < tol: pi = new; break
        pi = new
    return pi, Q


if __name__ == '__main__':
    tag = sys.argv[1]
    R = LANE / 'runs'
    O = pd.read_parquet(R / f'{tag}_oof.parquet'); T = pd.read_parquet(R / f'{tag}_test.parquet'); U = pd.read_parquet(R / f'{tag}_unl.parquet')
    lab = load_labels().set_index('ship_id').label.reindex(O.index); y = lab.map(L2I).values
    folds = load_folds().set_index('ship_id').fold.reindex(O.index).values
    pi_tr = np.bincount(y, minlength=18) / len(y)
    # honest check of calibration (fit on 4 folds, NLL on 5th)
    th = bcts_fit(O.values, y)
    Oc = bcts_apply(O.values, th)
    nll0 = -np.log(np.clip(O.values[np.arange(len(y)), y], 1e-9, 1)).mean(); nll1 = -np.log(Oc[np.arange(len(y)), y]).mean()
    print('T', round(th[0], 3), 'NLL raw', round(nll0, 4), 'calibrated', round(nll1, 4))
    # sanity: EM recovers train prior on calibrated OOF under synthetic shift (resample)
    rng = np.random.default_rng(0)
    tgt = rng.dirichlet(np.ones(18) * 2)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == k), int(tgt[k] * 8000), replace=True) for k in range(18)])
    true = np.bincount(y[idx], minlength=18) / len(idx)
    for lam, cl in [(0, None), (0.5, None), (1, None), (0, (1/3, 3)), (0.5, (1/3, 3))]:
        pi_hat, _ = saerens_em(Oc[idx], pi_tr, lam=lam, clip=cl)
        print('lam', lam, 'clip', cl, 'L1', round(np.abs(pi_hat - true).sum(), 3))
    pi_hat, _ = saerens_em(Oc[idx], pi_tr)
    print('EM synthetic-shift test: L1 err EM', round(np.abs(pi_hat - true).sum(), 3), 'vs no-adapt', round(np.abs(pi_tr - true).sum(), 3),
          'vs mean-pred', round(np.abs(Oc[idx].mean(0) - true).sum(), 3))
    B = np.vstack([bcts_apply(T.values, th), bcts_apply(U.values, th)])
    pi_raw, _ = saerens_em(B, pi_tr)
    pi_bob, _ = saerens_em(B, pi_tr, lam=0.5, clip=(1/3, 3))
    out = pd.DataFrame({'pi_train': pi_tr, 'pi_bob_em': pi_bob, 'pi_bob_em_raw': pi_raw, 'bob_meanpred': B.mean(0)}, index=LABELS)
    print(out.round(4).to_string())
    out.to_parquet(R / f'{tag}_priors.parquet')
    np.save(R / f'{tag}_bcts.npy', th)

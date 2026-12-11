"""Final: BCTS calibration -> regularised EM priors on BoB -> per-class weights tuned on OOF -> submission.
Importable: shift_adjust(oof, y, test, unl) and decide(...). Also a synthetic label-shift check of whether
prior adjustment helps macro-F1. Usage: python 09_final.py TAG [--noshift]"""
import sys, numpy as np, pandas as pd, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from common_c import *
import importlib.util
spec = importlib.util.spec_from_file_location('shift', str(Path(__file__).parent / '06_shift.py')); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)


def shift_adjust(oof, y, test, unl=None, lam=0.5, clip=(1 / 3, 3)):
    """oof/test/unl: DataFrames (cols LABELS). Returns calibrated OOF, prior-adjusted calibrated test, priors."""
    th = sh.bcts_fit(oof.values, y)
    Oc = sh.bcts_apply(oof.values, th); Tc = sh.bcts_apply(test.values, th)
    B = Tc if unl is None else np.vstack([Tc, sh.bcts_apply(unl.values, th)])
    pi_tr = np.bincount(y, minlength=18) / len(y)
    pi, _ = sh.saerens_em(B, pi_tr, lam=lam, clip=clip)
    Ta = Tc * (pi / pi_tr); Ta /= Ta.sum(1, keepdims=True)
    return pd.DataFrame(Oc, oof.index, LABELS), pd.DataFrame(Ta, test.index, LABELS), pi


def synthetic_check(Oc, y, folds, n_trials=5, seed=0):
    """Resample OOF to random target priors; compare macro-F1 of tuned weights with/without EM prior adjustment.
    Weights tuned on folds!=k, evaluated on shifted resample of fold k."""
    rng = np.random.default_rng(seed); pi_tr = np.bincount(y, minlength=18) / len(y)
    res = []
    for t in range(n_trials):
        k = t % 5; tr, va = folds != k, folds == k
        w, _ = tune_weights(Oc[tr], y[tr], iters=1)
        tgt = rng.dirichlet(np.ones(18) * 3)
        yv = y[va]; Ov = Oc[va]
        idx = np.concatenate([rng.choice(np.flatnonzero(yv == c), max(1, int(tgt[c] * 3000)), replace=True) for c in range(18)])
        P = Ov[idx]; yt = yv[idx]
        pi, _ = sh.saerens_em(P, pi_tr, lam=0.5, clip=(1 / 3, 3))
        pi0, _ = sh.saerens_em(P, pi_tr)
        f = lambda Q: f1_score(yt, Q.argmax(1), average='macro', labels=range(18))
        res.append((f(P * w), f(P * w * pi / pi_tr), f(P * w * pi0 / pi_tr)))
    r = np.array(res).mean(0)
    print(f'synthetic shift macro-F1: no-adjust {r[0]:.4f} | EM(reg) {r[1]:.4f} | EM(raw) {r[2]:.4f}')
    return r


if __name__ == '__main__':
    tag = sys.argv[1]; noshift = '--noshift' in sys.argv
    R = LANE / 'runs'
    O = pd.read_parquet(R / f'{tag}_oof.parquet'); T = pd.read_parquet(R / f'{tag}_test.parquet'); U = pd.read_parquet(R / f'{tag}_unl.parquet')
    lab = load_labels().set_index('ship_id').label.reindex(O.index); y = lab.map(L2I).values
    folds = load_folds().set_index('ship_id').fold.reindex(O.index).values
    Oc, Ta, pi = shift_adjust(O, y, T, U)
    synthetic_check(Oc.values, y, folds)
    # honest OOF of the decision rule on calibrated probs (nested weights)
    pn = np.zeros(len(y), int)
    for k in range(5):
        wk, _ = tune_weights(Oc.values[folds != k], y[folds != k], iters=2)
        pn[folds == k] = (Oc.values[folds == k] * wk).argmax(1)
    score = macro_f1(lab.values, np.array(LABELS)[pn])
    print('calibrated nested OOF macro-F1', round(score, 4))
    print(per_class(y, pn).round(3).to_string())
    w, _ = tune_weights(Oc.values, y)
    if noshift:
        Ta = pd.DataFrame(sh.bcts_apply(T.values, np.load(R / f'{tag}_bcts.npy')), T.index, LABELS)
    pred = np.array(LABELS)[(Ta.values * w).argmax(1)]
    print('test pred dist', pd.Series(pred).value_counts(normalize=True).round(3).to_dict())
    save_probs(O[LABELS], LANE / 'oof.parquet'); save_probs(T[LABELS], LANE / 'test_probs.parquet')
    save_probs(U[LABELS], LANE / 'unl_probs.parquet')
    sub = LANE.parents[1] / 'submissions' / f'C_{score:.4f}.csv'
    save_submission(T.index.values, pred, sub)
    json.dump({'tag': tag, 'nested_calibrated': score, 'w': w.tolist(), 'pi_bob': pi.tolist()}, open(R / f'{tag}_final.json', 'w'))
    print('wrote', sub)

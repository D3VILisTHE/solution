"""Per-class probability multipliers tuned for macro-F1 (coordinate ascent in log space).
Reports honest nested score (tune on 4 folds' OOF, apply to 5th) and in-sample score.
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
HERE = Path(__file__).resolve().parent; LANE = HERE.parent
sys.path.insert(0, str(LANE.parents[1] / 'shared'))
from common import LABELS, L2I, load_labels, load_folds


def mf1(y, P, w):
    return f1_score(y, (P * w).argmax(1), labels=range(18), average='macro', zero_division=0)


def tune(y, P, iters=3, grid=np.linspace(-1.5, 1.5, 25)):
    lw = np.zeros(P.shape[1])
    best = mf1(y, P, np.exp(lw))
    for _ in range(iters):
        for c in range(P.shape[1]):
            cur = lw[c]; bc = cur
            for g in grid:
                lw[c] = cur + g * 0.5 if _ else g
                s = mf1(y, P, np.exp(lw))
                if s > best + 1e-6: best, bc = s, lw[c]
            lw[c] = bc
    return np.exp(lw), best


def evaluate(oof, y, folds):
    P = oof.values
    nested = np.zeros(len(y), int)
    for k in range(5):
        tr = folds != k
        w, _ = tune(y[tr], P[tr])
        nested[~tr] = (P[~tr] * w).argmax(1)
    ns = f1_score(y, nested, labels=range(18), average='macro', zero_division=0)
    w, ins = tune(y, P)
    return ns, ins, w, nested


if __name__ == '__main__':
    run = sys.argv[1]
    oof = pd.read_parquet(LANE / 'runs' / run / 'oof.parquet')
    y = load_labels().set_index('ship_id').label.reindex(oof.index).map(L2I).values
    folds = load_folds().set_index('ship_id').fold.reindex(oof.index).values
    base = f1_score(y, oof.values.argmax(1), labels=range(18), average='macro')
    ns, ins, w, nested = evaluate(oof, y, folds)
    print(f'{run}: argmax {base:.4f} | nested-tuned {ns:.4f} | in-sample tuned {ins:.4f}')
    pcf = f1_score(y, nested, labels=range(18), average=None)
    print(' '.join(f'{l[:10]}={s:.3f}' for l, s in zip(LABELS, pcf)))
    pd.Series(w, index=LABELS).to_csv(LANE / 'runs' / run / 'class_w.csv')

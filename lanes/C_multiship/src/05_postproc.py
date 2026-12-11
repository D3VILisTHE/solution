"""Pair-consistent post-processing. For detected pairs (run05>=MINRUN) decide a pair class by type
combination and/or partner's probabilities. Evaluated on OOF with nested weights."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from common_c import *
PAIRC = ['fuel_transfer', 'catch_transshipment', 'rescue_assist', 'identity_swap']


def combo_class(t1, t2):
    s = {t1, t2}
    if 'reefer' in s and 'fishing' in s: return 'catch_transshipment'
    if 'tug' in s: return 'rescue_assist'
    if 'bunker' in s: return 'fuel_transfer'
    return None


def apply(P, X, minrun=6, mode='rule', alpha=0.5):
    """P: DataFrame probs (index ship ids incl partners where available)."""
    P = P.copy()
    m = X[(X.C_run05_max >= minrun) & X.C_partner_id.notna()]
    for s, o, t1, t2 in zip(m.index, m.C_partner_id, m.C_vessel_type.astype(str), m.C_p_type.astype(str)):
        if mode in ('rule', 'both'):
            c = combo_class(t1, t2)
            if c is not None:
                P.loc[s, c] = P.loc[s].max() * 1.5 + 0.01
                continue
        if mode in ('avg', 'both') and o in P.index:
            # share pair-class probability mass between partners
            P.loc[s, PAIRC] = (1 - alpha) * P.loc[s, PAIRC].values + alpha * P.loc[o, PAIRC].values
    return P


def nested_eval(P, y, folds):
    pn = np.zeros(len(y), int)
    for k in range(5):
        wk, _ = tune_weights(P.values[folds != k], y[folds != k], iters=2)
        pn[folds == k] = (P.values[folds == k] * wk).argmax(1)
    return pn


if __name__ == '__main__':
    tag = sys.argv[1]
    Xtr, Xte, Xun = load_X()
    O = pd.read_parquet(LANE / f'runs/{tag}_oof.parquet').reindex(Xtr.index)
    lab = load_labels().set_index('ship_id').label.reindex(Xtr.index); y = lab.map(L2I).values
    folds = load_folds().set_index('ship_id').fold.reindex(Xtr.index).values
    for mode, mr in [('none', 0), ('rule', 3), ('rule', 6), ('rule', 12), ('avg', 6), ('both', 6)]:
        P = O if mode == 'none' else apply(O, Xtr, mr, mode)
        pn = nested_eval(P, y, folds)
        pc = per_class(y, pn)
        print(mode, mr, 'argmax', round(macro_f1(lab.values, np.array(LABELS)[P.values.argmax(1)]), 4), 'nested', round(macro_f1(lab.values, np.array(LABELS)[pn]), 4), pc[PAIRC].round(3).to_dict())

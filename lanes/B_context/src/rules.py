"""Exact rule overrides measured on OOF (applied after nested class-weight tuning)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
HERE = Path(__file__).resolve().parent; LANE = HERE.parent
sys.path.insert(0, str(LANE.parents[1] / 'shared')); sys.path.insert(0, str(HERE))
from common import LABELS, L2I, load_labels, load_folds
from postproc import evaluate


def rule_masks(f):
    r = {}
    r['mpa_zone_start'] = ((f.B_length < 80) & (f.B_zone_d_first < 5), 'mpa_fishing')
    r['sanc_noimo_tanker'] = ((f.B_vtype == 5) & (f.B_has_imo == 0) & (f.B_sog_med > 5), 'sanctions_tanker')
    r['sanc_flag3'] = ((f.B_length > 150) & (f.B_n_flag_chg >= 3) & (f.B_sog_med > 5), 'sanctions_tanker')
    r['sanc_name2'] = ((f.B_length > 150) & (f.B_n_name_chg >= 2) & (f.B_sog_med > 5), 'sanctions_tanker')
    r['unlic_ns7'] = ((f.B_length < 80) & (f.B_unlic_sec_ns7_n >= 3) & (f.B_sog_8_30 < 0.01) & (f.B_lic_gear == 0), 'unlicensed_fishing')
    return r


if __name__ == '__main__':
    run = sys.argv[1]
    oof = pd.read_parquet(LANE / 'runs' / run / 'oof.parquet')
    y = load_labels().set_index('ship_id').label.reindex(oof.index).map(L2I).values
    folds = load_folds().set_index('ship_id').fold.reindex(oof.index).values
    f = pd.read_parquet(LANE / 'cache' / 'feat_train.parquet').reindex(oof.index)
    ns, ins, w, nested = evaluate(oof, y, folds)
    base = f1_score(y, nested, labels=range(18), average='macro')
    print(f'base nested {base:.4f}')
    for name, (m, lab) in rule_masks(f).items():
        p = nested.copy(); p[m.values] = L2I[lab]
        s = f1_score(y, p, labels=range(18), average='macro')
        c = L2I[lab]
        print(f'{name:20s} fires {m.sum():4d} precision {np.mean(y[m.values]==c):.3f} already-pred {np.mean(nested[m.values]==c):.3f} -> {s:.4f} ({s-base:+.4f}) class F1 {f1_score(y==c, nested==c):.3f}->{f1_score(y==c, p==c):.3f}')

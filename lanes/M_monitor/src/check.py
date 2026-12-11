"""Monitor check: re-score lane OOFs, validate submissions, scan for lat/lon features."""
import sys, glob, re
from pathlib import Path
sys.path.insert(0, '/Users/medhanshbansal/comps/dark-fleet-round2/solution/shared')
import pandas as pd, numpy as np
from common import LABELS, load_labels, macro_f1, SOL
from sklearn.metrics import f1_score
lab = load_labels().set_index('ship_id')['label']
for lane in ['A_kinematics', 'B_context', 'C_multiship']:
    d = SOL / 'lanes' / lane
    out = [lane]
    p = d / 'oof.parquet'
    if p.exists():
        o = pd.read_parquet(p)
        ok = list(o.columns) == LABELS and len(o) == 25000
        pred = o.reindex(lab.index)[LABELS].idxmax(axis=1)
        nan = pred.isna().sum()
        s = macro_f1(lab.values, pred.fillna('cargo_transit').values)
        pc = f1_score(lab.values, pred.fillna('cargo_transit').values, labels=LABELS, average=None, zero_division=0)
        out.append(f'oof rows={len(o)} cols_ok={ok} nan={nan} argmax_macroF1={s:.4f}' + (' **SUSPICIOUS>0.85**' if s > 0.85 else ''))
        out.append('  per-class: ' + ' '.join(f'{l[:10]}={v:.2f}' for l, v in zip(LABELS, pc)))
    else:
        out.append('no oof yet')
    t = d / 'test_probs.parquet'
    if t.exists():
        tp = pd.read_parquet(t); out.append(f'test_probs rows={len(tp)} cols_ok={list(tp.columns)==LABELS}')
    for f in ['features_train.parquet', 'features_test.parquet', 'features_unlabelled.parquet']:
        fp = d / f
        if fp.exists():
            import pyarrow.parquet as pq
            cols = pq.read_schema(fp).names
            bad = [c for c in cols if re.search(r'(^|_)(lat|lon|latitude|longitude|geohash|sector_id|port_id|zone_id)(_|$)', c.lower())]
            badpref = [c for c in cols if not c.startswith(lane[0] + '_') and c not in ('ship_id', '__index_level_0__')]
            out.append(f'{f}: ncols={len(cols)} suspicious_geo={bad[:15]} unprefixed={badpref[:5]}')
    for line in out: print(line)
for s in sorted(glob.glob(str(SOL / 'submissions' / '*.csv'))):
    sub = pd.read_csv(s)
    print(Path(s).name, 'rows', len(sub), 'valid', sub.label.isin(LABELS).all(), 'uniq_ids', sub.id.nunique(), 'top', sub.label.value_counts().head(3).to_dict())

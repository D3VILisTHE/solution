"""Conservative class-balanced pseudo-labels on unlabelled BoB ships.
Uses BCTS-calibrated + EM-prior-adjusted probs of run TAG. Per class: keep ships with adjusted prob >= THR,
at most FRAC * (EM prior * N_unl) ships per class (class-balanced cap). weight = prob.
Usage: python 08_pseudo.py TAG [THR] [FRAC]"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from common_c import *
import importlib.util
spec = importlib.util.spec_from_file_location('shift', str(Path(__file__).parent / '06_shift.py')); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)

tag = sys.argv[1]; THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8; FRAC = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
R = LANE / 'runs'
U = pd.read_parquet(R / f'{tag}_unl.parquet'); th = np.load(R / f'{tag}_bcts.npy'); pri = pd.read_parquet(R / f'{tag}_priors.parquet')
Pc = sh.bcts_apply(U.values, th)
Q = Pc * (pri.pi_bob_em.values / pri.pi_train.values); Q /= Q.sum(1, keepdims=True)
am = Q.argmax(1); mx = Q.max(1)
rows = []
for k, l in enumerate(LABELS):
    idx = np.flatnonzero((am == k) & (mx >= THR))
    cap = int(FRAC * pri.pi_bob_em.values[k] * len(U))
    idx = idx[np.argsort(-mx[idx])][:max(cap, 0)]
    rows += [(U.index[i], l, mx[i]) for i in idx]
PL = pd.DataFrame(rows, columns=['ship_id', 'label', 'weight'])
print(PL.label.value_counts().to_string())
PL.to_parquet(R / f'{tag}_pl_{THR}_{FRAC}.parquet')

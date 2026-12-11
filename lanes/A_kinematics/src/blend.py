"""Blend run OOF/test probs (geometric-free simple average with weights), tune per-class weights, save lane outputs.
python blend.py run1:w1 run2:w2 ... [--final]"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '/Users/medhanshbansal/comps/dark-fleet-round2/solution/shared')
sys.path.insert(0, '/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/A_kinematics/src')
from common import LABELS, L2I, load_labels, load_folds, save_probs, save_submission
from train import tune_weights, nested_weight_score
from sklearn.metrics import f1_score
L = '/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/A_kinematics'
args = [a for a in sys.argv[1:] if not a.startswith('--')]
final = '--final' in sys.argv
df = load_labels().merge(load_folds(), on='ship_id'); ids = df.ship_id.values
y = df.label.map(L2I).values; fo = df.fold.values
O = 0; T = 0; sw = 0
for a in args:
    r, w = a.split(':'); w = float(w)
    O = O + w * pd.read_parquet(f'{L}/runs/{r}_oof.parquet').reindex(ids).values
    T = T + w * pd.read_parquet(f'{L}/runs/{r}_test.parquet')
    sw += w
O /= sw; T /= sw
raw = f1_score(y, O.argmax(1), average='macro')
npred = nested_weight_score(O, y, fo); nested = f1_score(y, npred, average='macro')
w, ins = tune_weights(O, y)
pc = f1_score(y, npred, average=None, labels=range(18))
print(json.dumps(dict(blend=args, raw=round(raw, 4), nested=round(nested, 4), insample=round(ins, 4),
                      per_class={l: round(v, 3) for l, v in zip(LABELS, pc)}), indent=1))
if final:
    save_probs(pd.DataFrame(O, index=ids, columns=LABELS), f'{L}/oof.parquet')
    save_probs(T[LABELS], f'{L}/test_probs.parquet')
    pred = np.array(LABELS)[(T[LABELS].values * w).argmax(1)]
    path = f'/Users/medhanshbansal/comps/dark-fleet-round2/solution/submissions/A_kinematics_{nested:.4f}.csv'
    save_submission(T.index.values, pred, path)
    np.save(f'{L}/class_weights.npy', w)
    print('saved', path); print(pd.Series(pred).value_counts().to_string())

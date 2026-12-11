import sys; sys.path.insert(0,'shared')
import numpy as np, pandas as pd
from common import *
from sklearn.metrics import f1_score, confusion_matrix
y=load_labels().set_index('ship_id').label
P=sum(pd.read_parquet(f'lanes/{l}/oof.parquet').loc[y.index] for l in ['A_kinematics','B_context','C_multiship'])/3
# simple per-class weight coord ascent in-sample (just to see ceiling structure)
w=np.ones(18); Pv=P.values; yt=y.map(L2I).values
def sc(w): return f1_score(yt,(Pv*w).argmax(1),average='macro',labels=range(18))
for it in range(3):
  for k in range(18):
    best=(sc(w),w[k])
    for m in [0.3,0.5,0.7,0.85,1.2,1.5,2,3,5]:
      w2=w.copy(); w2[k]*=m; s=sc(w2)
      if s>best[0]: best=(s,w2[k])
    w[k]=best[1]
pred=(Pv*w).argmax(1)
print('insample tuned', sc(w))
f=f1_score(yt,pred,average=None,labels=range(18))
cm=confusion_matrix(yt,pred,labels=range(18))
for i,l in enumerate(LABELS):
  row=cm[i]; top=[(LABELS[j],row[j]) for j in np.argsort(-row)[:3] if j!=i][:2]
  print(f'{l:20s} n={row.sum():5d} F1={f[i]:.3f} pred={cm[:,i].sum():5d}  confused->{top}')

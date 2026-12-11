import sys; sys.path.insert(0,'../../shared')
import numpy as np, pandas as pd
from common import *
tag=sys.argv[1]
lab=load_labels().set_index('ship_id').label; ids=lab.index; y=lab.map(L2I).values
fo=load_folds().set_index('ship_id').fold.reindex(ids).values
P=pd.read_parquet(f'oof_{tag}.parquet').reindex(ids).values
vt=pd.read_csv(ROOT/'vessels.csv').set_index('ship_id').vessel_type.reindex(ids).values
G=np.exp(np.linspace(-1.5,1.5,19))
def f1(yv,pr):
    tp_=np.bincount(yv[yv==pr],minlength=18); d=np.bincount(pr,minlength=18)+np.bincount(yv,minlength=18); return np.mean(2*tp_/np.maximum(d,1))
def decode(p,W,g): return (p*W[g]).argmax(1)
def tune(p,yv,g,ng,it=2,groupwise=True):
    W=np.ones((ng,18))
    # global first
    for _ in range(it):
        for c in range(18):
            for gg in G:
                W2=W.copy(); W2[:,c]*=gg
                if f1(yv,decode(p,W2,g))>f1(yv,decode(p,W,g))+1e-6: W=W2
    if groupwise:
      for _ in range(1):
        for k in range(ng):
            for c in range(18):
                for gg in G:
                    W2=W.copy(); W2[k,c]*=gg
                    if f1(yv,decode(p,W2,g))>f1(yv,decode(p,W,g))+1e-6: W=W2
    return W
for name,grp in [('vtype',pd.Series(vt).astype('category').cat.codes.values)]:
    ng=grp.max()+1
    for gw in [False,True]:
        pr=np.zeros(len(y),int)
        for k in range(5):
            tr=fo!=k; W=tune(P[tr],y[tr],grp[tr],ng,groupwise=gw); pr[~tr]=decode(P[~tr],W,grp[~tr])
        print(name,'groupwise' if gw else 'global',round(f1(y,pr),4),flush=True)

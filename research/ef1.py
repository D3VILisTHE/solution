import sys; sys.path.insert(0,'shared')
import numpy as np, pandas as pd
from common import *
from sklearn.metrics import f1_score
y=load_labels().set_index('ship_id').label; f=load_folds().set_index('ship_id').loc[y.index].iloc[:,0].values
P=(sum(pd.read_parquet(f'lanes/{l}/oof.parquet').loc[y.index] for l in ['A_kinematics','B_context','C_multiship'])/3).values
yt=y.map(L2I).values
M=[0.5,0.7,0.85,1.2,1.4,2]
def ascent(score,Pv):
  w=np.ones(18)
  for it in range(3):
    for k in range(18):
      bs,bm=score(w),1
      for m in M:
        w2=w.copy(); w2[k]*=m; s=score(w2)
        if s>bs: bs,bm=s,m
      w[k]*=bm
  return w
def ef1(Pv):
  def s(w):
    pred=(Pv*w).argmax(1); tot=0
    for c in range(18):
      sel=pred==c; tp=Pv[sel,c].sum(); tot+=2*tp/(sel.sum()+Pv[:,c].sum()+1e-9)
    return tot/18
  return s
def tf1(Pv,yv): return lambda w: f1_score(yv,(Pv*w).argmax(1),average='macro',labels=range(18))
# temperature calibration helper (fit on train folds)
def temp(Pt,yv):
  best=(1e9,1)
  for T in [0.5,0.7,0.85,1,1.2,1.5,2,3]:
    Q=Pt**(1/T); Q/=Q.sum(1,keepdims=True); ll=-np.log(Q[np.arange(len(yv)),yv]+1e-9).mean()
    best=min(best,(ll,T))
  return best[1]
res=[]
for k in range(5):
  te=f==k; tr=~te
  wn=ascent(tf1(P[tr],yt[tr]),P[tr])
  T=temp(P[tr],yt[tr]); Q=P[te]**(1/T); Q/=Q.sum(1,keepdims=True)
  we=ascent(ef1(Q),Q)
  a=tf1(P[te],yt[te]); res.append((a(np.ones(18)),a(wn),tf1(Q,yt[te])(we)))
  print(k,T,np.round(res[-1],4))
print('mean argmax / nested-labels / self expected-F1:',np.round(np.mean(res,0),4))

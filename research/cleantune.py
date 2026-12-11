import sys; sys.path.insert(0,'shared')
import numpy as np, pandas as pd
from common import *
from sklearn.metrics import confusion_matrix
y=load_labels().set_index('ship_id').label; f=load_folds().set_index('ship_id').loc[y.index].iloc[:,0].values
P=(sum(pd.read_parquet(f'lanes/{l}/oof.parquet').loc[y.index] for l in ['A_kinematics','B_context','C_multiship'])/3).values
yt=y.map(L2I).values
eps=0.10; T=np.full((18,18),eps/17); np.fill_diagonal(T,1-eps); Ti=np.linalg.inv(T.T)
def f1s(yv,pred,clean):
  N=np.zeros((18,18)); np.add.at(N,(yv,pred),1)
  C=np.clip(Ti@N,0,None) if clean else N
  return np.mean(2*np.diag(C)/(C.sum(0)+C.sum(1)+1e-9))
M=[0.5,0.7,0.85,1.2,1.4,2]
def ascent(Pv,yv,clean):
  w=np.ones(18)
  for it in range(3):
    for k in range(18):
      bs,bm=f1s(yv,(Pv*w).argmax(1),clean),1
      for m in M:
        w2=w.copy(); w2[k]*=m; s=f1s(yv,(Pv*w2).argmax(1),clean)
        if s>bs: bs,bm=s,m
      w[k]*=bm
  return w
R=[]
for k in range(5):
  te=f==k
  r=[]
  for obj in [False,True]:
    w=ascent(P[~te],yt[~te],obj); pr=(P[te]*w).argmax(1)
    r+= [f1s(yt[te],pr,False), f1s(yt[te],pr,True)]
  R.append(r); print(k,np.round(r,4))
print('tuned-on-noisy: noisyF1 %.4f cleanF1 %.4f | tuned-on-clean: noisyF1 %.4f cleanF1 %.4f'%tuple(np.mean(R,0)))

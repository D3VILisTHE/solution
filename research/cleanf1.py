import sys; sys.path.insert(0,'shared')
import numpy as np, pandas as pd
from common import *
from sklearn.metrics import confusion_matrix
y=load_labels().set_index('ship_id').label
sub=None
P=(sum(pd.read_parquet(f'lanes/{l}/oof.parquet').loc[y.index] for l in ['A_kinematics','B_context','C_multiship'])/3).values
exec(open('research/perclass.py').read().split('pred=(Pv*w)')[0].split("print('insample")[0].replace("P=sum","P0=sum")) if False else None
yt=y.map(L2I).values
A=pd.read_parquet('lanes/A_kinematics/oof.parquet').loc[y.index].values
for name,Pv in [('blend argmax',P)]:
  pred=Pv.argmax(1)
  N=confusion_matrix(yt,pred,labels=range(18)).astype(float)  # rows noisy label, cols pred
  for eps in [0.05,0.10,0.15]:
    T=np.full((18,18),eps/17); np.fill_diagonal(T,1-eps)   # T[clean,noisy]
    # N[noisy,pred] = sum_clean T[clean,noisy] C[clean,pred]  -> C = inv(T.T) @ N
    C=np.clip(np.linalg.solve(T.T,N),0,None)
    tp=np.diag(C); f1=2*tp/(C.sum(0)+C.sum(1))
    tpn=np.diag(N); f1n=2*tpn/(N.sum(0)+N.sum(1))
    print(name,'eps',eps,'noisy-label F1',round(f1n.mean(),4),'est clean-label F1',round(f1.mean(),4))

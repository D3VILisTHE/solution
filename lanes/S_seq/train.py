import sys; sys.path.insert(0,'../../shared')
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn, time
from common import *
torch.manual_seed(int(sys.argv[1]) if len(sys.argv)>1 else 0)
TAG=sys.argv[2] if len(sys.argv)>2 else 'cnn'
dev='mps'
def load(t):
    z=np.load(f'{t}.npz',allow_pickle=True); return z['ids'],z['X'],z['M']
ti,TX,TM=load('train'); si,SX,SM=load('test')
v=pd.read_csv(ROOT/'vessels.csv').set_index('ship_id')
VT=sorted(v.vessel_type.unique())
def stat(ids):
    d=v.reindex(ids); s=[(d.vessel_type==t).values*1. for t in VT]+[np.log1p(d.length_m.fillna(50).values)/6, d.has_imo.fillna(0).values]
    return np.stack(s,1).astype(np.float32)
TS,SS=stat(ti),stat(si)
lab=load_labels().set_index('ship_id').label.reindex(ti); y=lab.map(L2I).values
fold=load_folds().set_index('ship_id').fold.reindex(ti).values
cnt=np.bincount(y,minlength=18); cw=torch.tensor((cnt.max()/cnt)**0.5,dtype=torch.float32,device=dev)
class Net(nn.Module):
    def __init__(s,c=TX.shape[2],h=128):
        super().__init__()
        s.inp=nn.Conv1d(c,h,1)
        s.blocks=nn.ModuleList([nn.Sequential(nn.Conv1d(h,h,5,padding=2*d,dilation=d),nn.BatchNorm1d(h),nn.GELU()) for d in [1,2,4,8,1,2]])
        s.head=nn.Sequential(nn.Linear(2*h+TS.shape[1],128),nn.GELU(),nn.Dropout(0.3),nn.Linear(128,18))
    def forward(s,x,m,st):
        x=s.inp(x.transpose(1,2))
        for b in s.blocks: x=x+b(x)
        m=m[:,None,:]
        mean=(x*m).sum(2)/m.sum(2).clamp(min=1); mx=(x-1e4*(1-m)).max(2).values
        return s.head(torch.cat([mean,mx,st],1))
def T(a): return torch.tensor(a,device=dev)
def predict(net,X,M,S):
    net.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(X),1024): out.append(Fn.softmax(net(T(X[i:i+1024]),T(M[i:i+1024]),T(S[i:i+1024])),1).cpu().numpy())
    return np.concatenate(out)
oof=np.zeros((len(y),18)); tst=np.zeros((len(si),18)); EP=18
for f in range(5):
    t0=time.time(); tr=np.flatnonzero(fold!=f); va=np.flatnonzero(fold==f)
    net=Net().to(dev); opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=EP*(len(tr)//256+1))
    for ep in range(EP):
        net.train(); np.random.shuffle(tr)
        for i in range(0,len(tr),256):
            b=tr[i:i+256]
            loss=Fn.cross_entropy(net(T(TX[b]),T(TM[b]),T(TS[b])),T(y[b]),weight=cw,label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    oof[va]=predict(net,TX[va],TM[va],TS[va]); tst+=predict(net,SX,SM,SS)/5
    print(f'fold {f} argmax {macro_f1(lab.values[va],np.array(LABELS)[oof[va].argmax(1)]):.4f} {time.time()-t0:.0f}s',flush=True)
print('OOF argmax',round(macro_f1(lab.values,np.array(LABELS)[oof.argmax(1)]),4))
pd.DataFrame(oof,index=ti,columns=LABELS).astype('float32').to_parquet(f'oof_{TAG}.parquet')
pd.DataFrame(tst,index=si,columns=LABELS).astype('float32').to_parquet(f'test_{TAG}.parquet')

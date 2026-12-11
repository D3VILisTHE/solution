"""Fast experiment runner on A(+B,+C) features. usage: exp.py tag [--c] [--clean drop|relabel --thr .05] [--seeds n]"""
import sys, argparse, json, time; sys.path.insert(0,'../../shared')
import numpy as np, pandas as pd, lightgbm as lgb
from common import *
ap=argparse.ArgumentParser(); ap.add_argument('tag'); ap.add_argument('--c',action='store_true'); ap.add_argument('--clean',default=None)
ap.add_argument('--thr',type=float,default=0.05); ap.add_argument('--seeds',type=int,default=1); ap.add_argument('--leaves',type=int,default=7)
ap.add_argument('--ff',type=float,default=0.3); ap.add_argument('--md',type=int,default=100); ap.add_argument('--lr',type=float,default=0.03); ap.add_argument('--extra',default=None)
a=ap.parse_args()
lab=load_labels().set_index('ship_id').label; ids=lab.index; y=lab.map(L2I).values
fo=load_folds().set_index('ship_id').fold.reindex(ids).values
tid=pd.read_csv(ROOT/'sample_submission.csv').id.values
def feats(split):
    X=pd.read_parquet(f'../A_kinematics/features_{split}.parquet')
    B=pd.read_parquet(f'../B_context/features_{split}.parquet'); X=X.join(B[[c for c in B.columns if c not in X.columns]])
    if a.c:
        C=pd.read_parquet(f'../C_multiship/features_{split}.parquet'); C=C.drop(columns=[c for c in C.columns if c in ('C__lat','C__lon')],errors='ignore')
        X=X.join(C[[c for c in C.columns if c not in X.columns]])
    for c in X.columns:
        if X[c].dtype==object or str(X[c].dtype)=='category': X[c]=X[c].astype('category').cat.codes
    return X
X=feats('train').reindex(ids)
if a.extra: X=X.join(pd.read_parquet(a.extra).drop(columns=['label'],errors='ignore').add_prefix('X_'))
Xt=feats('test').reindex(tid).reindex(columns=X.columns)
print('X',X.shape,flush=True)
cw=len(y)/(18*np.bincount(y,minlength=18)); yy=y.copy(); sw=cw[y].copy()
if a.clean:
    E=sum(pd.read_parquet(f'../{l}/oof.parquet').reindex(ids)[LABELS].values for l in ['A_kinematics','B_context','C_multiship'])/3
    E=(E+pd.read_parquet('../S_seq/oof_cnn.parquet').reindex(ids)[LABELS].values)/2
    pl=E[np.arange(len(y)),y]; sus=(pl<a.thr)&(E.max(1)>0.5)
    print('suspicious',sus.sum(),flush=True)
    if a.clean=='drop': sw[sus]=0
    else: yy[sus]=E[sus].argmax(1); sw=cw[yy]
P=dict(objective='multiclass',num_class=18,learning_rate=a.lr,num_leaves=a.leaves,min_data_in_leaf=a.md,feature_fraction=a.ff,
       bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,num_threads=8,verbose=-1)
oof=np.zeros((len(y),18)); tp=np.zeros((len(tid),18)); t0=time.time()
for k in range(5):
    tr=fo!=k; va=fo==k
    for s in range(a.seeds):
        P['seed']=42+s
        m=lgb.train(P,lgb.Dataset(X[tr],yy[tr],weight=sw[tr]),3000,valid_sets=[lgb.Dataset(X[va],y[va],weight=cw[y[va]])],callbacks=[lgb.early_stopping(100,verbose=False)])
        oof[va]+=m.predict(X[va],num_iteration=m.best_iteration)/a.seeds; tp+=m.predict(Xt,num_iteration=m.best_iteration)/5/a.seeds
    print('fold',k,round(time.time()-t0),flush=True)
def f1(yv,pr):
    tp_=np.bincount(yv[yv==pr],minlength=18); d=np.bincount(pr,minlength=18)+np.bincount(yv,minlength=18); return np.mean(2*tp_/np.maximum(d,1))
G=np.exp(np.linspace(-1.5,1.5,19))
def tune(p,yv,it=2):
    w=np.ones(18); b=f1(yv,p.argmax(1))
    for _ in range(it):
        for c in range(18):
            bw=w[c]
            for g in G:
                w2=w.copy(); w2[c]=bw*g; s=f1(yv,(p*w2).argmax(1))
                if s>b+1e-6: b=s; w[c]=w2[c]
    return w
pr=np.zeros(len(y),int)
for k in range(5):
    tr=fo!=k; pr[~tr]=(oof[~tr]*tune(oof[tr],y[tr])).argmax(1)
res=dict(tag=a.tag,argmax=round(f1(y,oof.argmax(1)),4),nested=round(f1(y,pr),4),args=vars(a)); print(json.dumps(res),flush=True)
open('results.jsonl','a').write(json.dumps(res)+'\n')
pd.DataFrame(oof,index=ids,columns=LABELS).astype('float32').to_parquet(f'oof_{a.tag}.parquet')
pd.DataFrame(tp,index=tid,columns=LABELS).astype('float32').to_parquet(f'test_{a.tag}.parquet')

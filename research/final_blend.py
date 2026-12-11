"""Final blend: lanes A,B,C + merged LGBM. Blend weights chosen on the nested per-class-weight objective."""
import sys, itertools
sys.path.insert(0,'lanes/M_monitor/src'); sys.argv=['x']
import numpy as np, pandas as pd
exec(open('lanes/M_monitor/src/blend.py').read().split('results = []')[0])  # reuse loaders + tuners
oof['MERGED']=pd.read_parquet(M/'runs/merged_lgb_oof.parquet').reindex(lab.index)[LABELS].values.astype(float)
tst['MERGED']=pd.read_parquet(M/'runs/merged_lgb_test.parquet').reindex(test_ids)[LABELS].values.astype(float)
SRC=['A_kinematics','B_context','C_multiship','MERGED']
def mix(src,w): return norm(sum(wi*norm(src[s]) for wi,s in zip(w,SRC)))
FASTG=np.exp(np.linspace(-1.2,1.2,13))
def nested(p):
    out=np.zeros_like(p)
    for f in range(5):
        tr=folds!=f; out[~tr]=p[~tr]*tune_class_w(p[tr],y[tr],iters=2,grid=FASTG)
    return fast_f1(y,out.argmax(1))
res=[]
for w in itertools.product([0,1,2],repeat=4):
    if sum(w)==0 or np.gcd.reduce([x for x in w if x])>1: continue
    s=nested(mix(oof,w)); res.append((s,w)); print(w,round(s,4),flush=True)
res.sort(reverse=True); print('TOP',res[:5])
s,w=res[0]; p,t=mix(oof,w),mix(tst,w)
wc=tune_class_w(p,y)                      # final per-class weights on full OOF
pred=np.array(LABELS)[(t*wc).argmax(1)]
sub=pd.DataFrame({'id':test_ids,'label':pred})
ss=pd.read_csv(SOL.parent/'sample_submission.csv'); assert set(sub.id)==set(ss.id) and len(sub)==15000
out=SOL/'submissions'/f'FINALBLEND_{s:.4f}.csv'; sub.to_csv(out,index=False)
np.save(SOL/'research/final_blend_w.npy',np.r_[w,wc]); print('saved',out); print(sub.label.value_counts().to_string())

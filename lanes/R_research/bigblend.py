import sys, itertools, numpy as np, pandas as pd
sys.argv=['x']
exec(open('lanes/M_monitor/src/blend.py').read().split('results = []')[0])
R='lanes/R_research/'
src={'A':('lanes/A_kinematics/oof.parquet','lanes/A_kinematics/test_probs.parquet'),
     'Acat':('lanes/A_kinematics/runs/e09_cat_bctx_oof.parquet','lanes/A_kinematics/runs/e09_cat_bctx_test.parquet'),
     's5':(R+'oof_base_s5.parquet',R+'test_base_s5.parquet'),'l15':(R+'oof_l15_s3.parquet',R+'test_l15_s3.parquet')}
O={k:norm(pd.read_parquet(a).reindex(lab.index)[LABELS].values) for k,(a,b) in src.items()}
Tt={k:norm(pd.read_parquet(b).reindex(test_ids)[LABELS].values) for k,(a,b) in src.items()}
G=np.exp(np.linspace(-1.2,1.2,13))
def nested(p):
    out=np.zeros_like(p)
    for f in range(5):
        tr=folds!=f; out[~tr]=p[~tr]*tune_class_w(p[tr],y[tr],iters=2,grid=G)
    return fast_f1(y,out.argmax(1))
KS=list(src); res=[]
for w in [(1,0,2,1)]:
    if sum(w)==0 or np.gcd.reduce([x for x in w if x])>1: continue
    p=norm(sum(wi*O[k] for wi,k in zip(w,KS))); s=nested(p); res.append((s,w)); print(dict(zip(KS,w)),round(s,4),flush=True)
res.sort(reverse=True); print('TOP',res[:5])
s,w=res[0]; p=norm(sum(wi*O[k] for wi,k in zip(w,KS))); t=norm(sum(wi*Tt[k] for wi,k in zip(w,KS)))
wc=tune_class_w(p,y); pred=np.array(LABELS)[(t*wc).argmax(1)]
pd.DataFrame({'id':test_ids,'label':pred}).to_csv(SOL/'research'/f'cand_bigblend_{s:.4f}.csv',index=False)
print(pd.Series(pred).value_counts().to_string())

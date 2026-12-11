import sys, numpy as np, pandas as pd
sys.argv=['x']
exec(open('lanes/M_monitor/src/blend.py').read().split('results = []')[0])
tags=sys.stdin.read().split() if False else [t for t in open('lanes/S_seq/tags.txt').read().split()]
for t in tags:
    oof[t]=pd.read_parquet(f'lanes/S_seq/oof_{t}.parquet').reindex(lab.index)[LABELS].values.astype(float)
    tst[t]=pd.read_parquet(f'lanes/S_seq/test_{t}.parquet').reindex(test_ids)[LABELS].values.astype(float)
S=norm(sum(norm(oof[t]) for t in tags)/len(tags)); St=norm(sum(norm(tst[t]) for t in tags)/len(tags))
A,At=norm(oof['A_kinematics']),norm(tst['A_kinematics'])
FASTG=np.exp(np.linspace(-1.2,1.2,13))
def nested(p):
    out=np.zeros_like(p)
    for f in range(5):
        tr=folds!=f; out[~tr]=p[~tr]*tune_class_w(p[tr],y[tr],iters=2,grid=FASTG)
    return fast_f1(y,out.argmax(1))
print('seq argmax',round(fast_f1(y,S.argmax(1)),4),'seq nested',round(nested(S),4))
best=None
for a in [1.0,0.8,0.7,0.6,0.5,0.4]:
    for kind in ['arith','geom']:
        p=norm(a*A+(1-a)*S) if kind=='arith' else norm(np.exp(a*np.log(A)+(1-a)*np.log(S)))
        s=nested(p); print(kind,a,round(s,4),flush=True)
        if best is None or s>best[0]: best=(s,a,kind)
print('BEST',best)
s,a,kind=best
p=norm(a*A+(1-a)*S) if kind=='arith' else norm(np.exp(a*np.log(A)+(1-a)*np.log(S)))
t=norm(a*At+(1-a)*St) if kind=='arith' else norm(np.exp(a*np.log(At)+(1-a)*np.log(St)))
wc=tune_class_w(p,y); pred=np.array(LABELS)[(t*wc).argmax(1)]
out=SOL/'research'/f'cand_AS_{s:.4f}.csv'; pd.DataFrame({'id':test_ids,'label':pred}).to_csv(out,index=False)
print('saved',out); print(pd.Series(pred).value_counts().to_string())

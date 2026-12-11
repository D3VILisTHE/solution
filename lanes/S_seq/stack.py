import sys, numpy as np, pandas as pd, lightgbm as lgb
sys.argv=['x']
exec(open('lanes/M_monitor/src/blend.py').read().split('results = []')[0])
oof['S']=pd.read_parquet('lanes/S_seq/oof_cnn.parquet').reindex(lab.index)[LABELS].values
tst['S']=pd.read_parquet('lanes/S_seq/test_cnn.parquet').reindex(test_ids)[LABELS].values
FASTG=np.exp(np.linspace(-1.2,1.2,13))
def nested(p):
    out=np.zeros_like(p)
    for f in range(5):
        tr=folds!=f; out[~tr]=p[~tr]*tune_class_w(p[tr],y[tr],iters=2,grid=FASTG)
    return fast_f1(y,out.argmax(1))
for srcs in [['A_kinematics','S'],['A_kinematics','B_context','C_multiship','S']]:
    X=np.hstack([np.log(norm(oof[s])) for s in srcs]); Xt=np.hstack([np.log(norm(tst[s])) for s in srcs])
    P=np.zeros((len(y),18)); Pt=np.zeros((len(Xt),18))
    for f in range(5):
        tr=folds!=f
        m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=15,min_child_samples=50,colsample_bytree=0.5,class_weight='balanced',verbose=-1)
        m.fit(X[tr],y[tr]); P[~tr]=m.predict_proba(X[~tr]); Pt+=m.predict_proba(Xt)/5
    print(srcs,'argmax',round(fast_f1(y,P.argmax(1)),4),'nested',round(nested(P),4),flush=True)
    np.save(f'lanes/S_seq/stack_{len(srcs)}_oof.npy',P); np.save(f'lanes/S_seq/stack_{len(srcs)}_test.npy',Pt)

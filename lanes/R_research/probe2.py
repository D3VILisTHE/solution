import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
y=pd.read_csv('train_labels.csv').set_index('ship_id').label
p=pd.read_parquet('train_pings.parquet',columns=['ship_id','ts','lat','lon','wind_speed','current_speed','current_dir','wave_height'])
for res,hrs in [(0.5,3),(1.0,6)]:
    p['k']=list(zip((p.lon/res).round(),(p.lat/res).round(),p.ts//(3600*hrs)))
    p['k']=p.k.astype(str)
    F={}
    for f in ['wind_speed','current_speed','wave_height']:
        grp=p.groupby('k')[f]; s=grp.transform('sum'); c=grp.transform('count'); ss=grp.transform(lambda x:(x**2).sum()) if False else None
        loo=(s-p[f])/(c-1).where(c>1)
        p['r']=(p[f]-loo).abs().where(c>=4)
        g=p.groupby('ship_id').r
        F['max_'+f]=g.max(); F['q90_'+f]=g.quantile(.9); F['frac_'+f]=p.assign(b=p.r>p.r.quantile(.95)).groupby('ship_id').b.mean()
    F=pd.DataFrame(F).join(y,how='inner')
    print('res',res,'hrs',hrs)
    for cls in ['gps_spoofing','identity_swap','going_dark']:
        t=(F.label==cls)
        print(' ',cls,{c:round(roc_auc_score(t,F[c].fillna(0)),3) for c in F.columns[:-1]})

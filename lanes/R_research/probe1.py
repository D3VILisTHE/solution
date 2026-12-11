import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
y=pd.read_csv('train_labels.csv').set_index('ship_id').label
p=pd.read_parquet('train_pings.parquet',columns=['ship_id','ts','lat','lon','depth_m','dist_shore_km','firmware','ais_class','msg_type','rssi','receiver','dim_bow','dim_stern','wind_speed','current_speed','wave_height'])
p['cx']=(p.lon*10).round().astype(int); p['cy']=(p.lat*10).round().astype(int)
for f in ['depth_m','dist_shore_km','wind_speed','current_speed','wave_height']:
    med=p.groupby(['cx','cy'])[f].transform('median'); p['r_'+f]=(p[f]-med).abs()
g=p.groupby('ship_id')
F=pd.DataFrame({'n_fw':g.firmware.nunique(),'n_cls':g.ais_class.nunique(),'n_msg':g.msg_type.nunique(),
  'n_dims':g.apply(lambda d:(d.dim_bow.astype(str)+d.dim_stern.astype(str)).nunique())})
for f in ['depth_m','dist_shore_km','wind_speed','current_speed','wave_height']:
    F['rmax_'+f]=g['r_'+f].max(); F['rq90_'+f]=g['r_'+f].quantile(0.9); F['rmean_'+f]=g['r_'+f].mean()
F=F.join(y,how='inner')
for cls in ['gps_spoofing','identity_swap']:
    t=(F.label==cls).astype(int); print('==',cls)
    for c in F.columns[:-1]:
        a=roc_auc_score(t,F[c].fillna(0)); 
        if abs(a-.5)>0.05: print(f'  {c:22s} AUC {a:.3f}')
    print(F.groupby(F.label==cls)[['n_fw','n_cls','n_msg','n_dims']].mean())
F.to_parquet('solution/lanes/R_research/probe1_train.parquet')

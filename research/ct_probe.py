import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
y=pd.read_csv('train_labels.csv'); y=y[y.label.isin(['cargo_transit','tanker_transit'])].set_index('ship_id')
p=pd.read_parquet('train_pings.parquet'); p=p[p.ship_id.isin(y.index)].sort_values(['ship_id','ts'])
p['hd']=np.where(p.heading==511,np.nan,np.abs(((p.heading-p.cog)+180)%360-180))
p['rotv']=p.rot.where(p.rot!=-128)
p['isS']=(p.receiver=='S').astype(float); p['isB']=(p.ais_class=='B').astype(float)
p['dlen']=p.dim_bow+p.dim_stern; p['bowfrac']=p.dim_bow/p.dlen
p['dts']=p.groupby('ship_id').ts.diff()
p['ddr']=p.groupby('ship_id').draught.diff().abs()
num=['sog','cog','hd','rotv','draught','rssi','wind_speed','wave_height','current_speed','depth_m','dist_shore_km','is_night','isS','isB','dlen','bowfrac','dts','ddr','nav_status','msg_type','lat','lon']
g=p.groupby('ship_id')[num].agg(['mean','std','median','min','max'])
g.columns=['_'.join(c) for c in g.columns]
g['n']=p.groupby('ship_id').size(); g['ndest']=p.groupby('ship_id').destination.nunique()
v=pd.read_csv('vessels.csv').set_index('ship_id')[['length_m','gross_tonnage','year_built','has_imo']]
g=g.join(v); g['gt_per_len']=g.gross_tonnage/g.length_m**2; g['len_vs_dims']=g.length_m-g.dlen_median
pc=pd.read_csv('port_calls.csv'); 
d=g.join(y); t=(d.label=='tanker_transit').astype(int)
r=[]
for c in g.columns:
    x=d[c]; m=x.notna()
    if m.sum()>500 and x[m].nunique()>1: a=roc_auc_score(t[m],x[m]); r.append((abs(a-.5),round(a,3),c))
for z in sorted(r,reverse=True)[:20]: print(z[1],z[2])
print(pc.columns.tolist())

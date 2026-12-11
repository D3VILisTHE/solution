"""Raw track -> fixed-length per-step feature tensors. No absolute lat/lon. BoB speed normalised like lane C."""
import numpy as np, pandas as pd, sys
R='/Users/medhanshbansal/comps/dark-fleet-round2/'
L=256
NS=[0,1,2,5,7,8,15]
def build(fn, bob):
    p=pd.read_parquet(R+fn).drop_duplicates(['ship_id','ts']).sort_values(['ship_id','ts']).reset_index(drop=True)
    if bob:
        p['sog']=p.sog*(1+0.22*np.clip((p.sog-1)/2,0,1))
    g=p.groupby('ship_id',sort=False)
    lat=np.radians(p.lat.values); lon=np.radians(p.lon.values)
    first=g.cumcount().values==0
    dlat=np.diff(lat,prepend=lat[0]); dlon=np.diff(lon,prepend=lon[0])
    a=np.sin(dlat/2)**2+np.cos(lat)*np.cos(np.roll(lat,1))*np.sin(dlon/2)**2
    dist=2*3440.065*np.arcsin(np.sqrt(np.clip(a,0,1)))  # nm
    dt=np.diff(p.ts.values,prepend=p.ts.values[0]).astype(float)
    dist[first]=0; dt[first]=0
    imp=np.where(dt>0,dist/(dt/3600+1e-9),0)
    brg=np.degrees(np.arctan2(np.sin(dlon)*np.cos(lat),np.cos(np.roll(lat,1))*np.sin(lat)-np.sin(np.roll(lat,1))*np.cos(lat)*np.cos(dlon)))
    cog=np.radians(p.cog.fillna(0).values); hd=p.heading.where(p.heading!=511)
    hdiff=np.radians(((hd-p.cog+180)%360-180).fillna(0).values)
    turn=np.radians(((p.cog-g.cog.shift()+180)%360-180).fillna(0).values)
    brgdiff=np.radians(((brg-p.cog.fillna(0)+180)%360-180)); brgdiff[(dist<0.05)|first]=0
    dlen=(p.dim_bow+p.dim_stern).values; dlc=np.r_[0,np.abs(np.diff(dlen))>0.5].astype(float); dlc[first]=0
    dr=p.draught.values; ddr=np.nan_to_num(np.r_[0,np.diff(dr)]); ddr[first]=0
    rot=p.rot.where(p.rot!=-128)
    F=[np.log1p(dt/60), p.sog.fillna(0).values/10, np.sin(cog), np.cos(cog), np.sin(hdiff), np.cos(hdiff), hd.isna().values*1.,
       np.sin(turn), np.cos(turn), np.nan_to_num(rot.values)/50, rot.isna().values*1., np.log1p(dist*10), np.log1p(imp)/3,
       np.log1p(np.abs(imp-p.sog.fillna(0).values))/3, np.sin(brgdiff), np.cos(brgdiff), dlc, ddr,
       (p.receiver=='S').values*1., ((p.rssi.fillna(-100)+100)/30).values, (p.ais_class=='B').values*1., (p.msg_type==18).values*1.,
       np.log1p(p.dist_shore_km.fillna(0).clip(0)).values/5, np.log1p(p.depth_m.fillna(0).abs()).values/8, p.is_night.fillna(0).values,
       p.wind_speed.fillna(0).values/15, p.current_speed.fillna(0).values]
    F+=[(p.nav_status==k).values*1. for k in NS]
    X=np.nan_to_num(np.stack(F,1).astype(np.float32))
    ids=p.ship_id.values; starts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1]; ends=np.r_[starts[1:],len(ids)]
    out=np.zeros((len(starts),L,X.shape[1]),np.float32); msk=np.zeros((len(starts),L),np.float32)
    for i,(s,e) in enumerate(zip(starts,ends)):
        n=e-s
        idx=np.arange(s,e) if n<=L else np.round(np.linspace(s,e-1,L)).astype(int)
        out[i,:len(idx)]=X[idx]; msk[i,:len(idx)]=1
    return ids[starts], out, msk
for fn,bob,tag in [('train_pings.parquet',0,'train'),('test_pings.parquet',1,'test'),('unlabelled_pings.parquet',1,'unl')]:
    ids,X,M=build(fn,bob); np.savez(f'{tag}.npz',ids=ids,X=X,M=M); print(tag,X.shape,flush=True)

import sys; sys.path.insert(0,'solution/shared')
import pandas as pd, numpy as np, lightgbm as lgb
from common import *
from sklearn.model_selection import cross_val_predict
y=load_labels()
p=pd.read_parquet('train_pings.parquet',columns=['ship_id','ts'])
p['row']=np.arange(len(p))
g=p.groupby('ship_id').agg(t0=('ts','min'),t1=('ts','max'),row0=('row','min'),n=('ts','size'))
g['dur']=g.t1-g.t0; g['t0_mod_day']=g.t0%86400; g['t0_mod_600']=g.t0%600; g['t0_mod_60']=g.t0%60
d=y.set_index('ship_id').join(g)
d['lbl_row']=np.arange(len(d))
for k in range(1,8): d[f'c{k}']=d.index.str[k].map(ord)
X=d.drop(columns='label'); yy=d.label.map(L2I)
for cols in [['lbl_row'],['row0'],['t0'],['t0_mod_day','t0_mod_600','t0_mod_60'],[f'c{k}' for k in range(1,8)],['dur','n']]:
    pr=cross_val_predict(lgb.LGBMClassifier(n_estimators=150,verbose=-1,class_weight='balanced'),X[cols],yy,cv=4)
    print(cols, round(macro_f1(yy.map(dict(enumerate(LABELS))),pd.Series(pr).map(dict(enumerate(LABELS)))),4))

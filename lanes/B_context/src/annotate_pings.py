"""Annotate pings of a split with geo/licence context; cache to parquet."""
import sys, time, pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from geo import annotate, licence_check, ROOT
split = sys.argv[1]
cols = ['ship_id','ts','lat','lon','sog','cog','heading','nav_status','draught','destination','dist_shore_km','depth_m','receiver','is_night']
t=time.time()
p = pd.read_parquet(ROOT / f'{split}_pings.parquet', columns=cols)
p = p.drop_duplicates(['ship_id','ts']).sort_values(['ship_id','ts']).reset_index(drop=True)
p = annotate(p); p = licence_check(p)
out = Path = ROOT / 'solution/lanes/B_context/cache' / f'pings_{split}.parquet'
p.to_parquet(out)
print(split, p.shape, time.time()-t)

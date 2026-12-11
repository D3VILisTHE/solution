"""Pull B_context side-table (non-kinematic) features into lane A cache, per monitor instruction."""
import pandas as pd, re
B = '/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/B_context'
C = '/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/A_kinematics/cache'
pat = re.compile(r'^B_(lic|unlic|zone|in_sector|n_sectors|n_lic|pc_|vtype|age|has_imo|foc|owner|n_flag|n_name|n_chg|n_foc|reg_|gt_per_len3|draught|n_draught|dest|n_dest|port_km|anch_km|fport|cport|near_)')
for s in ('train', 'test', 'unlabelled'):
    X = pd.read_parquet(f'{B}/features_{s}.parquet')
    cols = [c for c in X.columns if pat.match(c)]
    X = X[cols]
    for c in X.columns:
        if X[c].dtype == object or str(X[c].dtype) == 'category':
            X[c] = X[c].astype('category').cat.codes
    X.to_parquet(f'{C}/bctx_{s}.parquet')
    print(s, X.shape)
print(cols)

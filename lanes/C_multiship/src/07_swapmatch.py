"""identity_swap partner matching: each ship's biggest position jump (time, from, to); match ships whose
jumps are simultaneous and mirrored (A.from ~ B.to, A.to ~ B.from). Writes cache/swap_<file>.parquet"""
import numpy as np, pandas as pd, sys
from scipy.spatial import cKDTree
from pathlib import Path
ROOT = Path('/Users/medhanshbansal/comps/dark-fleet-round2'); OUT = ROOT / 'solution/lanes/C_multiship/cache'

def jumps(f, topk=3):
    d = pd.read_parquet(ROOT / f'{f}_pings.parquet', columns=['ship_id', 'ts', 'lat', 'lon', 'sog'])
    d = d.drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts']).reset_index(drop=True)
    s = d.ship_id.values; same = np.r_[False, s[1:] == s[:-1]]
    la = np.radians(d.lat.values); lo = np.radians(d.lon.values)
    km = 6371 * np.sqrt(np.r_[0, np.diff(la)] ** 2 + (np.cos(la) * np.r_[0, np.diff(lo)]) ** 2)
    dt = np.r_[1, np.diff(d.ts.values)]
    # excess distance beyond what reported speed allows
    exp = (d.sog.values * 1.852) * dt / 3600
    d['exc'] = np.where(same, km - np.maximum(exp, np.r_[0, exp[:-1]]) * 1.5 - 2, -1)
    d['plat'] = np.r_[np.nan, d.lat.values[:-1]]; d['plon'] = np.r_[np.nan, d.lon.values[:-1]]; d['pts'] = np.r_[0, d.ts.values[:-1]]
    J = d[d.exc > 3].sort_values('exc', ascending=False).groupby('ship_id').head(topk)
    return J[['ship_id', 'ts', 'pts', 'lat', 'lon', 'plat', 'plon', 'exc']]

def match(J, tol_km=5, tol_h=1.0):
    xy = lambda la, lo: np.c_[la * 111.0, lo * 111.0 * np.cos(np.radians(15))]
    # 4D key: (from, to) of A vs (to, from) of B, plus time
    A = np.c_[xy(J.plat.values, J.plon.values), xy(J.lat.values, J.lon.values), J.ts.values / 3600 * tol_km / tol_h]
    Bm = np.c_[xy(J.lat.values, J.lon.values), xy(J.plat.values, J.plon.values), J.ts.values / 3600 * tol_km / tol_h]
    T = cKDTree(Bm)
    pr = T.query_ball_point(A, r=tol_km * 2)
    rows = []
    ids = J.ship_id.values
    for i, lst in enumerate(pr):
        for j in lst:
            if ids[j] != ids[i]:
                rows.append((ids[i], ids[j], J.exc.values[i]))
    return pd.DataFrame(rows, columns=['s', 'o', 'exc'])

if __name__ == '__main__':
    for pool, files in [('train', ['train']), ('bob', ['test', 'unlabelled'])]:
        J = pd.concat([jumps(f) for f in files])
        M = match(J)
        F = pd.DataFrame({'swap_match': M.groupby('s').size(), 'swap_partner': M.groupby('s').o.first()})
        F['n_jumps'] = J.groupby('ship_id').size().reindex(F.index)
        Jc = J.groupby('ship_id').size().rename('n_jumps').to_frame()
        F = Jc.join(F[['swap_match', 'swap_partner']], how='outer').fillna({'swap_match': 0})
        F.to_parquet(OUT / f'swap_{pool}.parquet')
        print(pool, 'jump ships', len(Jc), 'matched', (F.swap_match > 0).sum())
        if pool == 'train':
            lab = pd.read_csv(ROOT / 'train_labels.csv').set_index('ship_id').label
            print(lab.reindex(F[F.swap_match > 0].index).value_counts().to_dict())
            print('identity_swap with any jump', lab.reindex(Jc.index).eq('identity_swap').sum())

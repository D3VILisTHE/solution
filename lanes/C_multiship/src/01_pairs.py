"""Pair/encounter detection per pool (train; test+unlabelled together).
Interpolate every ship on a 10-min grid (only inside gaps <= MAXGAP), then per time bucket
build a cKDTree on 3D unit-sphere coords and find all pairs within R km.
Output: lanes/C_multiship/cache/pairs_<pool>.parquet with one row per (bucket, a, b)."""
import sys, numpy as np, pandas as pd, time
from scipy.spatial import cKDTree
from pathlib import Path
ROOT = Path('/Users/medhanshbansal/comps/dark-fleet-round2')
OUT = ROOT / 'solution/lanes/C_multiship/cache'; OUT.mkdir(exist_ok=True)
STEP = 600; MAXGAP = 3 * 3600; R = 3.0  # km
EARTH = 6371.0

def grid(pings):
    pings = pings.drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts'])
    out = []
    for sid, g in pings.groupby('ship_id', sort=False):
        t = g.ts.values;
        if len(t) < 2: continue
        tg = np.arange((t[0] // STEP + 1) * STEP, t[-1], STEP)
        if len(tg) == 0: continue
        idx = np.searchsorted(t, tg)  # t[idx-1] < tg <= t[idx]
        gap = t[idx] - t[idx - 1]
        keep = gap <= MAXGAP
        tg = tg[keep]
        if len(tg) == 0: continue
        lat = np.interp(tg, t, g.lat.values); lon = np.interp(tg, t, g.lon.values)
        sog = np.interp(tg, t, g.sog.values)
        out.append(pd.DataFrame({'sid': sid, 'b': (tg // STEP).astype(np.int32), 'lat': lat, 'lon': lon, 'sog': sog.astype(np.float32)}))
    return pd.concat(out, ignore_index=True)

def find_pairs(G):
    la = np.radians(G.lat.values); lo = np.radians(G.lon.values)
    xyz = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * EARTH
    G = G.sort_values('b'); order = G.index.values
    xyz = xyz[order]; b = G.b.values; sid = G.sid.values; sog = G.sog.values
    starts = np.r_[0, np.flatnonzero(np.diff(b)) + 1, len(b)]
    recs = []
    for i in range(len(starts) - 1):
        s, e = starts[i], starts[i + 1]
        if e - s < 2: continue
        pr = cKDTree(xyz[s:e]).query_pairs(R, output_type='ndarray')
        if len(pr) == 0: continue
        p, q = pr[:, 0] + s, pr[:, 1] + s
        d = np.linalg.norm(xyz[p] - xyz[q], axis=1)
        recs.append(np.c_[np.full(len(p), b[s]), p, q, d])
    R_ = np.vstack(recs)
    p = R_[:, 1].astype(int); q = R_[:, 2].astype(int)
    a_, b_ = sid[p], sid[q]
    sw = a_ > b_
    A = np.where(sw, b_, a_); B = np.where(sw, a_, b_)
    sa = np.where(sw, sog[q], sog[p]); sb = np.where(sw, sog[p], sog[q])
    return pd.DataFrame({'b': R_[:, 0].astype(np.int32), 'a': A, 'c': B, 'd': R_[:, 3].astype(np.float32), 'sa': sa, 'sb': sb})

if __name__ == '__main__':
    cols = ['ship_id', 'ts', 'lat', 'lon', 'sog']
    pools = {'train': ['train'], 'bob': ['test', 'unlabelled']}
    for name, files in pools.items():
        t0 = time.time()
        Gs = [grid(pd.read_parquet(ROOT / f'{f}_pings.parquet', columns=cols)) for f in files]
        G = pd.concat(Gs, ignore_index=True); del Gs
        G.to_parquet(OUT / f'grid_{name}.parquet')
        print(name, 'grid', len(G), time.time() - t0, flush=True)
        P = find_pairs(G)
        P.to_parquet(OUT / f'pairs_{name}.parquet')
        print(name, 'pairs', len(P), time.time() - t0, flush=True)

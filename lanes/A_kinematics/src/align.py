"""Template-conditional robust moment matching of Bay-of-Bengal features to Arabian-Sea units.

The BoB generator rescales some motion templates (fishing x0.8, research x0.8 with 2x speed noise,
transit x0.84) while others (slow, 8-kn, purse-seine) are unchanged; ping density and rot noise differ.
We assign every ship to a coarse motion template using shift-robust rules, then for each template and
feature map BoB values with  f' = med_AS + (f - med_BoB) * range_AS / range_BoB  (range = p90-p10),
statistics computed on unlabelled+test BoB ships (unsupervised) and on train ships.

python align.py <train_feat> <suffix>
 writes cache/feat_test<suffix>.parquet, cache/feat_unlabelled<suffix>.parquet
"""
import sys
import numpy as np, pandas as pd, zlib

ROOT = '/Users/medhanshbansal/comps/dark-fleet-round2'
C = ROOT + '/solution/lanes/A_kinematics/cache'


def template(X):
    t = np.full(len(X), 5)
    sm = X.sog_med.values; ns7 = X.ns7.fillna(0).values; ss = X.sog_std.values
    t[(sm >= 6) & (ss > 0.35)] = 4
    t[(sm >= 1.5) & (sm < 6)] = 3
    t[(sm >= 1.5) & (ns7 > 0.3)] = 2
    t[(sm >= 0.5) & (sm < 1.5)] = 1
    t[sm < 0.5] = 0
    return pd.Series(t, index=X.index)


SKIP = {'tokens', 'vt_code'} | {f'vt_{t}' for t in ['fishing', 'tanker', 'cargo', 'reefer', 'tug', 'research', 'other', 'bunker']}


def stats(X, t):
    out = {}
    for k in np.unique(t):
        s = X[t.values == k]
        q = s.quantile([0.1, 0.5, 0.9])
        out[k] = q
    return out


def align(Xd, td, st_tr, st_d, cols):
    Y = Xd.copy()
    for k in np.unique(td):
        m = td.values == k
        if k not in st_tr:
            continue
        a = st_tr[k]; b = st_d[k]
        for c in cols:
            mt, md = a.loc[0.5, c], b.loc[0.5, c]
            rt, rd = a.loc[0.9, c] - a.loc[0.1, c], b.loc[0.9, c] - b.loc[0.1, c]
            if not np.isfinite(mt) or not np.isfinite(md):
                continue
            sc = rt / rd if (rd > 1e-9 and rt > 1e-9) else 1.0
            sc = float(np.clip(sc, 0.2, 5.0))
            Y.loc[m, c] = mt + (Xd.loc[m, c] - md) * sc
    return Y


def qmap(Xd, td, Xtr, ttr, Xref, tref, cols):
    """per-template quantile mapping: rank of value within BoB reference (Xref) -> train quantile."""
    Y = Xd.copy()
    for k in np.unique(td):
        m = td.values == k; mt = ttr.values == k; mr = tref.values == k
        for c in cols:
            a = Xtr.loc[mt, c].dropna().values; r = np.sort(Xref.loc[mr, c].dropna().values)
            if len(a) < 20 or len(r) < 20:
                continue
            v = Xd.loc[m, c].values
            ok = np.isfinite(v)
            lo = np.searchsorted(r, v[ok], 'left'); hi = np.searchsorted(r, v[ok], 'right')
            u = np.random.default_rng(zlib.crc32(f'{k}_{c}'.encode())).random(len(lo))
            pr = (lo + u * (hi - lo)) / len(r)  # random tie-breaking -> no artificial point masses
            out = v.copy(); out[ok] = np.quantile(a, np.clip(pr, 0, 1))
            Y.loc[m, c] = out
    return Y


def main(train_feat='feat_train', suffix='_al', mode='q'):
    from train import vessel_feats
    Xtr = pd.read_parquet(f'{C}/{train_feat}.parquet')
    Xte = pd.read_parquet(f'{C}/feat_test.parquet')
    Xun = pd.read_parquet(f'{C}/feat_unlabelled.parquet')
    Xtr = Xtr.join(vessel_feats(Xtr.index)); Xte = Xte.join(vessel_feats(Xte.index)); Xun = Xun.join(vessel_feats(Xun.index))
    cols = [c for c in Xtr.columns if c not in SKIP and Xtr[c].dtype.kind in 'fiu']
    for X in (Xtr, Xte, Xun):
        X[cols] = X[cols].astype(float)
    # templates always from raw (unaligned) features of each split
    raw = lambda n: pd.read_parquet(f'{C}/feat_{n}.parquet', columns=['sog_med', 'sog_std', 'ns7'])
    ttr = template(raw('train').reindex(Xtr.index)); tte = template(raw('test').reindex(Xte.index)); tun = template(raw('unlabelled').reindex(Xun.index))
    print('template mix train', ttr.value_counts(normalize=True).sort_index().round(3).tolist())
    print('template mix test ', tte.value_counts(normalize=True).sort_index().round(3).tolist())
    Xb = pd.concat([Xte, Xun]); tb = pd.concat([tte, tun])
    st_tr = stats(Xtr[cols], ttr); st_b = stats(Xb[cols], tb)
    for name, X, t in (('test', Xte, tte), ('unlabelled', Xun, tun)):
        if mode == 'q':
            cc = [c for c in cols if Xtr[c].nunique() > 2]
            Y = qmap(X, t, Xtr, ttr, Xb, tb, cc)
        else:
            Y = align(X, t, st_tr, st_b, cols)
        Y['A_template'] = t
        Y.to_parquet(f'{C}/feat_{name}{suffix}.parquet')
    Xtr['A_template'] = ttr
    Xtr.to_parquet(f'{C}/{train_feat}{suffix}.parquet')


if __name__ == '__main__':
    main(*sys.argv[1:])

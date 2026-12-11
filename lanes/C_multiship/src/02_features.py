"""Per-ship features for lane C: baseline single-ship (starter level+), pair/encounter,
loitering, identity-swap change points. Writes features_{train,test,unlabelled}.parquet."""
import numpy as np, pandas as pd, time
from pathlib import Path
ROOT = Path('/Users/medhanshbansal/comps/dark-fleet-round2')
LANE = ROOT / 'solution/lanes/C_multiship'; CACHE = LANE / 'cache'
V = pd.read_csv(ROOT / 'vessels.csv').set_index('ship_id')
TYPES = ['fishing', 'cargo', 'tanker', 'research', 'reefer', 'bunker', 'tug']

COLS = ['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'heading', 'nav_status', 'draught', 'msg_type', 'receiver',
        'rssi', 'ais_class', 'dim_bow', 'dim_stern', 'dist_shore_km', 'depth_m', 'firmware', 'current_speed', 'current_dir', 'wind_speed']


SPEED_K = 0.22  # BoB moving speeds are ~0.82x train (cargo/tanker/fishing/research medians); drift speeds unchanged

def baseline(file, norm=True):
    d = pd.read_parquet(ROOT / f'{file}_pings.parquet', columns=COLS)
    d = d.drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts']).reset_index(drop=True)
    fac = np.ones(len(d))
    if norm and file != 'train':  # per-sea speed normalisation (unsupervised, from unlabelled BoB distribution)
        # scale the ship's local (rolling-median) speed, not the additive reporting noise
        med = d.groupby('ship_id', sort=False).sog.transform(lambda x: x.rolling(7, center=True, min_periods=1).median()).values
        fac = 1 + SPEED_K * np.clip((med - 0.8) / 0.7, 0, 1)
        d['sog'] = d.sog + (fac - 1) * med
    d['fac'] = fac
    s = d.ship_id.values; same = np.r_[False, s[1:] == s[:-1]]
    la = np.radians(d.lat.values); lo = np.radians(d.lon.values)
    km = 6371 * np.sqrt(np.r_[0, np.diff(la)] ** 2 + (np.cos(la) * np.r_[0, np.diff(lo)]) ** 2)
    dt = np.r_[1, np.diff(d.ts.values)].astype(float)
    km = km * fac
    d['step'] = np.where(same, km, 0.0)
    d['dt'] = np.where(same, dt, np.nan)
    d['vimp'] = np.where(same, km / np.maximum(dt, 30) * 3600 / 1.852, np.nan)
    dc = np.abs(np.r_[0, np.diff(d.cog.values)]); dc = np.minimum(dc, 360 - dc)
    d['dcog'] = np.where(same, dc, np.nan)
    for k, col in [('fw', 'firmware'), ('ac', 'ais_class'), ('mt', 'msg_type'), ('db', 'dim_bow'), ('ds', 'dim_stern'), ('dr', 'draught')]:
        x = d[col].astype(str).values
        d['ch_' + k] = same & (np.r_[False, x[1:] != x[:-1]])
    d['slow'] = d.sog < 1; d['vslow'] = d.sog < 0.3
    d['mid'] = (d.sog >= 1) & (d.sog < 6); d['fast'] = d.sog >= 8
    d['T'] = d.receiver == 'T'; d['B'] = d.ais_class == 'B'
    for n in [0, 1, 2, 5, 7, 15]:
        d[f'ns{n}'] = d.nav_status == n
    d['hdg_off'] = np.where(d.heading == 511, np.nan, np.minimum(np.abs(d.heading - d.cog) % 360, 360 - np.abs(d.heading - d.cog) % 360))
    d['offshore_slow'] = d.slow & (d.dist_shore_km > 50)
    g = d.groupby('ship_id', sort=False)
    F = pd.DataFrame(index=g.size().index)
    F['n'] = g.size(); F['hours'] = (g.ts.max() - g.ts.min()) / 3600
    F['rate'] = F.n / F.hours.clip(lower=1)
    for c in ['sog']:
        F[c + '_mean'] = g[c].mean(); F[c + '_std'] = g[c].std(); F[c + '_max'] = g[c].max()
        for q in [0.1, 0.5, 0.9]:
            F[f'{c}_q{int(q*100)}'] = g[c].quantile(q)
    for c in ['slow', 'vslow', 'mid', 'fast', 'T', 'B', 'ns0', 'ns1', 'ns2', 'ns5', 'ns7', 'ns15', 'offshore_slow']:
        F[c] = g[c].mean()
    F['shore_mean'] = g.dist_shore_km.mean(); F['shore_min'] = g.dist_shore_km.min(); F['shore_max'] = g.dist_shore_km.max()
    F['depth_mean'] = g.depth_m.mean(); F['depth_min'] = g.depth_m.min()
    F['rssi_mean'] = g.rssi.mean()
    F['mt18'] = g.msg_type.apply(lambda x: (x == 18).mean())
    F['draught'] = g.draught.median(); F['draught_rng'] = g.draught.max() - g.draught.min()
    F['dim_len'] = (g.dim_bow.median() + g.dim_stern.median())
    F['path_km'] = g.step.sum()
    a = g[['lat', 'lon']]
    first = a.first(); last = a.last()
    F['net_km'] = 6371 * np.sqrt(np.radians(last.lat - first.lat) ** 2 + (np.cos(np.radians(first.lat)) * np.radians(last.lon - first.lon)) ** 2)
    F['net_km'] = F.net_km * g.fac.median()
    F['straight'] = F.net_km / F.path_km.clip(lower=0.1)
    # radius of gyration (km)
    lat0 = g.lat.transform('mean'); lon0 = g.lon.transform('mean')
    d['r2'] = (110.6 * (d.lat - lat0)) ** 2 + (111.3 * np.cos(np.radians(d.lat)) * (d.lon - lon0)) ** 2
    F['rgyr'] = np.sqrt(d.groupby('ship_id', sort=False).r2.mean()) * g.fac.median()
    F['dcog_mean'] = g.dcog.mean(); F['dcog_q90'] = g.dcog.quantile(0.9)
    F['hdg_off'] = g.hdg_off.mean()
    F['vimp_max'] = g.vimp.max(); F['n_v50'] = g.vimp.apply(lambda x: (x > 50).sum())
    F['step_max'] = g.step.max()
    F['gap_max_h'] = g.dt.max() / 3600; F['n_gap2h'] = g.dt.apply(lambda x: (x > 7200).sum())
    F['dt_med'] = g.dt.median() / 60
    F['cur_mean'] = g.current_speed.mean(); F['wind_mean'] = g.wind_speed.mean()
    # identity-swap change points: static fields
    chs = ['ch_fw', 'ch_ac', 'ch_mt', 'ch_db', 'ch_ds', 'ch_dr']
    for c in chs:
        F[c] = g[c].sum()
    F['n_static_ch'] = F[['ch_fw', 'ch_ac', 'ch_db', 'ch_ds']].sum(1)
    # change point coincident with a jump (within +-1 ping)
    st = d[['ch_fw', 'ch_ac', 'ch_db', 'ch_ds']].any(axis=1).values
    big = (d.vimp.values > 30) | (d.step.values > 20)
    near = st & (big | np.r_[big[1:], False] | np.r_[False, big[:-1]])
    d['swapjump'] = near
    F['swap_jump'] = d.groupby('ship_id', sort=False).swapjump.sum()
    # loitering: longest continuous slow (<1kn) offshore span in hours
    d['lo'] = (d.sog < 1.5) & (d.dist_shore_km > 30)
    brk = (~d.lo) | (~same) | (d.dt > 3 * 3600)
    d['seg'] = brk.cumsum()
    L = d[d.lo].groupby(['ship_id', 'seg']).ts.agg(lambda x: x.max() - x.min()) / 3600
    F['loiter_max_h'] = L.groupby(level=0).max().reindex(F.index).fillna(0)
    F['loiter_frac'] = F.loiter_max_h / F.hours.clip(lower=1)
    # slow-phase physics: drift with current? (drifting / waiting / transfer separation)
    sl = d.sog < 2
    rel = np.radians(d.cog - d.current_dir)
    d['cur_align'] = np.where(sl, np.cos(rel), np.nan)
    d['cur_ratio'] = np.where(sl, d.sog / d.current_speed.clip(lower=0.05), np.nan)
    hd = np.where((d.heading != 511) & sl, np.radians(d.heading), np.nan)
    d['hs'] = np.sin(hd); d['hc'] = np.cos(hd)
    d['wind_sl'] = np.where(sl, d.wind_speed, np.nan)
    g2 = d.groupby('ship_id', sort=False)
    F['cur_align'] = g2.cur_align.mean(); F['cur_ratio'] = g2.cur_ratio.median()
    F['slow_hdg_R'] = np.sqrt(g2.hs.mean() ** 2 + g2.hc.mean() ** 2)  # 1 = constant heading while slow
    F['ns0_slow'] = d[sl].groupby('ship_id').nav_status.apply(lambda x: (x == 0).mean()).reindex(F.index)
    F['ns1_slow'] = d[sl].groupby('ship_id').nav_status.apply(lambda x: (x == 1).mean()).reindex(F.index)
    # arrive-loiter-depart pattern: speed in first/last 15% of track vs middle
    pos = g2.cumcount() / g2.ts.transform('size').clip(lower=1)
    F['sog_head'] = d[pos < 0.15].groupby('ship_id').sog.mean().reindex(F.index)
    F['sog_tail'] = d[pos > 0.85].groupby('ship_id').sog.mean().reindex(F.index)
    F['sog_midp'] = d[(pos > 0.35) & (pos < 0.65)].groupby('ship_id').sog.mean().reindex(F.index)
    F['ald'] = (F.sog_head + F.sog_tail) / 2 - F.sog_midp
    # first slow and last slow relative position
    d['slw_pos'] = np.where(sl, pos, np.nan)
    F['slow_first'] = d.groupby('ship_id', sort=False).slw_pos.min(); F['slow_last'] = d.groupby('ship_id', sort=False).slw_pos.max()
    # nearest port distance (relative, not absolute geography)
    PT = pd.read_csv(ROOT / 'ports.csv')
    la_ = np.radians(F_lat := g.lat.mean()); lo_ = np.radians(g.lon.mean())
    dd = []
    for kind in ['commercial', 'fishing', 'offshore_anchorage']:
        q = PT[PT.kind == kind]
        dk = np.min([6371 * np.sqrt((la_ - np.radians(a1)) ** 2 + (np.cos(la_) * (lo_ - np.radians(o1))) ** 2) for a1, o1 in zip(q.lat, q.lon)], axis=0)
        F['dport_' + kind[:4]] = dk
    # partner-free position info for later: mean lat/lon NOT used as features
    F['_lat'] = g.lat.mean(); F['_lon'] = g.lon.mean()
    F['vessel_type'] = V.vessel_type.reindex(F.index).values
    F['length'] = V.length_m.reindex(F.index).values
    for c in ['gross_tonnage', 'year_built', 'has_imo']:
        if c in V.columns: F[c] = V[c].reindex(F.index).values
    F['dim_vs_len'] = F.dim_len / F.length
    return F


def runs(df, D, gaptol=2):
    """longest contiguous run (in buckets) per (a,c) with d<D."""
    x = df[df.d < D].sort_values(['a', 'c', 'b'])
    if len(x) == 0:
        return pd.DataFrame(columns=['a', 'c', 'run', 'nb', 'start'])
    newpair = (x.a.values[1:] != x.a.values[:-1]) | (x.c.values[1:] != x.c.values[:-1])
    br = np.r_[True, newpair | (np.diff(x.b.values) > gaptol)]
    x = x.assign(r=np.cumsum(br))
    R = x.groupby('r').agg(a=('a', 'first'), c=('c', 'first'), s=('b', 'min'), e=('b', 'max'), nb=('b', 'size'))
    R['run'] = R.e - R.s + 1
    R = R.sort_values('run', ascending=False)
    out = R.groupby(['a', 'c']).agg(run=('run', 'max'), start=('s', 'first'), end=('e', 'first'), nb=('nb', 'sum')).reset_index()
    return out


def pair_feats(pool, base):
    P = pd.read_parquet(CACHE / f'pairs_{pool}.parquet')
    G = pd.read_parquet(CACHE / f'grid_{pool}.parquet')
    r05 = runs(P, 0.5); r1 = runs(P, 1.0); r3 = runs(P, 3.0)
    pr = r1.merge(r05[['a', 'c', 'run', 'nb']].rename(columns={'run': 'run05', 'nb': 'nb05'}), on=['a', 'c'], how='left').fillna({'run05': 0, 'nb05': 0})
    pr = pr[pr.run >= 2].copy()
    # stats during encounter (d<1km)
    E = P[P.d < 1.0]
    st = E.groupby(['a', 'c']).agg(dmin=('d', 'min'), dmed=('d', 'median'), sa=('sa', 'mean'), sb=('sb', 'mean'))
    cor = E.groupby(['a', 'c'])[['sa', 'sb']].apply(lambda x: x.sa.corr(x.sb) if len(x) >= 4 else np.nan).rename('scorr')
    pr = pr.merge(st, on=['a', 'c'], how='left').merge(cor.reset_index(), on=['a', 'c'], how='left')
    # directed version: one row per (self, other)
    A = pr.rename(columns={'a': 's', 'c': 'o', 'sa': 's_sog', 'sb': 'o_sog'})
    B = pr.rename(columns={'c': 's', 'a': 'o', 'sb': 's_sog', 'sa': 'o_sog'})
    Dr = pd.concat([A, B], ignore_index=True)
    # approach: mean sog in the 1h before encounter start
    pre = Dr[['s', 'o', 'start']].copy()
    Gs = G[G.sid.isin(set(pre.s) | set(pre.o))][['sid', 'b', 'sog']]
    def pre_sog(who):
        m = pre[[who, 'start']].drop_duplicates().merge(Gs, left_on=who, right_on='sid')
        m = m[(m.b >= m.start - 6) & (m.b < m.start)]
        return m.groupby([who, 'start']).sog.mean()
    ps = pre_sog('s').rename('pre_s').reset_index(); po = pre_sog('o').rename('pre_o').reset_index()
    Dr = Dr.merge(ps, on=['s', 'start'], how='left').merge(po, on=['o', 'start'], how='left')
    Dr['approach'] = Dr.pre_s - Dr.pre_o  # >0: self came to partner
    # partner static/behaviour info
    Dr['o_type'] = base.vessel_type.reindex(Dr.o).values
    Dr['o_len'] = base.length.reindex(Dr.o).values
    for c in ['ns2', 'ns1', 'ns7', 'slow', 'sog_mean', 'loiter_max_h', 'hours', 'B']:
        Dr['o_' + c] = base[c].reindex(Dr.o).values
    Dr = Dr.sort_values(['s', 'run05', 'run'], ascending=[True, False, False])
    best = Dr.groupby('s').first()
    F = pd.DataFrame(index=base.index)
    F['np_1k'] = Dr[Dr.run >= 3].groupby('s').size().reindex(F.index).fillna(0)
    F['np_05'] = Dr[Dr.run05 >= 3].groupby('s').size().reindex(F.index).fillna(0)
    F['run1_max'] = best.run.reindex(F.index).fillna(0)
    F['run05_max'] = best.run05.reindex(F.index).fillna(0)
    F['nb05_tot'] = Dr.groupby('s').nb05.sum().reindex(F.index).fillna(0)
    for c in ['dmin', 'dmed', 's_sog', 'o_sog', 'scorr', 'approach', 'pre_s', 'pre_o', 'o_len', 'o_ns2', 'o_ns1', 'o_ns7', 'o_slow',
              'o_sog_mean', 'o_loiter_max_h', 'o_hours', 'o_B']:
        F['p_' + c] = best[c].reindex(F.index)
    F['p_type'] = best.o_type.reindex(F.index)
    F['partner_id'] = best.index.to_series().map(best.o).reindex(F.index)
    for t in TYPES:
        F['p_is_' + t] = (F.p_type == t).astype(float)
    F.loc[F.run1_max < 3, [c for c in F.columns if c.startswith('p_is_')]] = 0
    F['p_slow_both'] = ((F.p_s_sog < 2) & (F.p_o_sog < 2)).astype(float)
    F['p_move_both'] = ((F.p_s_sog > 1.5) & (F.p_o_sog > 1.5)).astype(float)
    # crowding (3 km, >=1 bucket) distinct ships
    c3 = pd.concat([r3[['a', 'c']].rename(columns={'a': 's'}), r3[['c', 'a']].rename(columns={'c': 's', 'a': 'c'})])
    F['crowd3'] = c3.groupby('s').size().reindex(F.index).fillna(0)
    F['crowd3_rate'] = F.crowd3 / base.hours.clip(lower=1)
    return F


if __name__ == '__main__':
    t0 = time.time()
    B = {f: baseline(f) for f in ['train', 'test', 'unlabelled']}
    print('baseline', time.time() - t0, flush=True)
    Ptr = pair_feats('train', B['train'])
    bob = pd.concat([B['test'], B['unlabelled']])
    Pbob = pair_feats('bob', bob)
    print('pairs', time.time() - t0, flush=True)
    # per-sea fleet normalisation: size percentiles within (sea, vessel_type) - BoB fleet is ~0.8x smaller
    for grp in [[B['train']], [B['test'], B['unlabelled']]]:
        allg = pd.concat(grp)
        for c in ['length', 'gross_tonnage', 'dim_len', 'draught']:
            r = allg.groupby('vessel_type')[c].rank(pct=True)
            for X in grp:
                X[c + '_pct'] = r.reindex(X.index).values
    Str = pd.read_parquet(CACHE / 'swap_train.parquet'); Sbob = pd.read_parquet(CACHE / 'swap_bob.parquet')
    for f, Pf, S in [('train', Ptr, Str), ('test', Pbob.loc[B['test'].index], Sbob), ('unlabelled', Pbob.loc[B['unlabelled'].index], Sbob)]:
        X = B[f].join(Pf)
        X['swap_match'] = S.swap_match.reindex(X.index).fillna(0)
        X['n_badjumps'] = S.n_jumps.reindex(X.index).fillna(0)
        X.columns = ['C_' + c for c in X.columns]
        X.index.name = 'ship_id'
        X.to_parquet(LANE / f'features_{f}.parquet')
        print(f, X.shape)

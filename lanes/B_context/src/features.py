"""Lane B ship-level features: side tables + context + baseline motion.
Usage: python features.py   (builds train/test/unlabelled from cache/pings_<split>.parquet)
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
LANE = HERE.parent
ROOT = LANE.parents[2]
sys.path.insert(0, str(HERE))

FOC = {'TG', 'GA', 'CM', 'LR', 'KM', 'MH', 'PA'}
TYPES = ['bunker', 'cargo', 'fishing', 'reefer', 'research', 'tanker', 'tug']
GEARS = ['trawl', 'longline', 'purse_seine']


def vessel_feats():
    v = pd.read_csv(ROOT / 'vessels.csv').set_index('ship_id')
    f = pd.DataFrame(index=v.index)
    f['vtype'] = v.vessel_type.map({t: i for i, t in enumerate(TYPES)})
    for t in TYPES:
        f[f'vt_{t}'] = (v.vessel_type == t).astype(int)
    f['length'] = v.length_m
    f['gt'] = v.gross_tonnage
    f['gt_per_len3'] = v.gross_tonnage / (v.length_m ** 3)
    f['age'] = 2026 - v.year_built
    f['has_imo'] = v.has_imo
    f['foc'] = v.flag.isin(FOC).astype(int)
    fs = v.owner_id.value_counts()
    f['owner_fleet'] = v.owner_id.map(fs)
    f['owner_single'] = (f.owner_fleet == 1).astype(int)
    for t in ['tanker', 'fishing', 'cargo']:
        f[f'owner_frac_{t}'] = (v.vessel_type == t).groupby(v.owner_id).transform('mean')
    f['owner_frac_foc'] = v.flag.isin(FOC).groupby(v.owner_id).transform('mean')
    f['owner_frac_noimo'] = (1 - v.has_imo).groupby(v.owner_id).transform('mean')
    # registry history
    r = pd.read_csv(ROOT / 'registry_history.csv')
    r['t'] = pd.to_datetime(r.date)
    ref = pd.Timestamp('2026-06-01')
    rf = r[r.field == 'flag']; rn = r[r.field == 'name']
    f['n_flag_chg'] = rf.groupby('ship_id').size().reindex(v.index).fillna(0)
    f['n_name_chg'] = rn.groupby('ship_id').size().reindex(v.index).fillna(0)
    f['n_chg'] = f.n_flag_chg + f.n_name_chg
    f['n_flags_hist'] = rf.groupby('ship_id').apply(lambda g: len(set(g.old_value) | set(g.new_value))).reindex(v.index).fillna(0)
    f['n_foc_hist'] = rf.groupby('ship_id').apply(lambda g: len((set(g.old_value) | set(g.new_value)) & FOC)).reindex(v.index).fillna(0)
    last = r.groupby('ship_id').t.max(); first = r.groupby('ship_id').t.min()
    f['_reg_last'] = last.reindex(v.index)
    f['_reg_first'] = first.reindex(v.index)
    f['reg_span_days'] = (last - first).dt.days.reindex(v.index)
    f['owner_mean_chg'] = f.n_chg.groupby(v.owner_id).transform('mean')
    f['owner_id'] = v.owner_id
    return f


def port_call_table():
    pc = pd.read_csv(ROOT / 'port_calls.csv')
    pc['arr'] = pd.to_datetime(pc.arrival).astype('int64') // 10**9
    pc['dep'] = pd.to_datetime(pc.departure).astype('int64') // 10**9
    ports = pd.read_csv(ROOT / 'ports.csv').set_index('port_id')
    pc['kind'] = pc.port_id.map(ports.kind); pc['region'] = pc.port_id.map(ports.region)
    pc['plat'] = pc.port_id.map(ports.lat); pc['plon'] = pc.port_id.map(ports.lon)
    return pc


def entropy(x):
    c = np.bincount(x); c = c[c > 0] / c.sum()
    return -(c * np.log(c)).sum()


def ship_feats(p, pc, vf):
    p = p.sort_values(['ship_id', 'ts']).reset_index(drop=True)
    sid = p.ship_id
    g = p.groupby('ship_id', sort=True)
    f = pd.DataFrame(index=g.size().index)
    # --- baseline motion (starter-level) ---
    f['n_msgs'] = g.size()
    t0 = g.ts.min(); t1 = g.ts.max()
    f['hours'] = (t1 - t0) / 3600
    f['msg_per_h'] = f.n_msgs / f.hours.clip(lower=0.1)
    dt = p.ts.diff().where(sid.eq(sid.shift()))
    f['gap_max_h'] = dt.groupby(sid).max() / 3600
    f['gap_med_min'] = dt.groupby(sid).median() / 60
    f['n_gap_2h'] = (dt > 7200).groupby(sid).sum()
    # reporting-rate-robust gap features (train sea has denser reporting than test sea)
    medgap = dt.groupby(sid).transform('median')
    f['gap_max_rel'] = dt.groupby(sid).max() / dt.groupby(sid).median()
    f['gap_frac_time_big'] = dt.where(dt > 6 * medgap, 0).groupby(sid).sum() / (dt.groupby(sid).sum() + 1)
    f['n_gap_rel6'] = (dt > 6 * medgap).groupby(sid).sum()
    for c in ['sog']:
        f['sog_mean'] = g.sog.mean(); f['sog_std'] = g.sog.std(); f['sog_med'] = g.sog.median()
        f['sog_q90'] = g.sog.quantile(0.9); f['sog_max'] = g.sog.max()
    for a, b in [(0, 0.5), (0.5, 2), (2, 5), (5, 8), (8, 30)]:
        f[f'sog_{a}_{b}'] = ((p.sog >= a) & (p.sog < b)).groupby(sid).mean()
    for s in [0, 1, 2, 5, 7, 8, 15]:
        f[f'ns_{s}'] = (p.nav_status == s).groupby(sid).mean()
    dc = (p.cog.diff().where(sid.eq(sid.shift())) + 180) % 360 - 180
    f['dcog_abs_mean'] = dc.abs().groupby(sid).mean()
    f['dcog_abs_med'] = dc.abs().groupby(sid).median()
    lat = p.lat.values; lon = p.lon.values
    kx = 111.32 * np.cos(np.radians(lat))
    dx = np.diff(lon, prepend=np.nan) * kx; dy = np.diff(lat, prepend=np.nan) * 111.32
    step = pd.Series(np.hypot(dx, dy)).where(sid.eq(sid.shift()))
    path = step.groupby(sid).sum()
    fl = g[['lat', 'lon']].first(); ll = g[['lat', 'lon']].last()
    net = np.hypot((ll.lon - fl.lon) * 111.32 * np.cos(np.radians(fl.lat)), (ll.lat - fl.lat) * 111.32)
    f['path_km'] = path; f['net_km'] = net; f['straight'] = net / path.clip(lower=0.01)
    f['radius_km'] = np.hypot(g.lat.std() * 111.32, g.lon.std() * 111.32)
    f['shore_mean'] = g.dist_shore_km.mean(); f['shore_min'] = g.dist_shore_km.min()
    f['shore0_frac'] = (p.dist_shore_km <= 0).groupby(sid).mean()
    f['depth_med'] = g.depth_m.median()
    f['terr_frac'] = (p.receiver == 'T').groupby(sid).mean()
    f['night_frac'] = g.is_night.mean()
    f['heading_na'] = (p.heading == 511).groupby(sid).mean()
    # --- draught ---
    f['draught_med'] = g.draught.median()
    f['draught_rng'] = g.draught.max() - g.draught.min()
    ddr = p.draught.diff().where(sid.eq(sid.shift()))
    chg = ddr.abs() > 0.05
    f['n_draught_chg'] = chg.groupby(sid).sum()
    f['n_draught_chg_sea'] = (chg & (p.port_km > 20) & (p.anch_km > 20)).groupby(sid).sum()
    f['draught_up_sea'] = ((ddr > 0.05) & (p.port_km > 20)).groupby(sid).sum()
    f['draught_dn_sea'] = ((ddr < -0.05) & (p.port_km > 20)).groupby(sid).sum()
    f['draught_na'] = p.draught.isna().groupby(sid).mean()
    # --- destination ---
    f['n_dest'] = g.destination.nunique()
    f['dest_na'] = p.destination.isna().groupby(sid).mean()
    f['dest_anch'] = p.destination.astype(str).str.startswith('R').groupby(sid).mean()
    dchg = (p.destination != p.destination.shift()) & sid.eq(sid.shift())
    f['n_dest_chg'] = dchg.groupby(sid).sum()
    ports = pd.read_csv(ROOT / 'ports.csv').set_index('port_id')
    dlat = p.destination.map(ports.lat); dlon = p.destination.map(ports.lon)
    ddist = np.hypot((dlon - p.lon) * kx, (dlat - p.lat) * 111.32)
    f['dest_dist_first'] = ddist.groupby(sid).first(); f['dest_dist_last'] = ddist.groupby(sid).last()
    f['dest_closing'] = (f.dest_dist_first - f.dest_dist_last) / f.path_km.clip(lower=1)
    f['dest_kind_fish'] = p.destination.map(ports.kind).eq('fishing').groupby(sid).mean()
    # --- ports / anchorage proximity ---
    for c in ['port_km', 'anch_km', 'fport_km', 'cport_km']:
        f[f'{c}_min'] = g[c].min(); f[f'{c}_med'] = g[c].median()
    f['port_km_first'] = g.port_km.first(); f['port_km_last'] = g.port_km.last()
    f['near_port_10'] = (p.port_km < 10).groupby(sid).mean()
    f['near_anch_10'] = (p.anch_km < 10).groupby(sid).mean()
    # --- fishing-like pings ---
    fish = ((p.nav_status == 7) | ((p.sog >= 0.5) & (p.sog <= 5))).values
    f['fishlike_frac'] = pd.Series(fish).groupby(sid).mean()
    # --- protected zones ---
    inz = p.in_zone.values
    f['zone_frac'] = g.in_zone.mean(); f['zone_any'] = g.in_zone.max().astype(int)
    f['zone_fish_frac'] = pd.Series(inz & fish).groupby(sid).sum() / pd.Series(fish).groupby(sid).sum().clip(lower=1)
    f['zone_fish_n'] = pd.Series(inz & fish).groupby(sid).sum()
    zt = pd.Series(np.where(inz, dt.fillna(0).values, 0)).groupby(sid).sum() / 3600
    f['zone_hours'] = zt
    f['zone_d_min'] = g.zone_signed_km.min(); f['zone_d_med'] = g.zone_signed_km.median()
    f['zone_d_first'] = g.zone_signed_km.first(); f['zone_d_last'] = g.zone_signed_km.last()
    f['zone_in_first'] = g.in_zone.first().astype(int); f['zone_in_last'] = g.in_zone.last().astype(int)
    f['zone_near5_frac'] = (p.zone_signed_km < 5).groupby(sid).mean()
    # --- licences ---
    ins = p.in_grid.values
    f['in_sector_frac'] = pd.Series(ins).groupby(sid).mean()
    fi = fish
    nfi = pd.Series(fi).groupby(sid).sum().clip(lower=1)
    lv = p.lic_valid.values; ls = p.lic_sector.values; ld = p.lic_date.values
    f['lic_ship'] = g.lic_ship.max().astype(int)
    f['lic_gear'] = g.lic_gear.first().map({k: i for i, k in enumerate(GEARS)})
    for k in GEARS:
        f[f'lic_{k}'] = (g.lic_gear.first() == k).astype(int)
    f['unlic_fish_frac'] = pd.Series(fi & ~lv).groupby(sid).sum() / nfi
    f['unlic_sector_frac'] = pd.Series(fi & ~ls).groupby(sid).sum() / nfi
    f['unlic_date_frac'] = pd.Series(fi & ls & ~lv).groupby(sid).sum() / nfi
    f['unlic_all_frac'] = pd.Series(~lv).groupby(sid).mean()
    f['lic_valid_first'] = g.lic_valid.first().astype(int); f['lic_valid_last'] = g.lic_valid.last().astype(int)
    f['lic_sector_first'] = g.lic_sector.first().astype(int); f['lic_sector_last'] = g.lic_sector.last().astype(int)
    lsh = p.lic_ship.values; ns7 = (p.nav_status == 7).values
    f['unlic_sec_ns7_n'] = pd.Series(lsh & ns7 & ~ls).groupby(sid).sum()
    f['unlic_sec_n'] = pd.Series(lsh & ~ls).groupby(sid).sum()
    f['unlic_date_n'] = pd.Series(lsh & ls & ~lv).groupby(sid).sum()
    f['n_sectors_visited'] = g.sector_id.nunique()
    f['n_sectors_unlic'] = p[lsh & ~ls].groupby('ship_id').sector_id.nunique().reindex(f.index).fillna(0)
    lic = pd.read_csv(ROOT / 'licences.csv')
    lic['vf'] = pd.to_datetime(lic.valid_from).astype('int64') // 10**9
    lic['vt'] = pd.to_datetime(lic.valid_to).astype('int64') // 10**9
    f['n_lic'] = lic.groupby('ship_id').size().reindex(f.index).fillna(0)
    lt = lic.merge(t0.rename('t0').reset_index(), on='ship_id').merge(t1.rename('t1').reset_index(), on='ship_id')
    lt['covr'] = (lt.vf <= lt.t0) & (lt.vt >= lt.t1)
    f['n_lic_cover_track'] = lt.groupby('ship_id').covr.sum().reindex(f.index).fillna(0)
    lt['exp_days'] = (lt.vt - lt.t1) / 86400
    lt['start_days'] = (lt.t0 - lt.vf) / 86400
    f['lic_exp_min_days'] = lt.groupby('ship_id').exp_days.min().reindex(f.index)
    f['lic_start_min_days'] = lt.groupby('ship_id').start_days.min().reindex(f.index)
    f['n_lic_sectors'] = lic.groupby('ship_id').sector_id.nunique().reindex(f.index).fillna(0)
    # --- port calls (relative to track start) ---
    pcs = pc[pc.ship_id.isin(f.index)].merge(t0.rename('t0').reset_index(), on='ship_id')
    pcs = pcs.merge(fl.rename(columns={'lat': 'flat', 'lon': 'flon'}).reset_index(), on='ship_id')
    pcs['before'] = pcs.dep <= pcs.t0
    pcs['stay_h'] = (pcs.dep - pcs.arr) / 3600
    pcs['days_before'] = (pcs.t0 - pcs.dep) / 86400
    pcs['pdist'] = np.hypot((pcs.plon - pcs.flon) * 111.32 * np.cos(np.radians(pcs.flat)), (pcs.plat - pcs.flat) * 111.32)
    region = np.where(fl.lon > 77, 'BB', 'AS')
    pcs['same_region'] = pcs.region.values == pcs.ship_id.map(pd.Series(region, index=fl.index)).values
    pg = pcs.groupby('ship_id')
    f['pc_n'] = pg.size().reindex(f.index).fillna(0)
    f['pc_n_before'] = pg.before.sum().reindex(f.index).fillna(0)
    f['pc_n_after'] = f.pc_n - f.pc_n_before
    f['pc_days_since_last'] = pcs[pcs.before].groupby('ship_id').days_before.min().reindex(f.index)
    f['pc_stay_mean_h'] = pg.stay_h.mean().reindex(f.index)
    f['pc_stay_max_h'] = pg.stay_h.max().reindex(f.index)
    f['pc_n_ports'] = pg.port_id.nunique().reindex(f.index).fillna(0)
    f['pc_frac_fish'] = (pcs.kind == 'fishing').groupby(pcs.ship_id).mean().reindex(f.index)
    f['pc_frac_anch'] = (pcs.kind == 'offshore_anchorage').groupby(pcs.ship_id).mean().reindex(f.index)
    f['pc_frac_same_region'] = pg.same_region.mean().reindex(f.index)
    lastpc = pcs[pcs.before].sort_values('dep').groupby('ship_id').last()
    f['pc_last_dist_km'] = lastpc.pdist.reindex(f.index)
    f['pc_last_kind_fish'] = (lastpc.kind == 'fishing').astype(float).reindex(f.index)
    f['pc_span_days'] = ((pg.dep.max() - pg.arr.min()) / 86400).reindex(f.index)
    # --- vessel/registry joined ---
    v = vf.reindex(f.index)
    for c in vf.columns:
        if not c.startswith('_') and c != 'owner_id':
            f[c] = v[c]
    f['reg_days_since_last'] = (pd.to_datetime(t0, unit='s') - v._reg_last).dt.days
    f['reg_days_since_first'] = (pd.to_datetime(t0, unit='s') - v._reg_first).dt.days
    f['len_dim_ratio'] = None
    return f, v.owner_id


def main():
    vf = vessel_feats(); pc = port_call_table()
    for split in ['train', 'test', 'unlabelled']:
        p = pd.read_parquet(LANE / 'cache' / f'pings_{split}.parquet')
        f, owner = ship_feats(p, pc, vf)
        f = f.drop(columns=['len_dim_ratio'])
        f = f.astype('float32')
        f.columns = ['B_' + c for c in f.columns]
        f['owner_id'] = owner.values
        f.index.name = 'ship_id'
        f.to_parquet(LANE / 'cache' / f'feat_{split}.parquet')
        print(split, f.shape, flush=True)


if __name__ == '__main__':
    main()

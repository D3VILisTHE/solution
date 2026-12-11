"""Lane A: per-ship kinematic features.

Usage: python features.py <split> [keep_frac] [seed]
  split in {train,test,unlabelled}. keep_frac<1 degrades the track by random ping drop
  (to mimic lower test ping density). Output: lanes/A_kinematics/cache/feat_<split>[_k<keep>_s<seed>].parquet
"""
import sys, os, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import ConvexHull, cKDTree

warnings.filterwarnings('ignore')
ROOT = '/Users/medhanshbansal/comps/dark-fleet-round2'
LANE = ROOT + '/solution/lanes/A_kinematics'
COLS = ['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'heading', 'rot', 'nav_status', 'draught',
        'receiver', 'rssi', 'ais_class', 'dim_bow', 'dim_stern', 'destination', 'wind_speed',
        'wave_height', 'current_speed', 'current_dir', 'depth_m', 'dist_shore_km', 'is_night', 'firmware']
R = 6371.0
PORTS = pd.read_csv(ROOT + '/ports.csv').set_index('port_id')


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def to_xy(lat, lon):
    lat0 = np.radians(np.mean(lat))
    x = np.radians(lon) * R * np.cos(lat0)
    y = np.radians(lat) * R
    return x, y


def q(a, p):
    return np.percentile(a, p) if len(a) else np.nan


def safe_mean(a):
    return float(np.mean(a)) if len(a) else np.nan


def runs(mask):
    """lengths (in pings) of True runs."""
    if not mask.any():
        return np.array([0])
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    s = np.where(d == 1)[0]; e = np.where(d == -1)[0]
    return e - s


def ship_feats(d, scale=1.0):
    f = {}
    n = len(d)
    ts = d.ts.values.astype(np.float64)
    lat = d.lat.values; lon = d.lon.values
    sog = d.sog.values * scale; cog = d.cog.values
    hd = d.heading.values.astype(float); rot = d.rot.values.astype(float)
    ns = d.nav_status.values
    night = d.is_night.values
    rec_T = (d.receiver.values == 'T')
    x, y = to_xy(lat, lon)
    x = x * scale; y = y * scale  # template speed rescaling (domain alignment); shore/port dists stay raw
    dur = (ts[-1] - ts[0]) / 3600.0
    f['n'] = n; f['dur_h'] = dur; f['rate_ph'] = n / max(dur, 0.1)
    dt = np.diff(ts) / 3600.0  # hours
    dxy = np.hypot(np.diff(x), np.diff(y))  # km
    if n < 3:
        return f
    # ---------- ping intervals / gaps ----------
    f['dt_med'] = np.median(dt); f['dt_p90'] = q(dt, 90); f['dt_max'] = dt.max()
    f['dt_max_rel'] = dt.max() / max(np.median(dt), 1e-3)
    for g in (1, 2, 3, 6, 12):
        f[f'gap_gt{g}h'] = (dt > g).sum()
    f['gap_time_frac3'] = dt[dt > 3].sum() / max(dur, 0.1)
    f['gap_time_frac1'] = dt[dt > 1].sum() / max(dur, 0.1)
    dts = np.sort(dt)[::-1]
    f['dt_2nd'] = dts[1] if len(dts) > 1 else 0
    f['dt_top1_over_2'] = dts[0] / max(dts[1], 1e-3) if len(dts) > 1 else 1
    i = int(np.argmax(dt))
    f['gap_shore_km'] = d.dist_shore_km.values[i]
    f['gap_depth_log'] = np.log1p(max(d.depth_m.values[i], 0))
    f['gap_pos_frac'] = (ts[i] - ts[0]) / max(ts[-1] - ts[0], 1)
    f['gap_disp_km'] = dxy[i]
    f['gap_implied_kn'] = dxy[i] / 1.852 / max(dt[i], 1e-3)
    f['gap_sog_before'] = sog[i]; f['gap_sog_after'] = sog[i + 1]
    f['gap_implied_over_sog'] = f['gap_implied_kn'] / (0.5 * (sog[i] + sog[i + 1]) + 0.5)
    f['gap_T_before'] = float(rec_T[i]); f['gap_rssi_before'] = d.rssi.values[i]
    w = (ts >= ts[i] - 6 * 3600) & (ts <= ts[i])
    f['gap_dens_before'] = w.sum() / 6.0 / f['rate_ph']
    w2 = (ts >= ts[i + 1]) & (ts <= ts[i + 1] + 6 * 3600)
    f['gap_dens_after'] = w2.sum() / 6.0 / f['rate_ph']
    f['gap_ns7_before'] = float(ns[max(0, i - 5):i + 1].mean() == 7) if i >= 0 else np.nan
    f['gap_night'] = night[i]
    # gap relative to receiver-specific expectation for this ship
    dT = dt[rec_T[1:]]; dS = dt[~rec_T[1:]]
    f['dtT_med'] = np.median(dT) if len(dT) else np.nan
    f['dtS_med'] = np.median(dS) if len(dS) else np.nan
    # ---------- receivers / signal ----------
    f['T_frac'] = rec_T.mean(); f['B_frac'] = (d.ais_class.values == 'B').mean()
    f['T_switches'] = np.abs(np.diff(rec_T.astype(int))).sum() / n
    rssi = d.rssi.values
    f['rssi_mean'] = rssi.mean(); f['rssi_std'] = rssi.std()
    if rec_T.sum() > 2:
        f['rssiT_mean'] = rssi[rec_T].mean(); f['rssiT_std'] = rssi[rec_T].std()
        ds = d.dist_shore_km.values[rec_T]
        f['rssiT_corr_shore'] = np.corrcoef(rssi[rec_T], ds)[0, 1] if ds.std() > 0 and rssi[rec_T].std() > 0 else np.nan
        f['T_far_frac'] = (ds > 100).mean()
        f['T_maxshore'] = ds.max()
    if (~rec_T).sum() > 2:
        f['rssiS_mean'] = rssi[~rec_T].mean(); f['rssiS_std'] = rssi[~rec_T].std()
    # ---------- speed ----------
    f['sog_mean'] = sog.mean(); f['sog_std'] = sog.std(); f['sog_med'] = np.median(sog)
    for p in (5, 10, 25, 75, 90, 95):
        f[f'sog_p{p}'] = q(sog, p)
    f['sog_max'] = sog.max(); f['sog_cv'] = sog.std() / (sog.mean() + 0.1)
    edges = [0, 0.5, 1, 2, 2.5, 3.5, 4.5, 5.5, 7, 8, 10, 12, 14, 100]
    h = np.histogram(sog, bins=edges)[0] / n
    for a, b, v in zip(edges[:-1], edges[1:], h):
        f[f'sogb_{a}_{b}'] = v
    f['sog_trawlband'] = ((sog >= 2.5) & (sog <= 5.5)).mean()
    f['sog_slow'] = (sog < 1).mean(); f['sog_fast'] = (sog > 8).mean()
    f['sog_dsog_abs'] = np.mean(np.abs(np.diff(sog)))
    f['sog_dsog_rel'] = np.mean(np.abs(np.diff(sog))) / (sog.mean() + 0.1)
    f['sog_rel_iqr'] = (q(sog, 75) - q(sog, 25)) / (np.median(sog) + 0.5)
    # bimodality: fraction slow and fraction fast both large
    f['sog_bimodal'] = min((sog < 2.5).mean(), (sog > 7).mean())
    # day/night
    if night.any() and (~night.astype(bool)).any():
        sn = sog[night == 1]; sd = sog[night == 0]
        f['sog_night'] = sn.mean(); f['sog_day'] = sd.mean()
        f['sog_night_minus_day'] = sn.mean() - sd.mean()
        f['fast_day_frac'] = (sd > 7).mean(); f['fast_night_frac'] = (sn > 7).mean()
        f['slow_night_frac'] = (sn < 1).mean(); f['slow_day_frac'] = (sd < 1).mean()
        f['trawl_night'] = ((sn >= 2.5) & (sn <= 5.5)).mean(); f['trawl_day'] = ((sd >= 2.5) & (sd <= 5.5)).mean()
    f['night_frac'] = night.mean()
    # run lengths (time-weighted by median dt)
    for name, m in (('slow', sog < 1), ('fish', (sog >= 2) & (sog <= 6)), ('fast', sog > 8), ('mid', (sog >= 1) & (sog < 2.5))):
        r = runs(m)
        f[f'run_{name}_max'] = r.max() / n; f[f'run_{name}_n'] = (r > 0).sum() * 100.0 / n
        f[f'run_{name}_mean'] = r[r > 0].mean() / n if (r > 0).any() else 0
    state = np.digitize(sog, [1, 2.5, 6, 9])
    f['state_switch_rate'] = (np.diff(state) != 0).mean()
    # burst then slow (seine): fast ping followed within 1h by slow ping
    fast_idx = np.where(sog > 8)[0]
    f['fast_to_slow'] = 0
    if len(fast_idx):
        sl = np.where(sog < 3)[0]
        if len(sl):
            j = np.searchsorted(sl, fast_idx)
            ok = j < len(sl)
            f['fast_to_slow'] = ((ts[sl[j[ok]]] - ts[fast_idx[ok]]) < 3600).mean() if ok.any() else 0
    # ---------- implied speed / spoofing ----------
    dt_s = np.maximum(dt, 1 / 3600.)
    isog = dxy / 1.852 / dt_s
    msog = 0.5 * (sog[1:] + sog[:-1])
    f['isog_med'] = np.median(isog); f['isog_max'] = isog.max(); f['isog_p95'] = q(isog, 95)
    f['isog_over_sog_med'] = np.median(isog[msog > 2] / msog[msog > 2]) if (msog > 2).sum() > 2 else np.nan
    f['isog_minus_sog_med'] = np.median(isog - msog)
    f['isog_minus_sog_absmed'] = np.median(np.abs(isog - msog))
    f['isog_minus_sog_p95'] = q(np.abs(isog - msog), 95)
    jump = isog > np.maximum(3 * msog, msog + 15)
    f['n_jump'] = jump.sum(); f['jump_frac'] = jump.mean()
    f['n_jump30'] = (isog > 30).sum(); f['n_jump60'] = (isog > 60).sum()
    f['max_step_km'] = dxy.max()
    # dead-reckoning residual
    c = np.radians(cog[:-1])
    px = x[:-1] + sog[:-1] * 1.852 * dt * np.sin(c)
    py = y[:-1] + sog[:-1] * 1.852 * dt * np.cos(c)
    res = np.hypot(x[1:] - px, y[1:] - py)
    resn = res / (sog[:-1] * 1.852 * dt + 0.2)
    sh = dt < 1.0
    if sh.sum() > 3:
        f['dr_res_med'] = np.median(resn[sh]); f['dr_res_p90'] = q(resn[sh], 90); f['dr_res_max'] = resn[sh].max()
        f['dr_res_km_p95'] = q(res[sh], 95)
        rm = pd.Series(resn[sh]).rolling(5, center=True, min_periods=3).median().values
        f['dr_res_roll_max'] = np.nanmax(rm)
        f['dr_res_hi_frac'] = (resn[sh] > 1.0).mean()
    # course from positions vs reported cog
    mv = (dxy > 0.05) & (msog > 2)
    if mv.sum() > 3:
        brg = np.degrees(np.arctan2(np.diff(x), np.diff(y))) % 360
        dcp = np.abs(wrap180(brg - cog[:-1]))[mv]
        f['brg_cog_diff_med'] = np.median(dcp); f['brg_cog_diff_p90'] = q(dcp, 90)
        f['brg_cog_bad_frac'] = (dcp > 60).mean()
    # repeated / identical values
    f['rep_pos_frac'] = ((np.diff(lat) == 0) & (np.diff(lon) == 0)).mean()
    f['rep_sog_frac'] = (np.diff(sog) == 0).mean()
    f['rep_cog_frac'] = (np.diff(cog) == 0).mean()
    f['uniq_pos_frac'] = len(set(zip(lat.round(5), lon.round(5)))) / n
    f['uniq_sog_frac'] = len(np.unique(sog)) / n
    dsh = d.dist_shore_km.values; dep = d.depth_m.values
    f['shore0_frac'] = (dsh <= 0.01).mean(); f['shallow_frac'] = (dep <= 10).mean()
    f['shore_med'] = np.median(dsh); f['shore_max'] = dsh.max(); f['shore_min'] = dsh.min(); f['shore_std'] = dsh.std()
    f['shore_range'] = dsh.max() - dsh.min()
    f['depth_log_med'] = np.log1p(np.median(np.maximum(dep, 0))); f['depth_log_std'] = np.std(np.log1p(np.maximum(dep, 0)))
    f['shore_jump_max'] = np.max(np.abs(np.diff(dsh)) / np.maximum(dt, 0.05))  # km/h of shore change
    f['depth_jump_max'] = np.max(np.abs(np.diff(np.log1p(np.maximum(dep, 0)))))
    # ---------- turning ----------
    dc = wrap180(np.diff(cog))
    mvp = msog > 1.0
    if mvp.sum() > 3:
        adc = np.abs(dc[mvp])
        f['dcog_mean'] = adc.mean(); f['dcog_med'] = np.median(adc); f['dcog_p90'] = q(adc, 90)
        f['dcog_gt30'] = (adc > 30).mean(); f['dcog_gt90'] = (adc > 90).mean(); f['dcog_gt150'] = (adc > 150).mean()
        f['dcog_lt5'] = (adc < 5).mean()
        f['turn_rate_med'] = np.median(adc / np.maximum(dt[mvp], 0.02))
        sdc = dc[mvp]
        f['turn_signed_sum'] = np.abs(sdc.sum()) / 360.0
        f['turn_abs_sum_ph'] = adc.sum() / max(dur, 0.1)
        f['turn_sign_consist'] = np.abs(np.sign(sdc).mean())
        # rolling cumulative turn in ~8 ping windows (loop detection)
        cs = np.concatenate([[0], np.cumsum(sdc)])
        k = 8
        if len(cs) > k:
            win = np.abs(cs[k:] - cs[:-k])
            f['loop_win_max'] = win.max(); f['loop_win_gt300'] = (win > 300).mean()
        # cog axis concentration (survey / longline): doubled-angle mean resultant
        cm = np.radians(cog[:-1][mvp])
        f['cog_R1'] = np.hypot(np.cos(cm).mean(), np.sin(cm).mean())
        f['cog_R2'] = np.hypot(np.cos(2 * cm).mean(), np.sin(2 * cm).mean())
        hh = np.histogram(cog[:-1][mvp] % 360, bins=12, range=(0, 360))[0] / mvp.sum()
        hs = np.sort(hh)[::-1]
        f['cog_hist_top1'] = hs[0]; f['cog_hist_top2'] = hs[:2].sum()
        f['cog_hist_ent'] = -(hh[hh > 0] * np.log(hh[hh > 0])).sum()
        top = np.argmax(hh); f['cog_hist_opp'] = hh[(top + 6) % 12]
    valid_rot = rot != -128
    f['rot_na_frac'] = 1 - valid_rot.mean()
    if valid_rot.sum() > 2:
        rv = rot[valid_rot]
        f['rot_abs_mean'] = np.abs(rv).mean(); f['rot_nz_frac'] = (rv != 0).mean(); f['rot_abs_p90'] = q(np.abs(rv), 90)
        f['rot_std'] = rv.std(); f['rot_signmean'] = np.sign(rv).mean()
    vh = hd != 511
    f['hd_na_frac'] = 1 - vh.mean()
    if vh.sum() > 2:
        hc = np.abs(wrap180(hd[vh] - cog[vh]))
        sv = sog[vh]
        f['hd_cog_diff_med'] = np.median(hc); f['hd_cog_diff_p90'] = q(hc, 90)
        if (sv > 3).sum() > 2:
            f['hd_cog_diff_fast_med'] = np.median(hc[sv > 3]); f['hd_cog_bad_fast'] = (hc[sv > 3] > 45).mean()
        if (sv < 2).sum() > 2:
            f['hd_cog_diff_slow_med'] = np.median(hc[sv < 2])
        dh = np.abs(wrap180(np.diff(hd[vh])))
        f['dhead_med'] = np.median(dh) if len(dh) else np.nan
    # ---------- geometry ----------
    path = dxy.sum()
    net = np.hypot(x[-1] - x[0], y[-1] - y[0])
    f['path_km'] = path; f['net_km'] = net; f['straight'] = net / (path + 1e-3)
    f['path_per_h'] = path / max(dur, 0.1)
    cx, cy = x.mean(), y.mean()
    f['rgyr_km'] = np.sqrt(np.mean((x - cx) ** 2 + (y - cy) ** 2))
    f['rgyr_over_path'] = f['rgyr_km'] / (path + 1e-3)
    f['bbox_km'] = np.hypot(x.max() - x.min(), y.max() - y.min())
    try:
        hull = ConvexHull(np.c_[x, y]); f['hull_area'] = hull.volume; f['hull_perim'] = hull.area
        f['hull_compact'] = 4 * np.pi * hull.volume / (hull.area ** 2 + 1e-9)
        f['hull_over_path2'] = hull.volume / (path ** 2 + 1e-6)
    except Exception:
        f['hull_area'] = 0; f['hull_compact'] = 0; f['hull_over_path2'] = 0; f['hull_perim'] = 0
    f['log_hull_area'] = np.log1p(f['hull_area'])
    # PCA elongation
    cov = np.cov(np.c_[x - cx, y - cy].T)
    ev = np.sort(np.linalg.eigvalsh(cov))
    f['elong'] = np.sqrt(ev[0] / (ev[1] + 1e-9))
    # windowed straightness (3h windows)
    tb = ((ts - ts[0]) // (3 * 3600)).astype(int)
    st = []
    for b in np.unique(tb):
        m = tb == b
        if m.sum() >= 4:
            ii = np.where(m)[0]
            pl = dxy[ii[0]:ii[-1]].sum()
            if pl > 0.2:
                st.append(np.hypot(x[ii[-1]] - x[ii[0]], y[ii[-1]] - y[ii[0]]) / pl)
    if st:
        st = np.array(st); f['wstraight_mean'] = st.mean(); f['wstraight_min'] = st.min(); f['wstraight_std'] = st.std()
        f['wstraight_lo_frac'] = (st < 0.5).mean()
    # revisit: fraction of positions within 1km of a position >=2h earlier
    if n >= 10:
        tree = cKDTree(np.c_[x, y])
        pairs = tree.query_pairs(1.0, output_type='ndarray')
        if len(pairs):
            tdiff = np.abs(ts[pairs[:, 0]] - ts[pairs[:, 1]])
            pp = pairs[tdiff > 2 * 3600]
            rv = np.zeros(n, bool); rv[pp[:, 0]] = True; rv[pp[:, 1]] = True
            f['revisit1km'] = rv.mean()
        else:
            f['revisit1km'] = 0
        # circle fit (spoofing / seine) on all positions
        A = np.c_[2 * (x - cx), 2 * (y - cy), np.ones(n)]
        bb = (x - cx) ** 2 + (y - cy) ** 2
        try:
            sol = np.linalg.lstsq(A, bb, rcond=None)[0]
            rr = np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 1e-9))
            dist = np.hypot(x - cx - sol[0], y - cy - sol[1])
            f['circ_r_km'] = rr; f['circ_res_rel'] = np.std(dist - rr) / (rr + 1e-3)
        except Exception:
            pass
    # local circles: windows of 2h with large cumulative turn & small extent (seine set)
    if mvp.sum() > 6:
        tb2 = ((ts - ts[0]) // (2 * 3600)).astype(int)
        nc = 0; nw = 0
        for b in np.unique(tb2):
            ii = np.where(tb2 == b)[0]
            if len(ii) >= 5:
                nw += 1
                tturn = np.abs(wrap180(np.diff(cog[ii]))).sum()
                ext = np.hypot(np.ptp(x[ii]), np.ptp(y[ii]))
                if tturn > 270 and ext < 3:
                    nc += 1
        f['circle_wins'] = nc; f['circle_win_frac'] = nc / max(nw, 1)
    # ---------- nav status, says-vs-does ----------
    for s in (0, 1, 2, 5, 7, 8, 15):
        f[f'ns{s}'] = (ns == s).mean()
    f['ns_switch'] = (np.diff(ns) != 0).sum()
    f['ns_nuniq'] = len(np.unique(ns))
    f['ns1_moving'] = ((ns == 1) & (sog > 1)).sum() / max((ns == 1).sum(), 1)
    f['ns0_still'] = ((ns == 0) & (sog < 0.5)).sum() / max((ns == 0).sum(), 1)
    f['ns7_fast'] = ((ns == 7) & (sog > 8)).sum() / max((ns == 7).sum(), 1)
    f['ns7_fishspeed'] = ((ns == 7) & (sog >= 1) & (sog <= 6)).sum() / max((ns == 7).sum(), 1)
    f['fishspeed_not7'] = (((sog >= 2) & (sog <= 5.5)) & (ns != 7)).mean()
    f['ns2_frac_slow'] = ((ns == 2) & (sog < 3)).mean()
    # drift: motion aligned with current
    cd = d.current_dir.values; cspd = d.current_speed.values
    slow = (sog < 3) & (sog > 0.05)
    if slow.sum() > 3:
        al = np.cos(np.radians(cog[slow] - cd[slow]))
        f['drift_align'] = al.mean(); f['drift_align_hi'] = (al > 0.8).mean()
        f['drift_sog_over_cur'] = np.median(sog[slow] / (cspd[slow] + 0.05))
        f['drift_sog_minus_cur'] = np.median(np.abs(sog[slow] - cspd[slow]))
        if vh[slow].sum() > 2:
            f['drift_hd_cog'] = np.median(np.abs(wrap180(hd[slow & vh] - cog[slow & vh])))
    # net displacement vs current vector
    if dur > 1:
        vx = (x[-1] - x[0]) / dur / 1.852; vy = (y[-1] - y[0]) / dur / 1.852
        cux = np.mean(cspd * np.sin(np.radians(cd))); cuy = np.mean(cspd * np.cos(np.radians(cd)))
        f['net_vel_kn'] = np.hypot(vx, vy)
        f['net_vs_current'] = np.hypot(vx - cux, vy - cuy)
        f['net_current_cos'] = (vx * cux + vy * cuy) / (np.hypot(vx, vy) * np.hypot(cux, cuy) + 1e-6)
        f['net_vel_over_cur'] = np.hypot(vx, vy) / (np.hypot(cux, cuy) + 0.05)
    f['wind_mean'] = d.wind_speed.values.mean(); f['wave_mean'] = d.wave_height.values.mean()
    f['cur_mean'] = cspd.mean()
    # destination consistency
    dest = d.destination.values
    f['dest_nuniq'] = len(pd.unique(dest))
    dmode = pd.Series(dest).mode().iloc[0]
    if dmode in PORTS.index:
        plat, plon = PORTS.loc[dmode, ['lat', 'lon']]
        lat0 = np.radians(np.mean(lat))
        px_ = np.radians(plon) * R * np.cos(lat0); py_ = np.radians(plat) * R
        dd = np.hypot(px_ - x / scale, py_ - y / scale)
        f['dest_dist_start'] = dd[0]; f['dest_dist_end'] = dd[-1]; f['dest_dist_min'] = dd.min()
        f['dest_approach_rate'] = (dd[0] - dd[-1]) / max(path / scale, 0.1)
        if mvp.sum() > 3:
            b = np.degrees(np.arctan2(px_ - x / scale, py_ - y / scale)) % 360
            m2 = np.r_[mvp, False] & (sog > 2)
            if m2.sum() > 2:
                f['dest_cos'] = np.cos(np.radians(cog[m2] - b[m2])).mean()
        f['dest_is_anch'] = float(PORTS.loc[dmode, 'kind'] == 'offshore_anchorage')
        f['dest_is_fishing'] = float(PORTS.loc[dmode, 'kind'] == 'fishing')
    # nearest port (any) distance
    lat0 = np.radians(np.mean(lat))
    ppx = np.radians(PORTS.lon.values) * R * np.cos(lat0); ppy = np.radians(PORTS.lat.values) * R
    dp = np.hypot(ppx[None, :] - x[:, None] / scale, ppy[None, :] - y[:, None] / scale).min(1)
    f['port_dist_med'] = np.median(dp); f['port_dist_min'] = dp.min()
    # ---------- identity-ish consistency (baseline level) ----------
    f['dims_nuniq'] = len(set(zip(d.dim_bow.values, d.dim_stern.values)))
    f['fw_nuniq'] = d.firmware.nunique(); f['cls_nuniq'] = d.ais_class.nunique()
    dr = d.draught.values
    f['draught_nuniq'] = len(np.unique(dr)); f['draught_range'] = dr.max() - dr.min(); f['draught_med'] = np.median(dr)
    f['len_ant'] = d.dim_bow.values[0] + d.dim_stern.values[0]
    # ---------- phase / change-point features ----------
    if n >= 8:
        cs1 = np.cumsum(sog); cs2 = np.cumsum(sog ** 2)
        k = np.arange(2, n - 1)
        m1 = cs1[k - 1] / k; m2 = (cs1[-1] - cs1[k - 1]) / (n - k)
        sse = (cs2[k - 1] - k * m1 ** 2) + ((cs2[-1] - cs2[k - 1]) - (n - k) * m2 ** 2)
        tot = cs2[-1] - n * (cs1[-1] / n) ** 2
        j = int(np.argmin(sse))
        f['cp_gain'] = 1 - sse[j] / (tot + 1e-9)
        f['cp_before'] = m1[j]; f['cp_after'] = m2[j]; f['cp_delta'] = m2[j] - m1[j]
        f['cp_pos'] = (ts[k[j]] - ts[0]) / max(ts[-1] - ts[0], 1)
        f['cp_ratio'] = (min(m1[j], m2[j]) + 0.3) / (max(m1[j], m2[j]) + 0.3)
        kk = k[j]
        f['cp_ns0_before'] = (ns[:kk] == 0).mean(); f['cp_ns0_after'] = (ns[kk:] == 0).mean()
        f['cp_ns2_after'] = (ns[kk:] == 2).mean(); f['cp_ns7_before'] = (ns[:kk] == 7).mean()
        f['cp_ns7_after'] = (ns[kk:] == 7).mean()
        f['cp_dcog_after'] = np.median(np.abs(dc[kk:])) if len(dc[kk:]) else np.nan
        third = max(n // 3, 1)
        f['sog_first3'] = np.median(sog[:third]); f['sog_last3'] = np.median(sog[-third:])
        f['sog_mid3'] = np.median(sog[third:2 * third]) if n >= 3 * third else np.nan
        f['sog_first_last_ratio'] = (f['sog_first3'] + 0.3) / (f['sog_last3'] + 0.3)
        ns2i = np.where(ns == 2)[0]
        f['ns2_onset'] = (ts[ns2i[0]] - ts[0]) / max(ts[-1] - ts[0], 1) if len(ns2i) else -1
        f['ns2_sog_before'] = np.median(sog[max(0, ns2i[0] - 6):ns2i[0]]) if len(ns2i) and ns2i[0] > 0 else np.nan
    # ---------- movement tokens (string for later TF-IDF) ----------
    sbin = np.digitize(sog, [0.5, 2, 3.5, 5.5, 8, 11])
    tbin = np.r_[0, np.digitize(np.abs(dc), [10, 45, 120])]
    tok = [f's{a}t{b}' for a, b in zip(sbin, tbin)]
    f['tokens'] = ' '.join(tok)
    return f


def work(args):
    sid, d, sc = args
    try:
        f = ship_feats(d, sc)
    except Exception as e:
        print('ERR', sid, e, flush=True); f = {}
    f['ship_id'] = sid
    return f


def clean(p):
    p = p.drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts'], kind='mergesort')
    return p


def degrade(p, keep, seed, gap_prob=0.35):
    """random thinning + (v2) random contiguous outage windows to mimic heavier test gap tail."""
    rng = np.random.default_rng(seed)
    m = rng.random(len(p)) < keep
    if gap_prob > 0:
        t0 = p.groupby('ship_id').ts.transform('min').values
        t1 = p.groupby('ship_id').ts.transform('max').values
        sids = p.ship_id.values
        u, inv = np.unique(sids, return_inverse=True)
        has = rng.random(len(u)) < gap_prob
        glen = rng.uniform(1, 6, len(u)) * 3600
        gpos = rng.random(len(u))
        gs = t0 + gpos[inv] * np.maximum(t1 - t0 - glen[inv], 0)
        inside = has[inv] & (p.ts.values >= gs) & (p.ts.values < gs + glen[inv])
        m &= ~inside
    # always keep first/last ping of each ship to preserve duration
    first = ~p.ship_id.duplicated(keep='first'); last = ~p.ship_id.duplicated(keep='last')
    return p[m | first.values | last.values]


def run(split, keep=1.0, seed=0, nproc=3, gap_prob=0.0, scale_file=None, tag_suffix=''):
    p = pd.read_parquet(f'{ROOT}/{split}_pings.parquet', columns=COLS)
    p = clean(p)
    if keep < 1:
        p = degrade(p, keep, seed, gap_prob)
    S = {}
    if scale_file:
        S = pd.read_parquet(scale_file).scale.to_dict()
    groups = [(sid, d, S.get(sid, 1.0)) for sid, d in p.groupby('ship_id', sort=False)]
    del p
    with Pool(nproc) as pool:
        out = pool.map(work, groups, chunksize=200)
    df = pd.DataFrame(out).set_index('ship_id')
    os.makedirs(f'{LANE}/cache', exist_ok=True)
    tag = f'feat_{split}' + (f'_k{keep}_s{seed}' if keep < 1 else '') + (f'_g{gap_prob}' if keep < 1 and gap_prob > 0 else '') + tag_suffix
    df.to_parquet(f'{LANE}/cache/{tag}.parquet')
    print(split, df.shape, flush=True)
    return df


if __name__ == '__main__':
    split = sys.argv[1]
    keep = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    gp = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    sf = sys.argv[5] if len(sys.argv) > 5 else None
    run(split, keep, seed, gap_prob=gp, scale_file=sf, tag_suffix='_sc' if sf else '')

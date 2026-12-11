"""Ping-level geo/context annotation: sector, in-zone, zone distance, port distance, licence validity."""
import numpy as np, pandas as pd, shapely
from shapely.geometry import Polygon
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]

def load_zones():
    z = pd.read_csv(ROOT / 'protected_zones.csv').sort_values(['zone_id', 'vertex'])
    return {zid: Polygon(list(zip(g.lon, g.lat))) for zid, g in z.groupby('zone_id')}

def km_per_deg(lat):
    return 111.32 * np.cos(np.radians(lat))

def annotate(p):
    """p has ship_id, ts, lat, lon. Adds sector_id, in_zone, zone_dist_km, port_dist_km, anch_dist_km."""
    lat = p.lat.values; lon = p.lon.values
    # sectors: 2-degree boxes; generator extends the grid beyond sectors.csv (licences use e.g. AS3-7, BB0--1)
    # id = <REG><floor((lat-8)/2)>-<floor((lon-lon0)/2)>, lon0 = 60 (AS) / 80 (BB)
    reg = np.where(lon < 77, 'AS', 'BB'); lon0 = np.where(lon < 77, 60.0, 80.0)
    row = np.floor((lat - 8) / 2).astype(int); col = np.floor((lon - lon0) / 2).astype(int)
    sid = pd.Series(reg) + pd.Series(row).astype(str) + '-' + pd.Series(col).astype(str)
    sid = sid.values
    sec = pd.read_csv(ROOT / 'sectors.csv')
    p['in_grid'] = pd.Series(sid).isin(set(sec.sector_id)).values
    p['sector_id'] = sid
    zones = load_zones()
    inz = np.zeros(len(p), bool); zd = np.full(len(p), np.inf)
    zone_of = np.full(len(p), None, dtype=object)
    for zid, poly in zones.items():
        c = shapely.contains_xy(poly, lon, lat)
        inz |= c; zone_of[c] = zid
        # approx distance in km: deg distance * 111 (crude, fine for relative use)
        pts = shapely.points(lon, lat)
        d = shapely.distance(poly.boundary, pts) * 111.0
        d[c] = -d[c]
        zd = np.where(np.abs(d) < np.abs(zd), d, zd)
    p['in_zone'] = inz; p['zone_signed_km'] = zd; p['zone_id'] = zone_of
    ports = pd.read_csv(ROOT / 'ports.csv')
    def mind(sub):
        best = np.full(len(p), np.inf)
        for r in sub.itertuples():
            dx = (lon - r.lon) * km_per_deg(lat); dy = (lat - r.lat) * 111.32
            best = np.minimum(best, np.hypot(dx, dy))
        return best
    p['port_km'] = mind(ports[ports.kind != 'offshore_anchorage'])
    p['anch_km'] = mind(ports[ports.kind == 'offshore_anchorage'])
    p['fport_km'] = mind(ports[ports.kind == 'fishing'])
    p['cport_km'] = mind(ports[ports.kind == 'commercial'])
    return p

def licence_check(p):
    """Adds lic_any (valid licence for ship+sector+date), lic_ship (ship has any licence at all),
    lic_sector_anydate, lic_date_anysector, lic_gear (ship's licence gear)."""
    lic = pd.read_csv(ROOT / 'licences.csv')
    lic['vf'] = pd.to_datetime(lic.valid_from).astype('int64') // 10**9
    lic['vt'] = (pd.to_datetime(lic.valid_to) + pd.Timedelta(days=1)).astype('int64') // 10**9
    gear = lic.groupby('ship_id').gear.first()
    p['lic_gear'] = p.ship_id.map(gear)
    p['lic_ship'] = p.lic_gear.notna()
    idx = np.arange(len(p))
    q = pd.DataFrame({'i': idx, 'ship_id': p.ship_id.values, 'sector_id': p.sector_id.values, 'ts': p.ts.values})
    q = q[p.lic_ship.values]
    m = q.merge(lic[['ship_id', 'sector_id', 'vf', 'vt']], on='ship_id', how='inner')
    same_sec = m.sector_id_x.values == m.sector_id_y.values
    in_date = (m.ts.values >= m.vf.values) & (m.ts.values < m.vt.values)
    def agg(mask):
        out = np.zeros(len(p), bool)
        out[np.unique(m.i.values[mask])] = True
        return out
    p['lic_valid'] = agg(same_sec & in_date)
    p['lic_sector'] = agg(same_sec)
    p['lic_date'] = agg(in_date)
    return p

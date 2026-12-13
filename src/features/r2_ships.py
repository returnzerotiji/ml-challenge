"""Round 2 (Dark Fleet): per-ship features from AIS pings + side tables.

Usage:
    python -m src.features.r2_ships [--version v3|v1] [--out DIR] [train] [bb]
        -> <DIR or data/processed>/r2_{train,test,unl}_<version>.parquet
    --version v1 reproduces the v1 features (incl. their unix-time bug) exactly; submission001/002 use v1.

Design rules (the test set is a DIFFERENT sea and season):
  * no absolute lat/lon, timestamps, months, port / sector / zone / owner IDs as features;
    geography enters only RELATIVE to the ship's own region (distance to the region's ports,
    inside a protected zone of that region, licensed for the sector it is in, ...).
  * everything is computed per ship from its own track + side tables; no label is used,
    so nothing here can leak targets across folds.
  * `grp` = encounter component (ships that stayed close together for >= MIN_SHARED windows);
    used only as the CV group so interacting ships never straddle folds. Never a feature.
Aggregates only are logged; no rows are printed.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree

from src.utils.core import ROOT, get_logger

RAW = ROOT / "data/raw/round2"
OUT = ROOT / "data/processed"
SPLIT_REGION = {"train": "AS", "test": "BB", "unl": "BB"}
KM_PER_DEG = 111.32
WIN_S = 900            # encounter window (15 min)
ENC_R_KM = 1.0         # "close" radius
MIN_SHARED = 4         # >= 1 hour together -> same CV group
log = get_logger("r2feat")
# v1 (commit 23ab61f): unix-time bug (pandas datetime64[us] // 10**9) broke licence validity and
#   registry / port-call recency. v3: fixed via to_unix(); adds protected-zone distance features.
VERSION = "v3"


def to_unix(s) -> pd.Series:
    """Datetime-like -> unix seconds, independent of pandas' datetime resolution (ns/us/s).
    VERSION == "v1" deliberately reproduces the v1 bug (resolution-dependent, 1000x off for [us])."""
    if VERSION == "v1":
        return pd.to_datetime(s).astype("int64") // 10**9
    return (pd.to_datetime(s) - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)


# ---------------------------------------------------------------- geometry helpers
def hav_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl, dp = np.radians(lon2 - lon1), p2 - p1
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def bearing(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def angdiff(a, b):
    """Signed smallest difference a-b in degrees, in (-180, 180]."""
    return (a - b + 180) % 360 - 180


# ---------------------------------------------------------------- loading
def load_pings(split: str) -> pd.DataFrame:
    name = {"train": "train_pings", "test": "test_pings", "unl": "unlabelled_pings"}[split]
    d = pd.read_parquet(RAW / f"{name}.parquet")
    n0 = len(d)
    d = d.sort_values(["ship_id", "ts"], kind="stable")
    dup = d.duplicated(["ship_id", "ts"]).to_numpy()
    ndup = pd.Series(dup).groupby(d["ship_id"].to_numpy()).sum()
    d = d[~dup].reset_index(drop=True)
    log.info(f"{split}: {n0:,} pings -> {len(d):,} after dropping {dup.sum():,} duplicate (ship, ts)")
    return d, ndup


def side_tables():
    t = {k: pd.read_csv(RAW / f"{k}.csv") for k in
         ("vessels", "registry_history", "port_calls", "licences", "ports", "protected_zones", "sectors")}
    return t


# ---------------------------------------------------------------- per-ping derived columns
def ping_columns(d: pd.DataFrame, region: str, T: dict) -> pd.DataFrame:
    sid = d["ship_id"].to_numpy()
    new = np.r_[True, sid[1:] != sid[:-1]]
    lat, lon, ts = d.lat.to_numpy(), d.lon.to_numpy(), d.ts.to_numpy().astype(float)
    plat, plon, pts = np.roll(lat, 1), np.roll(lon, 1), np.roll(ts, 1)
    dt = np.where(new, np.nan, ts - pts)
    dist = np.where(new, np.nan, hav_km(plat, plon, lat, lon))
    d["dt"] = dt
    d["step_km"] = dist
    d["impl_kn"] = dist / np.maximum(dt, 1) * 3600 / 1.852
    sog = d.sog.to_numpy()
    d["spd_mis"] = np.abs(d["impl_kn"].to_numpy() - (sog + np.roll(sog, 1)) / 2)
    cog = d.cog.to_numpy()
    dcog = np.where(new, np.nan, angdiff(cog, np.roll(cog, 1)))
    moving = (sog > 1.0) & np.r_[False, sog[:-1] > 1.0]
    d["dcog"] = np.where(moving, dcog, np.nan)
    d["turn_rate"] = np.abs(d["dcog"]) / np.maximum(dt, 1) * 60  # deg/min
    hd = d.heading.to_numpy().astype(float)
    hd = np.where(hd == 511, np.nan, hd)
    d["hd_cog"] = np.abs(angdiff(hd, cog))
    rot = d.rot.to_numpy().astype(float)
    d["rot_abs"] = np.abs(np.where(rot == -128, np.nan, rot))
    d["cur_align"] = np.cos(np.radians(angdiff(cog, d.current_dir.to_numpy())))
    d["is_T"] = (d.receiver.to_numpy() == "T").astype(np.int8)
    d["is_A"] = (d.ais_class.to_numpy() == "A").astype(np.int8)
    d["dim_tot"] = d.dim_bow + d.dim_stern

    # ports of this region (relative geography only)
    P = T["ports"][T["ports"].region == region].reset_index(drop=True)
    D = np.stack([hav_km(lat, lon, la, lo) for la, lo in zip(P.lat, P.lon)], axis=1)
    for kind in ("commercial", "fishing", "offshore_anchorage"):
        d[f"dport_{kind}"] = D[:, (P.kind == kind).to_numpy()].min(axis=1)
    d["dport_min"] = D.min(axis=1)
    # declared destination -> its port (same region); distance & heading agreement
    pid = {p: i for i, p in enumerate(P.port_id)}
    di = d.destination.map(pid).to_numpy(dtype=float)
    ok = ~np.isnan(di)
    dk = np.full(len(d), np.nan)
    dk[ok] = D[np.where(ok)[0], di[ok].astype(int)]
    d["ddest_km"] = dk
    bl = np.full(len(d), np.nan)
    ii = di[ok].astype(int)
    bl[ok] = bearing(lat[ok], lon[ok], P.lat.to_numpy()[ii], P.lon.to_numpy()[ii])
    d["dest_align"] = np.where(sog > 3, np.cos(np.radians(angdiff(cog, bl))), np.nan)
    kind_of = dict(zip(P.port_id, P.kind))
    dkind = d.destination.map(kind_of)
    for kind in ("commercial", "fishing", "offshore_anchorage"):
        d[f"dest_is_{kind}"] = (dkind == kind).astype(np.int8)

    # protected zones of this region
    Z = T["protected_zones"][T["protected_zones"].region == region].sort_values(["zone_id", "vertex"])
    inside = np.zeros(len(d), dtype=bool)
    pts = np.c_[lon, lat]
    for _, z in Z.groupby("zone_id"):
        inside |= MplPath(np.c_[z.lon, z.lat]).contains_points(pts)
    d["in_mpa"] = inside.astype(np.int8)
    zc = Z.groupby("zone_id")[["lat", "lon"]].mean()
    if VERSION != "v1":
        d["dzone_km"] = np.stack([hav_km(lat, lon, a, b) for a, b in zip(zc.lat, zc.lon)], axis=1).min(axis=1)

    # fishing sector + licence validity (ship, sector, date, gear)
    S = T["sectors"][T["sectors"].region == region].reset_index(drop=True)
    sec = np.full(len(d), -1)
    for i, s in S.iterrows():
        m = (lat >= s.lat_min) & (lat < s.lat_max) & (lon >= s.lon_min) & (lon < s.lon_max)
        sec[m] = i
    d["sector"] = np.where(sec >= 0, S.sector_id.to_numpy()[np.maximum(sec, 0)], None)
    fishy = (d.nav_status.to_numpy() == 7) | ((sog >= 0.5) & (sog <= 6))
    d["fishy"] = fishy.astype(np.int8)
    L = T["licences"].copy()
    L["vf"] = to_unix(L.valid_from)
    L["vt"] = to_unix(pd.to_datetime(L.valid_to) + pd.Timedelta(days=1))
    q = d.loc[fishy & (sec >= 0), ["ship_id", "sector", "ts"]].reset_index()
    m = q.merge(L[["ship_id", "sector_id", "gear", "vf", "vt"]], left_on=["ship_id", "sector"],
                right_on=["ship_id", "sector_id"], how="inner")
    m["valid"] = (m.ts >= m.vf) & (m.ts < m.vt)
    d["lic_sector"] = 0
    d.loc[m["index"].unique(), "lic_sector"] = 1
    for g in ("any", "trawl", "longline", "purse_seine"):
        sub = m[m.valid] if g == "any" else m[m.valid & (m.gear == g)]
        col = f"lic_valid_{g}"
        d[col] = 0
        d.loc[sub["index"].unique(), col] = 1
    return d


# ---------------------------------------------------------------- per-ship aggregation
def frac(s: pd.Series, g) -> pd.Series:
    return s.groupby(g).mean()


def ship_aggregate(d: pd.DataFrame) -> pd.DataFrame:
    g = d["ship_id"].to_numpy()
    G = d.groupby(g, sort=True)
    sog = d.sog
    F = pd.DataFrame(index=G.size().index)
    F["n_pings"] = G.size()
    dur = (G.ts.max() - G.ts.min()) / 3600
    F["dur_h"] = dur
    F["pings_per_h"] = F.n_pings / dur.clip(lower=0.1)
    for c, qs in (("sog", (0.1, 0.5, 0.9)), ("dt", (0.5, 0.9)), ("turn_rate", (0.5, 0.9)),
                  ("rssi", (0.1, 0.5, 0.9)), ("dist_shore_km", (0.1, 0.5, 0.9)), ("depth_m", (0.1, 0.5, 0.9)),
                  ("impl_kn", (0.5, 0.99)), ("spd_mis", (0.5, 0.9))):
        for qv in qs:
            F[f"{c}_q{int(qv*100)}"] = G[c].quantile(qv)
    for c in ("sog", "rot_abs", "hd_cog", "draught", "wind_speed", "wave_height", "current_speed", "dim_tot",
              "dport_commercial", "dport_fishing", "dport_offshore_anchorage", "dport_min", "ddest_km",
              "dest_align", "cur_align"):
        F[f"{c}_mean"] = G[c].mean()
    for c in ("sog", "draught", "dim_tot", "rssi", "dist_shore_km", "dcog"):
        F[f"{c}_std"] = G[c].std()
    for c in ("dport_min", "dport_offshore_anchorage", "ddest_km", "dist_shore_km"):
        F[f"{c}_min"] = G[c].min()
    F["impl_max"] = G.impl_kn.max()
    F["dt_max_h"] = G.dt.max() / 3600
    for lo, hi in ((0, 0.5), (0.5, 2), (2, 5), (5, 10), (10, 99)):
        F[f"sog_{lo}_{hi}"] = frac(((sog >= lo) & (sog < hi)).astype(float), g)
    for code in (0, 1, 2, 5, 7, 8, 15):
        F[f"nav_{code}"] = frac((d.nav_status == code).astype(float), g)
    F["nav_nuniq"] = G.nav_status.nunique()
    nav = d.nav_status
    F["nav1_moving"] = frac(((nav == 1) & (sog > 2)).astype(float), g)
    F["nav0_still"] = frac(((nav == 0) & (sog < 0.5)).astype(float), g)
    F["nav7_fast"] = frac(((nav == 7) & (sog > 8)).astype(float), g)
    F["nav7_frac_fishy"] = frac(((nav == 7) & (d.fishy == 1)).astype(float), g)
    for t in (1, 3, 18):
        F[f"msg_{t}"] = frac((d.msg_type == t).astype(float), g)
    F["is_T"] = G.is_T.mean()
    F["is_A"] = G.is_A.mean()
    F["classA_msg18"] = frac(((d.is_A == 1) & (d.msg_type == 18)).astype(float), g)
    F["T_far"] = frac(((d.is_T == 1) & (d.dist_shore_km > 80)).astype(float), g)
    F["T_dist_mean"] = d.dist_shore_km.where(d.is_T == 1).groupby(g).mean()
    F["S_dist_mean"] = d.dist_shore_km.where(d.is_T == 0).groupby(g).mean()
    F["rssi_T_mean"] = d.rssi.where(d.is_T == 1).groupby(g).mean()
    F["rssi_S_mean"] = d.rssi.where(d.is_T == 0).groupby(g).mean()
    F["hd_na"] = frac(d.heading.eq(511).astype(float), g)
    F["rot_na"] = frac(d.rot.eq(-128).astype(float), g)
    F["night"] = G.is_night.mean()
    F["night_fishy"] = d.fishy.where(d.is_night == 1).groupby(g).mean()
    # identity consistency inside the track
    for c in ("dim_bow", "dim_stern", "firmware", "ais_class", "destination", "draught"):
        F[f"{c}_nuniq"] = G[c].nunique()
    for c in ("dim_tot", "firmware", "destination", "is_A"):
        ch = d[c].ne(d.groupby(g)[c].shift()) & d.groupby(g).cumcount().gt(0)
        F[f"{c}_changes"] = ch.groupby(g).sum()
    F["firmware_mode"] = G.firmware.agg(lambda s: s.mode().iat[0])
    # turning / shape of track
    F["turn_abs_per_h"] = G.dcog.apply(lambda s: s.abs().sum()) / dur.clip(lower=0.1)
    F["turn_net_per_h"] = G.dcog.sum().abs() / dur.clip(lower=0.1)
    F["big_turns"] = frac((d.dcog.abs() > 30).astype(float), g)
    path = G.step_km.sum()
    first, last = G[["lat", "lon"]].first(), G[["lat", "lon"]].last()
    F["path_km"] = path
    F["net_km"] = hav_km(first.lat, first.lon, last.lat, last.lon)
    F["straight"] = F.net_km / path.clip(lower=0.01)
    mlat, mlon = G.lat.mean(), G.lon.mean()
    dx = (d.lon - mlon.reindex(g).to_numpy()) * np.cos(np.radians(d.lat)) * KM_PER_DEG
    dy = (d.lat - mlat.reindex(g).to_numpy()) * KM_PER_DEG
    F["rgyr_km"] = np.sqrt((dx ** 2 + dy ** 2).groupby(g).mean())
    # gaps (switching off vs. coverage holes)
    gap = d.dt > 7200
    F["n_gap2h"] = gap.groupby(g).sum()
    F["n_gap6h"] = (d.dt > 21600).groupby(g).sum()
    F["gap_h_frac"] = d.dt.where(gap).groupby(g).sum() / 3600 / dur.clip(lower=0.1)
    prev_shore = d.groupby(g).dist_shore_km.shift()
    F["gap_shore_mean"] = prev_shore.where(gap).groupby(g).mean()
    F["gap_jump_km_max"] = d.step_km.where(gap).groupby(g).max()
    F["gap_impl_kn_max"] = d.impl_kn.where(gap).groupby(g).max()
    prev_T = d.groupby(g).is_T.shift()
    F["gap_after_T"] = prev_T.where(gap).groupby(g).mean()
    F["gap_dt_ratio"] = F.dt_max_h * 3600 / F.dt_q50.clip(lower=1)
    # impossible motion = position faking
    F["impl_gt30"] = frac((d.impl_kn > 30).astype(float) * (d.dt < 7200), g)
    F["impl_gt30_n"] = ((d.impl_kn > 30) & (d.dt < 7200)).groupby(g).sum()
    F["spd_mis_gt5"] = frac((d.spd_mis > 5).astype(float), g)
    # low-speed drift with the current
    slow = sog < 2
    F["slow_cur_align"] = d.cur_align.where(slow).groupby(g).mean()
    F["slow_sog_over_cur"] = (sog / d.current_speed.clip(lower=0.05)).where(slow).groupby(g).median()
    # region-relative places
    F["near_port10"] = frac((d.dport_min < 10).astype(float), g)
    F["near_anch20"] = frac((d.dport_offshore_anchorage < 20).astype(float), g)
    for k in ("commercial", "fishing", "offshore_anchorage"):
        F[f"dest_is_{k}"] = G[f"dest_is_{k}"].mean()
    F["dest_last_km"] = G.ddest_km.last()
    F["in_mpa"] = G.in_mpa.mean()
    F["in_mpa_fishy"] = frac(((d.in_mpa == 1) & (d.fishy == 1)).astype(float), g)
    F["in_mpa_any"] = G.in_mpa.max()
    if "dzone_km" in d:
        F["dzone_min"] = G.dzone_km.min()
        F["dzone_mean"] = G.dzone_km.mean()
        F["dzone_lt20"] = frac((d.dzone_km < 20).astype(float), g)
        F["dzone_fishy_min"] = d.dzone_km.where(d.fishy == 1).groupby(g).min()
    F["fishy"] = G.fishy.mean()
    fishy_sec = (d.fishy == 1) & d.sector.notna()
    F["fishy_in_sector"] = frac(fishy_sec.astype(float), g)
    den = fishy_sec.groupby(g).sum().clip(lower=1)
    F["lic_sector_frac"] = d.lic_sector.groupby(g).sum() / den
    for gname in ("any", "trawl", "longline", "purse_seine"):
        F[f"lic_valid_{gname}_frac"] = d[f"lic_valid_{gname}"].groupby(g).sum() / den
    F["unlic_fishy_n"] = (fishy_sec & (d.lic_valid_any == 0)).groupby(g).sum()
    F["n_sectors"] = d.sector.groupby(g).nunique()
    F.index.name = "ship_id"
    return F


def side_features(ids: pd.Index, d: pd.DataFrame, T: dict) -> pd.DataFrame:
    V = T["vessels"].set_index("ship_id")
    F = pd.DataFrame(index=ids)
    v = V.reindex(ids)
    F["vessel_type"] = v.vessel_type
    F["flag"] = v.flag
    F["length_m"] = v.length_m
    F["gross_tonnage"] = v.gross_tonnage
    F["age"] = 2026 - v.year_built
    F["has_imo"] = v.has_imo
    F["owner_fleet"] = v.owner_id.map(V.owner_id.value_counts())
    F["owner_n_types"] = v.owner_id.map(V.groupby("owner_id").vessel_type.nunique())
    F["tonnage_per_len"] = F.gross_tonnage / F.length_m
    t0 = d.groupby("ship_id").ts.min().reindex(ids)
    H = T["registry_history"].copy()
    H["t"] = to_unix(H.date)
    H = H[H.ship_id.isin(ids)]
    H["t0"] = H.ship_id.map(t0)
    for f in ("flag", "name"):
        h = H[H.field == f]
        F[f"reg_{f}_changes"] = h.groupby("ship_id").size().reindex(ids).fillna(0)
        F[f"reg_{f}_changes_1y"] = h[h.t0 - h.t < 365 * 86400].groupby("ship_id").size().reindex(ids).fillna(0)
    F["reg_last_change_days"] = ((t0 - H.groupby("ship_id").t.max().reindex(ids)) / 86400)
    PC = T["port_calls"]
    PC = PC[PC.ship_id.isin(ids)].copy()
    PC["stay_h"] = (pd.to_datetime(PC.departure) - pd.to_datetime(PC.arrival)).dt.total_seconds() / 3600
    PC["kind"] = PC.port_id.map(dict(zip(T["ports"].port_id, T["ports"].kind)))
    F["pc_n"] = PC.groupby("ship_id").size().reindex(ids).fillna(0)
    F["pc_nuniq"] = PC.groupby("ship_id").port_id.nunique().reindex(ids).fillna(0)
    F["pc_stay_mean"] = PC.groupby("ship_id").stay_h.mean().reindex(ids)
    for k in ("commercial", "fishing", "offshore_anchorage"):
        F[f"pc_{k}"] = PC[PC.kind == k].groupby("ship_id").size().reindex(ids).fillna(0)
    PC["dep_t"] = to_unix(PC.departure)
    F["pc_days_since"] = (t0 - PC.groupby("ship_id").dep_t.max().reindex(ids)) / 86400
    L = T["licences"]
    L = L[L.ship_id.isin(ids)]
    F["lic_n"] = L.groupby("ship_id").size().reindex(ids).fillna(0)
    for gname in ("trawl", "longline", "purse_seine"):
        F[f"lic_n_{gname}"] = L[L.gear == gname].groupby("ship_id").size().reindex(ids).fillna(0)
    F["dims_over_len"] = d.groupby("ship_id").dim_tot.median().reindex(ids) / F.length_m
    return F


# ---------------------------------------------------------------- encounters (multi-ship)
def encounters(d: pd.DataFrame, V: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Ships within ENC_R_KM of each other in the same 15-min window. Returns per-ship encounter
    features and an encounter-component id (CV group)."""
    w = (d.ts // WIN_S).to_numpy()
    k = pd.DataFrame({"ship": d.ship_id.to_numpy(), "w": w, "lat": d.lat.to_numpy(), "lon": d.lon.to_numpy(),
                      "sog": d.sog.to_numpy(), "shore": d.dist_shore_km.to_numpy(),
                      "dport": d.dport_min.to_numpy()})
    k = k.groupby(["ship", "w"], sort=False).mean().reset_index()
    xy = np.c_[k.lon * np.cos(np.radians(k.lat)) * KM_PER_DEG, k.lat * KM_PER_DEG, k.w * 1e6]
    pairs = cKDTree(xy).query_pairs(ENC_R_KM, output_type="ndarray")
    a, b = k.ship.to_numpy()[pairs[:, 0]], k.ship.to_numpy()[pairs[:, 1]]
    keep = a != b
    P = pd.DataFrame({"a": a[keep], "b": b[keep],
                      "slow": ((k.sog.to_numpy()[pairs[:, 0]] < 3) & (k.sog.to_numpy()[pairs[:, 1]] < 3))[keep],
                      "off": (k.dport.to_numpy()[pairs[:, 0]] > 20)[keep]})
    both = pd.concat([P, P.rename(columns={"a": "b", "b": "a"})], ignore_index=True)
    vt = V.set_index("ship_id").vessel_type
    both["btype"] = both.b.map(vt)
    per_pair = both.groupby(["a", "b"]).agg(n=("slow", "size"), slow=("slow", "sum"), off=("off", "sum"),
                                            btype=("btype", "first")).reset_index()
    F = pd.DataFrame(index=pd.Index(np.unique(d.ship_id), name="ship_id"))
    G = per_pair.groupby("a")
    F["enc_partners"] = G.size()
    F["enc_max_windows"] = G.n.max()
    F["enc_max_slow_off"] = per_pair.assign(so=np.minimum(per_pair.slow, per_pair.off)).groupby("a").so.max()
    F["enc_partners_long"] = per_pair[per_pair.n >= MIN_SHARED].groupby("a").size()
    F["enc_slow_off_partners"] = per_pair[(per_pair.slow >= 2) & (per_pair.off >= 2)].groupby("a").size()
    long = per_pair[per_pair.n >= MIN_SHARED]
    for t in ("fishing", "reefer", "tanker", "bunker", "tug", "cargo", "research"):
        F[f"enc_long_{t}"] = long[long.btype == t].groupby("a").size()
    F = F.fillna(0)
    # connected components over long encounters -> CV groups
    ids = F.index.to_numpy()
    pos = {s: i for i, s in enumerate(ids)}
    parent = np.arange(len(ids))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for s1, s2 in long[["a", "b"]].itertuples(index=False):
        r1, r2 = find(pos[s1]), find(pos[s2])
        if r1 != r2:
            parent[r1] = r2
    grp = pd.Series([find(i) for i in range(len(ids))], index=F.index, name="grp")
    log.info(f"encounters: {len(pairs):,} close window-pairs, {len(long)//2:,} long ship pairs, "
             f"largest group {grp.value_counts().max()}")
    return F, grp


def build(only: list[str] | None = None, out_dir=None):
    t0 = time.time()
    out_dir = OUT if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    T = side_tables()
    lab = pd.read_csv(RAW / "train_labels.csv").set_index("ship_id").label
    pools = {"train": ["train"], "bb": ["test", "unl"]}
    for pool, splits in pools.items():
        if only and pool not in only:
            continue
        frames, pings = {}, []
        for s in splits:
            d, ndup = load_pings(s)
            d = ping_columns(d, SPLIT_REGION[s], T)
            F = ship_aggregate(d).join(side_features(pd.Index(np.unique(d.ship_id), name="ship_id"), d, T))
            F["dup_frac"] = ndup.reindex(F.index).fillna(0) / (F.n_pings + ndup.reindex(F.index).fillna(0))
            frames[s] = F
            pings.append(d[["ship_id", "ts", "lat", "lon", "sog", "dist_shore_km", "dport_min"]])
            log.info(f"{s}: {F.shape} features in {time.time() - t0:.0f}s")
        E, grp = encounters(pd.concat(pings, ignore_index=True), T["vessels"])
        for s, F in frames.items():
            F = F.join(E).join(grp)
            F.insert(0, "id", F.index)  # sample_submission calls the ship id "id"
            if s == "train":
                F["label"] = lab.reindex(F.index).to_numpy()
            F.reset_index(drop=True).to_parquet(out_dir / f"r2_{s}_{VERSION}.parquet", index=False)
            log.info(f"wrote r2_{s}_{VERSION}.parquet {F.shape}")
    log.info(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("pools", nargs="*", choices=["train", "bb"])
    ap.add_argument("--version", default="v3", choices=["v1", "v3"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    VERSION = a.version
    build(a.pools or None, Path(a.out) if a.out else None)

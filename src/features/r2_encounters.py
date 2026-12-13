"""Round 2 H1: multi-ship encounter features on a shared, interpolated time grid.

v1 encounters (src/features/r2_ships.py) matched raw pings in 15-min windows; with a ~12-min median
ping interval partners rarely share a window. Here every track is linearly interpolated onto a common
10-min grid (only inside segments with no gap > 1 h), then ships within ENC_R_KM at the same grid time
are paired. Pools: train (Arabian Sea) and test+unlabelled (Bay of Bengal) separately.

Usage:  python -m src.features.r2_encounters   -> data/processed/r2_{train,test,unl}_v2.parquet (= v1 + enc2_*)
No labels are used. The CV group column `grp` is carried over from v1 unchanged (folds stay identical).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.features.r2_ships import KM_PER_DEG, RAW, OUT, SPLIT_REGION, hav_km, load_pings, log

STEP = 600
MAX_GAP = 3600
ENC_R_KM = 0.5


def grid_tracks(d: pd.DataFrame) -> pd.DataFrame:
    sid = d.ship_id.to_numpy()
    starts = np.r_[0, np.where(sid[1:] != sid[:-1])[0] + 1, len(sid)]
    ts, lat, lon, sog = (d[c].to_numpy().astype(float) for c in ("ts", "lat", "lon", "sog"))
    out = []
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        t = ts[a:b]
        if b - a < 2:
            continue
        g = np.arange(np.ceil(t[0] / STEP) * STEP, t[-1] + 1, STEP)
        j = np.searchsorted(t, g, side="right")
        j = np.clip(j, 1, len(t) - 1)
        ok = (t[j] - t[j - 1]) <= MAX_GAP
        g = g[ok]
        if not len(g):
            continue
        out.append(pd.DataFrame({"ship": sid[a], "w": (g // STEP).astype(np.int64),
                                 "lat": np.interp(g, t, lat[a:b]), "lon": np.interp(g, t, lon[a:b]),
                                 "sog": np.interp(g, t, sog[a:b])}))
    return pd.concat(out, ignore_index=True)


def enc_features(k: pd.DataFrame, V: pd.DataFrame, ports: pd.DataFrame) -> pd.DataFrame:
    xy = np.c_[k.lon * np.cos(np.radians(k.lat)) * KM_PER_DEG, k.lat * KM_PER_DEG, k.w * 1e6]
    pairs = cKDTree(xy).query_pairs(ENC_R_KM, output_type="ndarray")
    ship, sog = k.ship.to_numpy(), k.sog.to_numpy()
    lat, lon = k.lat.to_numpy(), k.lon.to_numpy()
    i, j = pairs[:, 0], pairs[:, 1]
    keep = ship[i] != ship[j]
    i, j = i[keep], j[keep]
    dport = np.min(np.stack([hav_km(lat[i], lon[i], la, lo) for la, lo in zip(ports.lat, ports.lon)], 1), 1)
    P = pd.DataFrame({"a": ship[i], "b": ship[j], "slow": (sog[i] < 2) & (sog[j] < 2),
                      "move": (sog[i] > 1) & (sog[j] > 1), "off": dport > 20,
                      "sa": sog[i], "sb": sog[j]})
    both = pd.concat([P, P.rename(columns={"a": "b", "b": "a", "sa": "sb", "sb": "sa"})], ignore_index=True)
    pp = both.groupby(["a", "b"]).agg(n=("slow", "size"), slow_off=("slow", lambda s: 0), slow=("slow", "sum"),
                                      move=("move", "sum"), off=("off", "sum"),
                                      sa=("sa", "mean"), sb=("sb", "mean")).reset_index()
    so = both[both.slow & both.off].groupby(["a", "b"]).size()
    pp["slow_off"] = pp.set_index(["a", "b"]).index.map(so).fillna(0).to_numpy()
    vt = V.set_index("ship_id").vessel_type
    pp["btype"] = pp.b.map(vt)
    F = pd.DataFrame(index=pd.Index(np.unique(ship), name="id"))
    G = pp.groupby("a")
    F["enc2_partners"] = G.size()
    F["enc2_max_n"] = G.n.max()
    F["enc2_sum_n"] = G.n.sum()
    F["enc2_max_slow_off"] = G.slow_off.max()
    F["enc2_max_move"] = G.move.max()
    long = pp[pp.n >= 3]
    F["enc2_partners_long"] = long.groupby("a").size()
    F["enc2_long_own_sog"] = long.groupby("a").sa.mean()
    F["enc2_long_partner_sog"] = long.groupby("a").sb.mean()
    for t in ("fishing", "reefer", "tanker", "bunker", "tug", "cargo", "research"):
        F[f"enc2_long_{t}"] = long[long.btype == t].groupby("a").size()
    cnt = [c for c in F.columns if not c.endswith("_sog")]
    F[cnt] = F[cnt].fillna(0)
    log.info(f"enc2: {len(pairs):,} close grid pairs, ships with long partner {(F.enc2_partners_long > 0).sum():,}")
    return F


def build():
    t0 = time.time()
    V = pd.read_csv(RAW / "vessels.csv")
    ports = pd.read_csv(RAW / "ports.csv")
    for pool, splits in {"train": ["train"], "bb": ["test", "unl"]}.items():
        k = pd.concat([grid_tracks(load_pings(s)[0]) for s in splits], ignore_index=True)
        log.info(f"{pool}: {len(k):,} grid points ({time.time() - t0:.0f}s)")
        F = enc_features(k, V, ports[ports.region == SPLIT_REGION[splits[0]]])
        for s in splits:
            base = pd.read_parquet(OUT / f"r2_{s}_v1.parquet")
            out = base.join(F, on="id")
            new = [c for c in F.columns]
            cnt = [c for c in new if not c.endswith("_sog")]
            out[cnt] = out[cnt].fillna(0)
            out.to_parquet(OUT / f"r2_{s}_v2.parquet", index=False)
            log.info(f"wrote r2_{s}_v2.parquet {out.shape} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    build()

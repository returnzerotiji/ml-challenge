"""Round 2 lever L1: track phase / pattern features on a fixed 10-min grid (cadence-invariant).

Targets the fishing-pattern error cluster (trawling / longlining / purse_seining / research_survey and the
illegal-fishing classes) and the reporting-cadence drift (raw dt statistics are the top train-vs-test
drift features). Every track is linearly interpolated onto a 10-min grid inside segments without
gaps > 1 h; all features below are computed on that grid only.

  pat_frac_<regime>, pat_segs_per_day, pat_<regime>_run_mean_h / _max_h   speed-regime phases
  pat_rev_per_day, pat_straight_frac, pat_legs_per_day, pat_lawnmower    survey lines (180° reversals
                                                                          between long straight legs)
  pat_loops_per_day, pat_turn_max_1h                                      purse-seine circles
  pat_revisit_frac                                                        longline haul / survey overlap
  pat_tow_runs_per_day, pat_tow_run_mean_h                                trawl tows (2-5 kn, >= 1 h)
  pat_dcourse_q50 / _q90, pat_speed_cv_1h                                 turning / speed regularity

Usage:  python -m src.features.r2_patterns  -> data/processed/r2_{train,test,unl}_v4.parquet (= v1 + pat_*)
No labels are used; `grp` is carried over from v1 unchanged.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.features.r2_ships import KM_PER_DEG, OUT, angdiff, bearing, load_pings, log

STEP = 600
MAX_GAP = 3600
REGIMES = [("stop", 0, 0.5), ("slow", 0.5, 2), ("tow", 2, 5), ("steam", 5, 9), ("fast", 9, 99)]


def grid(d: pd.DataFrame) -> pd.DataFrame:
    """Interpolated 10-min grid; `seg` increments wherever a grid gap breaks continuity."""
    sid = d.ship_id.to_numpy()
    starts = np.r_[0, np.where(sid[1:] != sid[:-1])[0] + 1, len(sid)]
    ts, lat, lon, sog = (d[c].to_numpy().astype(float) for c in ("ts", "lat", "lon", "sog"))
    parts = []
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        t = ts[a:b]
        if b - a < 2:
            continue
        g = np.arange(np.ceil(t[0] / STEP) * STEP, t[-1] + 1, STEP)
        j = np.clip(np.searchsorted(t, g, side="right"), 1, len(t) - 1)
        ok = (t[j] - t[j - 1]) <= MAX_GAP
        if not ok.any():
            continue
        g = g[ok]
        parts.append(pd.DataFrame({"ship": sid[a], "w": (g // STEP).astype(np.int64),
                                   "lat": np.interp(g, t, lat[a:b]), "lon": np.interp(g, t, lon[a:b]),
                                   "sog": np.interp(g, t, sog[a:b])}))
    k = pd.concat(parts, ignore_index=True)
    ship = k.ship.to_numpy()
    w = k.w.to_numpy()
    newseg = np.r_[True, (ship[1:] != ship[:-1]) | (w[1:] - w[:-1] != 1)]
    k["seg"] = np.cumsum(newseg)
    return k


def runs(flag: np.ndarray, seg: np.ndarray):
    """Run ids of consecutive True values inside the same continuity segment."""
    start = flag & np.r_[True, ~flag[:-1] | (seg[1:] != seg[:-1])]
    rid = np.cumsum(start)
    return np.where(flag, rid, 0)


def pattern_features(k: pd.DataFrame) -> pd.DataFrame:
    ship, seg = k.ship.to_numpy(), k.seg.to_numpy()
    lat, lon, sog = k.lat.to_numpy(), k.lon.to_numpy(), k.sog.to_numpy()
    same = np.r_[False, seg[1:] == seg[:-1]]
    # movement course from displacement between consecutive grid points
    step_km = np.r_[np.nan, np.hypot((lon[1:] - lon[:-1]) * np.cos(np.radians(lat[1:])) * KM_PER_DEG,
                                     (lat[1:] - lat[:-1]) * KM_PER_DEG)]
    crs = np.r_[np.nan, bearing(lat[:-1], lon[:-1], lat[1:], lon[1:])]
    moving = same & (step_km > 0.3)
    crs = np.where(moving, crs, np.nan)
    prev_ok = np.r_[False, moving[1:] & moving[:-1] & same[1:]]
    dcrs = np.where(prev_ok, angdiff(crs, np.r_[np.nan, crs[:-1]]), np.nan)
    G = pd.Series(ship)
    hours = G.groupby(ship).size() * STEP / 3600
    days = (hours / 24).clip(lower=1 / 24)
    F = pd.DataFrame(index=hours.index)
    F.index.name = "id"
    F["pat_grid_hours"] = hours
    # speed regimes and their runs
    reg = np.zeros(len(k), dtype=int)
    for i, (_, lo, hi) in enumerate(REGIMES):
        reg[(sog >= lo) & (sog < hi)] = i
    change = np.r_[True, (reg[1:] != reg[:-1]) | (seg[1:] != seg[:-1])]
    F["pat_segs_per_day"] = pd.Series(change).groupby(ship).sum() / days
    for i, (name, _, _) in enumerate(REGIMES):
        f = reg == i
        F[f"pat_frac_{name}"] = pd.Series(f.astype(float)).groupby(ship).mean()
        rid = runs(f, seg)
        r = pd.DataFrame({"ship": ship[f], "rid": rid[f]}).groupby(["ship", "rid"]).size() * STEP / 3600
        r = r.groupby(level=0)
        F[f"pat_{name}_run_mean_h"] = r.mean()
        F[f"pat_{name}_run_max_h"] = r.max()
    # tow runs >= 1 h
    rid = runs(reg == 2, seg)
    tr = pd.DataFrame({"ship": ship[reg == 2], "rid": rid[reg == 2]}).groupby(["ship", "rid"]).size() * STEP / 3600
    tr = tr[tr >= 1].groupby(level=0)
    F["pat_tow_runs_per_day"] = tr.size() / days
    F["pat_tow_run_mean_h"] = tr.mean()
    # straight legs and reversals (survey lines)
    adc = np.abs(dcrs)
    F["pat_dcourse_q50"] = pd.Series(adc).groupby(ship).quantile(0.5)
    F["pat_dcourse_q90"] = pd.Series(adc).groupby(ship).quantile(0.9)
    straight = adc < 10
    F["pat_straight_frac"] = pd.Series(straight.astype(float)).where(~np.isnan(adc)).groupby(ship).mean()
    rev = adc > 150
    # reversal over up to 3 steps (a U-turn takes 10-30 min): net course change between t-3 and t
    c3 = np.r_[[np.nan] * 3, crs[:-3]]
    seg3 = np.r_[[-1] * 3, seg[:-3]]
    u = (np.abs(angdiff(crs, c3)) > 150) & (seg3 == seg) & moving
    F["pat_rev_per_day"] = pd.Series((rev | u).astype(float)).groupby(ship).sum() / days
    lid = runs(straight & ~np.isnan(adc), seg)
    legs = pd.DataFrame({"ship": ship[lid > 0], "rid": lid[lid > 0]}).groupby(["ship", "rid"]).size()
    long_legs = legs[legs >= 6]                      # >= 1 h straight
    F["pat_legs_per_day"] = long_legs.groupby(level=0).size() / days
    F["pat_leg_len_cv"] = long_legs.groupby(level=0).agg(lambda s: s.std() / s.mean() if len(s) > 1 else np.nan)
    F["pat_lawnmower"] = F.pat_legs_per_day.fillna(0) * F.pat_rev_per_day.fillna(0)
    # loops: cumulative signed turning within 1 h
    dc0 = pd.Series(np.nan_to_num(dcrs))
    roll = dc0.groupby(seg).rolling(6, min_periods=3).sum().reset_index(level=0, drop=True).sort_index()
    ar = roll.abs().to_numpy()
    F["pat_turn_max_1h"] = pd.Series(ar).groupby(ship).max()
    F["pat_loops_per_day"] = pd.Series((ar >= 300).astype(float)).groupby(ship).sum() / days
    # speed regularity within 1 h
    sv = pd.Series(sog).groupby(seg).rolling(6, min_periods=3).std().reset_index(level=0, drop=True).sort_index()
    F["pat_speed_cv_1h"] = (sv / (pd.Series(sog).groupby(seg).rolling(6, min_periods=3).mean()
                                   .reset_index(level=0, drop=True).sort_index() + 0.1)).groupby(ship).median()
    # revisits: moving points within 1 km of the same ship's own moving track >= 3 h earlier
    x = lon * np.cos(np.radians(lat)) * KM_PER_DEG
    y = lat * KM_PER_DEG
    w = k.w.to_numpy()
    mv = sog > 1
    starts = np.r_[0, np.where(ship[1:] != ship[:-1])[0] + 1, len(ship)]
    rv = np.full(len(starts) - 1, np.nan)
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        idx = np.where(mv[a:b])[0]
        if len(idx) < 20:
            continue
        P = np.c_[x[a:b][idx], y[a:b][idx]]
        pr = cKDTree(P).query_pairs(1.0, output_type="ndarray")
        if len(pr):
            far = np.abs(w[a:b][idx][pr[:, 0]] - w[a:b][idx][pr[:, 1]]) >= 18
            hit = np.unique(pr[far].ravel())
            rv[i] = len(hit) / len(idx)
        else:
            rv[i] = 0.0
    F["pat_revisit_frac"] = pd.Series(rv, index=pd.unique(ship))
    cnt = [c for c in F.columns if c.endswith("_per_day")]
    F[cnt] = F[cnt].fillna(0)
    return F


def build():
    t0 = time.time()
    for s in ("train", "test", "unl"):
        k = grid(load_pings(s)[0])
        F = pattern_features(k)
        base = pd.read_parquet(OUT / f"r2_{s}_v1.parquet")
        out = base.join(F, on="id")
        out.to_parquet(OUT / f"r2_{s}_v4.parquet", index=False)
        log.info(f"{s}: grid {len(k):,} pts, wrote r2_{s}_v4.parquet {out.shape} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    build()

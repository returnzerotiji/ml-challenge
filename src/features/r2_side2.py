"""Round 2 Block 3 (GBDT side): shift-robust table = v1 minus sea-specific columns + registry-history / port-call
dynamics (correct unix times via to_unix).

Dropped from v1 (sea / weather / receiver-network specific, or the v1 absolute-date bug): weather means, depth and
distance-to-shore statistics, RSSI and receiver-distance statistics, reg_*_1y and reg_last_change_days (v1 bug).
Added: flag/name change dynamics relative to the ship's own track start, port-call kind mix, dwell, transitions,
recency. No labels used.

Usage:  python -m src.features.r2_side2   -> data/processed/r2_{train,test,unl}_v5.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.r2_ships import OUT, RAW, log, to_unix

SEA_COLS_PREFIX = ("wind_speed", "wave_height", "current_speed", "depth_m", "dist_shore_km", "rssi", "T_dist_mean",
                   "S_dist_mean", "rssi_T_mean", "rssi_S_mean", "gap_shore_mean", "slow_sog_over_cur")
BUGGY = ("reg_flag_changes_1y", "reg_name_changes_1y", "reg_last_change_days")


def side2(ids: pd.Index, t0: pd.Series) -> pd.DataFrame:
    F = pd.DataFrame(index=ids)
    H = pd.read_csv(RAW / "registry_history.csv")
    H = H[H.ship_id.isin(ids)].copy()
    H["t"] = to_unix(H.date)
    H["age_d"] = (H.ship_id.map(t0) - H.t) / 86400
    for f in ("flag", "name"):
        h = H[H.field == f]
        g = h.groupby("ship_id")
        F[f"r2_{f}_n"] = g.size().reindex(ids).fillna(0)
        F[f"r2_{f}_last_d"] = g.age_d.min().reindex(ids)
        F[f"r2_{f}_first_d"] = g.age_d.max().reindex(ids)
        F[f"r2_{f}_n_90d"] = h[h.age_d.between(0, 90)].groupby("ship_id").size().reindex(ids).fillna(0)
        F[f"r2_{f}_n_365d"] = h[h.age_d.between(0, 365)].groupby("ship_id").size().reindex(ids).fillna(0)
        span = (F[f"r2_{f}_first_d"] - F[f"r2_{f}_last_d"]).clip(lower=30) / 365
        F[f"r2_{f}_rate_py"] = F[f"r2_{f}_n"] / span
    hf = H[H.field == "flag"]
    F["r2_flag_distinct"] = pd.concat([hf[["ship_id", "old_value"]].rename(columns={"old_value": "v"}),
                                       hf[["ship_id", "new_value"]].rename(columns={"new_value": "v"})]
                                      ).dropna().groupby("ship_id").v.nunique().reindex(ids).fillna(0)
    P = pd.read_csv(RAW / "port_calls.csv")
    P = P[P.ship_id.isin(ids)].copy()
    kind = dict(zip(*pd.read_csv(RAW / "ports.csv")[["port_id", "kind"]].T.values))
    P["kind"] = P.port_id.map(kind)
    P["arr"], P["dep"] = to_unix(P.arrival), to_unix(P.departure)
    P = P.sort_values(["ship_id", "arr"])
    P["dwell_h"] = (P.dep - P.arr) / 3600
    P["since_d"] = (P.ship_id.map(t0) - P.dep) / 86400
    g = P.groupby("ship_id")
    F["r2_pc_n"] = g.size().reindex(ids).fillna(0)
    for k in ("commercial", "fishing", "offshore_anchorage"):
        F[f"r2_pc_frac_{k}"] = (P.kind == k).groupby(P.ship_id).mean().reindex(ids)
    F["r2_pc_dwell_mean"] = g.dwell_h.mean().reindex(ids)
    F["r2_pc_dwell_max"] = g.dwell_h.max().reindex(ids)
    F["r2_pc_last_d"] = g.since_d.min().reindex(ids)
    F["r2_pc_first_d"] = g.since_d.max().reindex(ids)
    F["r2_pc_interval_d"] = ((F.r2_pc_first_d - F.r2_pc_last_d) / (F.r2_pc_n - 1).clip(lower=1)).where(F.r2_pc_n > 1)
    P["kind_change"] = P.kind.ne(g.kind.shift()) & g.cumcount().gt(0)
    F["r2_pc_kind_transitions"] = P.kind_change.groupby(P.ship_id).sum().reindex(ids).fillna(0)
    last = g.kind.last().reindex(ids)
    for k in ("commercial", "fishing", "offshore_anchorage"):
        F[f"r2_pc_last_is_{k}"] = (last == k).astype(float)
    return F


def build():
    for s in ("train", "test", "unl"):
        v1 = pd.read_parquet(OUT / f"r2_{s}_v1.parquet")
        pings = pd.read_parquet(RAW / f"{dict(train='train_pings', test='test_pings', unl='unlabelled_pings')[s]}.parquet",
                                columns=["ship_id", "ts"])
        t0 = pings.groupby("ship_id").ts.min()
        drop = [c for c in v1.columns if c.startswith(SEA_COLS_PREFIX) or c in BUGGY]
        F = side2(pd.Index(v1.id), t0)
        out = v1.drop(columns=drop).join(F, on="id")
        out.to_parquet(OUT / f"r2_{s}_v5.parquet", index=False)
        log.info(f"{s}: v5 {out.shape} (dropped {len(drop)} sea-specific/buggy cols, added {F.shape[1]} side2 cols)")


if __name__ == "__main__":
    build()

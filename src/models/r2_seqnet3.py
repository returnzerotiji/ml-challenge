"""Round 2 Tab-1 GPU worker: frequency-domain (G1) and geometric trajectory-shape (G2) representations.

  python -m src.models.r2_seqnet3 build   -> data/interim/r2_seq3_{train,test}.npz
      per-ping channels = seq2 (51 v1 + 18 kinematic) + 10 geometric; static = 27 base + 45 spectral + 10 geometric
All transforms are fixed (log1p / ratios / divisors / FFT band powers): nothing is fitted on data, so no fold
statistic can leak. Train with src.models.r2_seqnet2 cv --tensors r2_seq3 --model {tcnattn,msres}.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from src.models import r2_seqnet as base
from src.models.r2_seqnet2 import _roll, kinematic_channels
from src.utils.core import ROOT, get_logger

log = get_logger("r2seq3")
NB = 12                                    # spectral bands per signal


# ---------------------------------------------------------------- G1: spectral statics on a uniform 10-min grid
def _bands(x: np.ndarray) -> np.ndarray:
    n = len(x)
    out = np.zeros(NB + 3, dtype=np.float32)
    if n < 16:
        return out
    x = (x - x.mean()) * np.hanning(n)
    pw = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(n)                 # cycles per 10-min step, 0 .. 0.5
    pw, f = pw[1:], f[1:]
    tot = pw.sum()
    if tot <= 0:
        return out
    edges = np.exp(np.linspace(np.log(f[0]), np.log(0.5 + 1e-9), NB + 1))
    idx = np.clip(np.searchsorted(edges, f, side="right") - 1, 0, NB - 1)
    out[:NB] = np.bincount(idx, weights=pw, minlength=NB) / tot
    out[NB] = np.log1p(tot / n)
    out[NB + 1] = float((f * pw).sum() / tot) * 2            # centroid in [0, 1]
    out[NB + 2] = np.log1p(1.0 / f[np.argmax(pw)]) / 6        # dominant period (steps), log-scaled
    return out


def spectral_static(d: pd.DataFrame) -> pd.DataFrame:
    from src.features.r2_patterns import grid
    from src.features.r2_ships import angdiff, bearing
    k = grid(d)
    ship, lat, lon, sog = k.ship.to_numpy(), k.lat.to_numpy(), k.lon.to_numpy(), k.sog.to_numpy()
    seg = k.seg.to_numpy()
    same = np.r_[False, seg[1:] == seg[:-1]]
    crs = np.r_[np.nan, bearing(lat[:-1], lon[:-1], lat[1:], lon[1:])]
    turn = np.where(same & np.r_[False, same[1:]], np.abs(angdiff(crs, np.r_[np.nan, crs[:-1]])), 0.0)
    turn = np.nan_to_num(turn) / 180
    acc = np.where(same, sog - np.r_[sog[0], sog[:-1]], 0.0)
    starts = np.r_[0, np.where(ship[1:] != ship[:-1])[0] + 1, len(ship)]
    rows, ids = [], []
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        rows.append(np.concatenate([_bands(sog[a:b] / 10), _bands(turn[a:b]), _bands(acc[a:b] / 3)]))
        ids.append(ship[a])
    names = [f"spec_{sig}_{j}" for sig in ("sog", "turn", "acc") for j in
             [f"b{q}" for q in range(NB)] + ["logpow", "centroid", "domperiod"]]
    return pd.DataFrame(np.stack(rows), index=pd.Index(ids, name="id"), columns=names)


# ---------------------------------------------------------------- G2: geometric channels + statics
def geometric(d: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    from src.features.r2_ships import KM_PER_DEG, angdiff
    sid = d.ship_id.to_numpy()
    new = np.r_[True, sid[1:] != sid[:-1]]
    start = np.maximum.accumulate(np.where(new, np.arange(len(sid)), 0))
    n = len(sid)
    lat, lon = d.lat.to_numpy(), d.lon.to_numpy()
    x, y = lon * np.cos(np.radians(lat)) * KM_PER_DEG, lat * KM_PER_DEG
    step = np.nan_to_num(d.step_km.to_numpy())
    dcog = np.nan_to_num(d.dcog.to_numpy())
    sog = d.sog.to_numpy().astype(float)
    cog = d.cog.to_numpy().astype(float)
    ts = d.ts.to_numpy().astype(float)
    curv = np.log1p(np.abs(dcog) / np.maximum(step, 0.05)) / 3
    K = 32
    cnt = np.minimum(np.arange(n) - start + 1, K)
    path32 = _roll(step, start, K) * cnt
    j32 = np.maximum(start, np.arange(n) - K + 1)
    net32 = np.hypot(x - x[j32], y - y[j32])
    tort32 = np.clip(np.log1p(path32 / np.maximum(net32, 0.05)), 0, 3) / 3
    K2 = 16
    mx, my = _roll(x, start, K2), _roll(y, start, K2)
    cxx = np.maximum(_roll(x * x, start, K2) - mx ** 2, 0)
    cyy = np.maximum(_roll(y * y, start, K2) - my ** 2, 0)
    cxy = _roll(x * y, start, K2) - mx * my
    tr, det = cxx + cyy, cxx * cyy - cxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 0)
    aspect16 = np.where(l1 > 1e-9, l2 / np.maximum(l1, 1e-12), 1.0)
    # whole-track principal axis
    g = pd.DataFrame({"s": sid, "x": x, "y": y, "xx": x * x, "yy": y * y, "xy": x * y}).groupby("s", sort=False)
    m = g.mean()
    Cxx, Cyy, Cxy = m.xx - m.x ** 2, m.yy - m.y ** 2, m.xy - m.x * m.y
    theta = 0.5 * np.degrees(np.arctan2(2 * Cxy, Cxx - Cyy))          # axis angle from east, degrees
    th_ping = pd.Series(sid).map(theta).to_numpy()
    cx, cy = pd.Series(sid).map(m.x).to_numpy(), pd.Series(sid).map(m.y).to_numpy()
    axis_brg = (90 - th_ping) % 360                                   # axis as a compass bearing
    moving = sog > 1
    rel = np.radians(angdiff(cog, axis_brg))
    cos_rel, sin_rel = np.where(moving, np.cos(rel), 0.0), np.where(moving, np.sin(rel), 0.0)
    nx, ny = -np.sin(np.radians(th_ping)), np.cos(np.radians(th_ping))   # unit normal to the axis
    rg = np.sqrt(pd.Series((x - cx) ** 2 + (y - cy) ** 2).groupby(sid).transform("mean").to_numpy()) + 1.0
    lateral = np.clip(((x - cx) * nx + (y - cy) * ny) / rg, -3, 3) / 3
    dt8 = ts - ts[np.maximum(start, np.arange(n) - 7)]
    j8 = np.maximum(start, np.arange(n) - 7)
    drift8 = np.hypot(x - x[j8], y - y[j8]) / np.maximum(dt8 / 3600, 1e-3) / 1.852          # knots
    stationary = sog < 1
    micro = np.where(stationary, np.log1p(drift8) / 2, 0.0)
    ch = {"g_curv": curv, "g_tort32": tort32, "g_aspect16": aspect16, "g_cos_axis": cos_rel, "g_sin_axis": sin_rel,
          "g_lateral": lateral, "g_axis_aligned": moving & (np.abs(cos_rel) > 0.9), "g_stationary": stationary,
          "g_microdrift": micro, "g_absturn": np.clip(np.abs(dcog) / 90, 0, 2)}
    names = list(ch)
    X = np.stack([np.nan_to_num(np.asarray(ch[k], dtype=np.float32)) for k in names], axis=1)
    # per-ship statics
    rows, ids = [], []
    starts = np.r_[0, np.where(new[1:])[0] + 1, n]
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        px, py = x[a:b] - x[a:b].mean(), y[a:b] - y[a:b].mean()
        c = np.cov(np.vstack([px, py])) if b - a > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(c))
        pca_ratio = float(ev[0] / ev[1]) if ev[1] > 1e-9 else 1.0
        bw, bh = np.ptp(px), np.ptp(py)
        bbox = max(bw * bh, 1e-6)
        try:
            hull = ConvexHull(np.c_[px, py]).volume if b - a >= 4 and min(bw, bh) > 1e-3 else 0.0
        except Exception:
            hull = 0.0
        cr = cos_rel[a:b][moving[a:b]]
        sgn = np.sign(cr[np.abs(cr) > 0.7])
        days = max((ts[b - 1] - ts[a]) / 86400, 1 / 24)
        stat = drift8[a:b][stationary[a:b]]
        path, net = step[a:b].sum(), np.hypot(x[b - 1] - x[a], y[b - 1] - y[a])
        rows.append([pca_ratio, np.log1p(max(bw, bh) / max(min(bw, bh), 0.01)) / 5, hull / bbox, np.log1p(hull) / 8,
                     float(np.mean(np.abs(cr) > 0.9)) if len(cr) else 0.0,
                     np.log1p(np.sum(sgn[1:] != sgn[:-1]) / days) / 3 if len(sgn) > 1 else 0.0,
                     np.log1p(path / max(net, 0.05)) / 5, np.log1p(np.median(stat)) / 2 if len(stat) else 0.0,
                     float(np.mean(stationary[a:b])), np.log1p(rg[a]) / 5])
        ids.append(sid[a])
    snames = ["gs_pca_ratio", "gs_bbox_aspect", "gs_hull_fill", "gs_hull_area", "gs_axis_aligned", "gs_reversals_pd",
              "gs_tortuosity", "gs_stat_drift", "gs_stationary", "gs_rgyr"]
    return X, names, pd.DataFrame(np.array(rows, dtype=np.float32), index=pd.Index(ids, name="id"), columns=snames)


def build(splits=("train", "test")):
    """Low-peak-RAM build: the ping frame is dropped before the fp16 tensor is allocated and the three float32 channel
    blocks are cleaned in place (identical values to concatenate -> where(isfinite) -> fp16). Split "unl" = the 25k
    unlabelled Bay of Bengal ships (allowed by the problem statement; used only as the unlabelled DANN target)."""
    import gc
    from src.features.r2_ships import SPLIT_REGION, load_pings, ping_columns, side_tables
    T = side_tables()
    for s in splits:
        t0 = time.time()
        d, _ = load_pings(s)
        spec = spectral_static(d)
        d = ping_columns(d, SPLIT_REGION[s], T)
        X1, n1 = base.ping_channels(d)
        X2, n2 = kinematic_channels(d)
        X3, n3, gstat = geometric(d)
        sid = d.ship_id.to_numpy()
        del d
        gc.collect()
        Xs = [np.asarray(X, dtype=np.float32) for X in (X1, X2, X3)]
        del X1, X2, X3
        for X in Xs:
            X[~np.isfinite(X)] = 0
        starts = np.r_[0, np.where(sid[1:] != sid[:-1])[0] + 1, len(sid)]
        ids = sid[starts[:-1]]
        S = np.zeros((len(ids), base.L, sum(X.shape[1] for X in Xs)), dtype=np.float16)
        lens = np.zeros(len(ids), dtype=np.int32)
        for i in range(len(ids)):
            a, b = starts[i], starts[i + 1]
            idx = np.arange(a, b) if b - a <= base.L else np.round(np.linspace(a, b - 1, base.L)).astype(int)
            S[i, :len(idx)] = np.concatenate([X[idx] for X in Xs], axis=1)
            lens[i] = len(idx)
        del Xs
        gc.collect()
        F = pd.read_parquet(ROOT / f"data/processed/r2_{s}_v1.parquet").set_index("id").loc[ids]
        static = np.concatenate([base.static_vector(F), spec.reindex(ids).fillna(0).to_numpy(np.float32),
                                 gstat.reindex(ids).fillna(0).to_numpy(np.float32)], axis=1)
        static = np.where(np.isfinite(static), static, 0).astype(np.float32)
        np.savez(base.CACHE / f"r2_seq3_{s}.npz", S=S, lens=lens, ids=np.asarray(ids, dtype=str), static=static,
                 channels=np.array(n1 + n2 + n3), static_names=np.array(
                     [f"base_{i}" for i in range(27)] + list(spec.columns) + list(gstat.columns)))
        log.info(f"{s}: seq3 {S.shape} ({len(n1)}+{len(n2)}+{len(n3)} channels), static {static.shape[1]} "
                 f"(27 base + {spec.shape[1]} spectral + {gstat.shape[1]} geometric) in {time.time() - t0:.0f}s")
        del S


# ---------------------------------------------------------------- G3: domain-adversarial training (DANN)
def train_predict_dann(S, lens, st, y, tr, va, extra, n_class, seed, epochs, device, target, lam=0.5, bs=128, lr=2e-3,
                       model_fn=None, loss_fn=None):
    """base.train_predict (same seeding, deterministic flags, optimiser, schedule, batching, prediction) + DANN: a
    domain head reads the pooled representation (the class head's input, captured by a forward pre-hook, so the
    model code is untouched) through a gradient-reversal layer, ramped lam * (2 / (1 + exp(-10 p)) - 1). Every step
    pairs the training-fold batch (domain 0) with an equal-size batch of unlabelled Bay of Bengal ships (domain 1).
    target = (U, U_lens, U_static) already on `device`. No target labels exist; validation rows are never seen."""
    import torch
    from torch import nn

    class GRL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, coef):
            ctx.coef = coef
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -ctx.coef * g, None

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    model = model_fn(S.shape[2], st.shape[1], n_class).to(device)
    feats = {}
    model.head.register_forward_pre_hook(lambda mod, inp: feats.__setitem__("z", inp[0]))
    dom = nn.Sequential(nn.Linear(model.head[0].in_features, 64), nn.GELU(), nn.Linear(64, 1)).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(dom.parameters()), lr=lr, weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(tr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    lossf = loss_fn(y[tr]).to(device) if loss_fn else nn.CrossEntropyLoss(label_smoothing=0.1)
    bce = nn.BCEWithLogitsLoss()
    gen = np.random.default_rng(seed)
    S_dev = torch.from_numpy(S).to(device)
    lens_dev, st_dev = torch.from_numpy(lens).to(device), torch.from_numpy(st).to(device)
    y_dev = torch.from_numpy(y).to(device)
    U_dev, Ul_dev, Us_dev = target
    ar = torch.arange(S.shape[1], device=device)[None, :]

    def batch(Sd, Ld, Sx, idx):
        it = torch.from_numpy(idx).to(device)
        return Sd[it].float(), (ar < Ld[it][:, None]).float(), Sx[it]

    model.train()
    dom.train()
    step = 0
    for ep in range(epochs):
        perm = tr[gen.permutation(len(tr))]
        uperm = gen.permutation(len(U_dev))
        for i in range(0, len(perm), bs):
            idx = np.sort(perm[i:i + bs])
            uidx = np.sort(uperm[i % len(uperm):i % len(uperm) + len(idx)])
            logits = model(*batch(S_dev, lens_dev, st_dev, idx))
            zs = feats["z"]
            model(*batch(U_dev, Ul_dev, Us_dev, uidx))
            zu = feats["z"]
            coef = float(lam * (2.0 / (1.0 + np.exp(-10.0 * step / steps)) - 1.0))
            dl = dom(GRL.apply(torch.cat([zs, zu]), coef)).squeeze(1)
            dy = torch.cat([torch.zeros(len(zs), device=device), torch.ones(len(zu), device=device)])
            loss = lossf(logits, y_dev[torch.from_numpy(idx).to(device)]) + bce(dl, dy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1

    model.eval()

    def predict(S_, lens_, st_):
        out = []
        with torch.no_grad():
            for i in range(0, len(S_), 512):
                sl = np.arange(i, min(i + 512, len(S_)))
                x = torch.from_numpy(S_[sl].astype(np.float32)).to(device)
                mask = (ar < torch.from_numpy(lens_[sl]).to(device)[:, None]).float()
                out.append(torch.softmax(model(x, mask, torch.from_numpy(st_[sl]).to(device)), 1).cpu().numpy())
        return np.concatenate(out)

    pv = predict(S[va], lens[va], st[va])
    out = [predict(*e) for e in extra]
    del S_dev
    if device == "cuda":
        torch.cuda.empty_cache()
    return pv, out


if __name__ == "__main__":
    import sys
    build(tuple(a for a in sys.argv[2:]) or ("train", "test"))

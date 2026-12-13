"""Round 2 overnight Wave 2: richer kinematic sequence channels, multi-scale residual CNN, shift-invariant channel
subsets and fold-internal loss variants. Reuses src.models.r2_seqnet (tensor layout, deterministic train loop).

  python -m src.models.r2_seqnet2 build                       -> data/interim/r2_seq2_{train,test}.npz (v1 + kinematic)
  python -m src.models.r2_seqnet2 cv <exp_id> [--model msres|strided] [--drop GROUP,...] [--loss ce_ls|cb|focal]
                                          [--epochs 14] [--seed 42]
Leakage rules as in r2_seqnet: hand-scaled channels (no fitted statistics), persisted r2 folds, fixed epochs,
class-balanced / focal weights computed from the TRAINING-fold labels only.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.models import r2_seqnet as base
from src.utils.core import ROOT, append_jsonl, get_logger, read_jsonl, run_metadata

log = get_logger("r2seq2")
SEA_SPECIFIC = {   # Block 3: channels tied to the sea / its tables / its weather (permutation importance ~0)
    "geography": ["shore", "depth", "dport_min", "dport_anch", "dport_fish", "dport_comm"],
    "environment": ["wind", "wave", "cur", "cur_align", "night"],
    "destination": ["dest_align", "ddest", "dest_comm", "dest_fish", "dest_anch"],
    "receiver": ["rssi", "is_T"],
}


# ---------------------------------------------------------------- extra kinematic channels
def _roll(x, start, k):
    """Trailing-window mean of x over the last k pings of the same ship (fewer at the track start)."""
    i = np.arange(len(x))
    j = np.maximum(start, i - k + 1)
    cs = np.r_[0.0, np.cumsum(x)]
    return (cs[i + 1] - cs[j]) / (i - j + 1)


def kinematic_channels(d: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    from src.features.r2_ships import KM_PER_DEG, angdiff
    sid = d.ship_id.to_numpy()
    new = np.r_[True, sid[1:] != sid[:-1]]
    start = np.maximum.accumulate(np.where(new, np.arange(len(sid)), 0))
    dt = np.nan_to_num(d.dt.to_numpy(), nan=600.0)
    sog = d.sog.to_numpy().astype(float)
    prev_sog = np.where(new, sog, np.roll(sog, 1))
    acc = np.clip((sog - prev_sog) / np.maximum(dt, 60) * 60, -2, 2) / 2
    dcog = np.nan_to_num(d.dcog.to_numpy())
    turn = np.clip(dcog / np.maximum(dt, 60) * 60, -30, 30) / 30
    hd = d.heading.to_numpy().astype(float)
    hd_ok = hd != 511
    prev_hd, prev_ok = np.roll(hd, 1), np.roll(hd_ok, 1)
    dhead = np.where(hd_ok & prev_ok & ~new, angdiff(hd, prev_hd), 0.0) / 180
    lat, lon = d.lat.to_numpy(), d.lon.to_numpy()
    x, y = lon * np.cos(np.radians(lat)) * KM_PER_DEG, lat * KM_PER_DEG
    step = np.nan_to_num(d.step_km.to_numpy())
    K = 8
    m_sog = _roll(sog, start, K)
    s_sog = np.sqrt(np.maximum(_roll(sog ** 2, start, K) - m_sog ** 2, 0))
    m_turn = _roll(np.abs(dcog), start, K)
    net_turn = _roll(dcog, start, K) * np.minimum(np.arange(len(sog)) - start + 1, K)
    path = _roll(step, start, K) * np.minimum(np.arange(len(sog)) - start + 1, K)
    j = np.maximum(start, np.arange(len(sog)) - K + 1)
    net = np.hypot(x - x[j], y - y[j])
    straight = np.where(path > 0.05, np.clip(net / np.maximum(path, 1e-6), 0, 1), 0.0)
    mx, my = _roll(x, start, K), _roll(y, start, K)
    disp = np.sqrt(np.maximum(_roll(x ** 2, start, K) - mx ** 2 + _roll(y ** 2, start, K) - my ** 2, 0))
    g = pd.Series(x).groupby(sid)
    cx, cy = g.transform("mean").to_numpy(), pd.Series(y).groupby(sid).transform("mean").to_numpy()
    rg = np.sqrt(pd.Series((x - cx) ** 2 + (y - cy) ** 2).groupby(sid).transform("mean").to_numpy()) + 1.0
    d_start = np.hypot(x - x[start], y - y[start])
    dmax = pd.Series(d_start).groupby(sid).transform("max").to_numpy() + 1e-6
    cpath = pd.Series(step).groupby(sid).cumsum().to_numpy()
    tpath = pd.Series(step).groupby(sid).transform("sum").to_numpy() + 1e-6
    gap = dt > 7200
    last_gap_idx = np.maximum.accumulate(np.where(gap | new, np.arange(len(sid)), 0))
    ts = d.ts.to_numpy().astype(float)
    since_gap = np.log1p((ts - ts[last_gap_idx]) / 3600) / 4
    cur_align = np.nan_to_num(d.cur_align.to_numpy())
    ch = {
        "k_acc": acc, "k_turn": turn, "k_dhead": dhead, "k_sog_m8": np.clip(m_sog / 10, 0, 3),
        "k_sog_s8": np.clip(s_sog / 3, 0, 3), "k_turn_m8": np.clip(m_turn / 90, 0, 2),
        "k_netturn8": np.clip(net_turn / 360, -2, 2), "k_straight8": straight, "k_disp8": np.log1p(disp) / 3,
        "k_stop": sog < 0.5, "k_loiter": (sog < 2) & (straight < 0.5), "k_drift": (sog > 0.3) & (sog < 2.5) & (cur_align > 0.7),
        "k_relx": np.clip((x - cx) / rg, -5, 5) / 5, "k_rely": np.clip((y - cy) / rg, -5, 5) / 5,
        "k_dstart": d_start / dmax, "k_cpath": cpath / tpath, "k_gap": gap, "k_since_gap": since_gap,
    }
    names = list(ch)
    return np.stack([np.asarray(ch[k], dtype=np.float32) for k in names], axis=1), names


def build(splits=("train", "test")):
    """splits may include "unl" (unlabelled Bay of Bengal ships, inputs only)."""
    from src.features.r2_ships import SPLIT_REGION, load_pings, ping_columns, side_tables
    T = side_tables()
    for s in splits:
        t0 = time.time()
        d, _ = load_pings(s)
        d = ping_columns(d, SPLIT_REGION[s], T)
        X1, n1 = base.ping_channels(d)
        X2, n2 = kinematic_channels(d)
        X = np.concatenate([X1, X2], axis=1)
        X = np.where(np.isfinite(X), X, 0).astype(np.float32)
        sid = d.ship_id.to_numpy()
        starts = np.r_[0, np.where(sid[1:] != sid[:-1])[0] + 1, len(sid)]
        ids = sid[starts[:-1]]
        S = np.zeros((len(ids), base.L, X.shape[1]), dtype=np.float16)
        lens = np.zeros(len(ids), dtype=np.int32)
        for i in range(len(ids)):
            a, b = starts[i], starts[i + 1]
            idx = np.arange(a, b) if b - a <= base.L else np.round(np.linspace(a, b - 1, base.L)).astype(int)
            S[i, :len(idx)] = X[idx]
            lens[i] = len(idx)
        F = pd.read_parquet(ROOT / f"data/processed/r2_{s}_v1.parquet").set_index("id").loc[ids]
        np.savez(base.CACHE / f"r2_seq2_{s}.npz", S=S, lens=lens, ids=np.asarray(ids, dtype=str),
                 static=base.static_vector(F), channels=np.array(n1 + n2))
        log.info(f"{s}: seq2 tensor {S.shape} ({len(n1)} v1 + {len(n2)} kinematic channels) in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- models / losses
def msres(c_in: int, s_in: int, n_class: int, width: int = 96, dropout: float = 0.1):
    """Multi-scale residual 1D-CNN: per stage, parallel undilated convs k=3/7/15 -> concat -> 1x1, residual, then
    2x downsampling (512 -> 32). Deterministic-friendly (no dilation)."""
    import torch
    from torch import nn

    class MSBlock(nn.Module):
        def __init__(self, w):
            super().__init__()
            b = w // 3
            self.br = nn.ModuleList([nn.Conv1d(w, b, k, padding=k // 2) for k in (3, 7, 15)])
            self.mix = nn.Conv1d(3 * b, w, 1)
            self.norm = nn.GroupNorm(8, w)
            self.drop = nn.Dropout(dropout)

        def forward(self, x, m):
            h = torch.cat([c(x) for c in self.br], 1)
            return (x + self.drop(nn.functional.gelu(self.norm(self.mix(h))))) * m

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(c_in, width, 1)
            self.blocks = nn.ModuleList([MSBlock(width) for _ in range(5)])
            self.stat = nn.Sequential(nn.Linear(s_in, 64), nn.GELU())
            self.head = nn.Sequential(nn.Linear(2 * width + 64, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, n_class))

        def forward(self, x, mask, s):
            m = mask.unsqueeze(1)
            h = self.inp(x.transpose(1, 2)) * m
            for i, b in enumerate(self.blocks):
                h = b(h, m)
                if i < len(self.blocks) - 1:
                    h = nn.functional.avg_pool1d(h, 2)
                    m = nn.functional.max_pool1d(m, 2)
                    h = h * m
            mean = h.sum(2) / m.sum(2).clamp(min=1)
            mx = h.masked_fill(m == 0, -1e4).max(2).values
            return self.head(torch.cat([mean, mx, self.stat(s)], 1))

    return Net()


def tcnattn(c_in: int, s_in: int, n_class: int, width: int = 96, heads: int = 4, dropout: float = 0.1):
    """G1: multi-scale conv stem (k 3/7/15, 3 stages, 512 -> 64 steps) + 2 pre-LN self-attention layers with a key
    padding mask (plain matmul + softmax, deterministic) + masked mean/max pooling + static MLP."""
    import torch
    from torch import nn

    class MSBlock(nn.Module):
        def __init__(self, w):
            super().__init__()
            b = w // 3
            self.br = nn.ModuleList([nn.Conv1d(w, b, k, padding=k // 2) for k in (3, 7, 15)])
            self.mix = nn.Conv1d(3 * b, w, 1)
            self.norm = nn.GroupNorm(8, w)
            self.drop = nn.Dropout(dropout)

        def forward(self, x, m):
            return (x + self.drop(nn.functional.gelu(self.norm(self.mix(torch.cat([c(x) for c in self.br], 1)))))) * m

    class Attn(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(w), nn.LayerNorm(w)
            self.qkv, self.out = nn.Linear(w, 3 * w), nn.Linear(w, w)
            self.ff = nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * w, w))
            self.drop = nn.Dropout(dropout)

        def forward(self, h, key_mask):                  # h: (B, T, W); key_mask: (B, T) 1 = valid
            B, T, W = h.shape
            q, k, v = self.qkv(self.ln1(h)).view(B, T, 3, heads, W // heads).permute(2, 0, 3, 1, 4)
            att = (q @ k.transpose(-1, -2)) / (W // heads) ** 0.5
            att = att.masked_fill(key_mask[:, None, None, :] == 0, -1e4).softmax(-1)
            z = (self.drop(att) @ v).transpose(1, 2).reshape(B, T, W)
            h = h + self.drop(self.out(z))
            return h + self.drop(self.ff(self.ln2(h)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(c_in, width, 1)
            self.blocks = nn.ModuleList([MSBlock(width) for _ in range(3)])
            self.attn = nn.ModuleList([Attn(width) for _ in range(2)])
            self.stat = nn.Sequential(nn.Linear(s_in, 96), nn.GELU())
            self.head = nn.Sequential(nn.Linear(2 * width + 96, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, n_class))

        def forward(self, x, mask, s):
            m = mask.unsqueeze(1)
            h = self.inp(x.transpose(1, 2)) * m
            for b in self.blocks:
                h = b(h, m)
                h = nn.functional.avg_pool1d(h, 2)
                m = nn.functional.max_pool1d(m, 2)
                h = h * m
            km = m.squeeze(1)
            t = h.transpose(1, 2)
            for a in self.attn:
                t = a(t, km) * km.unsqueeze(-1)
            h = t.transpose(1, 2)
            mean = h.sum(2) / m.sum(2).clamp(min=1)
            mx = h.masked_fill(m == 0, -1e4).max(2).values
            return self.head(torch.cat([mean, mx, self.stat(s)], 1))

    return Net()


def dtcn(c_in: int, s_in: int, n_class: int, spec_idx=(0, 1, 2), width: int = 96,
         dilations=(1, 2, 4, 8, 16, 32), win: int = 32, dropout: float = 0.1, spec_impl: str = "fft"):
    """G1c: exact dilated TCN + per-ping short-time FFT magnitude channels.
    Spectral channels (fixed transform, no parameters): for speed, turn rate and acceleration (channels spec_idx), a
    centred Hann-windowed `win`-step FFT magnitude at every step, pooled into 4 log-spaced bands, log1p -> 12 channels.
    After one 2x pool (512 -> 256 steps), residual blocks of two kernel-3 convs with dilation d (1..32; receptive field
    ~253 steps). A dilated conv equals an undilated conv applied to the d interleaved subsequences (space-to-batch), so
    cuDNN runs its fast deterministic undilated kernels; the result is the exact dilated convolution."""
    import torch
    from torch import nn
    F = nn.functional
    nb = win // 2 + 1
    edges = [1, 2, 4, 8, nb]                       # bins [1], [2,3], [4..7], [8..16]

    class DConv(nn.Module):
        def __init__(self, ci, co, k, d):
            super().__init__()
            self.conv, self.d = nn.Conv1d(ci, co, k, padding=k // 2), d

        def forward(self, x):                      # (B, C, L), L % d == 0
            if self.d == 1:
                return self.conv(x)
            B, C, L = x.shape
            d = self.d
            z = self.conv(x.view(B, C, L // d, d).permute(0, 3, 1, 2).reshape(B * d, C, L // d))
            return z.view(B, d, z.shape[1], L // d).permute(0, 2, 3, 1).reshape(B, z.shape[1], L)

    class Block(nn.Module):
        def __init__(self, w, d):
            super().__init__()
            self.c1, self.c2 = DConv(w, w, 3, d), DConv(w, w, 3, d)
            self.n1, self.n2 = nn.GroupNorm(8, w), nn.GroupNorm(8, w)
            self.drop = nn.Dropout(dropout)

        def forward(self, x, m):
            h = self.drop(F.gelu(self.n1(self.c1(x)))) * m
            h = self.drop(F.gelu(self.n2(self.c2(h)))) * m
            return (x + h) * m

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("hann", torch.hann_window(win, periodic=False))
            if spec_impl == "dft":                 # |rfft| via a fixed Hann-weighted DFT basis (cuBLAS, no cuFFT plans)
                t, f = torch.arange(win, dtype=torch.float64)[:, None], torch.arange(nb, dtype=torch.float64)[None, :]
                h = torch.hann_window(win, periodic=False, dtype=torch.float64)[:, None]
                self.register_buffer("dft_c", (h * torch.cos(2 * np.pi * t * f / win)).float())
                self.register_buffer("dft_s", (h * torch.sin(2 * np.pi * t * f / win)).float())
            self.spec_idx = list(spec_idx)
            self.inp = nn.Conv1d(c_in + 4 * len(self.spec_idx), width, 1)
            self.blocks = nn.ModuleList([Block(width, d) for d in dilations])
            self.stat = nn.Sequential(nn.Linear(s_in, 64), nn.GELU())
            self.head = nn.Sequential(nn.Linear(2 * width + 64, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, n_class))

        def spectral(self, x, mask):               # x (B, L, C), mask (B, L) -> (B, 4 * n_sig, L)
            sig = (x[:, :, self.spec_idx] * mask[..., None]).transpose(1, 2)
            fr = F.pad(sig, (win // 2, win - win // 2 - 1)).unfold(2, win, 1)          # (B, n_sig, L, win)
            if spec_impl == "dft":
                fr = fr - fr.mean(-1, keepdim=True)
                mag = torch.hypot(fr @ self.dft_c, fr @ self.dft_s)
            else:
                fr = (fr - fr.mean(-1, keepdim=True)) * self.hann
                mag = torch.fft.rfft(fr, dim=-1).abs()
            bands = torch.stack([mag[..., a:b].sum(-1) for a, b in zip(edges[:-1], edges[1:])], -1)
            B, n_sig, L, _ = bands.shape
            return torch.log1p(bands).permute(0, 1, 3, 2).reshape(B, n_sig * 4, L) * mask[:, None, :]

        def forward(self, x, mask, s):
            m = mask.unsqueeze(1)
            h = torch.cat([x.transpose(1, 2), self.spectral(x, mask)], 1)
            h = self.inp(h) * m
            h = F.avg_pool1d(h, 2)
            m = F.max_pool1d(m, 2)
            h = h * m
            for b in self.blocks:
                h = b(h, m)
            mean = h.sum(2) / m.sum(2).clamp(min=1)
            mx = h.masked_fill(m == 0, -1e4).max(2).values
            return self.head(torch.cat([mean, mx, self.stat(s)], 1))

    return Net()


def model_factory(model: str, kept: list[str]):
    """model_fn(c_in, s_in, n_class) for train_predict; None = r2_seqnet's built-in archs (e.g. strided)."""
    if model == "msres":
        return lambda c, s_, n: msres(c, s_, n)
    if model == "tcnattn":
        return lambda c, s_, n: tcnattn(c, s_, n)
    if model in ("dtcn", "dtcn2"):
        idx = [kept.index(ch) for ch in ("sog", "k_turn", "k_acc")]
        impl = "dft" if model == "dtcn2" else "fft"
        return lambda c, s_, n: dtcn(c, s_, n, spec_idx=idx, spec_impl=impl)
    return None


def make_loss(kind: str, n_class: int):
    """Loss factories built from TRAINING-fold labels only."""
    import torch
    from torch import nn
    if kind == "ce_ls":
        return None

    def cb_weights(y_tr, beta=0.999):
        n = np.bincount(y_tr, minlength=n_class).astype(float)
        w = (1 - beta) / (1 - np.power(beta, np.maximum(n, 1)))
        return torch.tensor(w / w.mean(), dtype=torch.float32)

    if kind == "cb":
        return lambda y_tr: nn.CrossEntropyLoss(weight=cb_weights(y_tr), label_smoothing=0.05)

    class Focal(nn.Module):
        def __init__(self, alpha, gamma=2.0):
            super().__init__()
            self.register_buffer("alpha", alpha)
            self.gamma = gamma

        def forward(self, logits, target):
            logp = nn.functional.log_softmax(logits, 1)
            lp = logp.gather(1, target[:, None]).squeeze(1)
            return (-(self.alpha[target]) * (1 - lp.exp()) ** self.gamma * lp).mean()

    if kind == "focal":
        return lambda y_tr: Focal(cb_weights(y_tr) ** 0.5)

    class GCE(nn.Module):
        """Generalized cross-entropy (Zhang & Sabuncu 2018), (1 - p_y^q) / q: bounded per-sample loss, so the ~10%
        mislabelled ships cannot dominate the gradient (focal does the opposite: it up-weights hard examples)."""
        def __init__(self, alpha, q=0.7):
            super().__init__()
            self.register_buffer("alpha", alpha)
            self.q = q

        def forward(self, logits, target):
            p = nn.functional.softmax(logits, 1).gather(1, target[:, None]).squeeze(1).clamp_min(1e-6)
            return (self.alpha[target] * (1 - p ** self.q) / self.q).mean()

    if kind == "gce":
        return lambda y_tr: GCE(cb_weights(y_tr) ** 0.5)

    class FocalLS(nn.Module):
        """(1 - eps) * class-balanced focal (rare classes) + eps * uniform cross-entropy (label smoothing against the
        ~10% label noise)."""
        def __init__(self, alpha, gamma=2.0, eps=0.1):
            super().__init__()
            self.register_buffer("alpha", alpha)
            self.gamma, self.eps = gamma, eps

        def forward(self, logits, target):
            logp = nn.functional.log_softmax(logits, 1)
            lp = logp.gather(1, target[:, None]).squeeze(1)
            focal = -(self.alpha[target]) * (1 - lp.exp()) ** self.gamma * lp
            return ((1 - self.eps) * focal - self.eps * logp.mean(1)).mean()

    if kind == "focal_ls":
        return lambda y_tr: FocalLS(cb_weights(y_tr) ** 0.5)

    class TrimCE(nn.Module):
        """Label-smoothed CE with loss truncation against the ~10% label noise: after `warm` epochs, the highest-loss
        `frac` of every batch is dropped (threshold from detached sorted losses + mask: no index-based backward, so
        deterministic). Steps per epoch assume train_predict's batch size 128."""
        def __init__(self, steps_per_epoch, warm=3, frac=0.1, ls=0.1):
            super().__init__()
            self.spe, self.warm, self.frac, self.step = steps_per_epoch, warm, frac, 0
            self.ce = nn.CrossEntropyLoss(label_smoothing=ls, reduction="none")

        def forward(self, logits, target):
            per = self.ce(logits, target)
            self.step += 1
            if self.step <= self.warm * self.spe:
                return per.mean()
            k = max(1, int(round(len(per) * (1 - self.frac))))
            thr = per.detach().sort().values[k - 1]
            keep = (per.detach() <= thr).float()
            return (per * keep).sum() / keep.sum()

    if kind == "trim":
        return lambda y_tr: TrimCE(int(np.ceil(len(y_tr) / 128)))
    raise ValueError(kind)


# ---------------------------------------------------------------- CV
def cv(exp_id: str, model: str = "msres", tensors: str = "r2_seq2", drop: list[str] | None = None,
       loss: str = "ce_ls", epochs: int = 14, seed: int = 42, base_exp: str = "r2_e001_lgbm_base", hypothesis: str = "",
       dann: float = 0.0):
    """dann > 0: domain-adversarial training (r2_seqnet3.train_predict_dann) against the unlabelled Bay of Bengal
    ships in <tensors>_unl.npz (same channels / drop); dann = 0 is the plain path, unchanged."""
    import torch
    from sklearn.metrics import f1_score
    from src import run_cv
    if any(r["exp_id"] == exp_id for r in read_jsonl(run_cv.REGISTRY)):
        raise SystemExit(f"{exp_id} already in registry")
    brec = [r for r in read_jsonl(run_cv.REGISTRY) if r["exp_id"] == base_exp][-1]
    t0 = time.time()
    tr_z, te_z = np.load(base.CACHE / f"{tensors}_train.npz"), np.load(base.CACHE / f"{tensors}_test.npz")
    chans = list(tr_z["channels"])
    drop_ch = sorted({c for gname in (drop or []) for c in SEA_SPECIFIC[gname]} & set(chans))
    keep = np.array([i for i, c in enumerate(chans) if c not in drop_ch])
    order = pd.read_parquet(ROOT / "data/processed/r2_train_v1.parquet", columns=["id", "label"])
    pos = pd.Series(np.arange(len(tr_z["ids"])), index=tr_z["ids"]).loc[order.id].to_numpy()
    S = tr_z["S"][pos][:, :, keep] if len(keep) < len(chans) else tr_z["S"][pos]
    lens, st = tr_z["lens"][pos], tr_z["static"][pos]
    classes = np.array(brec["classes"])
    y = order.label.map({c: i for i, c in enumerate(classes)}).to_numpy().astype(np.int64)
    te_order = pd.read_parquet(ROOT / "data/processed/r2_test_v1.parquet", columns=["id"]).id.to_numpy()
    tpos = pd.Series(np.arange(len(te_z["ids"])), index=te_z["ids"]).loc[te_order].to_numpy()
    St = te_z["S"][tpos][:, :, keep] if len(keep) < len(chans) else te_z["S"][tpos]
    lt, stt = te_z["lens"][tpos], te_z["static"][tpos]
    del tr_z, te_z
    folds = pd.read_parquet(ROOT / f"artifacts/oof/folds_{brec['fold_key']}.parquet")
    folds = folds[folds.repeat == 0]
    Kc = len(classes)
    model_fn = model_factory(model, [chans[i] for i in keep])
    oof, test_sum, fold_scores = np.zeros((len(y), Kc)), np.zeros((len(St), Kc)), []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target = None
    if dann > 0:
        un_z = np.load(base.CACHE / f"{tensors}_unl.npz")
        if list(un_z["channels"]) != chans:
            raise SystemExit("unlabelled tensor channels differ from the training tensor")
        U = un_z["S"][:, :, keep] if len(keep) < len(chans) else un_z["S"]
        target = tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in (U, un_z["lens"], un_z["static"]))
        del un_z, U
    for k in range(5):
        tr = folds.row_idx[folds.fold != k].to_numpy()
        va = folds.row_idx[folds.fold == k].to_numpy()
        tf = time.time()
        if dann > 0:
            from src.models.r2_seqnet3 import train_predict_dann
            pv, (pt,) = train_predict_dann(S, lens, st, y, tr, va, [(St, lt, stt)], Kc, seed + k, epochs, device,
                                           target, lam=dann, model_fn=model_fn, loss_fn=make_loss(loss, Kc))
        else:
            pv, (pt,) = base.train_predict(S, lens, st, y, tr, va, [(St, lt, stt)], Kc, seed + k, epochs, device,
                                           model_fn=model_fn, loss_fn=make_loss(loss, Kc))
        oof[va], test_sum = pv, test_sum + pt / 5
        sc = f1_score(y[va], pv.argmax(1), average="macro")
        fold_scores.append({"repeat": 0, "fold": k, "n_val": int(len(va)), "score": float(sc)})
        log.info(f"{exp_id} fold {k}: macro-F1 {sc:.4f} ({time.time() - tf:.0f}s on {device})")
        if device == "cuda":
            torch.cuda.empty_cache()
    oof_score = float(f1_score(y, oof.argmax(1), average="macro"))
    pc = [f"p_{i}" for i in range(Kc)]
    oof_path = ROOT / f"artifacts/oof/{exp_id}.parquet"
    of = pd.concat([pd.DataFrame({"id": order.id.to_numpy()}), pd.DataFrame(oof, columns=pc)], axis=1)
    of["y"] = y
    of.to_parquet(oof_path, index=False)
    te_path = ROOT / f"experiments/predictions/{exp_id}_test.parquet"
    pd.concat([pd.DataFrame({"id": te_order}), pd.DataFrame(test_sum, columns=pc)], axis=1).to_parquet(te_path, index=False)
    fs = np.array([f["score"] for f in fold_scores])
    cfg = dict(brec["config"])
    params = {"model": model, "tensors": tensors, "drop_groups": drop or [], "dropped_channels": drop_ch,
              "n_channels": int(S.shape[2]), "loss": loss, "epochs": epochs, "seed": seed, "L": base.L}
    if dann > 0:
        params.update({"dann_lambda": dann, "dann_target": f"{tensors}_unl (unlabelled Bay of Bengal ships)"})
    cfg.update({"exp_id": exp_id, "model": {"name": "seqnet2", "params": params}})
    rec = {"exp_id": exp_id, "round": "round2", **run_metadata(), "hypothesis": hypothesis, "model": "seqnet2",
           "model_params": params, "features": [tensors], "n_features": int(S.shape[2] + st.shape[1]),
           "validation": brec["validation"], "fold_key": brec["fold_key"], "seeds": [seed + k for k in range(5)],
           "metric": "f1_macro", "greater_is_better": True, "fold_scores": fold_scores, "cv_mean": float(fs.mean()),
           "cv_std": float(fs.std(ddof=1)), "oof_score": oof_score, "holdout_score": None,
           "classes": [str(c) for c in classes], "runtime_s": round(time.time() - t0, 1), "device": device,
           "torch": torch.__version__, "config": cfg,
           "artifacts": {"oof": str(oof_path.relative_to(ROOT)), "test": str(te_path.relative_to(ROOT))}}
    append_jsonl(run_cv.REGISTRY, rec)
    log.info(f"{exp_id}: OOF macro-F1 {oof_score:.4f} | folds {np.round(fs, 4).tolist()} | {rec['runtime_s']}s")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "cv"])
    ap.add_argument("exp_id", nargs="?")
    ap.add_argument("--model", default="msres", choices=["msres", "strided", "tcnattn", "dtcn", "dtcn2"])
    ap.add_argument("--tensors", default="r2_seq2")
    ap.add_argument("--drop", default="")
    ap.add_argument("--loss", default="ce_ls", choices=["ce_ls", "cb", "focal", "gce", "focal_ls", "trim"])
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--dann", type=float, default=0.0)
    a = ap.parse_args()
    if a.cmd == "build":
        build(tuple(a.exp_id.split(",")) if a.exp_id else ("train", "test"))
    else:
        cv(a.exp_id, a.model, a.tensors, [g for g in a.drop.split(",") if g], a.loss, a.epochs, a.seed,
           hypothesis=a.hypothesis, dann=a.dann)

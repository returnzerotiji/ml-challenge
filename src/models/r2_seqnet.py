"""Round 2 Lever B: sequence network over ordered AIS pings (PyTorch; GPU if available).

Usage:
    python -m src.models.r2_seqnet build            # cache tensors -> data/interim/r2_seq_{train,test}.npz
    python -m src.models.r2_seqnet cv <exp_id> [--epochs 14]   # 5-fold CV on the persisted r2 folds -> registry

Leakage rules:
  * per-ping channels and the static vector are hand-scaled transforms (log1p / fixed divisors / one-hots):
    nothing is fitted on data, so no fold statistics can leak;
  * the exact persisted Round 2 folds are used (same fold_key as r2_e001), validation folds = labelled Arabian Sea;
  * fixed number of epochs, NO early stopping / model selection on the validation fold;
  * test predictions = mean of the 5 fold models. Deterministic: seeded, cudnn deterministic, deterministic algos.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from src.utils.core import ROOT, append_jsonl, get_logger, load_config, read_jsonl, run_metadata

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
L = 512
CACHE = ROOT / "data/interim"
NAV = (0, 1, 2, 5, 7, 8, 15)
VTYPES = ("fishing", "cargo", "tanker", "research", "reefer", "bunker", "tug")
FIRMWARE = ("v2.1", "v3.0", "v3.4", "v4.0")
log = get_logger("r2seq")


# ---------------------------------------------------------------- tensors
def _nz(a, fill=0.0):
    a = np.asarray(a, dtype=np.float32)
    return np.where(np.isfinite(a), a, fill).astype(np.float32)


def ping_channels(d: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """d = output of r2_ships.ping_columns (sorted by ship, ts; deduplicated)."""
    sid = d.ship_id.to_numpy()
    g = d.groupby(sid, sort=False)
    t0, t1 = g.ts.transform("min").to_numpy(), g.ts.transform("max").to_numpy()
    dr_med = g.draught.transform("median").to_numpy()
    dim_mode = g.dim_tot.transform(lambda s: s.mode().iat[0]).to_numpy()
    moving = np.isfinite(d.dcog.to_numpy())
    dc = np.radians(np.nan_to_num(d.dcog.to_numpy()))
    ch = {
        "sog": np.clip(d.sog / 10, 0, 3), "log_dt_min": np.log1p(_nz(d.dt) / 60),
        "dcog_sin": np.sin(dc) * moving, "dcog_cos": np.where(moving, np.cos(dc), 1.0), "moving": moving,
        "hd_cog": _nz(d.hd_cog) / 180, "hd_na": d.heading.eq(511), "rot": np.clip(_nz(d.rot_abs) / 128, 0, 1),
        "rot_na": d.rot.eq(-128), "msg18": d.msg_type.eq(18), "msg3": d.msg_type.eq(3), "is_T": d.is_T, "is_A": d.is_A,
        "rssi": (d.rssi + 80) / 20, "shore": np.log1p(d.dist_shore_km.clip(lower=0)) / 5,
        "depth": np.log1p(d.depth_m.abs()) / 8, "night": d.is_night, "draught_dev": (d.draught - dr_med) / 2,
        "draught": d.draught / 20, "wind": d.wind_speed / 20, "wave": d.wave_height / 5,
        "cur": d.current_speed / 3, "cur_align": _nz(d.cur_align),
        "dport_min": np.log1p(d.dport_min) / 6, "dport_anch": np.log1p(d.dport_offshore_anchorage) / 6,
        "dport_fish": np.log1p(d.dport_fishing) / 6, "dport_comm": np.log1p(d.dport_commercial) / 6,
        "dest_align": _nz(d.dest_align), "ddest": np.log1p(_nz(d.ddest_km)) / 7,
        "dest_comm": d.dest_is_commercial, "dest_fish": d.dest_is_fishing, "dest_anch": d.dest_is_offshore_anchorage,
        "in_mpa": d.in_mpa, "fishy": d.fishy, "in_sector": d.sector.notna(), "lic_sector": d.lic_sector,
        "lic_any": d.lic_valid_any, "lic_trawl": d.lic_valid_trawl, "lic_longline": d.lic_valid_longline,
        "lic_seine": d.lic_valid_purse_seine, "impl": np.clip(np.log1p(_nz(d.impl_kn)) / 4, 0, 2),
        "spd_mis": np.clip(_nz(d.spd_mis) / 10, 0, 3), "dim_change": d.dim_tot.to_numpy() != dim_mode,
        "t_frac": (d.ts - t0) / np.maximum(t1 - t0, 1),
    }
    for c in NAV:
        ch[f"nav_{c}"] = d.nav_status.eq(c)
    names = list(ch)
    X = np.stack([_nz(np.asarray(ch[k], dtype=np.float32)) for k in names], axis=1)
    return X, names


def static_vector(F: pd.DataFrame) -> np.ndarray:
    cols = [np.asarray(F.vessel_type.eq(v), np.float32) for v in VTYPES]
    cols += [np.asarray(F.firmware_mode.eq(f), np.float32) for f in FIRMWARE]
    for c, fn in (("length_m", lambda x: np.log1p(x) / 6), ("gross_tonnage", lambda x: np.log1p(x) / 12),
                  ("age", lambda x: x / 50), ("has_imo", lambda x: x), ("owner_fleet", lambda x: np.log1p(x) / 5),
                  ("reg_flag_changes", lambda x: np.log1p(x)), ("reg_name_changes", lambda x: np.log1p(x)),
                  ("pc_n", lambda x: np.log1p(x) / 3), ("pc_nuniq", lambda x: np.log1p(x) / 2),
                  ("lic_n", lambda x: np.log1p(x) / 2), ("lic_n_trawl", lambda x: np.log1p(x) / 2),
                  ("lic_n_longline", lambda x: np.log1p(x) / 2), ("lic_n_purse_seine", lambda x: np.log1p(x) / 2),
                  ("dims_over_len", lambda x: x), ("n_pings", lambda x: np.log1p(x) / 7),
                  ("dur_h", lambda x: np.log1p(x) / 5)):
        cols.append(_nz(fn(F[c].to_numpy(dtype=float))))
    return np.stack(cols, axis=1).astype(np.float32)


def build(splits=("train", "test")):
    """splits may include "unl" (the 25,000 unlabelled Bay of Bengal ships; inputs only, used for self-supervised
    pretraining and pseudo-labels)."""
    from src.features.r2_ships import SPLIT_REGION, load_pings, ping_columns, side_tables
    CACHE.mkdir(parents=True, exist_ok=True)
    T = side_tables()
    for s in splits:
        t0 = time.time()
        d, _ = load_pings(s)
        d = ping_columns(d, SPLIT_REGION[s], T)
        X, names = ping_channels(d)
        sid = d.ship_id.to_numpy()
        starts = np.r_[0, np.where(sid[1:] != sid[:-1])[0] + 1, len(sid)]
        ids = sid[starts[:-1]]
        S = np.zeros((len(ids), L, X.shape[1]), dtype=np.float16)
        lens = np.zeros(len(ids), dtype=np.int32)
        for i in range(len(ids)):
            a, b = starts[i], starts[i + 1]
            idx = np.arange(a, b) if b - a <= L else np.round(np.linspace(a, b - 1, L)).astype(int)
            S[i, :len(idx)] = X[idx]
            lens[i] = len(idx)
        F = pd.read_parquet(ROOT / f"data/processed/r2_{s}_v1.parquet").set_index("id").loc[ids]
        np.savez(CACHE / f"r2_seq_{s}.npz", S=S, lens=lens, ids=np.asarray(ids, dtype=str), static=static_vector(F),
                 channels=np.array(names))
        log.info(f"{s}: {S.shape} seq tensor, {X.shape[1]} channels, static {static_vector(F).shape[1]} "
                 f"({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------- model
def make_model(c_in: int, s_in: int, n_class: int, width: int = 96, dropout: float = 0.1, arch: str = "strided"):
    """arch 'strided' (default): undilated convs + 2x downsampling per stage (512 -> 32 steps); fast with
    cuDNN deterministic kernels. arch 'dilated': dilations 1..16 at full length (12x slower when deterministic)."""
    import torch
    from torch import nn

    if arch == "gru":
        return _gru_net(c_in, s_in, n_class, width)

    class Block(nn.Module):
        def __init__(self, w, dil):
            super().__init__()
            self.conv = nn.Conv1d(w, w, 5, padding=2 * dil, dilation=dil)
            self.norm = nn.GroupNorm(8, w)
            self.drop = nn.Dropout(dropout)

        def forward(self, x, m):
            return (x + self.drop(nn.functional.gelu(self.norm(self.conv(x))))) * m

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(c_in, width, 1)
            dils = (1, 1, 1, 1, 1) if arch == "strided" else (1, 2, 4, 8, 16)
            self.blocks = nn.ModuleList([Block(width, d) for d in dils])
            self.down = arch == "strided"
            self.stat = nn.Sequential(nn.Linear(s_in, 64), nn.GELU())
            self.head = nn.Sequential(nn.Linear(2 * width + 64, 128), nn.GELU(), nn.Dropout(0.2),
                                      nn.Linear(128, n_class))

        def forward(self, x, mask, s):            # x: (B, L, C), mask: (B, L)
            m = mask.unsqueeze(1)
            h = self.inp(x.transpose(1, 2)) * m
            for i, b in enumerate(self.blocks):
                h = b(h, m)
                if self.down and i < len(self.blocks) - 1:
                    h = nn.functional.avg_pool1d(h, 2)
                    m = nn.functional.max_pool1d(m, 2)
                    h = h * m
            mean = h.sum(2) / m.sum(2).clamp(min=1)
            mx = h.masked_fill(m == 0, -1e4).max(2).values
            return self.head(torch.cat([mean, mx, self.stat(s)], 1))

    return Net()


def _gru_net(c_in: int, s_in: int, n_class: int, width: int = 64):
    """Bidirectional GRU over 4x-downsampled pings (512 -> 128 steps), packed by true length so padding is never
    read, masked mean+max pooling of the outputs, plus the static vector."""
    import torch
    from torch import nn

    class GRUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(c_in, width, 1)
            self.gru = nn.GRU(width, width, batch_first=True, bidirectional=True)
            self.stat = nn.Sequential(nn.Linear(s_in, 64), nn.GELU())
            self.head = nn.Sequential(nn.Linear(4 * width + 64, 128), nn.GELU(), nn.Dropout(0.2),
                                      nn.Linear(128, n_class))

        def forward(self, x, mask, s):
            m = mask.unsqueeze(1)
            h = nn.functional.gelu(self.inp(x.transpose(1, 2))) * m
            h = nn.functional.avg_pool1d(h, 4)
            m4 = nn.functional.max_pool1d(m, 4)
            h = h * m4
            lens = m4.squeeze(1).sum(1).clamp(min=1).long().cpu()
            packed = nn.utils.rnn.pack_padded_sequence(h.transpose(1, 2), lens, batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=h.shape[2])
            o = out.transpose(1, 2) * m4
            mean = o.sum(2) / m4.sum(2).clamp(min=1)
            mx = o.masked_fill(m4 == 0, -1e4).max(2).values
            return self.head(torch.cat([mean, mx, self.stat(s)], 1))

    return GRUNet()


def train_predict(S, lens, st, y, tr, va, extra, n_class, seed, epochs, device, bs=128, lr=2e-3,
                  arch="strided", width=96, return_model=False, model_fn=None, loss_fn=None, sample_weight=None):
    """model_fn(c_in, s_in, n_class) overrides make_model; loss_fn(y_train) -> torch loss module overrides the
    default label-smoothed CE (built from TRAINING-fold labels only). return_model also returns (model, predict).
    sample_weight (one per row of S, e.g. 0.5 for pseudo-labelled rows) switches to a weighted label-smoothed CE;
    None keeps the original unweighted path bit-for-bit."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    model = (model_fn(S.shape[2], st.shape[1], n_class) if model_fn else
             make_model(S.shape[2], st.shape[1], n_class, width=width, arch=arch)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(tr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    lossf = loss_fn(y[tr]).to(device) if loss_fn else nn.CrossEntropyLoss(label_smoothing=0.1)
    if sample_weight is not None:
        lossf_none = nn.CrossEntropyLoss(label_smoothing=0.1, reduction="none")
        w_dev = torch.from_numpy(np.asarray(sample_weight, dtype=np.float32)).to(device)
    gen = np.random.default_rng(seed)

    S_dev = torch.from_numpy(S).to(device)               # fp16 on device once; batches indexed there
    lens_dev, st_dev = torch.from_numpy(lens).to(device), torch.from_numpy(st).to(device)
    y_dev = torch.from_numpy(y).to(device)
    ar = torch.arange(S.shape[1], device=device)[None, :]

    def batch(idx):
        it = torch.from_numpy(idx).to(device)
        return S_dev[it].float(), (ar < lens_dev[it][:, None]).float(), st_dev[it]

    model.train()
    for ep in range(epochs):
        perm = tr[gen.permutation(len(tr))]
        for i in range(0, len(perm), bs):
            idx = np.sort(perm[i:i + bs])
            x, m, s = batch(idx)
            it = torch.from_numpy(idx).to(device)
            if sample_weight is None:
                loss = lossf(model(x, m, s), y_dev[it])
            else:
                wb = w_dev[it]
                loss = (lossf_none(model(x, m, s), y_dev[it]) * wb).sum() / wb.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

    model.eval()

    def predict(S_, lens_, st_):
        out = []
        with torch.no_grad():
            for i in range(0, len(S_), 512):
                sl = np.arange(i, min(i + 512, len(S_)))
                x = torch.from_numpy(S_[sl].astype(np.float32)).to(device)
                ar = torch.arange(S_.shape[1], device=device)[None, :]
                mask = (ar < torch.from_numpy(lens_[sl]).to(device)[:, None]).float()
                out.append(torch.softmax(model(x, mask, torch.from_numpy(st_[sl]).to(device)), 1).cpu().numpy())
        return np.concatenate(out)

    pv = predict(S[va], lens[va], st[va])
    out = [predict(*e) for e in extra]
    if return_model:
        return pv, out, model, predict
    del S_dev
    if device == "cuda":
        torch.cuda.empty_cache()
    return pv, out


def cv(exp_id: str, epochs: int = 14, seed: int = 42, base_exp: str = "r2_e001_lgbm_base", arch: str = "strided",
       width: int = 96):
    import torch
    from sklearn.metrics import f1_score
    from src import run_cv
    if any(r["exp_id"] == exp_id for r in read_jsonl(run_cv.REGISTRY)):
        raise SystemExit(f"{exp_id} already in registry")
    base = [r for r in read_jsonl(run_cv.REGISTRY) if r["exp_id"] == base_exp][-1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    tr_z, te_z = np.load(CACHE / "r2_seq_train.npz"), np.load(CACHE / "r2_seq_test.npz")
    S, lens, st, ids = tr_z["S"], tr_z["lens"], tr_z["static"], tr_z["ids"]
    lab = pd.read_parquet(ROOT / "data/processed/r2_train_v1.parquet", columns=["id", "label"]).set_index("id").label
    classes = np.array(base["classes"])
    cmap = {c: i for i, c in enumerate(classes)}
    # rows in the SAME order as the GBDT train frame (the fold file indexes that order)
    order = pd.read_parquet(ROOT / "data/processed/r2_train_v1.parquet", columns=["id"]).id.to_numpy()
    pos = pd.Series(np.arange(len(ids)), index=ids).loc[order].to_numpy()
    S, lens, st = S[pos], lens[pos], st[pos]
    y = lab.loc[order].map(cmap).to_numpy().astype(np.int64)
    te_order = pd.read_parquet(ROOT / "data/processed/r2_test_v1.parquet", columns=["id"]).id.to_numpy()
    tpos = pd.Series(np.arange(len(te_z["ids"])), index=te_z["ids"]).loc[te_order].to_numpy()
    St, lt, stt = te_z["S"][tpos], te_z["lens"][tpos], te_z["static"][tpos]
    folds = pd.read_parquet(ROOT / f"artifacts/oof/folds_{base['fold_key']}.parquet")
    folds = folds[folds.repeat == 0]
    K = len(classes)
    oof, test_sum, fold_scores = np.zeros((len(y), K)), np.zeros((len(St), K)), []
    for k in range(5):
        tr = folds.row_idx[folds.fold != k].to_numpy()
        va = folds.row_idx[folds.fold == k].to_numpy()
        tf = time.time()
        pv, (pt,) = train_predict(S, lens, st, y, tr, va, [(St, lt, stt)], K, seed + k, epochs, device,
                                  arch=arch, width=width)
        oof[va], test_sum = pv, test_sum + pt / 5
        sc = f1_score(y[va], pv.argmax(1), average="macro")
        fold_scores.append({"repeat": 0, "fold": k, "n_val": int(len(va)), "score": float(sc)})
        log.info(f"{exp_id} fold {k}: macro-F1 {sc:.4f} ({time.time() - tf:.0f}s on {device})")
    oof_score = float(f1_score(y, oof.argmax(1), average="macro"))
    pc = [f"p_{i}" for i in range(K)]
    oof_path = ROOT / f"artifacts/oof/{exp_id}.parquet"
    of = pd.concat([pd.DataFrame({"id": order}), pd.DataFrame(oof, columns=pc)], axis=1)
    of["y"] = y
    of.to_parquet(oof_path, index=False)
    te_path = ROOT / f"experiments/predictions/{exp_id}_test.parquet"
    pd.concat([pd.DataFrame({"id": te_order}), pd.DataFrame(test_sum, columns=pc)], axis=1).to_parquet(te_path, index=False)
    fs = np.array([f["score"] for f in fold_scores])
    cfg = dict(base["config"])
    cfg.update({"exp_id": exp_id, "model": {"name": "seqnet", "params": {"epochs": epochs, "L": L, "width": width,
                                                                        "arch": arch, "seed": seed,
                                                                        "lr": 2e-3, "bs": 128, "label_smoothing": 0.1}}})
    rec = {"exp_id": exp_id, "round": "round2", **run_metadata(), "hypothesis":
           "Lever B: dilated 1D-CNN over ordered pings (+ static vector), fixed epochs, same folds as r2_e001",
           "model": "seqnet", "model_params": cfg["model"]["params"], "features": ["seq_v1"],
           "n_features": int(S.shape[2] + st.shape[1]), "validation": base["validation"], "fold_key": base["fold_key"],
           "seeds": [seed + k for k in range(5)], "metric": "f1_macro", "greater_is_better": True,
           "fold_scores": fold_scores, "cv_mean": float(fs.mean()), "cv_std": float(fs.std(ddof=1)),
           "oof_score": oof_score, "holdout_score": None, "classes": [str(c) for c in classes],
           "runtime_s": round(time.time() - t0, 1), "device": device, "torch": torch.__version__, "config": cfg,
           "artifacts": {"oof": str(oof_path.relative_to(ROOT)), "test": str(te_path.relative_to(ROOT))}}
    append_jsonl(run_cv.REGISTRY, rec)
    log.info(f"{exp_id}: OOF macro-F1 {oof_score:.4f} | folds {np.round(fs, 4).tolist()} | {rec['runtime_s']}s on {device}")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "cv"])
    ap.add_argument("exp_id", nargs="?", help="cv: experiment id; build: comma-separated splits (default train,test)")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--arch", default="strided", choices=["strided", "dilated", "gru"])
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.cmd == "build":
        build(tuple(a.exp_id.split(",")) if a.exp_id else ("train", "test"))
    else:
        cv(a.exp_id, a.epochs, a.seed, arch=a.arch, width=a.width)

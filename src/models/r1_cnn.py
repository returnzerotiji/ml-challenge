"""Round 1: 1D CNN on order-tracked spectra (experiment r1_e005+).

Inputs per machine:
  order branch (2 ch, 631 pts): log amplitude spectrum and log squared-envelope spectrum
      (400-1000 Hz band) sampled at orders 0.25..16 (step 0.025) of the machine's own speed
  hz branch (1 ch, 1024 pts):   log amplitude spectrum 0..1023 Hz (hum, ring band fixed in Hz)
  meta (dense): machine_type, sensor_mount, bearing one-hots; standardised rpm, load, power,
      age, temperature; the fitted bearing's fault orders (bpfo, bpfi, 2*bsf, ftf)

Uses the SAME persisted folds as the GBDT runs, writes OOF/test probabilities in the
registry format, so blend.py and submission.make work unchanged.

Usage:
    python -m src.models.r1_cnn <exp_id> [--epochs 40] [--seeds 0] [--smooth 0.05]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.evaluation.metrics import get_metric
from src.run_cv import REGISTRY
from src.utils.core import ROOT, append_jsonl, read_jsonl, run_metadata

RAW = ROOT / "data/raw/round1"
CACHE = ROOT / "data/processed/r1_cnn_inputs.npz"
FOLDS = ROOT / "artifacts/oof/folds_round1_stratified_kfold_k5_r1_s42_h0.0.parquet"
N = 2048
ORD = np.arange(0.25, 16.0001, 0.025)


def _interp_rows(A: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Linear interpolation of each row of A at fractional bin positions pos (n, k)."""
    lo = np.clip(np.floor(pos).astype(int), 0, A.shape[1] - 2)
    fr = np.clip(pos - lo, 0, 1)
    a = np.take_along_axis(A, lo, axis=1)
    b = np.take_along_axis(A, lo + 1, axis=1)
    return a + (b - a) * fr


def spectra(X: np.ndarray, f0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = X.astype(np.float64)
    X = X - X.mean(axis=1, keepdims=True)
    w = np.hanning(N)
    Az = np.abs(np.fft.rfft(X * w, n=N * 8, axis=1)) * 2 / w.sum()            # 0.125 Hz bins
    amp_ord = np.log(_interp_rows(Az, ORD[None, :] * f0[:, None] * 8) + 1e-7)
    S = np.fft.fft(X, axis=1)
    H = np.zeros(N)
    H[400:1001] = 2.0
    env2 = np.abs(np.fft.ifft(S * H[None, :], axis=1)) ** 2
    env2 -= env2.mean(axis=1, keepdims=True)
    Ez = np.abs(np.fft.rfft(env2 * w, n=N * 4, axis=1))                         # 0.25 Hz bins
    Ez /= (np.median(Ez[:, 20:1600], axis=1, keepdims=True) + 1e-12)
    env_ord = np.log(_interp_rows(Ez, ORD[None, :] * f0[:, None] * 4) + 1e-7)
    A = np.abs(np.fft.rfft(X * w, axis=1)) * 2 / w.sum()
    amp_hz = np.log(A[:, :1024] + 1e-7)
    return amp_ord.astype(np.float32), env_ord.astype(np.float32), amp_hz.astype(np.float32)


def build_inputs():
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        return {k: z[k] for k in z.files}
    bear = pd.read_csv(RAW / "bearings.csv").astype({"bearing_model": str})
    out = {}
    metas = {s: pd.read_csv(RAW / f"{s}_machines.csv") for s in ("train", "test")}
    allm = pd.concat(metas.values(), ignore_index=True).astype({"bearing_model": str})
    cats = {c: sorted(allm[c].unique()) for c in ("machine_type", "sensor_mount", "bearing_model")}
    nums = ["rpm", "load_pct", "power_kw", "age_years", "temperature_c"]
    mu, sd = metas["train"][nums].mean(), metas["train"][nums].std()
    for s, meta in metas.items():
        X = np.load(RAW / f"{s}_vibration.npy", allow_pickle=False, mmap_mode="r")
        f0 = meta.rpm.to_numpy(float) / 60
        parts = [spectra(np.asarray(X[i:i + 1000]), f0[i:i + 1000]) for i in range(0, len(meta), 1000)]
        out[f"{s}_ord"] = np.stack([np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])], 1)
        out[f"{s}_hz"] = np.concatenate([p[2] for p in parts])[:, None, :]
        m = meta.astype({"bearing_model": str}).merge(bear, on="bearing_model", how="left")
        dense = [((meta[nums] - mu) / sd).to_numpy()]
        for c, levels in cats.items():
            dense.append((meta[c].astype(str).to_numpy()[:, None] == np.array(levels)[None, :]).astype(float))
        dense.append(np.c_[m.bpfo_order, m.bpfi_order, 2 * m.bsf_order, m.ftf_order] / 5.0)
        out[f"{s}_meta"] = np.concatenate(dense, 1).astype(np.float32)
    np.savez(CACHE, **out)
    return out


def make_model(n_meta: int, n_class: int = 5):
    import torch.nn as nn

    def branch(cin, stride):
        # CPU-sized (Smart App Control blocks CUDA torch on this machine): one conv per block
        layers, c = [nn.Conv1d(cin, 24, 7, stride=stride, padding=3), nn.BatchNorm1d(24), nn.GELU()], 24
        for cout, k in [(32, 5), (48, 5), (64, 3), (96, 3)]:
            layers += [nn.Conv1d(c, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.GELU(), nn.MaxPool1d(2)]
            c = cout
        return nn.Sequential(*layers), c

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.ord, co = branch(2, 1)
            self.hz, ch = branch(1, 2)
            self.meta = nn.Sequential(nn.Linear(n_meta, 64), nn.GELU())
            self.head = nn.Sequential(nn.Linear(2 * co + 2 * ch + 64, 256), nn.GELU(), nn.Dropout(0.3),
                                      nn.Linear(256, n_class))

        def forward(self, xo, xh, xm):
            a, b = self.ord(xo), self.hz(xh)
            import torch
            z = torch.cat([a.mean(-1), a.amax(-1), b.mean(-1), b.amax(-1), self.meta(xm)], 1)
            return self.head(z)
    return Net()


def run(exp_id: str, epochs: int, seeds: list[int], smooth: float, lr: float, bs: int = 256):
    import torch
    import torch.nn.functional as F
    if any(r["exp_id"] == exp_id for r in read_jsonl(REGISTRY)):
        raise SystemExit(f"{exp_id} exists")
    t0 = time.time()
    torch.set_num_threads(6)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = build_inputs()
    tr = pd.read_csv(RAW / "train_machines.csv")
    te = pd.read_csv(RAW / "test_machines.csv")
    classes = sorted(tr.label.unique())
    y = tr.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
    folds = pd.read_parquet(FOLDS)
    folds = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()
    # per-channel standardisation from train
    st = {}
    for k in ("ord", "hz"):
        a = D[f"train_{k}"]
        st[k] = (a.mean(axis=(0, 2), keepdims=True), a.std(axis=(0, 2), keepdims=True) + 1e-6)
    T = lambda s, k: torch.tensor((D[f"{s}_{k}"] - st[k][0]) / st[k][1] if k in st else D[f"{s}_{k}"])
    Xo, Xh, Xm = T("train", "ord"), T("train", "hz"), torch.tensor(D["train_meta"])
    To, Th, Tm = T("test", "ord"), T("test", "hz"), torch.tensor(D["test_meta"])
    Y = torch.tensor(y)
    metric = get_metric("f1_macro")
    oof = np.zeros((len(y), 5))
    test = np.zeros((len(te), 5))
    fold_scores = []

    def predict(model, a, b, c):
        model.eval()
        ps = []
        with torch.no_grad():
            for i in range(0, len(a), 1024):
                ps.append(torch.softmax(model(a[i:i+1024].to(dev), b[i:i+1024].to(dev), c[i:i+1024].to(dev)).float(), 1).cpu().numpy())
        return np.concatenate(ps)

    for k in range(5):
        tri, vai = np.where(folds != k)[0], np.where(folds == k)[0]
        pv = np.zeros((len(vai), 5))
        for s in seeds:
            torch.manual_seed(1000 * s + k)
            np.random.seed(1000 * s + k)
            model = make_model(Xm.shape[1]).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            steps = epochs * int(np.ceil(len(tri) / bs))
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.2)
            for ep in range(epochs):
                model.train()
                perm = torch.tensor(np.random.permutation(tri))
                for i in range(0, len(perm), bs):
                    idx = perm[i:i + bs]
                    xo = Xo[idx].to(dev)
                    # augmentation: small order-axis shift (rpm error +-0.5%) via roll of 0-1 bins + gain jitter
                    if np.random.rand() < 0.5:
                        xo = torch.roll(xo, int(np.random.choice([-1, 1])), dims=-1)
                    logits = model(xo, Xh[idx].to(dev), Xm[idx].to(dev))
                    loss = F.cross_entropy(logits, Y[idx].to(dev), label_smoothing=smooth)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sch.step()
            pv += predict(model, Xo[vai], Xh[vai], Xm[vai]) / len(seeds)
            test += predict(model, To, Th, Tm) / (5 * len(seeds))
        oof[vai] = pv
        sc = metric(y[vai], pv.argmax(1))
        fold_scores.append({"repeat": 0, "fold": k, "n_val": len(vai), "score": sc})
        print(f"  fold {k}: f1_macro={sc:.6f}  ({time.time() - t0:.0f}s)", flush=True)

    oof_score = metric(y, oof.argmax(1))
    fs = np.array([f["score"] for f in fold_scores])
    op = ROOT / f"artifacts/oof/{exp_id}.parquet"
    tp = ROOT / f"experiments/predictions/{exp_id}_test.parquet"
    pd.concat([pd.DataFrame({"id": tr.id}), pd.DataFrame(oof, columns=[f"p_{i}" for i in range(5)])], axis=1).assign(y=y).to_parquet(op, index=False)
    pd.concat([pd.DataFrame({"id": te.id}), pd.DataFrame(test, columns=[f"p_{i}" for i in range(5)])], axis=1).to_parquet(tp, index=False)
    from src.utils.core import load_config
    cfg = load_config("configs/default.yaml", "configs/validation.yaml")
    cfg.update({"exp_id": exp_id})
    cfg["model"] = {"name": "cnn1d", "params": {"epochs": epochs, "seeds": seeds, "label_smoothing": smooth, "lr": lr, "bs": bs}}
    rec = {"exp_id": exp_id, "round": "round1", **run_metadata(),
           "hypothesis": "1D CNN on order-tracked amplitude + envelope spectra and Hz spectrum learns detectors "
                         "beyond hand features; errors partly uncorrelated with GBDTs.",
           "model": "cnn1d", "model_params": cfg["model"]["params"], "features": ["spectra_order_env_hz"],
           "validation": cfg["validation"], "fold_key": "round1_stratified_kfold_k5_r1_s42_h0.0", "seeds": seeds,
           "metric": "f1_macro", "greater_is_better": True, "fold_scores": fold_scores,
           "cv_mean": float(fs.mean()), "cv_std": float(fs.std(ddof=1)), "oof_score": float(oof_score),
           "holdout_score": None, "best_iterations": None, "classes": classes,
           "runtime_s": round(time.time() - t0, 1), "config": cfg,
           "artifacts": {"oof": str(op.relative_to(ROOT)), "test": str(tp.relative_to(ROOT))}}
    append_jsonl(REGISTRY, rec)
    print(f"{exp_id}: OOF f1_macro={oof_score:.6f} folds mean={fs.mean():.6f} std={rec['cv_std']:.6f} {rec['runtime_s']}s on {dev}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    run(a.exp_id, a.epochs, a.seeds, a.smooth, a.lr)


if __name__ == "__main__":
    main()

"""Compare Round 1 experiments on their saved OOF predictions (same folds). Aggregates only.

Usage:  python -m research.modelling.r1_compare_oof <baseline_exp> <exp> [<exp> ...] [--slices]
        --slices adds imbalance->healthy by machine_type and bearing->healthy by dominant envelope fault line.
Prints a markdown block: OOF macro-F1, log loss, per-class F1, targeted error counts, paired per-fold deltas.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

from src.utils.core import ROOT

CL = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
FOLDS = ROOT / "artifacts/oof/folds_round1_stratified_kfold_k5_r1_s42_h0.0.parquet"


def load(exp: str):
    o = pd.read_parquet(ROOT / f"artifacts/oof/{exp}.parquet")
    P = o[[f"p_{i}" for i in range(5)]].to_numpy()
    return o.id.to_numpy(), o.y.to_numpy(), P


def dominant_fault(ids: np.ndarray) -> np.ndarray:
    """Strongest envelope line (bpfo / bpfi / bsf) per row, computed exactly as in r1_slice_diagnosis
    (300-1000 Hz squared envelope, 8x pad, +-2% around nominal rpm-based fault frequencies, median floor 5-400 Hz)."""
    from src.features.r1_vibration import _peak_at
    raw = ROOT / "data/raw/round1"
    meta = pd.read_csv(raw / "train_machines.csv")
    pos = pd.Series(np.arange(len(meta)), index=meta.id).loc[ids].to_numpy()
    m = meta.iloc[pos][["bearing_model", "rpm"]].astype({"bearing_model": str}).merge(
        pd.read_csv(raw / "bearings.csv").astype({"bearing_model": str}), on="bearing_model", how="left")
    X = np.load(raw / "train_vibration.npy", allow_pickle=False, mmap_mode="r")
    N, EP, w = 2048, 8, np.hanning(2048)
    H = np.zeros(N)
    H[300:1001] = 2
    out = np.empty(len(ids), dtype=object)
    for s in range(0, len(ids), 1000):
        sl = slice(s, s + 1000)
        x = np.asarray(X[np.sort(pos[sl])]).astype(np.float64)[np.argsort(np.argsort(pos[sl]))]
        x -= x.mean(1, keepdims=True)
        env2 = np.abs(np.fft.ifft(np.fft.fft(x, axis=1) * H, axis=1)) ** 2
        env2 -= env2.mean(1, keepdims=True)
        E = np.abs(np.fft.rfft(env2 * w, n=N * EP, axis=1))
        ef = np.median(E[:, 5 * EP:400 * EP], axis=1) + 1e-12
        fr = m.rpm.to_numpy()[sl] / 60
        pk = [_peak_at(E, f * fr * EP, rel_tol=0.02, abs_tol=1.5) / ef
              for f in (m.bpfo_order.to_numpy()[sl], m.bpfi_order.to_numpy()[sl], 2 * m.bsf_order.to_numpy()[sl])]
        out[sl] = np.array(["bpfo", "bpfi", "bsf"])[np.nan_to_num(np.log(np.array(pk)), nan=-99).argmax(0)]
    return out


def stats(exp, mount, fo, mtype=None, ftype=None):
    ids, y, P = load(exp)
    p = P.argmax(1)
    mb, bh = mount == "motor_base", mount == "bearing_housing"
    pc = f1_score(y, p, average=None)
    ih, bhh = (y == 2) & (p == 1), (y == 0) & (p == 1)
    sl = {}
    if mtype is not None:
        sl = {f"  imb->healthy {t}": int((ih & (mtype == t)).sum()) for t in ["compressor", "conveyor_motor", "pump", "fan"]}
    if ftype is not None:
        sl |= {f"  bear->healthy {f} (all mounts)": int((bhh & (ftype == f)).sum()) for f in ["bpfo", "bpfi", "bsf"]}
        sl["  bear->healthy bsf on motor_base"] = int((bhh & (ftype == "bsf") & mb).sum())
    return {
        "exp": exp, "oof_f1": f1_score(y, p, average="macro"),
        "logloss": log_loss(y, np.clip(P, 1e-7, 1), labels=range(5)),
        **{f"F1 {c}": pc[i] for i, c in enumerate(CL)},
        "imb->healthy": int(ih.sum()),
        **{k: v for k, v in sl.items() if "imb->" in k},
        "bear->healthy": int(bhh.sum()),
        "  motor_base": int((bhh & mb).sum()),
        "  bearing_housing": int((bhh & bh).sum()),
        **{k: v for k, v in sl.items() if "bear->" in k},
        "healthy->bear": int(((y == 1) & (p == 0)).sum()),
        "healthy->imb": int(((y == 1) & (p == 2)).sum()),
        "total errors": int((y != p).sum()),
        "_fold_f1": np.array([f1_score(y[fo == k], p[fo == k], average="macro") for k in range(5)]),
        "_ok": p == y,
    }


def main(base: str, exps: list[str], slices: bool = False):
    ids, y0, _ = load(base)
    meta = pd.read_csv(ROOT / "data/raw/round1/train_machines.csv").set_index("id").loc[ids]
    mount = meta.sensor_mount.astype(str).to_numpy()
    folds = pd.read_parquet(FOLDS)
    fo = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()
    mtype = ftype = None
    if slices:
        mtype = meta.machine_type.astype(str).to_numpy()
        ftype = np.full(len(ids), None, dtype=object)
        ftype[y0 == 0] = dominant_fault(ids[y0 == 0])
    rows = [stats(e, mount, fo, mtype, ftype) for e in [base, *exps]]
    b = rows[0]
    for r in rows:
        d = r["_fold_f1"] - b["_fold_f1"]
        r["d_oof_f1 vs base"] = r["oof_f1"] - b["oof_f1"]
        r["folds improved"] = f"{int((d > 0).sum())}/5"
        r["mean fold delta"] = d.mean()
        r["fixed / broken rows"] = f"{int((r['_ok'] & ~b['_ok']).sum())} / {int((~r['_ok'] & b['_ok']).sum())}"
    t = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]).set_index("exp").T
    fmt = lambda v: f"{v:.5f}" if isinstance(v, float) else str(v)
    print("| metric | " + " | ".join(t.columns) + " |")
    print("|---|" + "---|" * len(t.columns))
    for k, r in t.iterrows():
        print(f"| {k} | " + " | ".join(fmt(v) for v in r.values) + " |")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--slices"]
    main(args[0], args[1:], slices="--slices" in sys.argv)

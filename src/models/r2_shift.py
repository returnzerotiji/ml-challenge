"""Round 2 domain-shift experiments on the e012 sequence net (src.models.r2_seqnet) with the 25,000 unlabelled Bay
of Bengal ships. Their inputs are used; labels do not exist. Test ships are never pseudo-labelled.

S1  Self-supervised target pretraining. e012's exact backbone (input conv + 5 strided conv blocks) learns masked
    kinematic reconstruction on all 65,000 tracks (25k Arabian Sea train + 25k unlabelled + 15k test, inputs only):
    25% of the 16-ping windows of a track are zeroed and the backbone predicts the window means of 9 kinematic channels
    there. e012's exact recipe (14 epochs, OneCycle 2e-3, label-smoothed CE, seed 42 + fold, same folds) then
    fine-tunes from those weights; only the initialisation differs from r2_e012_seqnet.
S2  Fold-internal pseudo-labels (research/modelling/r2_s2_pseudo.py builds them). The teacher for fold k uses only
    models trained without fold k: `teacher` re-trains e012's fold models (bit-identical to r2_e012_seqnet, checked)
    to score the unlabelled ships. `student` trains e012 on the training folds + the selected ships (weight 0.5).

  python -m src.models.r2_shift export                         v1-ordered, memory-mappable tensors (once)
  python -m src.models.r2_shift pretrain [--epochs 20 --seed 7]  -> artifacts/ssl/e012_backbone_s<seed>.pt
  python -m src.models.r2_shift finetune <exp_id> [--ckpt ...]   -> registry
  python -m src.models.r2_shift teacher                         -> artifacts/semi/teacher_e012.npz
  python -m src.models.r2_shift student <exp_id> <pl.npz> [--ckpt <pretrained backbone>]   -> registry
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from src.models.r2_seqnet import CACHE, L, make_model, train_predict
from src.utils.core import ROOT, append_jsonl, get_logger, read_jsonl, run_metadata

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
log = get_logger("r2shift")
KIN = ("sog", "log_dt_min", "dcog_sin", "dcog_cos", "moving", "rot", "hd_cog", "impl", "spd_mis")
SSL_DIR, SEMI_DIR = ROOT / "artifacts/ssl", ROOT / "artifacts/semi"
BASE_SEQ = "r2_e012_seqnet"


# ---------------------------------------------------------------- data
def export():
    """data/interim/r2_seq_{split}_S.npy (rows in data/processed/r2_{split}_v1 id order, memory-mappable) + meta npz."""
    for split in ("train", "test", "unl"):
        z = np.load(CACHE / f"r2_seq_{split}.npz")
        order = pd.read_parquet(ROOT / f"data/processed/r2_{split}_v1.parquet", columns=["id"]).id.to_numpy()
        pos = pd.Series(np.arange(len(z["ids"])), index=z["ids"]).loc[order].to_numpy()
        S = z["S"]
        out = np.lib.format.open_memmap(CACHE / f"r2_seq_{split}_S.npy", mode="w+", dtype=S.dtype, shape=S.shape)
        for i in range(0, len(pos), 2000):
            out[i:i + 2000] = S[pos[i:i + 2000]]
        out.flush()
        del out, S
        np.savez(CACHE / f"r2_seq_{split}_meta.npz", ids=order.astype(str), lens=z["lens"][pos],
                 static=z["static"][pos], channels=z["channels"])
        log.info(f"exported {split}: {len(pos)} ships")


def load(split):
    m = np.load(CACHE / f"r2_seq_{split}_meta.npz")
    return (np.load(CACHE / f"r2_seq_{split}_S.npy", mmap_mode="r"), m["lens"], m["static"], m["ids"],
            [str(c) for c in m["channels"]])


def labels_and_folds():
    base = [r for r in read_jsonl(ROOT / "experiments/results/registry.jsonl") if r["exp_id"] == BASE_SEQ][-1]
    classes = np.array(base["classes"])
    lab = pd.read_parquet(ROOT / "data/processed/r2_train_v1.parquet", columns=["id", "label"])
    y = lab.label.map({c: i for i, c in enumerate(classes)}).to_numpy().astype(np.int64)
    folds = pd.read_parquet(ROOT / f"artifacts/oof/folds_{base['fold_key']}.parquet")
    folds = folds[folds.repeat == 0]
    return base, classes, y, folds


def _det(seed):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


# ---------------------------------------------------------------- S1: pretraining
def _backbone(net, x, m):
    """Net.forward of r2_seqnet up to the final (B, width, L/16) feature map."""
    from torch import nn
    m = m.unsqueeze(1)
    h = net.inp(x.transpose(1, 2)) * m
    for i, b in enumerate(net.blocks):
        h = b(h, m)
        if net.down and i < len(net.blocks) - 1:
            h = nn.functional.avg_pool1d(h, 2)
            m = nn.functional.max_pool1d(m, 2)
            h = h * m
    return h, m


def pretrain(epochs=20, seed=7, bs=256, lr=1e-3, mask_p=0.25, width=96):
    import torch
    from torch import nn
    _det(seed)
    dev = "cuda"
    parts = [load(s) for s in ("train", "unl", "test")]
    ch = parts[0][4]
    kin = [ch.index(c) for c in KIN]
    n = sum(len(p[0]) for p in parts)
    S_dev = torch.empty((n, L, len(ch)), dtype=torch.float16, device=dev)
    lens = np.concatenate([p[1] for p in parts])
    o = 0
    for S, *_ in parts:                                   # copy in chunks: host RAM stays small
        for i in range(0, len(S), 2000):
            blk = np.ascontiguousarray(S[i:i + 2000])
            S_dev[o + i:o + i + len(blk)] = torch.from_numpy(blk).to(dev)
        o += len(S)
    lens_dev = torch.from_numpy(lens).to(dev)
    ar = torch.arange(L, device=dev)[None, :]
    nw, wl = L // 16, 16

    def windows(x, m):                                    # window means of the kinematic channels over valid pings
        B = x.shape[0]
        xk = x[:, :, kin] * m[..., None]
        num = xk.view(B, nw, wl, len(kin)).sum(2)
        den = m.view(B, nw, wl).sum(2)
        return num / den.clamp(min=1)[..., None], den > 0

    with torch.no_grad():                                 # target scale from a fixed subset (inputs only)
        idx = torch.arange(0, n, 13, device=dev)[:4000]
        x = S_dev[idx].float()
        m = (ar < lens_dev[idx][:, None]).float()
        t, v = windows(x, m)
        t = t[v]
        mu, sd = t.mean(0), t.std(0).clamp(min=1e-3)
    net = make_model(len(ch), parts[0][2].shape[1], 18, width=width).to(dev)
    rec = nn.Conv1d(width, len(kin), 1).to(dev)
    params = list(net.inp.parameters()) + list(net.blocks.parameters()) + list(rec.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    steps = epochs * int(np.ceil(n / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    gen = np.random.default_rng(seed)
    tg = torch.Generator(device=dev).manual_seed(seed)
    net.train()
    t0, hist = time.time(), []
    for ep in range(epochs):
        perm, tot, cnt, base = gen.permutation(n), 0.0, 0.0, 0.0
        for i in range(0, n, bs):
            it = torch.from_numpy(np.sort(perm[i:i + bs])).to(dev)
            x = S_dev[it].float()
            m = (ar < lens_dev[it][:, None]).float()
            tgt, valid = windows(x, m)
            tgt = (tgt - mu) / sd
            wm = (torch.rand(valid.shape, generator=tg, device=dev) < mask_p) & valid
            xin = x * (1.0 - wm.repeat_interleave(wl, 1).float())[..., None]
            h, _ = _backbone(net, xin, m)
            pred = rec(h).transpose(1, 2)
            sel = wm.float()[..., None]
            k = (sel.sum() * len(kin)).clamp(min=1)
            loss = (((pred - tgt) ** 2) * sel).sum() / k
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * float(k)
            base += float(((tgt ** 2) * sel).sum())
            cnt += float(k)
        hist.append(round(tot / cnt, 4))
        log.info(f"pretrain epoch {ep}: masked-window MSE {tot / cnt:.4f} (predicting the mean: {base / cnt:.4f}) "
                 f"{time.time() - t0:.0f}s")
    SSL_DIR.mkdir(parents=True, exist_ok=True)
    path = SSL_DIR / f"e012_backbone_s{seed}.pt"
    state = {k: v.detach().cpu() for k, v in net.state_dict().items() if k.startswith(("inp.", "blocks."))}
    torch.save({"backbone": state, "epochs": epochs, "seed": seed, "mask_p": mask_p, "lr": lr, "bs": bs,
                "kin": KIN, "mse_history": hist, "n_tracks": n}, path)
    log.info(f"saved {path.relative_to(ROOT)} ({time.time() - t0:.0f}s)")
    del S_dev
    torch.cuda.empty_cache()
    return path


def pretrained_model_fn(ckpt):
    import torch
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["backbone"]

    def fn(c_in, s_in, n_class):
        net = make_model(c_in, s_in, n_class)              # same RNG use as e012, so head / stat init match e012
        missing, unexpected = net.load_state_dict(state, strict=False)
        assert not unexpected and all(k.startswith(("stat.", "head.")) for k in missing), (missing, unexpected)
        return net
    return fn


# ---------------------------------------------------------------- shared fold loop
def run_folds(model_fn=None, pl=None, predict_unl=False, seed=42, epochs=14):
    """e012's fold loop (r2_seqnet.cv) on the v1-ordered tensors. pl = dict fold -> (unl row indices, pseudo labels,
    weight): those unlabelled ships join the TRAINING rows of that fold. Returns oof, test, unl (or None), scores."""
    import torch
    from sklearn.metrics import f1_score
    base, classes, y, folds = labels_and_folds()
    S, lens, st, ids, _ = load("train")
    St, lt, stt, tids, _ = load("test")
    Su, lu, stu, uids, _ = load("unl") if (predict_unl or pl) else (None, None, None, None, None)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K = len(classes)
    oof, test, unl, scores = np.zeros((len(y), K)), np.zeros((len(St), K)), None, []
    if predict_unl:
        unl = np.zeros((5, len(Su), K))
    S_mem = np.ascontiguousarray(S) if pl is None else None
    for k in range(5):
        tr = folds.row_idx[folds.fold != k].to_numpy()
        va = folds.row_idx[folds.fold == k].to_numpy()
        extra = [(St, lt, stt)] + ([(Su, lu, stu)] if predict_unl else [])
        tf = time.time()
        if pl is None:
            pv, out = train_predict(S_mem, lens, st, y, tr, va, extra, K, seed + k, epochs, dev, model_fn=model_fn)
        else:
            ui, yl, w = pl[k]
            Sx = np.concatenate([np.asarray(S), np.asarray(Su[np.sort(ui)])])   # unlabelled rows in sorted order
            lx = np.r_[lens, lu[np.sort(ui)]]
            sx = np.concatenate([st, stu[np.sort(ui)]])
            yx = np.r_[y, np.asarray(yl)[np.argsort(ui)]]
            wx = np.r_[np.ones(len(y), np.float32), np.full(len(ui), w, np.float32)]
            trx = np.r_[tr, len(y) + np.arange(len(ui))]
            pv, out = train_predict(Sx, lx, sx, yx, trx, va, extra, K, seed + k, epochs, dev, model_fn=model_fn,
                                    sample_weight=wx)
            del Sx
        oof[va] = pv
        test += out[0] / 5
        if predict_unl:
            unl[k] = out[1]
        scores.append(float(f1_score(y[va], pv.argmax(1), average="macro")))
        log.info(f"fold {k}: macro-F1 {scores[-1]:.4f} ({time.time() - tf:.0f}s)")
    return dict(base=base, classes=classes, y=y, ids=ids, tids=tids, uids=uids, oof=oof, test=test, unl=unl,
                scores=scores)


def register(exp_id, R, hypothesis, params):
    from sklearn.metrics import f1_score
    from src import run_cv
    if any(r["exp_id"] == exp_id for r in read_jsonl(run_cv.REGISTRY)):
        raise SystemExit(f"{exp_id} already in registry")
    base, y, K = R["base"], R["y"], len(R["classes"])
    pc = [f"p_{i}" for i in range(K)]
    oof_path = ROOT / f"artifacts/oof/{exp_id}.parquet"
    of = pd.concat([pd.DataFrame({"id": R["ids"]}), pd.DataFrame(R["oof"], columns=pc)], axis=1)
    of["y"] = y
    of.to_parquet(oof_path, index=False)
    te_path = ROOT / f"experiments/predictions/{exp_id}_test.parquet"
    pd.concat([pd.DataFrame({"id": R["tids"]}), pd.DataFrame(R["test"], columns=pc)], axis=1).to_parquet(te_path,
                                                                                                          index=False)
    fs = np.array(R["scores"])
    cfg = dict(base["config"])
    name = base.get("model", "seqnet")
    cfg.update({"exp_id": exp_id, "model": {"name": name, "params": {**base["model_params"], **params}}})
    rec = {"exp_id": exp_id, "round": "round2", **run_metadata(), "hypothesis": hypothesis, "model": name,
           "model_params": cfg["model"]["params"], "features": base.get("features", ["seq_v1"]),
           "n_features": base["n_features"], "base_exp": base["exp_id"],
           "validation": base["validation"], "fold_key": base["fold_key"], "seeds": [42 + k for k in range(5)],
           "metric": "f1_macro", "greater_is_better": True,
           "fold_scores": [{"repeat": 0, "fold": k, "score": s} for k, s in enumerate(R["scores"])],
           "cv_mean": float(fs.mean()), "cv_std": float(fs.std(ddof=1)),
           "oof_score": float(f1_score(y, R["oof"].argmax(1), average="macro")), "holdout_score": None,
           "classes": [str(c) for c in R["classes"]], "config": cfg,
           "artifacts": {"oof": str(oof_path.relative_to(ROOT)), "test": str(te_path.relative_to(ROOT))}}
    append_jsonl(run_cv.REGISTRY, rec)
    log.info(f"{exp_id}: OOF macro-F1 {rec['oof_score']:.4f} | folds {np.round(fs, 4).tolist()}")
    return rec


def teacher():
    """Re-train e012's fold models (same seeds / data / order) and score the unlabelled ships; the OOF must equal the
    registered r2_e012_seqnet exactly."""
    from src.ensemble.nested_blend_cw import load as load_exp
    R = run_folds(predict_unl=True)
    _, o, t = load_exp(BASE_SEQ)
    pc = [c for c in o.columns if c.startswith("p_")]
    ref = o.set_index("id").loc[R["ids"], pc].to_numpy()
    reft = t.set_index("id").loc[R["tids"], pc].to_numpy()
    d_oof, d_te = float(np.abs(ref - R["oof"]).max()), float(np.abs(reft - R["test"]).max())
    log.info(f"teacher e012 vs registered {BASE_SEQ}: max |diff| OOF {d_oof:.2e}, test {d_te:.2e}")
    SEMI_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(SEMI_DIR / "teacher_e012.npz", unl=R["unl"], uids=R["uids"].astype(str), oof=R["oof"], test=R["test"],
             d_oof=d_oof, d_test=d_te)
    if d_oof > 0 or d_te > 0:
        raise SystemExit("teacher e012 does not reproduce the registered model exactly")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "pretrain", "finetune", "teacher", "student"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    if a.cmd == "export":
        export()
    elif a.cmd == "pretrain":
        pretrain(epochs=a.epochs, seed=a.seed)
    elif a.cmd == "finetune":
        ckpt = a.ckpt or str(SSL_DIR / f"e012_backbone_s{a.seed}.pt")
        R = run_folds(model_fn=pretrained_model_fn(ckpt))
        register(a.args[0], R, "S1: e012 fine-tuned from a backbone pretrained by masked kinematic reconstruction on "
                 "all 65,000 tracks (train + unlabelled + test inputs, no labels); recipe otherwise = r2_e012_seqnet",
                 {"init": os.path.relpath(ckpt, ROOT).replace("\\", "/")})
    elif a.cmd == "teacher":
        teacher()
    else:
        z = np.load(a.args[1], allow_pickle=False)
        pl = {k: (z[f"idx_{k}"], z[f"lab_{k}"], float(z["weight"])) for k in range(5)}
        R = run_folds(pl=pl, model_fn=pretrained_model_fn(a.ckpt) if a.ckpt else None)
        extra = {"pseudo_labels": os.path.relpath(a.args[1], ROOT).replace("\\", "/")}
        if a.ckpt:
            extra["init"] = os.path.relpath(a.ckpt, ROOT).replace("\\", "/")
        register(a.args[0], R, "S2: e012 student on the training folds + class-balanced high-confidence pseudo-labelled "
                 "unlabelled Bay of Bengal ships (fold-internal teacher = submission003's rule without the fold)"
                 + ("; initialised from the S1 pretrained backbone" if a.ckpt else ""), extra)


if __name__ == "__main__":
    main()

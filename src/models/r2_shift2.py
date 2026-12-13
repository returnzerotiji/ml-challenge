"""Round 2 Track B: target-sea pretraining + debiased pseudo-labels for the seqnet2 architectures.

  e025  multi-scale residual CNN (msres) on r2_seq2 without the sea-specific channel groups (as r2_e025_msres_shiftinv)
  g1ce  multi-scale conv stem + self-attention (tcnattn) on r2_seq3 (as r2_e043_t1_g1ce_tcnattn_ce)

Pretraining is src.models.r2_shift's S1 recipe on the architecture's own backbone (everything before pooling and the
head): 25% of the windows that map to one final time step (msres 16 pings, tcnattn 8) are zeroed on all 65,000 tracks
(train + unlabelled + test inputs, no labels) and the window means of 9 kinematic channels are reconstructed. The
tensors are streamed in shuffled contiguous chunks (the 79-channel seq3 set does not fit in GPU memory).
Fine-tuning / students use the architecture's exact recipe (r2_seqnet.train_predict, 14 epochs, CE-LS, seed 42 + fold,
same folds); students add pseudo-labelled unlabelled ships at weight 0.5 (research/modelling/r2_s2_pseudo.py).

  python -m src.models.r2_shift2 export <arch>
  python -m src.models.r2_shift2 pretrain <arch> [--epochs 15 --seed 11]
  python -m src.models.r2_shift2 finetune <arch> <exp_id>
  python -m src.models.r2_shift2 student <arch> <exp_id> <pl.npz> [--unl]
  python -m src.models.r2_shift2 rerun_unl <arch> <registered exp_id> <pl.npz>

--unl / rerun_unl also score the 25,000 unlabelled Bay of Bengal ships with every fold model (fold k's model never saw
fold k's labels) and save oof / test / unl[k] to artifacts/semi/<exp_id>_unl.npz: the inputs of a fold-internal
Round-2 teacher (research/modelling/r2_distill.py). Prediction runs after training, so OOF / test are unchanged.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from src.models import r2_seqnet as base
from src.models.r2_seqnet2 import SEA_SPECIFIC, model_factory
from src.models.r2_shift import KIN, SEMI_DIR, SSL_DIR, register
from src.utils.core import ROOT, get_logger, read_jsonl

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
log = get_logger("r2shift2")
ARCH = {
    "e025": dict(base_exp="r2_e025_msres_shiftinv", model="msres", tensors="r2_seq2",
                 drop=["geography", "environment", "destination", "receiver"], window=16),
    "g1ce": dict(base_exp="r2_e043_t1_g1ce_tcnattn_ce", model="tcnattn", tensors="r2_seq3", drop=[], window=8),
}


def _path(arch, split, what):
    return base.CACHE / f"{ARCH[arch]['tensors']}_{arch}_{split}_{what}"


def export(arch):
    """v1-ordered, channel-subset, memory-mappable copies (same arrays as r2_seqnet2.cv builds in memory)."""
    a = ARCH[arch]
    for split in ("train", "test", "unl"):
        z = np.load(base.CACHE / f"{a['tensors']}_{split}.npz")
        chans = list(z["channels"])
        drop = {c for g in a["drop"] for c in SEA_SPECIFIC[g]} & set(chans)
        keep = np.array([i for i, c in enumerate(chans) if c not in drop])
        order = pd.read_parquet(ROOT / f"data/processed/r2_{split}_v1.parquet", columns=["id"]).id.to_numpy()
        pos = pd.Series(np.arange(len(z["ids"])), index=z["ids"]).loc[order].to_numpy()
        S = z["S"]
        out = np.lib.format.open_memmap(_path(arch, split, "S.npy"), mode="w+", dtype=S.dtype,
                                        shape=(len(pos), S.shape[1], len(keep)))
        for i in range(0, len(pos), 1000):
            out[i:i + 1000] = S[pos[i:i + 1000]][:, :, keep]
        out.flush()
        del out, S
        np.savez(_path(arch, split, "meta.npz"), ids=order.astype(str), lens=z["lens"][pos], static=z["static"][pos],
                 channels=np.array([chans[i] for i in keep]))
        log.info(f"exported {arch} {split}: {len(pos)} ships, {len(keep)} channels")


def load(arch, split):
    m = np.load(_path(arch, split, "meta.npz"))
    return (np.load(_path(arch, split, "S.npy"), mmap_mode="r"), m["lens"], m["static"], m["ids"],
            [str(c) for c in m["channels"]])


def backbone(net, x, m, model):
    """The architecture's forward pass up to (B, width, T_final) before pooling / head."""
    from torch import nn
    m = m.unsqueeze(1)
    h = net.inp(x.transpose(1, 2)) * m
    if model == "msres":
        for i, b in enumerate(net.blocks):
            h = b(h, m)
            if i < len(net.blocks) - 1:
                h = nn.functional.avg_pool1d(h, 2)
                m = nn.functional.max_pool1d(m, 2)
                h = h * m
        return h, m
    for b in net.blocks:                                   # tcnattn
        h = b(h, m)
        h = nn.functional.avg_pool1d(h, 2)
        m = nn.functional.max_pool1d(m, 2)
        h = h * m
    km = m.squeeze(1)
    t = h.transpose(1, 2)
    for a in net.attn:
        t = a(t, km) * km.unsqueeze(-1)
    return t.transpose(1, 2), m


def _prefixes(model):
    return ("inp.", "blocks.") + (("attn.",) if model == "tcnattn" else ())


def pretrain(arch, epochs=15, seed=11, bs=128, lr=1e-3, mask_p=0.25, chunk=4096):
    import torch
    from torch import nn
    from src.models.r2_shift import _det
    a = ARCH[arch]
    _det(seed)
    dev = "cuda"
    parts = [load(arch, s) for s in ("train", "unl", "test")]
    ch = parts[0][4]
    kin = [ch.index(c) for c in KIN]
    wl = a["window"]
    nw = base.L // wl
    chunks = [(p, i) for p in range(3) for i in range(0, len(parts[p][0]), chunk)]
    ar = torch.arange(base.L, device=dev)[None, :]

    def windows(x, m):
        B = x.shape[0]
        num = (x[:, :, kin] * m[..., None]).view(B, nw, wl, len(kin)).sum(2)
        den = m.view(B, nw, wl).sum(2)
        return num / den.clamp(min=1)[..., None], den > 0

    with torch.no_grad():                                   # target scale from a fixed subset of every part
        xs, ms = [], []
        for S, lens, *_ in parts:
            idx = np.arange(0, len(S), 25)[:1500]
            xs.append(torch.from_numpy(np.asarray(S[idx], dtype=np.float32)).to(dev))
            ms.append((ar < torch.from_numpy(lens[idx]).to(dev)[:, None]).float())
        t, v = windows(torch.cat(xs), torch.cat(ms))
        t = t[v]
        mu, sd = t.mean(0), t.std(0).clamp(min=1e-3)
        del xs, ms
    net = model_factory(a["model"], ch)(len(ch), parts[0][2].shape[1], 18).to(dev)
    rec = nn.Conv1d(net.inp.out_channels, len(kin), 1).to(dev)
    params = [p for n, p in net.named_parameters() if n.startswith(_prefixes(a["model"]))] + list(rec.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    n = sum(len(p[0]) for p in parts)
    steps = epochs * sum(int(np.ceil(min(chunk, len(parts[p][0]) - i) / bs)) for p, i in chunks)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    gen = np.random.default_rng(seed)
    tg = torch.Generator(device=dev).manual_seed(seed)
    net.train()
    t0, hist = time.time(), []
    for ep in range(epochs):
        tot = cnt = base_ = 0.0
        for ci in gen.permutation(len(chunks)):
            p, i = chunks[ci]
            S, lens = parts[p][0], parts[p][1]
            j = min(i + chunk, len(S))
            Sc = torch.from_numpy(np.ascontiguousarray(S[i:j])).to(dev)
            lc = torch.from_numpy(lens[i:j]).to(dev)
            perm = gen.permutation(j - i)
            for b in range(0, j - i, bs):
                it = torch.from_numpy(np.sort(perm[b:b + bs])).to(dev)
                x = Sc[it].float()
                m = (ar < lc[it][:, None]).float()
                tgt, valid = windows(x, m)
                tgt = (tgt - mu) / sd
                wm = (torch.rand(valid.shape, generator=tg, device=dev) < mask_p) & valid
                xin = x * (1.0 - wm.repeat_interleave(wl, 1).float())[..., None]
                h, _ = backbone(net, xin, m, a["model"])
                pred = rec(h).transpose(1, 2)
                sel = wm.float()[..., None]
                k = (sel.sum() * len(kin)).clamp(min=1)
                loss = (((pred - tgt) ** 2) * sel).sum() / k
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss) * float(k)
                base_ += float(((tgt ** 2) * sel).sum())
                cnt += float(k)
            del Sc
        hist.append(round(tot / cnt, 4))
        log.info(f"{arch} pretrain epoch {ep}: masked-window MSE {tot / cnt:.4f} (mean predictor {base_ / cnt:.4f}) "
                 f"{time.time() - t0:.0f}s")
    SSL_DIR.mkdir(parents=True, exist_ok=True)
    path = SSL_DIR / f"{arch}_backbone_s{seed}.pt"
    state = {k: v.detach().cpu() for k, v in net.state_dict().items() if k.startswith(_prefixes(a["model"]))}
    torch.save({"backbone": state, "arch": arch, "epochs": epochs, "seed": seed, "mask_p": mask_p, "lr": lr, "bs": bs,
                "window": wl, "kin": KIN, "mse_history": hist, "n_tracks": n}, path)
    log.info(f"saved {path.relative_to(ROOT)} ({time.time() - t0:.0f}s)")
    torch.cuda.empty_cache()
    return path


def model_fn(arch, ckpt=None):
    import torch
    a = ARCH[arch]
    _, _, _, _, ch = load(arch, "train")
    make = model_factory(a["model"], ch)
    if ckpt is None:
        return make
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["backbone"]

    def fn(c_in, s_in, n_class):
        net = make(c_in, s_in, n_class)                   # same RNG use as the original, head init unchanged
        missing, unexpected = net.load_state_dict(state, strict=False)
        assert not unexpected and all(k.startswith(("stat.", "head.")) for k in missing), (missing, unexpected)
        return net
    return fn


def run_folds(arch, fn, pl=None, seed=42, epochs=14, unl_pred=False):
    import torch
    from sklearn.metrics import f1_score
    from src.models.r2_shift import labels_and_folds
    _, classes, y, folds = labels_and_folds()
    brec = [r for r in read_jsonl(ROOT / "experiments/results/registry.jsonl") if r["exp_id"] == ARCH[arch]["base_exp"]][-1]
    S, lens, st, ids, _ = load(arch, "train")
    St, lt, stt, tids, _ = load(arch, "test")
    Su, lu, stu, uids, _ = load(arch, "unl") if (pl or unl_pred) else (None,) * 5
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K = len(classes)
    oof, test, scores = np.zeros((len(y), K)), np.zeros((len(St), K)), []
    unl = np.zeros((5, len(Su), K)) if unl_pred else None
    extra = [(St, lt, stt)] + ([(Su, lu, stu)] if unl_pred else [])
    for k in range(5):
        tr = folds.row_idx[folds.fold != k].to_numpy()
        va = folds.row_idx[folds.fold == k].to_numpy()
        tf = time.time()
        if pl is None:
            pv, (pt, *pu) = base.train_predict(np.asarray(S), lens, st, y, tr, va, extra, K, seed + k, epochs, dev,
                                               model_fn=fn)
        else:
            ui, yl, w = pl[k]
            su = np.sort(ui)
            Sx = np.concatenate([np.asarray(S), np.asarray(Su[su])])
            yx = np.r_[y, np.asarray(yl)[np.argsort(ui)]]
            wx = np.r_[np.ones(len(y), np.float32), np.full(len(ui), w, np.float32)]
            pv, (pt, *pu) = base.train_predict(Sx, np.r_[lens, lu[su]], np.concatenate([st, stu[su]]), yx,
                                               np.r_[tr, len(y) + np.arange(len(ui))], va, extra, K, seed + k,
                                               epochs, dev, model_fn=fn, sample_weight=wx)
            del Sx
        oof[va], test = pv, test + pt / 5
        if unl_pred:
            unl[k] = pu[0]
        scores.append(float(f1_score(y[va], pv.argmax(1), average="macro")))
        log.info(f"{arch} fold {k}: macro-F1 {scores[-1]:.4f} ({time.time() - tf:.0f}s)")
        torch.cuda.empty_cache()
    return dict(base=brec, classes=classes, y=y, ids=ids, tids=tids, oof=oof, test=test, scores=scores, unl=unl,
                uids=uids)


def save_unl(exp_id, R):
    path = SEMI_DIR / f"{exp_id}_unl.npz"
    np.savez(path, oof=R["oof"], test=R["test"], unl=R["unl"], ids=np.asarray(R["ids"]).astype(str),
             tids=np.asarray(R["tids"]).astype(str), uids=np.asarray(R["uids"]).astype(str), y=R["y"],
             scores=np.array(R["scores"]))
    log.info(f"saved {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "pretrain", "finetune", "student", "rerun_unl"])
    ap.add_argument("arch", choices=list(ARCH))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--unl", action="store_true")
    a = ap.parse_args()
    ckpt = SSL_DIR / f"{a.arch}_backbone_s{a.seed}.pt"
    rel = lambda p: os.path.relpath(p, ROOT).replace("\\", "/")
    if a.cmd == "export":
        export(a.arch)
    elif a.cmd == "pretrain":
        pretrain(a.arch, epochs=a.epochs, seed=a.seed)
    elif a.cmd == "finetune":
        R = run_folds(a.arch, model_fn(a.arch, ckpt))
        register(a.args[0], R, f"Track B: {ARCH[a.arch]['base_exp']} fine-tuned from a backbone pretrained by masked "
                 "kinematic reconstruction on all 65,000 tracks (inputs only); recipe otherwise unchanged",
                 {"init": rel(ckpt)})
    elif a.cmd == "rerun_unl":                          # re-train a registered student, keep its unlabelled scores
        z = np.load(a.args[1], allow_pickle=False)
        pl = {k: (z[f"idx_{k}"], z[f"lab_{k}"], float(z["weight"])) for k in range(5)}
        R = run_folds(a.arch, model_fn(a.arch, ckpt), pl=pl, unl_pred=True)
        rec = [r for r in read_jsonl(ROOT / "experiments/results/registry.jsonl") if r["exp_id"] == a.args[0]][-1]
        o = pd.read_parquet(ROOT / rec["artifacts"]["oof"])
        pc = [c for c in o.columns if c.startswith("p_")]
        d = float(np.abs(o.set_index("id").loc[np.asarray(R["ids"]).astype(str), pc].to_numpy() - R["oof"]).max())
        log.info(f"rerun of {a.args[0]}: max |OOF diff| vs registered {d:.2e}")
        save_unl(a.args[0], dict(R, d_oof=d))
    else:
        z = np.load(a.args[1], allow_pickle=False)
        pl = {k: (z[f"idx_{k}"], z[f"lab_{k}"], float(z["weight"])) for k in range(5)}
        R = run_folds(a.arch, model_fn(a.arch, ckpt), pl=pl, unl_pred=a.unl)
        if a.unl:
            save_unl(a.args[0], R)
        register(a.args[0], R, f"Track B: {ARCH[a.arch]['base_exp']} from the pretrained backbone + debiased "
                 f"pseudo-labelled unlabelled ships ({z['rule']})", {"init": rel(ckpt), "pseudo_labels": rel(a.args[1])})


if __name__ == "__main__":
    main()

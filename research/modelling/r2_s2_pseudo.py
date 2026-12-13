"""Round 2 S2: class-balanced Bay of Bengal pseudo-labels with a FOLD-INTERNAL teacher (submission003's rule).

For outer fold k the teacher is submission003's architecture fitted without fold k: e001 and e012 fold-k models
(trained on the other four folds; re-derived bit-exactly), blend weight alpha_k and 18 class weights w_k chosen on the
other folds' OOF rows (the nested procedure that scored submission003, re-derived exactly). It scores the 25,000
unlabelled Bay of Bengal ships (never test rows). Per class the most confident ships with posterior >= TAU are kept,
at most CAP per class (class-balanced). Students (e001 LightGBM here, e012 in src.models.r2_shift) train on the four
folds + those ships at weight WEIGHT and are scored on fold k as usual.

  python -m research.modelling.r2_s2_pseudo teacher_e001        -> artifacts/semi/teacher_e001.npz (OOF checked)
  python -m research.modelling.r2_s2_pseudo select              -> artifacts/semi/pl_s2.npz (needs both teachers)
  python -m research.modelling.r2_s2_pseudo select [a|b]             -> artifacts/semi/pl_s2[b].npz
  python -m research.modelling.r2_s2_pseudo student_e001 <exp_id> <pl.npz>   -> registry
  python -m research.modelling.r2_s2_pseudo repro_e001 <exp_id> <pl.npz>     re-train, compare with the registry
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import copy
import json
import sys
import time

import numpy as np
import pandas as pd

from src import run_cv
from src.data.io import categorical_columns, feature_columns, load_round, prepare_frames
from src.ensemble.fastcw import fit_w_fast
from src.ensemble.nested_blend_cw import ALPHAS, fast_f1, load
from src.models.zoo import _lgbm, align_unlabelled, fit_predict
from src.utils.core import ROOT, append_jsonl, load_config, read_jsonl, run_metadata

SEMI = ROOT / "artifacts/semi"
CFG = "experiments/configs/r2_e001_lgbm_base.yaml"
TAU, CAP, WEIGHT = 0.6, 250, 0.5          # S2a, declared before any student was trained
FRAC = 0.2                                # S2b (declared after seeing S2a's lopsided pick, before any student):
                                          # top FRAC of each predicted class, at most CAP per class
# S2c (declared after the S2b blends flooded research_survey): as S2b, but the teacher posterior is the calibrated
# blend WITHOUT the class weights (the multipliers are a macro-F1 decision step, not calibration)
# S2d (user, 11 Dec 23:30): as S2b, but the teacher's research_survey column is scaled down until research_survey is
# at most RESEARCH_CAP of the teacher's argmax labels on the unlabelled ships (debiased teacher)
RESEARCH_CAP = 0.08
# S2e (11 Dec ~23:55, after the S2d student still flooded research_survey): S2d without any research_survey labels
SUB3, E001, E012 = "r2_e014_blend_seq_cw", "r2_e001_lgbm_base", "r2_e012_seqnet"


def frames():
    """e001's exact frames (src.run_cv) + the unlabelled frame with the training vocabulary."""
    cfg = load_config(CFG)
    train, test, _ = load_round(cfg)
    d = cfg["data"]
    train = train[train[d["train_target_col"]].notna()].reset_index(drop=True)
    y, classes = run_cv.encode_target(train[d["train_target_col"]], "multiclass")
    cols = feature_columns(train, test, cfg)
    cat_cols = categorical_columns(train, cols, cfg)
    X, Xt = prepare_frames(train, test, cols, cat_cols)
    U = pd.read_parquet(ROOT / "data/processed/r2_unl_v1.parquet")
    Xu = align_unlabelled(U, X)
    rec = [r for r in read_jsonl(run_cv.REGISTRY) if r["exp_id"] == E001][-1]
    folds = pd.read_parquet(ROOT / f"artifacts/oof/folds_{rec['fold_key']}.parquet")
    folds = folds[folds.repeat == 0]
    return cfg, rec, X, y.to_numpy(), Xt, Xu, train[d["id_col"]].to_numpy(), test[d["id_col"]].to_numpy(), \
        U["id"].to_numpy(), folds, cat_cols, classes


def teacher_e001():
    cfg, rec, X, y, Xt, Xu, ids, tids, uids, folds, cat_cols, classes = frames()
    m = cfg["model"]
    oof, test, unl = np.zeros((len(y), 18)), np.zeros((len(Xt), 18)), np.zeros((5, len(Xu), 18))
    for k in range(5):
        tr = folds.row_idx[folds.fold != k].to_numpy()
        va = folds.row_idx[folds.fold == k].to_numpy()
        t0 = time.time()
        pv, (pt, pu), _ = fit_predict(m["name"], "multiclass", m.get("params"), 18, cfg["seed"],
                                      m.get("num_boost_round", 5000), m.get("early_stopping_rounds", 200), cat_cols,
                                      X.iloc[tr], y[tr], X.iloc[va], y[va], [Xt, Xu])
        oof[va], test, unl[k] = pv, test + pt / 5, pu
        print(f"teacher e001 fold {k}: macro-F1 {fast_f1(y[va], pv.argmax(1), 18):.4f} ({time.time() - t0:.0f}s)",
              flush=True)
    _, o, t = load(E001)
    pc = [c for c in o.columns if c.startswith("p_")]
    d_oof = float(np.abs(o.set_index("id").loc[ids, pc].to_numpy() - oof).max())
    d_te = float(np.abs(t.set_index("id").loc[tids, pc].to_numpy() - test).max())
    print(f"teacher e001 vs registered {E001}: max |diff| OOF {d_oof:.2e}, test {d_te:.2e}", flush=True)
    SEMI.mkdir(parents=True, exist_ok=True)
    np.savez(SEMI / "teacher_e001.npz", unl=unl, uids=uids.astype(str), oof=oof, test=test, d_oof=d_oof, d_test=d_te)
    if d_oof > 1e-12 or d_te > 1e-12:
        raise SystemExit("teacher e001 does not reproduce the registered model")


def sub3_rules():
    """submission003's nested rule per outer fold (alpha_k, w_k), re-derived from the registered OOF; the nested
    score must equal the registered one exactly."""
    _, oa, _ = load(E001)
    _, ob, _ = load(E012)
    pc = [c for c in oa.columns if c.startswith("p_")]
    ob = ob.set_index("id").loc[oa["id"]].reset_index()
    PA, PB, y = oa[pc].to_numpy(), ob[pc].to_numpy(), oa.y.to_numpy()
    rec = [r for r in read_jsonl(run_cv.REGISTRY) if r["exp_id"] == SUB3][-1]
    folds = pd.read_parquet(ROOT / f"artifacts/oof/folds_{rec['fold_key']}.parquet")
    fo = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()
    rules, pred = {}, np.zeros(len(y), dtype=int)
    for k in range(5):
        tr, va = fo != k, fo == k
        best = (-1.0, None, None)
        for a in ALPHAS:
            w, s = fit_w_fast((1 - a) * PA[tr] + a * PB[tr], y[tr], 18)
            if s > best[0] + 1e-12:
                best = (s, a, w)
        _, a, w = best
        rules[k] = (float(a), w)
        pred[va] = (((1 - a) * PA[va] + a * PB[va]) * w).argmax(1)
    score = fast_f1(y, pred, 18)
    if abs(score - rec["nested_score"]) > 1e-12:
        raise SystemExit(f"submission003 rule re-derivation mismatch {score} vs {rec['nested_score']}")
    return rules, score


def class_balanced(Q, tau, cap):
    """Rows whose top posterior >= tau, per predicted class at most `cap` (most confident first, stable order).
    Returns (row indices, their pseudo-labels)."""
    lab, conf = Q.argmax(1), Q.max(1)
    idx = []
    for c in range(Q.shape[1]):
        cand = np.where((lab == c) & (conf >= tau))[0]
        idx.append(cand[np.argsort(-conf[cand], kind="stable")[:cap]])
    idx = np.concatenate(idx)
    return idx, lab[idx]


def class_topk(Q, frac, cap):
    """Class-balanced without an absolute threshold: per predicted class the most confident ceil(frac * n_c) rows,
    at most `cap` (stable order). Returns (row indices, their pseudo-labels)."""
    lab, conf = Q.argmax(1), Q.max(1)
    idx = []
    for c in range(Q.shape[1]):
        cand = np.where(lab == c)[0]
        n = min(cap, int(np.ceil(frac * len(cand))))
        idx.append(cand[np.argsort(-conf[cand], kind="stable")[:n]])
    idx = np.concatenate(idx)
    return idx, lab[idx]


def select(variant="a"):
    t1, t2 = np.load(SEMI / "teacher_e001.npz"), np.load(SEMI / "teacher_e012.npz")
    uids = t1["uids"]
    u2 = pd.Series(np.arange(len(t2["uids"])), index=t2["uids"]).loc[uids].to_numpy()
    rules, score = sub3_rules()
    print(f"submission003 nested rule re-derived exactly ({score:.6f})")
    out, summary = {"weight": WEIGHT, "tau": TAU, "cap": CAP, "uids": uids}, {}
    for k in range(5):
        a, w = rules[k]
        M = ((1 - a) * t1["unl"][k] + a * t2["unl"][k][u2]) * (w if variant in ("a", "b", "d", "e") else 1.0)
        if variant in ("d", "e"):
            r, f = 13, 1.0                                   # research_survey column index in the class order
            while (M.argmax(1) == r).mean() > RESEARCH_CAP:
                f *= 0.95
                M[:, r] *= 0.95
            summary.setdefault("research_factor", {})[k] = round(f, 4)
        Q = M / M.sum(1, keepdims=True)
        idx, lab = class_balanced(Q, TAU, CAP) if variant == "a" else class_topk(Q, FRAC, CAP)
        if variant == "e":
            keep = lab != 13                                 # no research_survey pseudo-labels
            idx, lab = idx[keep], lab[keep]
        if variant in ("d", "e"):
            summary.setdefault("research_share", {})[k] = round(float((Q.argmax(1) == 13).mean()), 4)
        conf = Q.max(1)
        out[f"idx_{k}"], out[f"lab_{k}"] = idx, lab
        summary[k] = {"alpha": a, "n": int(len(idx)), "per_class": np.bincount(lab, minlength=18).tolist(),
                      "conf_median_all": float(np.median(conf)), "share_conf_ge_tau": float((conf >= TAU).mean())}
        print(f"fold {k}: alpha {a}, {len(idx)} pseudo-labels, per class {summary[k]['per_class']}, "
              f"{summary[k]['share_conf_ge_tau'] * 100:.1f}% of unlabelled ships >= {TAU}", flush=True)
    tag = "" if variant == "a" else variant
    out["rule"] = {"a": f"tau {TAU} cap {CAP}", "b": f"top {FRAC} per class, cap {CAP}",
                   "c": f"no class weights; top {FRAC} per class, cap {CAP}",
                   "d": f"research_survey <= {RESEARCH_CAP:.0%} of teacher labels; top {FRAC} per class, cap {CAP}",
                   "e": f"as d, without research_survey pseudo-labels"}[variant]
    np.savez(SEMI / f"pl_s2{tag}.npz", **out)
    (SEMI / f"pl_s2{tag}.json").write_text(json.dumps(summary, indent=1))


def student_e001(exp_id, pl_path=SEMI / "pl_s2.npz", repro=False):
    """Train (or, with repro=True, re-train without registering and compare with the registered predictions)."""
    if not repro and any(r["exp_id"] == exp_id for r in read_jsonl(run_cv.REGISTRY)):
        raise SystemExit(f"{exp_id} already in registry")
    cfg, rec, X, y, Xt, Xu, ids, tids, uids, folds, cat_cols, classes = frames()
    z = np.load(pl_path)
    upos = pd.Series(np.arange(len(uids)), index=uids.astype(str)).loc[z["uids"]].to_numpy()
    m = cfg["model"]
    p = dict(m.get("params") or {})
    oof, test, scores, t0 = np.zeros((len(y), 18)), np.zeros((len(Xt), 18)), [], time.time()
    for k in range(5):
        tr = folds.row_idx[folds.fold != k].to_numpy()
        va = folds.row_idx[folds.fold == k].to_numpy()
        ui, yl = upos[z[f"idx_{k}"]], z[f"lab_{k}"]
        Xs = pd.concat([X.iloc[tr], Xu.iloc[ui]], ignore_index=True)
        ys = np.r_[y[tr], yl]
        ws = np.r_[np.ones(len(tr)), np.full(len(ui), float(z["weight"]))]
        pv, (pt,), _ = _lgbm("multiclass", p, 18, cfg["seed"], m.get("num_boost_round", 5000),
                             m.get("early_stopping_rounds", 200), cat_cols, Xs, ys, X.iloc[va], y[va], [Xt], weight=ws)
        oof[va], test = pv, test + pt / 5
        scores.append(fast_f1(y[va], pv.argmax(1), 18))
        print(f"student e001 fold {k}: {len(ui)} pseudo rows, macro-F1 {scores[-1]:.4f}", flush=True)
    pc = [f"p_{i}" for i in range(18)]
    if repro:
        _, o, t = load(exp_id)
        d_oof = float(np.abs(o.set_index("id").loc[ids, pc].to_numpy() - oof).max())
        d_te = float(np.abs(t.set_index("id").loc[tids, pc].to_numpy() - test).max())
        print(f"REPRO_MODEL|{exp_id}|max |diff| OOF {d_oof:.2e}, test {d_te:.2e}|"
              f"{'PASS' if d_oof == 0 and d_te == 0 else 'FAIL'}")
        np.savez(SEMI / f"repro_{exp_id}.npz", oof=oof, test=test, ids=ids.astype(str), tids=tids.astype(str))
        return
    oof_path = ROOT / f"artifacts/oof/{exp_id}.parquet"
    of = pd.concat([pd.DataFrame({"id": ids}), pd.DataFrame(oof, columns=pc)], axis=1)
    of["y"] = y
    of.to_parquet(oof_path, index=False)
    te_path = ROOT / f"experiments/predictions/{exp_id}_test.parquet"
    pd.concat([pd.DataFrame({"id": tids}), pd.DataFrame(test, columns=pc)], axis=1).to_parquet(te_path, index=False)
    fs = np.array(scores)
    c = copy.deepcopy(cfg)
    c["exp_id"] = exp_id
    r = {"exp_id": exp_id, "round": "round2", **run_metadata(), "hypothesis": "S2: e001 student on the training folds + "
         "class-balanced high-confidence pseudo-labelled unlabelled Bay of Bengal ships (fold-internal teacher = "
         f"submission003's rule without the fold; {z['rule']}, weight {float(z['weight'])})",
         "model": "lgbm", "model_params": p, "features": [], "n_features": int(X.shape[1]), "validation": rec["validation"],
         "fold_key": rec["fold_key"], "seeds": [cfg["seed"]], "metric": "f1_macro", "greater_is_better": True,
         "fold_scores": [{"repeat": 0, "fold": k, "score": float(s)} for k, s in enumerate(scores)],
         "cv_mean": float(fs.mean()), "cv_std": float(fs.std(ddof=1)), "oof_score": fast_f1(y, oof.argmax(1), 18),
         "holdout_score": None, "classes": rec["classes"], "runtime_s": round(time.time() - t0, 1), "config": c,
         "pseudo_labels": os.path.relpath(pl_path, ROOT).replace("\\", "/"),
         "artifacts": {"oof": str(oof_path.relative_to(ROOT)), "test": str(te_path.relative_to(ROOT))}}
    append_jsonl(run_cv.REGISTRY, r)
    print(f"{exp_id}: OOF macro-F1 {r['oof_score']:.4f} | folds {np.round(fs, 4).tolist()}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "teacher_e001":
        teacher_e001()
    elif cmd == "select":
        select(sys.argv[2] if len(sys.argv) > 2 else "a")
    elif cmd in ("student_e001", "repro_e001"):
        student_e001(sys.argv[2], ROOT / sys.argv[3] if len(sys.argv) > 3 else SEMI / "pl_s2.npz",
                     repro=cmd == "repro_e001")
    else:
        raise SystemExit(__doc__)

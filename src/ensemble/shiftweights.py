"""Lever D: class weights fitted for the TARGET sea's class mix (label-shift calibration).

1. Re-create the source experiment's fold models exactly (same config, folds, seed) and score the test AND
   unlabelled target-domain rows; the test average must equal the saved test predictions (identity check).
2. Estimate the target class prior with EM for label shift (Saerens, Latinne & Decaestecker 2002) on all
   target rows (test + unlabelled), using only model probabilities (no labels). Also estimated on test-only
   and unlabelled-only as a stability check. Prior floored at PRIOR_FLOOR, then renormalised.
3. Fit per-class multipliers that maximise macro-F1 on the source OOF rows re-weighted by
   pi_target(y) / pi_source(y), i.e. macro-F1 under the target class mix. Nested (fold-wise) diagnostics are
   reported; the test rule uses weights fitted on all OOF rows.
4. Distribution gate: no class may exceed `max_share` of test predictions; otherwise KILLED, nothing written.

Usage:  python -m src.ensemble.shiftweights <new_id> <source_exp_id> --compare r2_e003_e001_cw [--max-share 0.20]
On PASS a registry record is written (then build with src.submission.make <new_id>).
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src import run_cv
from src.data.io import categorical_columns, feature_columns, load_round, prepare_frames
from src.ensemble.classweights import fit_weights
from src.evaluation.decisions import record_decision
from src.models.zoo import align_unlabelled, fit_predict
from src.utils import core
from src.validation.splits import train_idx_for

PRIOR_FLOOR = 0.002


def em_prior(P: np.ndarray, pi_s: np.ndarray, tol: float = 1e-10, max_iter: int = 5000):
    pi = pi_s.copy()
    for it in range(1, max_iter + 1):
        Q = P * (pi / pi_s)
        Q /= Q.sum(1, keepdims=True)
        new = Q.mean(0)
        if np.abs(new - pi).max() < tol:
            return new, it
        pi = new
    return pi, max_iter


def target_probs(rec: dict, unl_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Average fold-model probabilities on (test, unlabelled), refit exactly as in run_cv."""
    cache = core.ROOT / f"experiments/predictions/{rec['exp_id']}_unl.parquet"
    te_saved = pd.read_parquet(core.ROOT / rec["artifacts"]["test"])
    pc = [c for c in te_saved.columns if c.startswith("p_")]
    if cache.exists():
        return te_saved[pc].to_numpy(), pd.read_parquet(cache)[pc].to_numpy()
    cfg = rec["config"]
    d, m, v = cfg["data"], cfg["model"], cfg["validation"]
    train, test, _ = load_round(cfg)
    train = train[train[d["train_target_col"]].notna()].reset_index(drop=True)
    y, classes = run_cv.encode_target(train[d["train_target_col"]], "multiclass")
    cols = feature_columns(train, test, cfg)
    cat = categorical_columns(train, cols, cfg)
    X, Xt = prepare_frames(train, test, cols, cat)
    Xu = align_unlabelled(pd.read_parquet(core.ROOT / unl_path), X)
    folds = pd.read_parquet(core.ROOT / f"artifacts/oof/folds_{rec['fold_key']}.parquet")
    seeds = cfg.get("seeds") or [cfg["seed"]]
    St, Su, n = np.zeros((len(Xt), len(classes))), np.zeros((len(Xu), len(classes))), 0
    for k in range(v["n_splits"]):
        tr, va = train_idx_for(folds, 0, k, v["scheme"])
        for s in seeds:
            _, (pt, pu), _ = fit_predict(m["name"], "multiclass", m.get("params"), len(classes), s,
                                         m.get("num_boost_round", 5000), m.get("early_stopping_rounds", 200), cat,
                                         X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va], [Xt, Xu])
            St += pt
            Su += pu
            n += 1
    St, Su = St / n, Su / n
    diff = np.abs(St - te_saved[pc].to_numpy()).max()
    print(f"identity check: refit fold models reproduce saved test probabilities, max |diff| = {diff:.2e}")
    if diff > 1e-6:
        raise SystemExit("refit does not reproduce the source experiment; aborting")
    pd.concat([pd.DataFrame({"id": pd.read_parquet(core.ROOT / unl_path, columns=["id"]).id}),
               pd.DataFrame(Su, columns=pc)], axis=1).to_parquet(cache, index=False)
    return St, Su


def run(new_id: str, src_id: str, compare: str, max_share: float = 0.20,
        unl_path: str = "data/processed/r2_unl_v1.parquet") -> dict | None:
    reg = core.read_jsonl(run_cv.REGISTRY)
    if any(r["exp_id"] == new_id for r in reg):
        raise SystemExit(f"{new_id} already in registry")
    rec = [r for r in reg if r["exp_id"] == src_id][-1]
    cmp_rec = [r for r in reg if r["exp_id"] == compare][-1]
    classes = np.array(rec["classes"])
    K = len(classes)
    oof = pd.read_parquet(core.ROOT / rec["artifacts"]["oof"])
    pc = [c for c in oof.columns if c.startswith("p_")]
    P, y = oof[pc].to_numpy(), oof["y"].to_numpy()
    pi_s = np.bincount(y, minlength=K) / len(y)

    Pt, Pu = target_probs(rec, unl_path)
    pi_all, it = em_prior(np.r_[Pt, Pu], pi_s)
    pi_te, _ = em_prior(Pt, pi_s)
    pi_un, _ = em_prior(Pu, pi_s)
    pi_t = np.maximum(pi_all, PRIOR_FLOOR)
    pi_t /= pi_t.sum()
    pri = pd.DataFrame({"AS_train_%": pi_s * 100, "BB_EM_all_%": pi_all * 100, "BB_EM_test_%": pi_te * 100,
                        "BB_EM_unl_%": pi_un * 100, "BB_used_%": pi_t * 100,
                        "BB_mean_prob_%": np.r_[Pt, Pu].mean(0) * 100}, index=classes)
    print(f"EM converged in {it} iterations on {len(Pt) + len(Pu):,} Bay of Bengal ships")
    print(pri.round(2).sort_values("AS_train_%", ascending=False).to_string())
    print(f"stability: max |EM_test - EM_unl| = {np.abs(pi_te - pi_un).max() * 100:.2f} pp")

    sw = (pi_t / pi_s)[y]                      # OOF rows re-weighted to the target class mix
    folds = pd.read_parquet(core.ROOT / f"artifacts/oof/folds_{rec['fold_key']}.parquet")
    fold_of = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()
    nested = np.zeros_like(P)
    fold_scores = []
    for k in sorted(set(fold_of)):
        tr, va = fold_of != k, fold_of == k
        w = fit_weights(P[tr], y[tr], sample_weight=sw[tr])
        nested[va] = P[va] * w
        fold_scores.append({"repeat": 0, "fold": int(k), "n_val": int(va.sum()),
                            "score": float(f1_score(y[va], nested[va].argmax(1), average="macro"))})
    w_all = fit_weights(P, y, sample_weight=sw)
    nested_as = float(f1_score(y, nested.argmax(1), average="macro"))
    nested_bb = float(f1_score(y, nested.argmax(1), average="macro", sample_weight=sw))
    c_oof = pd.read_parquet(core.ROOT / cmp_rec["artifacts"]["oof"])
    c_pred = c_oof[pc].to_numpy().argmax(1)
    cmp_as = float(f1_score(y, c_pred, average="macro"))
    cmp_bb = float(f1_score(y, c_pred, average="macro", sample_weight=sw))
    print(f"\nnested macro-F1 on Arabian Sea OOF: {nested_as:.4f} (unweighted) | under BB class mix: {nested_bb:.4f}")
    print(f"{compare} for comparison:           {cmp_as:.4f} (unweighted) | under BB class mix: {cmp_bb:.4f}")

    test_new = Pt * w_all
    te_cmp = pd.read_parquet(core.ROOT / cmp_rec["artifacts"]["test"])[pc].to_numpy()
    shares = pd.DataFrame({"before_%": pd.Series(classes[te_cmp.argmax(1)]).value_counts(normalize=True) * 100,
                           "after_%": pd.Series(classes[test_new.argmax(1)]).value_counts(normalize=True) * 100}
                          ).reindex(classes).fillna(0)
    shares["BB_used_prior_%"] = pi_t * 100
    shares["weight"] = np.round(w_all, 3)
    print(f"\ntest class shares, before ({compare}) vs after:")
    print(shares.round(2).sort_values("after_%", ascending=False).to_string())
    top_c, top_s = shares["after_%"].idxmax(), shares["after_%"].max() / 100
    if top_s > max_share:
        why = f"distribution gate FAILED: {top_c} = {top_s:.1%} of test predictions > {max_share:.0%}"
        print("KILLED:", why)
        record_decision(new_id, "KILLED", why, rec["round"], source=src_id)
        return None
    print(f"distribution gate PASS: max class {top_c} = {top_s:.1%} <= {max_share:.0%}")

    norm = lambda M: M / M.sum(1, keepdims=True)
    id_col = rec["config"]["data"]["id_col"]
    of = pd.concat([oof[[id_col]], pd.DataFrame(norm(nested), columns=pc)], axis=1)
    of["y"] = y
    oof_path = core.ROOT / f"artifacts/oof/{new_id}.parquet"
    of.to_parquet(oof_path, index=False)
    te = pd.read_parquet(core.ROOT / rec["artifacts"]["test"])
    te[pc] = norm(test_new)
    te_path = core.ROOT / f"experiments/predictions/{new_id}_test.parquet"
    te.to_parquet(te_path, index=False)
    fs = np.array([f["score"] for f in fold_scores])
    new = copy.deepcopy({k: rec[k] for k in ("round", "metric", "greater_is_better", "fold_key", "classes",
                                             "validation", "features", "n_features", "seeds", "config")})
    new.update({"exp_id": new_id, **core.run_metadata(), "model": f"{rec['model']}+bbweights", "source": src_id,
                "hypothesis": "Lever D: class weights fitted for the EM-estimated Bay of Bengal class mix",
                "bb_prior": dict(zip(classes, np.round(pi_t, 5).tolist())), "em_iterations": it,
                "class_weights": dict(zip(classes, np.round(w_all, 4).tolist())),
                "fold_scores": fold_scores, "cv_mean": float(fs.mean()), "cv_std": float(fs.std(ddof=1)),
                "oof_score": nested_as, "nested_score": nested_as, "nested_score_bb_mix": nested_bb,
                "compare": {"exp_id": compare, "nested_as": cmp_as, "nested_bb_mix": cmp_bb},
                "test_max_share": {"class": str(top_c), "share": float(top_s)}, "holdout_score": None,
                "artifacts": {"oof": str(oof_path.relative_to(core.ROOT)), "test": str(te_path.relative_to(core.ROOT))}})
    new["config"]["exp_id"] = new_id
    core.append_jsonl(run_cv.REGISTRY, new)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new_id")
    ap.add_argument("source_id")
    ap.add_argument("--compare", required=True)
    ap.add_argument("--max-share", type=float, default=0.20)
    a = ap.parse_args()
    run(a.new_id, a.source_id, a.compare, a.max_share)


if __name__ == "__main__":
    main()

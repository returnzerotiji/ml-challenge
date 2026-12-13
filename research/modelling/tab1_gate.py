"""Tab-1 gate: nested blend of the submission004 members (e001, e012, e023, e025) + new model(s) + nested class
weights, computed with parallel worker processes and the exact fast fitter (fit_w_fast == fit_w).

Usage:  python -m research.modelling.tab1_gate <new_id> <step> <new_exp> [<new_exp> ...]
        python -m research.modelling.tab1_gate selfcheck 0.1      (no new model: must re-derive r2_e029 exactly)
PASS = nested >= 0.3715 AND better than submission004 (r2_e029) on >= 4/5 folds AND max test class <= 17% AND
research_survey <= 15%. On PASS: registry record + submissions/round2/cand_gpu_best.csv (only if it beats the nested
score of the current cand_gpu_best, recorded in cand_gpu_best.json). Never touches submission003/004.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # elementwise numpy only: BLAS thread pools cost ~700 MB commit per worker, no speed

import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import run_cv
from src.ensemble.nested_blend_cw import fast_f1, fit_w_fast, load_members, simplex
from src.evaluation.decisions import record_decision
from src.utils import core

BASE = ["r2_e001_lgbm_base", "r2_e012_seqnet", "r2_e023_msres_kin", "r2_e025_msres_shiftinv"]
INCUMBENT = "r2_e029_final_c"                     # = submission004 (same members, same nested procedure)
BAR, MAX_SHARE, MAX_RESEARCH = 0.3715, 17.0, 15.0


def _incumbent():
    r = [r for r in core.read_jsonl(run_cv.REGISTRY) if r["exp_id"] == INCUMBENT][-1]
    return float(r["nested_score"]), np.array([f["score"] for f in r["fold_scores"]])


REF, REF_FOLDS = _incumbent()                     # exact registered values (0.36980 / 5 fold scores)


def _task(args):
    members, step, k = args
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members(members)
    rows = fold_of != k if k >= 0 else np.ones(len(y), dtype=bool)
    best = (-1.0, None, None)
    for wts in simplex(len(members), step):
        w, s = fit_w_fast(sum(wj * Pj[rows] for wj, Pj in zip(wts, Ps)), y[rows], len(pc))
        if s > best[0] + 1e-12:
            best = (s, wts, w)
    return k, best[1], best[2]


def main(new_id, step, new_exps):
    members = BASE + list(new_exps)
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = {k: (wts, w) for k, wts, w in ex.map(_task, [(members, step, k) for k in (-1, 0, 1, 2, 3, 4)])}
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members(members)
    K, cl = len(pc), np.array(recs[0]["classes"])
    pred, adj, per = np.zeros(len(y), dtype=int), np.zeros_like(Ps[0]), []
    for k in range(5):
        va = fold_of == k
        wts, w = res[k]
        M = sum(wj * Pj[va] for wj, Pj in zip(wts, Ps)) * w
        adj[va], pred[va] = M / M.sum(1, keepdims=True), M.argmax(1)
        per.append(fast_f1(y[va], pred[va], K))
    score, per = fast_f1(y, pred, K), np.array(per)
    wts, w = res[-1]
    T = sum(wj * Tj for wj, Tj in zip(wts, Ts)) * w
    T = T / T.sum(1, keepdims=True)
    mix = pd.Series(cl[T.argmax(1)]).value_counts(normalize=True) * 100
    better = int((per > REF_FOLDS + 1e-12).sum())
    top3 = ", ".join(f"{c} {v:.1f}%" for c, v in mix.head(3).items())
    print(f"RESULT|{new_id}|{'+'.join(members)}|nested {score:.4f}|vs {REF:.4f} {score - REF:+.4f}|folds>{better}/5 "
          f"{np.round(per, 4).tolist()}|top3 {top3}|research {mix.get('research_survey', 0):.1f}%|weights "
          f"{tuple(round(float(x), 2) for x in wts)}|per-fold weights "
          f"{[tuple(round(float(x), 2) for x in res[k][0]) for k in range(5)]}", flush=True)
    if not new_exps:                              # self-check: must re-derive the incumbent exactly, records nothing
        d = max(abs(score - REF), float(np.abs(per - REF_FOLDS).max()))
        print(f"SELFCHECK|{'OK' if d < 1e-12 else 'MISMATCH'}|max |diff| vs {INCUMBENT} = {d:.2e}")
        return
    ok = score >= BAR and better >= 4 and mix.iloc[0] <= MAX_SHARE and mix.get("research_survey", 0) <= MAX_RESEARCH
    print(f"GATE|{'PASS' if ok else 'FAIL'}|nested {score:.4f} (>= {BAR}), folds better {better}/5 (>= 4), max share "
          f"{mix.iloc[0]:.1f}% (<= {MAX_SHARE}), research {mix.get('research_survey', 0):.1f}% (<= {MAX_RESEARCH})")
    record_decision(new_id, "KEPT" if ok else "KILLED", f"tab1 gate: nested {score:.4f}, folds better {better}/5, "
                    f"max {mix.iloc[0]:.1f}%, research {mix.get('research_survey', 0):.1f}%", "round2")
    if not ok:
        return
    id_col = recs[0]["config"]["data"]["id_col"]
    oof_path = core.ROOT / f"artifacts/oof/{new_id}.parquet"
    of = pd.concat([pd.DataFrame({id_col: ids}), pd.DataFrame(adj, columns=pc)], axis=1)
    of["y"] = y
    of.to_parquet(oof_path, index=False)
    te = t0[[id_col]].copy()
    te[pc] = T
    te_path = core.ROOT / f"experiments/predictions/{new_id}_test.parquet"
    te.to_parquet(te_path, index=False)
    rec = copy.deepcopy({k: recs[0][k] for k in ("round", "metric", "greater_is_better", "fold_key", "classes",
                                                 "validation", "config")})
    rec.update({"exp_id": new_id, **core.run_metadata(), "model": "blend+cw", "members": members, "step": step,
                "member_weights": [float(x) for x in wts], "class_weights": np.round(w, 4).tolist(),
                "fold_scores": [{"repeat": 0, "fold": i, "score": float(s)} for i, s in enumerate(per)],
                "oof_score": float(score), "nested_score": float(score), "cv_mean": float(per.mean()),
                "cv_std": float(per.std(ddof=1)), "holdout_score": None,
                "artifacts": {"oof": str(oof_path.relative_to(core.ROOT)), "test": str(te_path.relative_to(core.ROOT))}})
    rec["config"]["exp_id"] = new_id
    core.append_jsonl(run_cv.REGISTRY, rec)
    # candidate CSV (validated with the submission validator; replaces only a weaker cand)
    from src.submission.make import validate_submission
    sample = pd.read_csv(core.ROOT / "data/raw/round2/sample_submission.csv")
    sub = sample[["id"]].merge(pd.DataFrame({"id": te[id_col].values, "label": cl[T.argmax(1)]}), on="id", how="left")
    checks = validate_submission(sub, sample, "id", "label", None, list(cl))
    meta_path = core.ROOT / "submissions/round2/cand_gpu_best.json"
    prev = json.loads(meta_path.read_text()) if meta_path.exists() else {"nested": -1}
    if score > prev["nested"]:
        sub.to_csv(core.ROOT / "submissions/round2/cand_gpu_best.csv", index=False)
        meta_path.write_text(json.dumps({"exp_id": new_id, "nested": score, "folds": per.tolist(), "members": members,
                                         "member_weights": [float(x) for x in wts], "max_share": float(mix.iloc[0]),
                                         "research": float(mix.get("research_survey", 0)), "checks": checks}, indent=1))
        print(f"WROTE submissions/round2/cand_gpu_best.csv ({new_id}); checks: {checks}")
    else:
        print(f"kept existing cand_gpu_best ({prev.get('exp_id')}, nested {prev['nested']:.4f})")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3:])

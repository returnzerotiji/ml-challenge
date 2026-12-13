"""Keep/kill gate: candidate vs incumbent on the SAME persisted folds, against pre-declared bars.

Usage:
    python -m src.evaluation.gate <candidate_exp> <incumbent_exp> --min-delta 0.001
        [--min-folds K] [--min-boot-p 0.8] [--n-boot 200] [--record --reason "..."]

The bars must be stated BEFORE looking at the result (write them in the experiment's hypothesis).
A candidate is KEPT only if ALL hold (deltas are oriented so that positive = candidate better):
  1. OOF delta >= --min-delta (in metric units)
  2. candidate better on >= --min-folds of the paired folds (default: ceil(0.8 * n_folds))
  3. paired row-bootstrap P(delta > 0) >= --min-boot-p
Otherwise it is KILLED. --record appends the verdict to experiments/results/decisions.jsonl.
Blends have no per-fold scores; they are judged by src.ensemble.blend (nested score must beat
the best single model).
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

from src import run_cv
from src.evaluation.decisions import record_decision
from src.evaluation.metrics import get_metric
from src.utils import core


def _rec(exp_id: str) -> dict:
    recs = [r for r in core.read_jsonl(run_cv.REGISTRY) if r["exp_id"] == exp_id]
    if not recs:
        raise SystemExit(f"{exp_id} not in registry")
    return recs[-1]


def _oof(rec: dict) -> pd.DataFrame:
    return pd.read_parquet(core.ROOT / rec["artifacts"]["oof"])


def gate(cand: str, inc: str, min_delta: float, min_folds: int | None = None, min_boot_p: float = 0.8,
         n_boot: int = 200, seed: int = 0, record: bool = False, reason: str = "") -> dict:
    rc, ri = _rec(cand), _rec(inc)
    for r in (rc, ri):
        if not r.get("fold_scores"):
            raise SystemExit(f"{r['exp_id']} has no per-fold scores (blend?); use src.ensemble.blend acceptance")
    if rc["fold_key"] != ri["fold_key"]:
        raise SystemExit(f"different folds ({rc['fold_key']} vs {ri['fold_key']}): not a paired comparison")
    if rc["metric"] != ri["metric"]:
        raise SystemExit(f"different metrics ({rc['metric']} vs {ri['metric']})")
    metric = get_metric(rc["metric"])
    sign = 1.0 if metric.greater_is_better else -1.0
    task = rc["config"]["task"]["type"]
    id_col = rc["config"]["data"]["id_col"]

    # 1-2: paired per-fold deltas from the registry (each fold scored on identical rows)
    fc = {(f["repeat"], f["fold"]): f["score"] for f in rc["fold_scores"]}
    fi = {(f["repeat"], f["fold"]): f["score"] for f in ri["fold_scores"]}
    keys = sorted(set(fc) & set(fi))
    fold_d = np.array([sign * (fc[k] - fi[k]) for k in keys])
    n_better = int((fold_d > 0).sum())
    min_folds = math.ceil(0.8 * len(keys)) if min_folds is None else min_folds
    oof_d = sign * (rc["oof_score"] - ri["oof_score"])

    # 3: paired bootstrap over OOF rows (row-sampling noise only; fold consistency covers the rest)
    oc, oi = _oof(rc), _oof(ri)
    oc = oc.set_index(id_col).loc[oi[id_col]].reset_index()
    if not np.array_equal(oc["y"].to_numpy(), oi["y"].to_numpy()):
        raise SystemExit("OOF targets differ after aligning on IDs: not the same rows")
    y = oi["y"].to_numpy()
    pc = run_cv.to_metric_input(run_cv.frame_to_pred(oc.drop(columns=["y"])), metric, task)
    pi = run_cv.to_metric_input(run_cv.frame_to_pred(oi.drop(columns=["y"])), metric, task)
    n_boot = int(min(n_boot, max(50, 4e7 // max(len(y), 1))))  # compute budget on very large OOF sets
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        try:
            boot.append(sign * (metric(y[idx], pc[idx]) - metric(y[idx], pi[idx])))
        except ValueError:  # degenerate resample (e.g. one class only)
            continue
    boot = np.array(boot)
    p_boot = float((boot > 0).mean()) if len(boot) else float("nan")
    ci = (float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))) if len(boot) else (np.nan, np.nan)

    checks = {"oof_delta": oof_d >= min_delta, "folds_better": n_better >= min_folds,
              "bootstrap": bool(p_boot >= min_boot_p)}
    verdict = "KEPT" if all(checks.values()) else "KILLED"
    out = {"candidate": cand, "incumbent": inc, "metric": metric.name, "verdict": verdict,
           "oof_candidate": rc["oof_score"], "oof_incumbent": ri["oof_score"], "oof_delta": float(oof_d),
           "fold_deltas": [float(x) for x in fold_d], "folds_better": n_better, "n_folds": len(keys),
           "p_boot": p_boot, "ci90": ci, "n_boot": len(boot),
           "bars": {"min_delta": min_delta, "min_folds": min_folds, "min_boot_p": min_boot_p}, "checks": checks}
    print(f"### gate: {cand} vs {inc} ({metric.name}, {'higher' if sign > 0 else 'lower'} is better)\n"
          f"- OOF {rc['oof_score']:.6f} vs {ri['oof_score']:.6f}: delta {oof_d:+.6f} (bar >= {min_delta}) "
          f"-> {'PASS' if checks['oof_delta'] else 'FAIL'}\n"
          f"- paired folds better: {n_better}/{len(keys)} (bar >= {min_folds}) "
          f"-> {'PASS' if checks['folds_better'] else 'FAIL'}; deltas "
          + " ".join(f"{x:+.5f}" for x in fold_d) + "\n"
          f"- bootstrap P(delta>0) = {p_boot:.3f} over {len(boot)} resamples, 90% CI [{ci[0]:+.6f}, {ci[1]:+.6f}] "
          f"(bar >= {min_boot_p}) -> {'PASS' if checks['bootstrap'] else 'FAIL'}\n"
          f"- **VERDICT: {verdict}** (positive delta = candidate better)")
    if record:
        record_decision(cand, verdict, reason or f"gate vs {inc}", rc.get("round"),
                        vs=inc, oof_delta=float(oof_d), folds_better=f"{n_better}/{len(keys)}",
                        p_boot=p_boot, bars=out["bars"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("incumbent")
    ap.add_argument("--min-delta", type=float, required=True, help="pre-declared bar, metric units, >0")
    ap.add_argument("--min-folds", type=int, default=None)
    ap.add_argument("--min-boot-p", type=float, default=0.8)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    gate(a.candidate, a.incumbent, a.min_delta, a.min_folds, a.min_boot_p, a.n_boot, record=a.record,
         reason=a.reason)


if __name__ == "__main__":
    main()

"""Nested blend of two multiclass experiments + nested per-class weights (macro-F1), on shared folds.

For every outer fold k: on the OTHER folds' OOF rows choose alpha (p = (1-a) p_A + a p_B) and the per-class
multipliers jointly (coordinate ascent, same grid and rule as src.ensemble.classweights) to maximise macro-F1;
apply both to fold k. The concatenated held-out predictions give the nested score. Also reported: nested blend
without class weights, and each member alone with nested class weights. Self-check: alpha fixed to 0
must reproduce `classweights` on member A exactly.

Usage:  python -m src.ensemble.nested_blend_cw <new_id> <exp_A> <exp_B> [--bar 0.3752] [--register]
                                                 [--override "<reason>"]
--register writes a registry record (test = rule fitted on all OOF) ONLY if the nested score >= --bar,
unless --override gives an explicit, logged reason (stored in the record together with the failed gate).
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd

from src import run_cv
from src.ensemble.classweights import GRID
from src.utils import core

ALPHAS = np.round(np.arange(0, 1.01, 0.1), 2)


def fast_f1(y, pred, K):
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean())


def fit_w(P, y, K, n_pass=3):
    w = np.ones(K)
    best = fast_f1(y, (P * w).argmax(1), K)
    for _ in range(n_pass):
        improved = False
        for c in range(K):
            for g in GRID:
                w2 = w.copy()
                w2[c] = g
                s = fast_f1(y, (P * w2).argmax(1), K)
                if s > best + 1e-9:
                    best, w, improved = s, w2, True
        if not improved:
            break
    return w, best


def fit_rule(PA, PB, y, K, alphas, use_w=True):
    best = (-1, None, None)
    for a in alphas:
        Pb = (1 - a) * PA + a * PB
        if use_w:
            w, s = fit_w(Pb, y, K)
        else:
            w, s = np.ones(K), fast_f1(y, Pb.argmax(1), K)
        if s > best[0] + 1e-12:
            best = (s, a, w)
    return best[1], best[2]


def load(exp):
    rec = [r for r in core.read_jsonl(run_cv.REGISTRY) if r["exp_id"] == exp][-1]
    o = pd.read_parquet(core.ROOT / rec["artifacts"]["oof"])
    t = pd.read_parquet(core.ROOT / rec["artifacts"]["test"])
    return rec, o, t


def run(new_id, exp_a, exp_b, bar=0.3752, register=False, override=None):
    ra, oa, ta = load(exp_a)
    rb, ob, tb = load(exp_b)
    if ra["fold_key"] != rb["fold_key"] or ra["classes"] != rb["classes"]:
        raise SystemExit("members must share folds and class order")
    id_col = ra["config"]["data"]["id_col"]
    pc = [c for c in oa.columns if c.startswith("p_")]
    ob = ob.set_index(id_col).loc[oa[id_col]].reset_index()
    if not np.array_equal(oa.y.to_numpy(), ob.y.to_numpy()):
        raise SystemExit("OOF labels differ after aligning ids")
    tb = tb.set_index(id_col).loc[ta[id_col]].reset_index()
    PA, PB, y = oa[pc].to_numpy(), ob[pc].to_numpy(), oa.y.to_numpy()
    K = len(pc)
    folds = pd.read_parquet(core.ROOT / f"artifacts/oof/folds_{ra['fold_key']}.parquet")
    fold_of = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()

    def nested(alphas, use_w):
        pred = np.zeros(len(y), dtype=int)
        per, chosen = [], []
        for k in sorted(set(fold_of)):
            tr, va = fold_of != k, fold_of == k
            a, w = fit_rule(PA[tr], PB[tr], y[tr], K, alphas, use_w)
            pred[va] = (((1 - a) * PA[va] + a * PB[va]) * w).argmax(1)
            per.append(fast_f1(y[va], pred[va], K))
            chosen.append(float(a))
        return fast_f1(y, pred, K), per, chosen

    rows = {}
    for name, alphas, use_w in (("A alone + nested cw", [0.0], True), ("B alone + nested cw", [1.0], True),
                                ("blend, no cw", ALPHAS, False), ("blend + nested cw", ALPHAS, True)):
        rows[name] = nested(alphas, use_w)
        s, per, ch = rows[name]
        print(f"  {name:22s} nested macro-F1 {s:.4f} | folds {np.round(per, 4).tolist()} | alpha per fold {ch}")
    print(f"  raw OOF: A {fast_f1(y, PA.argmax(1), K):.4f} | B {fast_f1(y, PB.argmax(1), K):.4f}")
    score, per, chosen = rows["blend + nested cw"]
    verdict = "KEPT" if score >= bar else "KILLED"
    print(f"  GATE: blend + nested cw {score:.4f} vs bar {bar:.4f} -> {verdict}")
    out = {"score": score, "per_fold": per, "alphas": chosen, "verdict": verdict,
           "rows": {k: v[0] for k, v in rows.items()}}
    if register and (verdict == "KEPT" or override):
        a, w = fit_rule(PA, PB, y, K, ALPHAS, True)
        norm = lambda M: M / M.sum(1, keepdims=True)
        te = ta.copy()
        te[pc] = norm(((1 - a) * ta[pc].to_numpy() + a * tb[pc].to_numpy()) * w)
        te_path = core.ROOT / f"experiments/predictions/{new_id}_test.parquet"
        te.to_parquet(te_path, index=False)
        rec = copy.deepcopy({k: ra[k] for k in ("round", "metric", "greater_is_better", "fold_key", "classes",
                                                "validation", "config")})
        rec.update({"exp_id": new_id, **core.run_metadata(), "model": "blend+cw", "members": [exp_a, exp_b],
                    "alpha": float(a), "class_weights": np.round(w, 4).tolist(),
                    "gate": {"bar": bar, "nested": score, "verdict": verdict}, "override": override,
                    "fold_scores": [{"repeat": 0, "fold": i, "score": s} for i, s in enumerate(per)],
                    "oof_score": score, "nested_score": score, "cv_mean": float(np.mean(per)),
                    "cv_std": float(np.std(per, ddof=1)), "holdout_score": None,
                    "artifacts": {"oof": ra["artifacts"]["oof"], "test": str(te_path.relative_to(core.ROOT))}})
        rec["config"]["exp_id"] = new_id
        core.append_jsonl(run_cv.REGISTRY, rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new_id")
    ap.add_argument("exp_a")
    ap.add_argument("exp_b")
    ap.add_argument("--bar", type=float, default=0.3752)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--override", default=None, help="explicit reason to register despite a failed gate")
    a = ap.parse_args()
    run(a.new_id, a.exp_a, a.exp_b, a.bar, a.register, a.override)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- N-member version (same rule, simplex grid)
def simplex(n: int, step: float = 0.1) -> list[tuple]:
    """Weight tuples on a step grid summing to 1. For n == 2 the order is (1-a, a) for a ascending, identical
    to the 2-member search above."""
    if n == 2:
        return [(1 - a, a) for a in ALPHAS]
    k = int(round(1 / step))
    out = []

    def rec(prefix, left):
        if len(prefix) == n - 1:
            out.append(tuple(np.round([p * step for p in prefix] + [left * step], 10)))
            return
        for i in range(left + 1):
            rec(prefix + [i], left - i)
    rec([], k)
    return out


GRID_WIDE = np.exp(np.linspace(np.log(0.1), np.log(30.0), 49))


def fit_w_refined(P, y, K, n_pass=8, restarts=3, seed=0):
    """Wider/finer grid (0.1-30, 49 points), up to `n_pass` passes, `restarts` seeded class orders
    (restart 0 = natural order); returns the best in-sample (weights, score)."""
    rng = np.random.default_rng(seed)
    best_w, best_s = None, -1.0
    for r in range(restarts):
        order = np.arange(K) if r == 0 else rng.permutation(K)
        w = np.ones(K)
        s0 = fast_f1(y, (P * w).argmax(1), K)
        for _ in range(n_pass):
            improved = False
            for c in order:
                for g in GRID_WIDE:
                    w2 = w.copy()
                    w2[c] = g
                    sc = fast_f1(y, (P * w2).argmax(1), K)
                    if sc > s0 + 1e-9:
                        s0, w, improved = sc, w2, True
            if not improved:
                break
        if s0 > best_s + 1e-12:
            best_s, best_w = s0, w
    return best_w, best_s


def nested_preds(Ps: list, y, fold_of, K, combos, use_w=True, fitter=None):
    """Fold-wise: choose member weights (from `combos`) and class weights on the other folds, apply to the held-out
    fold. Returns (pred labels, nested adjusted probabilities, per-fold scores, chosen member weights)."""
    pred, adj, per, chosen = np.zeros(len(y), dtype=int), np.zeros_like(Ps[0]), [], []
    for k in sorted(set(fold_of)):
        tr, va = fold_of != k, fold_of == k
        best = (-1.0, None, None)
        for wts in combos:
            Pb = sum(wj * Pj[tr] for wj, Pj in zip(wts, Ps))
            w, s = (fitter or fit_w)(Pb, y[tr], K) if use_w else (np.ones(K), fast_f1(y[tr], Pb.argmax(1), K))
            if s > best[0] + 1e-12:
                best = (s, wts, w)
        _, wts, w = best
        M = sum(wj * Pj[va] for wj, Pj in zip(wts, Ps)) * w
        adj[va] = M / M.sum(1, keepdims=True)
        pred[va] = M.argmax(1)
        per.append(fast_f1(y[va], pred[va], K))
        chosen.append(tuple(float(x) for x in wts))
    return pred, adj, per, chosen


def load_members(exps: list[str]):
    """Aligned OOF / test probability matrices of several experiments (shared folds and class order required)."""
    recs, oofs, tests = zip(*[load(e) for e in exps])
    if len({r["fold_key"] for r in recs}) != 1 or len({tuple(r["classes"]) for r in recs}) != 1:
        raise SystemExit("members must share folds and class order")
    id_col = recs[0]["config"]["data"]["id_col"]
    pc = [c for c in oofs[0].columns if c.startswith("p_")]
    ref, tref = oofs[0][id_col], tests[0][id_col]
    Ps, Ts = [], []
    for o, t in zip(oofs, tests):
        o = o.set_index(id_col).loc[ref].reset_index()
        if not np.array_equal(o.y.to_numpy(), oofs[0].y.to_numpy()):
            raise SystemExit("OOF labels differ after aligning ids")
        Ps.append(o[pc].to_numpy())
        Ts.append(t.set_index(id_col).loc[tref].reset_index()[pc].to_numpy())
    folds = pd.read_parquet(core.ROOT / f"artifacts/oof/folds_{recs[0]['fold_key']}.parquet")
    fold_of = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()
    return recs, Ps, Ts, oofs[0].y.to_numpy(), fold_of, ref.to_numpy(), tests[0], pc


def fit_full(Ps, y, K, combos, fitter=None):
    """Rule fitted on ALL OOF rows (used for the test set): best member weights + class weights."""
    best = (-1.0, None, None)
    for wts in combos:
        w, sc = (fitter or fit_w)(sum(wj * Pj for wj, Pj in zip(wts, Ps)), y, K)
        if sc > best[0] + 1e-12:
            best = (sc, wts, w)
    return best[1], best[2]


def register_multi(new_id, exps, combos, nested_score, per_fold, adj_oof, fitter=None, note="", extra=None):
    """Registry record for an N-member nested blend rule: nested OOF artifact = the nested adjusted
    probabilities; test = rule fitted on all OOF rows."""
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members(exps)
    K = len(pc)
    wts, w = fit_full(Ps, y, K, combos, fitter)
    norm = lambda M: M / M.sum(1, keepdims=True)
    id_col = recs[0]["config"]["data"]["id_col"]
    oof_path = core.ROOT / f"artifacts/oof/{new_id}.parquet"
    of = pd.concat([pd.DataFrame({id_col: ids}), pd.DataFrame(adj_oof, columns=pc)], axis=1)
    of["y"] = y
    of.to_parquet(oof_path, index=False)
    te = t0[[id_col]].copy()
    te[pc] = norm(sum(wj * Tj for wj, Tj in zip(wts, Ts)) * w)
    te_path = core.ROOT / f"experiments/predictions/{new_id}_test.parquet"
    te.to_parquet(te_path, index=False)
    rec = copy.deepcopy({k: recs[0][k] for k in ("round", "metric", "greater_is_better", "fold_key", "classes",
                                                 "validation", "config")})
    rec.update({"exp_id": new_id, **core.run_metadata(), "model": "blend+cw", "members": list(exps),
                "member_weights": [float(x) for x in wts], "class_weights": np.round(w, 4).tolist(),
                "fold_scores": [{"repeat": 0, "fold": i, "score": float(sc)} for i, sc in enumerate(per_fold)],
                "oof_score": float(nested_score), "nested_score": float(nested_score),
                "cv_mean": float(np.mean(per_fold)), "cv_std": float(np.std(per_fold, ddof=1)), "holdout_score": None,
                "note": note, **(extra or {}),
                "artifacts": {"oof": str(oof_path.relative_to(core.ROOT)), "test": str(te_path.relative_to(core.ROOT))}})
    rec["config"]["exp_id"] = new_id
    core.append_jsonl(run_cv.REGISTRY, rec)
    return rec


# ---------------------------------------------------------------- exact fast class-weight fitter
def fit_w_fast(P, y, K, n_pass=3):
    """Identical result to fit_w (same grid, same class order, same sequential strict-improvement acceptance), but
    the 25 grid scores of a class are computed together from one argmax of the other classes."""
    w = np.ones(K)
    best = fast_f1(y, (P * w).argmax(1), K)
    n = len(y)
    for _ in range(n_pass):
        improved = False
        for c in range(K):
            S = P * w
            Sm = S.copy()
            Sm[:, c] = -np.inf
            oarg = Sm.argmax(1)
            omax = Sm[np.arange(n), oarg]
            pc = P[:, c][:, None] * GRID[None, :]                     # (n, G)
            take = (pc > omax[:, None]) | ((pc == omax[:, None]) & (c < oarg[:, None]))
            preds = np.where(take, c, oarg[:, None])                  # (n, G)
            scores = [fast_f1(y, preds[:, i], K) for i in range(len(GRID))]
            for i, g in enumerate(GRID):
                if scores[i] > best + 1e-9:
                    best, improved = scores[i], True
                    w = w.copy()
                    w[c] = g
        if not improved:
            break
    return w, best

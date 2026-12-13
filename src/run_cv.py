"""Cross-validated experiment runner.

Usage:
    python -m src.run_cv experiments/configs/<exp>.yaml [--force]

Produces (exp_id = config `exp_id`):
    artifacts/oof/<exp_id>.parquet               OOF predictions (CV rows)
    experiments/predictions/<exp_id>_test.parquet  test predictions (fold+seed average)
    experiments/predictions/<exp_id>_holdout.parquet  holdout predictions (if holdout)
    experiments/logs/<exp_id>.log
    experiments/results/registry.jsonl           one JSON record per experiment

Compute budget (optional config block, strongly recommended):
    budget: {max_runtime_s: 900, max_rss_mb: 10000}
After every fold the runner projects total runtime from the per-fold pace and checks peak RSS.
If either exceeds its budget the run is aborted, nothing is registered, and a KILLED_BUDGET
decision is appended to experiments/results/decisions.jsonl.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from src.data.io import categorical_columns, feature_columns, load_round, prepare_frames
from src.evaluation.decisions import record_decision
from src.evaluation.metrics import get_metric
from src.features.registry import apply_families
from src.models.zoo import fit_predict
from src.utils.core import (ROOT, append_jsonl, config_hash, get_logger, load_config, read_jsonl,
                            require_complete, run_metadata, seed_everything)
from src.validation.splits import carve_holdout, make_folds, save_folds, train_idx_for

REGISTRY = ROOT / "experiments/results/registry.jsonl"


class BudgetExceeded(RuntimeError):
    pass


def check_budget(budget: dict, t0: float, t_loop: float, done: int, n_total: int, peak_rss: int) -> str | None:
    """Return a reason string if the run must be aborted, else None."""
    max_s, max_mb = budget.get("max_runtime_s"), budget.get("max_rss_mb")
    now = time.time()
    projected = (t_loop - t0) + (now - t_loop) / max(done, 1) * n_total
    if max_s and projected > max_s:
        return (f"projected runtime {projected:.0f}s > budget {max_s}s "
                f"(after {done}/{n_total} folds, {now - t0:.0f}s elapsed)")
    if max_mb and peak_rss / 2**20 > max_mb:
        return f"peak RSS {peak_rss / 2**20:.0f}MB > budget {max_mb}MB"
    return None


# ------------------------------------------------------------------ helpers
def encode_target(y: pd.Series, task: str):
    """Return (encoded y, classes). Binary positive class = 1/True or the 2nd sorted level."""
    if task == "regression":
        return y.astype(float), None
    classes = np.array(sorted(pd.unique(y.dropna())))
    if task == "binary" and len(classes) != 2:
        raise ValueError(f"binary task but target has {len(classes)} classes")
    mapping = {c: i for i, c in enumerate(classes)}
    return y.map(mapping).astype(int), classes


def to_metric_input(pred: np.ndarray, metric, task: str, threshold: float = 0.5):
    if metric.input in ("proba", "value"):
        return pred
    if task == "binary":
        return (pred >= threshold).astype(int)
    if task == "multiclass":
        return pred.argmax(axis=1)
    return np.rint(pred)


def score(metric, y, pred, task):
    return metric(y, to_metric_input(pred, metric, task))


def pred_frame(ids: pd.Series, pred: np.ndarray, id_col: str) -> pd.DataFrame:
    if pred.ndim == 1:
        return pd.DataFrame({id_col: ids.values, "pred": pred})
    return pd.concat([pd.DataFrame({id_col: ids.values}),
                      pd.DataFrame(pred, columns=[f"p_{i}" for i in range(pred.shape[1])])], axis=1)


def frame_to_pred(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in df.columns if c == "pred" or c.startswith("p_")]
    return df["pred"].to_numpy() if cols == ["pred"] else df[cols].to_numpy()


# ------------------------------------------------------------------ main
def run(cfg: dict, force: bool = False) -> dict:
    require_complete(cfg)
    exp_id = cfg["exp_id"]
    if not force and any(r["exp_id"] == exp_id for r in read_jsonl(REGISTRY)):
        raise SystemExit(f"{exp_id} already in registry. Use a new exp_id (or --force to re-run).")

    for sub in ("artifacts/oof", "artifacts/reports", "experiments/predictions", "experiments/logs"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    log = get_logger(f"run.{exp_id}", ROOT / f"experiments/logs/{exp_id}.log")
    t0 = time.time()
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss

    d, task_cfg, v, m = cfg["data"], cfg["task"], cfg["validation"], cfg["model"]
    task, metric = task_cfg["type"], get_metric(task_cfg["metric"])
    seed_everything(cfg["seed"])

    train, test, _ = load_round(cfg)
    tcol, id_col = d["train_target_col"], d["id_col"]
    train = train[train[tcol].notna()].reset_index(drop=True)
    y, classes = encode_target(train[tcol], task)
    n_class = len(classes) if classes is not None else None

    cols = feature_columns(train, test, cfg)
    cat_cols = categorical_columns(train, cols, cfg)
    num_cols = [c for c in cols if c not in cat_cols]
    X_all, X_test = prepare_frames(train, test, cols, cat_cols)
    log.info(f"{exp_id}: train={X_all.shape} test={X_test.shape} cats={len(cat_cols)} task={task} metric={metric.name}")
    log.info(f"hypothesis: {cfg.get('hypothesis', '')}")

    # --- holdout (never used for selection until final check)
    hold = carve_holdout(train, v.get("holdout_frac", 0.0), cfg["seed"], tcol, task, d.get("group_col"), d.get("time_col"))
    cv_idx = np.where(~hold)[0]
    cv_df = train.iloc[cv_idx].reset_index(drop=True)

    # --- persisted folds: identical across experiments with the same scheme
    fkey = f"{cfg['round']}_{v['scheme']}_k{v['n_splits']}_r{v.get('n_repeats', 1)}_s{cfg['seed']}_h{v.get('holdout_frac', 0.0)}"
    fpath = ROOT / f"artifacts/oof/folds_{fkey}.parquet"
    if fpath.exists():
        folds = pd.read_parquet(fpath)
        assert folds.row_idx.max() + 1 == len(cv_df), "fold file does not match data; delete it"
    else:
        folds = make_folds(cv_df, tcol, task, v["scheme"], v["n_splits"], v.get("n_repeats", 1),
                           cfg["seed"], d.get("group_col"), d.get("time_col"))
        save_folds(folds, fpath)

    seeds = cfg.get("seeds") or [cfg["seed"]]
    n_rep = v.get("n_repeats", 1)
    shape = (len(cv_idx), n_class) if task == "multiclass" else (len(cv_idx),)
    oof_sum, oof_cnt = np.zeros(shape), np.zeros(len(cv_idx))
    te_shape = (len(X_test), n_class) if task == "multiclass" else (len(X_test),)
    test_sum, n_models = np.zeros(te_shape), 0
    ho_sum = np.zeros((hold.sum(), n_class) if task == "multiclass" else (hold.sum(),))
    fold_scores, best_iters, imps = [], [], []
    Xcv, ycv = X_all.iloc[cv_idx].reset_index(drop=True), y.iloc[cv_idx].reset_index(drop=True)
    Xho = X_all.iloc[np.where(hold)[0]].reset_index(drop=True)

    budget = cfg.get("budget") or {}
    n_total, n_done, t_loop = n_rep * v["n_splits"], 0, time.time()
    for r in range(n_rep):
        for k in range(v["n_splits"]):
            tr, va = train_idx_for(folds, r, k, v["scheme"])
            if len(va) == 0:
                continue
            Xtr, ytr, Xva, yva = Xcv.iloc[tr], ycv.iloc[tr], Xcv.iloc[va], ycv.iloc[va]
            others = [Xva, X_test] + ([Xho] if len(Xho) else [])
            Xtr, others = apply_families(cfg["features"].get("families"), Xtr, ytr, others, cat_cols,
                                         num_cols, task, cfg["seed"], cfg["features"].get("params"))
            Xva_f, Xte_f, *rest = others
            fold_pred = np.zeros((len(va), n_class) if task == "multiclass" else len(va))
            for s in seeds:
                pv, extra, info = fit_predict(m["name"], task, m.get("params"), n_class, s,
                                              m.get("num_boost_round", 5000), m.get("early_stopping_rounds", 200),
                                              cat_cols, Xtr, ytr, Xva_f, yva, [Xte_f] + rest)
                fold_pred += pv / len(seeds)
                test_sum += extra[0]
                if rest:
                    ho_sum += extra[1]
                n_models += 1
                best_iters.append(info["best_iteration"])
                if info["importance"] is not None:
                    imps.append(info["importance"])
            oof_sum[va] += fold_pred
            oof_cnt[va] += 1
            sc = score(metric, yva.to_numpy(), fold_pred, task)
            fold_scores.append({"repeat": r, "fold": k, "n_val": len(va), "score": sc})
            peak_rss = max(peak_rss, proc.memory_info().rss)
            log.info(f"  repeat {r} fold {k}: {metric.name}={sc:.6f} (n_val={len(va)}) best_iter={best_iters[-1]}")
            n_done += 1
            why = check_budget(budget, t0, t_loop, n_done, n_total, peak_rss)
            if why:
                log.error(f"{exp_id}: KILLED_BUDGET: {why}")
                record_decision(exp_id, "KILLED_BUDGET", why, cfg["round"], budget=budget,
                                fold_scores_so_far=fold_scores)
                raise BudgetExceeded(f"{exp_id}: {why}")

    valid = oof_cnt > 0
    oof = oof_sum[valid] / (oof_cnt[valid][:, None] if task == "multiclass" else oof_cnt[valid])
    oof_score = score(metric, ycv.to_numpy()[valid], oof, task)
    fs = np.array([f["score"] for f in fold_scores])
    test_pred = test_sum / n_models
    ho_score = None
    if hold.any():
        ho_pred = ho_sum / n_models
        ho_score = score(metric, y.to_numpy()[hold], ho_pred, task)

    # --- persist artefacts
    oof_path = ROOT / f"artifacts/oof/{exp_id}.parquet"
    of = pred_frame(train[id_col].iloc[cv_idx][valid], oof, id_col)
    of["y"] = ycv.to_numpy()[valid]
    of.to_parquet(oof_path, index=False)
    te_path = ROOT / f"experiments/predictions/{exp_id}_test.parquet"
    te_path.parent.mkdir(parents=True, exist_ok=True)
    pred_frame(test[id_col], test_pred, id_col).to_parquet(te_path, index=False)
    if hold.any():
        pred_frame(train[id_col][hold], ho_pred, id_col).assign(y=y.to_numpy()[hold]).to_parquet(
            ROOT / f"experiments/predictions/{exp_id}_holdout.parquet", index=False)
    if imps:
        imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
        imp.rename("gain").to_csv(ROOT / f"artifacts/reports/{exp_id}_importance.csv")

    rec = {
        "exp_id": exp_id, "round": cfg["round"], **run_metadata(),
        "hypothesis": cfg.get("hypothesis", ""), "model": m["name"], "model_params": m.get("params", {}),
        "features": cfg["features"].get("families", []), "n_features": X_all.shape[1],
        "validation": v, "fold_key": fkey, "seeds": seeds, "metric": metric.name,
        "greater_is_better": metric.greater_is_better,
        "fold_scores": fold_scores, "cv_mean": float(fs.mean()), "cv_std": float(fs.std(ddof=1)) if len(fs) > 1 else 0.0,
        "oof_score": float(oof_score), "holdout_score": ho_score,
        "best_iterations": best_iters, "classes": None if classes is None else [str(c) for c in classes],
        "runtime_s": round(time.time() - t0, 1), "peak_rss_mb": round(peak_rss / 2**20),
        "config_hash": config_hash(cfg), "config": cfg,
        "artifacts": {"oof": str(oof_path.relative_to(ROOT)), "test": str(te_path.relative_to(ROOT))},
    }
    append_jsonl(REGISTRY, rec)
    log.info(f"{exp_id}: OOF {metric.name}={oof_score:.6f} | folds mean={fs.mean():.6f} std={rec['cv_std']:.6f}"
             f" | holdout={ho_score} | {rec['runtime_s']}s, peak {rec['peak_rss_mb']}MB")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    try:
        run(load_config(a.config), force=a.force)
    except BudgetExceeded as e:
        raise SystemExit(f"KILLED_BUDGET {e}")


if __name__ == "__main__":
    main()

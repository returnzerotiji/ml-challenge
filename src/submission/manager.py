"""Submission candidate management: numbering, preservation, logging, ranking.

Layout (per round, never mixed):
    submissions/<round>/submissionNNN.csv      immutable candidate files
    submissions/<round>/submission_log.csv     one row per candidate (+ manual upload results)
    submissions/<round>/BEST_SUBMISSIONS.md    ranking by validation performance and robustness
    submissions/reports/<round>/submissionNNN.json   full metadata per candidate

Guarantees:
  * numbers are sequential and never reused (max over files, log and reports, plus 1)
  * files are opened in exclusive-create mode, so nothing is ever overwritten
  * a candidate whose predictions duplicate an existing one is refused (saves upload slots)
  * the written file is read back from disk and validated again (round trip)
  * a sample submission whose hash is blocklisted (Zindi file) is refused
  * nothing is ever uploaded. Upload results are recorded by hand with `record`

CLI:
    python -m src.submission.manager summary <round> [--since YYYY-MM-DD]
    python -m src.submission.manager record <round> <submissionNNN> <public_score> [--date YYYY-MM-DD]
    python -m src.submission.manager rank <round>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import core

DAILY_UPLOAD_LIMIT = {"round1": 10, "round2": 10}   # round1: 10/day observed on the live platform 3 Dec (public page said 5)

# Files that must never serve as a Hack4Hack template (sha256 -> description)
BLOCKLISTED_SAMPLES = {
    "abe8491a7a01fb2567632589ed2633db62352d4711de29a911fff0c26db45535":
        "Zindi 'Financial Stress Prediction Challenge' SampleSubmission.csv (not Hack4Hack)",
}

LOG_FIELDS = ["submission_id", "file", "created", "exp_id", "model", "features", "validation", "metric",
              "greater_is_better", "honest_score", "oof_score", "cv_mean", "cv_std", "worst_fold",
              "n_folds", "holdout_score", "nested_score", "n_rows", "pred_sha256", "sample_sha256",
              "uploaded", "upload_date", "public_lb", "note"]
NAME_RE = re.compile(r"^submission(\d{3,})\.(csv|json)$")


class CandidateRefused(ValueError):
    pass


# ------------------------------------------------------------------ paths
def round_dir(round_: str) -> Path:
    if round_ not in DAILY_UPLOAD_LIMIT:
        raise ValueError(f"unknown round {round_}")
    return core.ROOT / "submissions" / round_


def reports_dir(round_: str) -> Path:
    return core.ROOT / "submissions" / "reports" / round_


def log_path(round_: str) -> Path:
    return round_dir(round_) / "submission_log.csv"


# ------------------------------------------------------------------ helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pred_hash(values: pd.Series) -> str:
    return hashlib.sha256(pd.Series(values).astype(str).str.cat(sep="\n").encode()).hexdigest()


def read_log(round_: str) -> pd.DataFrame:
    p = log_path(round_)
    if not p.exists():
        return pd.DataFrame(columns=LOG_FIELDS)
    return pd.read_csv(p, dtype={"submission_id": str, "pred_sha256": str})


def next_number(round_: str) -> int:
    used = [0]
    for d in (round_dir(round_), reports_dir(round_)):
        if d.exists():
            used += [int(m.group(1)) for p in d.iterdir() if (m := NAME_RE.match(p.name))]
    log = read_log(round_)
    used += [int(s.replace("submission", "")) for s in log["submission_id"].dropna()]
    return max(used) + 1


def check_sample_allowed(sample_path: Path) -> str:
    h = sha256_file(sample_path)
    if h in BLOCKLISTED_SAMPLES:
        raise CandidateRefused(f"sample submission is blocklisted: {BLOCKLISTED_SAMPLES[h]}")
    return h


# ------------------------------------------------------------------ save
def save_candidate(round_: str, sub: pd.DataFrame, sample: pd.DataFrame, sample_path: Path,
                   file_format: str, validate_fn, rec: dict, note: str = "") -> Path:
    """Validate, number and preserve one candidate. `validate_fn(df)` raises on failure."""
    if file_format != "csv":
        raise CandidateRefused(f"submission format '{file_format}' not implemented; only 'csv' is "
                               "verified-capable. Check the official submission instructions.")
    sample_sha = check_sample_allowed(sample_path)
    checks = validate_fn(sub)

    target_cols = [c for c in sub.columns if c != sub.columns[0]]
    ph = pred_hash(sub[target_cols].round(10).astype(str).agg("|".join, axis=1))
    log = read_log(round_)
    dup = log[log["pred_sha256"] == ph]
    if len(dup):
        raise CandidateRefused(f"predictions identical to {dup['submission_id'].iloc[0]}; not saved")

    rdir, repdir = round_dir(round_), reports_dir(round_)
    rdir.mkdir(parents=True, exist_ok=True)
    repdir.mkdir(parents=True, exist_ok=True)
    n = next_number(round_)
    sid = f"submission{n:03d}"
    path = rdir / f"{sid}.csv"
    with open(path, "x", newline="", encoding="utf-8") as f:  # 'x' = never overwrite
        sub.to_csv(f, index=False)

    # round trip: what is on disk must itself pass validation
    try:
        checks_disk = validate_fn(pd.read_csv(path, dtype={sub.columns[0]: str}))
    except Exception as e:
        bad = path.with_name(f"{sid}.INVALID.csv")
        path.rename(bad)
        raise CandidateRefused(f"written file failed re-validation ({e}); kept as {bad.name}") from e

    fs = [f["score"] for f in rec.get("fold_scores") or []]
    gib = bool(rec["greater_is_better"])
    honest = rec.get("nested_score") if rec.get("nested_score") is not None else rec["oof_score"]
    worst = (min(fs) if gib else max(fs)) if fs else None
    created = datetime.now().isoformat(timespec="seconds")
    v = rec["config"].get("validation", {})
    row = {
        "submission_id": sid, "file": path.name, "created": created, "exp_id": rec["exp_id"],
        "model": rec["model"] if rec["model"] != "blend" else "blend(" + "+".join(rec.get("members", [])) + ")",
        "features": ",".join(rec.get("features") or rec["config"].get("features", {}).get("families") or []) or "raw",
        "validation": f"{v.get('scheme')} k={v.get('n_splits')} r={v.get('n_repeats', 1)} holdout={v.get('holdout_frac', 0)}",
        "metric": rec["metric"], "greater_is_better": gib, "honest_score": honest,
        "oof_score": rec["oof_score"], "cv_mean": rec.get("cv_mean"), "cv_std": rec.get("cv_std"),
        "worst_fold": worst, "n_folds": len(fs), "holdout_score": rec.get("holdout_score"),
        "nested_score": rec.get("nested_score"), "n_rows": len(sub), "pred_sha256": ph,
        "sample_sha256": sample_sha, "uploaded": False, "upload_date": "", "public_lb": "", "note": note,
    }
    report = {**row, "round": round_, "path": str(path.relative_to(core.ROOT)),
              "validation_checks": checks, "validation_checks_on_disk": checks_disk,
              "fold_scores": rec.get("fold_scores"), "best_iterations": rec.get("best_iterations"),
              "model_params": rec.get("model_params"), "blend_weights": rec.get("weights"),
              "seeds": rec.get("seeds"), "fold_key": rec.get("fold_key"), "config_hash": rec.get("config_hash"),
              "git_commit": rec.get("git_commit"), "libs": rec.get("libs"),
              "hypothesis": rec.get("hypothesis"), "experiment_config": rec["config"],
              "prediction_summary": {c: sub[c].describe().round(6).to_dict() for c in target_cols
                                     if pd.api.types.is_numeric_dtype(sub[c])}}
    with open(repdir / f"{sid}.json", "x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=core._json_default)

    new = not log_path(round_).exists()
    with open(log_path(round_), "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    write_best(round_)
    return path


# ------------------------------------------------------------------ ranking
def _target(path: Path) -> pd.Series | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df[df.columns[1]]


def write_best(round_: str) -> Path:
    log = read_log(round_)
    out = round_dir(round_) / "BEST_SUBMISSIONS.md"
    L = [f"# Best submission candidates: {round_}\n",
         "_Auto-generated by `src/submission/manager.py` after every new candidate and every recorded upload. "
         "Ranked by **validation** performance (nested score for blends, OOF otherwise) on shared folds. "
         "Public LB is shown only where an upload was actually recorded._\n",
         f"Upload limit: **{DAILY_UPLOAD_LIMIT[round_]} per team per day**. "
         f"Uploads recorded today ({date.today()}): "
         f"{int((log['upload_date'].astype(str) == str(date.today())).sum()) if len(log) else 0}.\n"]
    if log.empty:
        out.write_text("\n".join(L + ["_No candidates yet._\n"]), encoding="utf-8")
        return out
    gib = bool(str(log["greater_is_better"].iloc[0]) == "True")
    log = log.sort_values("honest_score", ascending=not gib).reset_index(drop=True)
    best = log.iloc[0]
    best_pred = _target(round_dir(round_) / best["file"])
    se_best = (best["cv_std"] or 0) / np.sqrt(max(int(best["n_folds"] or 1), 1))
    most_stable = log["cv_std"].astype(float).idxmin() if log["cv_std"].notna().any() else None

    L.append("| Rank | Submission | Exp | Model | Features | Metric | Honest score | Δ vs #1 | Fold std | Worst fold "
             "| Holdout | Spearman vs #1 | Mean abs diff vs #1 | Public LB | Path |")
    L.append("|" + "---|" * 15)
    reasons = []
    for i, r in log.iterrows():
        pred = _target(round_dir(round_) / r["file"])
        if pred is None or best_pred is None:
            rho = mad = float("nan")
        else:
            rho = pred.rank().corr(best_pred.rank())
            mad = float(np.mean(np.abs(pred.to_numpy(dtype=float) - best_pred.to_numpy(dtype=float)))) \
                if pd.api.types.is_numeric_dtype(pred) else float("nan")
        delta = r["honest_score"] - best["honest_score"]
        lb = r["public_lb"] if str(r["uploaded"]) == "True" and pd.notna(r["public_lb"]) and r["public_lb"] != "" else "not uploaded"
        fmt = lambda x: "" if pd.isna(x) or x == "" else f"{float(x):.6f}"
        L.append(f"| {i+1} | {r['submission_id']} | {r['exp_id']} | {r['model']} | {r['features']} | {r['metric']} "
                 f"| {fmt(r['honest_score'])} | {delta:+.6f} | {fmt(r['cv_std'])} | {fmt(r['worst_fold'])} "
                 f"| {fmt(r['holdout_score'])} | {rho:.4f} | {mad:.5f} | {lb} | `submissions/{round_}/{r['file']}` |")
        why = []
        if pred is None:
            why.append("**CSV FILE MISSING on disk: cannot be uploaded; regenerate from its JSON report**")
        if i == 0:
            why.append("highest validated score")
        elif abs(delta) <= se_best:
            why.append(f"within 1 standard error of #1 (|Δ| ≤ {se_best:.6f}): statistically tied")
        if i == most_stable:
            why.append("most stable across folds (lowest fold std)")
        if i > 0 and r["model"].split("(")[0] != best["model"].split("(")[0] and not rho >= 0.98:
            why.append(f"different model family from #1 with ρ={rho:.3f}: a hedge against #1 being over-tuned to CV")
        if i > 0 and not why:
            why.append("dominated by #1 on validation: low upload priority")
        if isinstance(r["note"], str) and r["note"]:
            why.append(f"note: {r['note']}")
        reasons.append(f"- **{r['submission_id']}**: " + "; ".join(why))
    L += ["", "## Why each candidate is worth considering", *reasons, ""]
    out.write_text("\n".join(L), encoding="utf-8")
    return out


# ------------------------------------------------------------------ manual upload record
def record_upload(round_: str, sid: str, public_score: float, when: str | None = None) -> None:
    p = log_path(round_)
    log = read_log(round_)
    if sid not in set(log["submission_id"]):
        raise SystemExit(f"{sid} not in {p}")
    log["uploaded"] = log["uploaded"].astype(object)
    log["upload_date"] = log["upload_date"].astype(object)
    log["public_lb"] = log["public_lb"].astype(object)
    m = log["submission_id"] == sid
    log.loc[m, ["uploaded", "upload_date", "public_lb"]] = [True, when or str(date.today()), public_score]
    log.to_csv(p, index=False)
    write_best(round_)
    print(f"recorded {sid}: public LB {public_score}")


def summary(round_: str, since: str | None = None) -> pd.DataFrame:
    log = read_log(round_)
    if since:
        log = log[log["created"] >= since]
    cols = ["submission_id", "exp_id", "model", "features", "metric", "honest_score", "cv_std", "worst_fold",
            "holdout_score", "public_lb", "file"]
    out = log[cols].copy()
    out["path"] = [str(round_dir(round_) / f) for f in out.pop("file")]
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(out.to_string(index=False) if len(out) else "no candidates")
    return out


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("summary"); s.add_argument("round"); s.add_argument("--since")
    r = sp.add_parser("record"); r.add_argument("round"); r.add_argument("submission_id")
    r.add_argument("public_score", type=float); r.add_argument("--date")
    k = sp.add_parser("rank"); k.add_argument("round")
    a = ap.parse_args()
    if a.cmd == "summary":
        summary(a.round, a.since)
    elif a.cmd == "record":
        record_upload(a.round, a.submission_id, a.public_score, a.date)
    else:
        print("wrote", write_best(a.round))


if __name__ == "__main__":
    main()

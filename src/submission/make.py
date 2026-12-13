"""Build + validate a submission from an experiment's (or blend's) test predictions.

Usage:
    python -m src.submission.make <exp_id> [--note "why this is worth submitting"]

Never uploads anything. A valid candidate is preserved by src/submission/manager.py as
submissions/<round>/submissionNNN.csv (+ log row, JSON report, BEST_SUBMISSIONS.md).
After a MANUAL upload, record the observed public score with:
    python -m src.submission.manager record <round> submissionNNN <score>
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.data.io import read_table
from src.run_cv import REGISTRY, frame_to_pred
from src.submission.manager import check_sample_allowed, save_candidate
from src.utils.core import ROOT, read_jsonl


class SubmissionError(ValueError):
    pass


def validate_submission(sub: pd.DataFrame, sample: pd.DataFrame, id_col: str, prediction: str,
                        clip: list | None = None, allowed_labels: list | None = None) -> list[str]:
    """Raise SubmissionError on any hard failure; return list of passed checks."""
    ok = []
    if list(sub.columns) != list(sample.columns):
        raise SubmissionError(f"columns {list(sub.columns)} != sample {list(sample.columns)}")
    ok.append("column names and order match sample")
    if len(sub) != len(sample):
        raise SubmissionError(f"rows {len(sub)} != sample {len(sample)}")
    ok.append(f"row count {len(sub)}")
    if sub[id_col].duplicated().any():
        raise SubmissionError("duplicate IDs")
    if set(sub[id_col].astype(str)) != set(sample[id_col].astype(str)):
        raise SubmissionError("ID set differs from sample submission")
    ok.append("ID coverage exact, no duplicates")
    if (sub[id_col].astype(str).values != sample[id_col].astype(str).values).any():
        raise SubmissionError("ID order differs from sample (we always emit sample order)")
    ok.append("ID order matches sample")
    for c in sub.columns:
        if c == id_col:
            continue
        col = sub[c]
        if col.isna().any():
            raise SubmissionError(f"{c}: {col.isna().sum()} missing values")
        if prediction in ("proba", "value"):
            if not pd.api.types.is_numeric_dtype(col):
                raise SubmissionError(f"{c}: non-numeric dtype {col.dtype}")
            if not np.isfinite(col.to_numpy(dtype=float)).all():
                raise SubmissionError(f"{c}: non-finite values")
        if prediction == "proba" and ((col < 0) | (col > 1)).any():
            raise SubmissionError(f"{c}: probabilities outside [0,1]")
        if clip:
            lo, hi = clip
            if (lo is not None and (col < lo).any()) or (hi is not None and (col > hi).any()):
                raise SubmissionError(f"{c}: values outside clip range {clip}")
        if prediction == "label" and allowed_labels is not None:
            bad = set(col.astype(str)) - set(map(str, allowed_labels))
            if bad:
                raise SubmissionError(f"{c}: labels not seen in train: {sorted(bad)[:5]}")
        if col.nunique() == 1:
            ok.append(f"WARNING {c}: constant prediction")
    ok.append("no missing / non-finite values; dtypes and ranges valid")
    return ok


def build(exp_id: str, note: str = "") -> Path:
    recs = [r for r in read_jsonl(REGISTRY) if r["exp_id"] == exp_id]
    if not recs:
        raise SystemExit(f"{exp_id} not in registry")
    rec = recs[-1]
    cfg = rec["config"]
    d, t = cfg["data"], cfg["task"]
    id_col, out_col = d["id_col"], d["submission_target_col"]
    sample_path = ROOT / cfg["paths"]["raw_dir"] / cfg["paths"]["sample_submission"]
    check_sample_allowed(sample_path)
    sample = read_table(sample_path)
    pred_df = pd.read_parquet(ROOT / rec["artifacts"]["test"])
    pred = frame_to_pred(pred_df)

    if t["prediction"] == "label":
        classes = np.array(rec["classes"]) if rec["classes"] else None
        if t["type"] == "binary":
            lab = (pred >= cfg.get("threshold", 0.5)).astype(int)
        elif t["type"] == "multiclass":
            lab = pred.argmax(axis=1)
        else:
            lab = np.rint(pred).astype(int)
        values = classes[lab] if classes is not None else lab
    elif t["prediction"] == "proba" and pred.ndim == 2:
        raise SystemExit("multiclass proba submission layout must be mapped to sample columns explicitly")
    else:
        values = pred.astype(float)
        if t.get("clip"):
            lo, hi = t["clip"]
            values = np.clip(values, lo if lo is not None else -np.inf, hi if hi is not None else np.inf)

    out = pd.DataFrame({id_col: pred_df[id_col].values, out_col: values})
    # emit in sample order (labels are written as text; CSV makes "1" and 1 identical)
    out = sample[[id_col]].merge(out, on=id_col, how="left")
    validate = lambda df: validate_submission(df, sample, id_col, t["prediction"], t.get("clip"),
                                              rec["classes"] if t["prediction"] == "label" else None)
    path = save_candidate(cfg["round"], out, sample, sample_path, t["submission_format"], validate, rec, note)
    print(f"VALID candidate saved -> {path.relative_to(ROOT)}  (NOT uploaded)")
    for c in validate(out):
        print("  [ok]" if not c.startswith("WARNING") else "  [!!]", c)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    build(a.exp_id, a.note)


if __name__ == "__main__":
    main()

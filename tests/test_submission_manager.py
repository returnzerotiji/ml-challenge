"""Submission manager: numbering, immutability, duplicates, blocklist, round separation, ranking."""
import json

import numpy as np
import pandas as pd
import pytest

from src.submission import manager as M
from src.submission.make import validate_submission
from src.utils import core


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ROOT", tmp_path)
    return tmp_path


def setup(root, n=50):
    ids = [f"X{i:04d}" for i in range(n)]
    sample = pd.DataFrame({"ID": ids, "Target": 0.5})
    sp = root / "sample.csv"
    sample.to_csv(sp, index=False)
    return sample, sp


def rec(exp, score, std=0.01, model="lgbm"):
    return {"exp_id": exp, "model": model, "metric": "roc_auc", "greater_is_better": True,
            "oof_score": score, "cv_mean": score, "cv_std": std, "holdout_score": None,
            "fold_scores": [{"score": score + d} for d in (-std, 0, std)],
            "config": {"validation": {"scheme": "stratified_kfold", "n_splits": 3}, "features": {"families": []}}}


def save(root, sample, sp, seed, exp="e", score=0.8, round_="round1", **kw):
    preds = np.random.default_rng(seed).random(len(sample))
    sub = pd.DataFrame({"ID": sample.ID, "Target": preds})
    v = lambda df: validate_submission(df, sample, "ID", "proba")
    return M.save_candidate(round_, sub, sample, sp, "csv", v, rec(exp, score, **kw))


def test_sequential_numbering_reports_log_and_best(root):
    sample, sp = setup(root)
    p1, p2 = save(root, sample, sp, 1, "a", 0.80), save(root, sample, sp, 2, "b", 0.82, model="catboost")
    assert (p1.name, p2.name) == ("submission001.csv", "submission002.csv")
    rep = json.loads((root / "submissions/reports/round1/submission002.json").read_text())
    assert rep["exp_id"] == "b" and rep["validation_checks_on_disk"] and len(rep["fold_scores"]) == 3
    log = M.read_log("round1")
    assert list(log.submission_id) == ["submission001", "submission002"]
    best = (root / "submissions/round1/BEST_SUBMISSIONS.md").read_text(encoding="utf-8")
    assert best.index("submission002") < best.index("submission001")  # ranked by validation
    assert "not uploaded" in best


def test_number_never_reused_after_file_deleted(root):
    sample, sp = setup(root)
    p1 = save(root, sample, sp, 1)
    p1.unlink()  # even if someone deletes the csv, the log + report keep the number taken
    assert save(root, sample, sp, 2).name == "submission002.csv"


def test_never_overwrites(root):
    sample, sp = setup(root)
    save(root, sample, sp, 1)
    (root / "submissions/round1/submission_log.csv").unlink()
    (root / "submissions/reports/round1/submission001.json").unlink()
    # numbering falls back to the file on disk -> 002, never rewriting 001
    assert save(root, sample, sp, 2).name == "submission002.csv"


def test_duplicate_predictions_refused(root):
    sample, sp = setup(root)
    save(root, sample, sp, 1, "a")
    with pytest.raises(M.CandidateRefused, match="identical"):
        save(root, sample, sp, 1, "b")


def test_invalid_candidate_not_saved(root):
    sample, sp = setup(root)
    bad = pd.DataFrame({"ID": sample.ID, "Target": np.nan})
    v = lambda df: validate_submission(df, sample, "ID", "proba")
    with pytest.raises(Exception):
        M.save_candidate("round1", bad, sample, sp, "csv", v, rec("x", 0.8))
    assert not (root / "submissions/round1/submission001.csv").exists()


def test_unverified_format_refused(root):
    sample, sp = setup(root)
    with pytest.raises(M.CandidateRefused, match="format"):
        M.save_candidate("round1", sample, sample, sp, "parquet", lambda d: [], rec("x", 0.8))


def test_blocklisted_zindi_sample_refused(root, monkeypatch):
    sample, sp = setup(root)
    monkeypatch.setitem(M.BLOCKLISTED_SAMPLES, M.sha256_file(sp), "test zindi file")
    with pytest.raises(M.CandidateRefused, match="blocklisted"):
        save(root, sample, sp, 1)


def test_rounds_are_separate(root):
    sample, sp = setup(root)
    save(root, sample, sp, 1, round_="round1")
    p = save(root, sample, sp, 2, round_="round2")
    assert p.name == "submission001.csv" and p.parent.name == "round2"
    assert (root / "submissions/reports/round2/submission001.json").exists()
    with pytest.raises(ValueError):
        M.round_dir("round3")


def test_record_upload_shows_observed_lb_only(root):
    sample, sp = setup(root)
    save(root, sample, sp, 1, "a", 0.8)
    save(root, sample, sp, 2, "b", 0.7)
    M.record_upload("round1", "submission002", 0.7123, "2026-12-03")
    log = M.read_log("round1").set_index("submission_id")
    assert str(log.loc["submission002", "uploaded"]) == "True"
    best = (root / "submissions/round1/BEST_SUBMISSIONS.md").read_text(encoding="utf-8")
    assert "0.7123" in best and best.count("not uploaded") == 1
    # ranking still by validation, not by the public score
    assert best.index("| 1 | submission001") > 0

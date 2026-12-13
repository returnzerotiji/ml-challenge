"""End-to-end pipeline test on SYNTHETIC data in a temp project root.
Never reads or writes real competition data or the real registry."""
import importlib

import numpy as np
import pandas as pd
import pytest

from src.utils.core import ROOT as REAL_ROOT, deep_merge, load_config

CFGS = (REAL_ROOT / "configs/default.yaml", REAL_ROOT / "configs/validation.yaml")

MODULES = ["src.utils.core", "src.data.io", "src.run_cv", "src.submission.make",
           "src.ensemble.blend", "src.evaluation.report", "src.data.audit"]


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n_tr, n_te = 800, 300

    def frame(n, prefix):
        x1, x2 = rng.normal(size=n), rng.normal(size=n)
        cat = rng.choice(["a", "b", "c", "d"], n)
        x1[rng.random(n) < 0.1] = np.nan
        return pd.DataFrame({"ID": [f"{prefix}{i:05d}" for i in range(n)], "x1": x1, "x2": x2, "cat": cat})

    tr, te = frame(n_tr, "TR"), frame(n_te, "TE")
    logit = np.nan_to_num(tr.x1) * 1.5 - tr.x2 + (tr.cat == "a") * 1.0
    tr["label"] = (rng.random(n_tr) < 1 / (1 + np.exp(-logit))).astype(int)
    tr["yreg"] = logit + rng.normal(scale=0.3, size=n_tr)
    raw = tmp_path / "data/raw/round1"
    raw.mkdir(parents=True)
    tr.to_csv(raw / "train.csv", index=False)
    te.to_csv(raw / "test.csv", index=False)
    te[["ID"]].assign(Target=0.5).to_csv(raw / "sample.csv", index=False)
    for m in MODULES:
        mod = importlib.import_module(m)
        monkeypatch.setattr(mod, "ROOT", tmp_path, raising=False)
        if hasattr(mod, "REGISTRY"):
            monkeypatch.setattr(mod, "REGISTRY", tmp_path / "experiments/results/registry.jsonl")
    return tmp_path


def cfg_for(task="binary", metric="roc_auc", prediction="proba", target="label", **over):
    base = load_config(*CFGS)
    base = deep_merge(base, {
        "paths": {"train": "train.csv", "test": "test.csv", "sample_submission": "sample.csv"},
        "data": {"train_target_col": target, "id_col": "ID", "submission_target_col": "Target"},
        "task": {"type": task, "metric": metric, "prediction": prediction, "submission_format": "csv",
                 "clip": [0, 1] if prediction == "proba" else None},
        "validation": {"scheme": "stratified_kfold", "n_splits": 3, "holdout_frac": 0.15},
        "model": {"num_boost_round": 60, "early_stopping_rounds": 20},
    })
    return deep_merge(base, over)


def test_binary_full_flow(tmp_root):
    from src.ensemble.blend import blend
    from src.evaluation.report import write
    from src.run_cv import run
    from src.submission.make import build

    r1 = run(cfg_for(exp_id="t_lgbm", model={"name": "lgbm"}))
    r2 = run(cfg_for(exp_id="t_lin", model={"name": "linear"}, features={"families": ["missing_ind", "freq_enc"]}))
    r3 = run(cfg_for(exp_id="t_te", model={"name": "lgbm"}, features={"families": ["target_enc"]}))
    for r in (r1, r2, r3):
        assert 0.7 < r["oof_score"] <= 1.0 and r["holdout_score"] is not None
        assert len(r["fold_scores"]) == 3
    assert r1["fold_key"] == r2["fold_key"]  # identical folds across experiments
    with pytest.raises(SystemExit):  # no silent overwrite
        run(cfg_for(exp_id="t_lgbm", model={"name": "lgbm"}))
    b = blend("t_blend", ["t_lgbm", "t_lin"])
    assert set(b["weights"]) == {"t_lgbm", "t_lin"} and abs(sum(b["weights"].values()) - 1) < 1e-6
    paths = [build(e) for e in ("t_lgbm", "t_blend")]
    assert [p.name for p in paths] == ["submission001.csv", "submission002.csv"]
    for p in paths:
        sub = pd.read_csv(p)
        assert list(sub.columns) == ["ID", "Target"] and len(sub) == 300 and sub.Target.between(0, 1).all()
    write("round1")
    assert (tmp_root / "research/BEST_RESULTS_round1.md").exists()


def test_regression_and_labels(tmp_root):
    from src.run_cv import run
    from src.submission.make import build
    r = run(cfg_for(task="regression", metric="rmse", prediction="value", target="yreg",
                    exp_id="t_reg", model={"name": "lgbm"}, validation={"scheme": "kfold"}))
    y = pd.read_csv(tmp_root / "data/raw/round1/train.csv").yreg
    assert r["oof_score"] < 0.8 * y.std()  # clearly beats the predict-the-mean baseline
    build("t_reg")
    r = run(cfg_for(metric="accuracy", prediction="label", exp_id="t_lab", model={"name": "lgbm"}))
    sub = pd.read_csv(build("t_lab"))
    assert set(sub.Target.unique()) <= {0, 1}


def test_tbd_config_refused():
    from src.run_cv import run
    # default.yaml is now the real Round 1 config (no TBD left), so inject one explicitly; otherwise this
    # test would run a real CV and append an "x" record to the project registry (happened 2026-12-03).
    cfg = load_config(*CFGS) | {"exp_id": "x"}
    cfg["task"] = {**cfg["task"], "metric": "TBD"}
    with pytest.raises(ValueError, match="TBD"):
        run(cfg)


def test_audit_runs_without_and_with_target(tmp_root):
    from src.data.audit import audit
    cfg = cfg_for()
    cfg["data"]["train_target_col"] = "TBD"            # before target is known
    text = open(audit(cfg), encoding="utf-8").read()
    assert "Adversarial validation" in text and "skipped" in text
    text = open(audit(cfg_for()), encoding="utf-8").read()
    assert "leakage screen" in text and "TR00000" not in text  # no raw IDs leak into report

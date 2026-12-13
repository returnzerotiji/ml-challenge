"""Clean reproduction of Round 2 submission002 (r2_e003_e001_cw) from the raw files.

Usage:  python -m research.modelling.r2_reproduce_sub002

Steps (nothing existing is overwritten; outputs go to data/repro/round2 + repro_* artefacts, all gitignored):
  1. rebuild v1 features from data/raw/round2 (src.features.r2_ships --version v1) and compare with
     data/processed/r2_*_v1.parquet
  2. regenerate the CV folds from the config seed and compare with the saved fold file
  3. re-run r2_e001 (same config, features from step 1) into a separate registry
  4. re-fit the nested class weights (r2_e003) on it
  5. compare predicted labels with submissions/round2/submission002.csv
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd

from src import run_cv
from src.ensemble import classweights
from src.utils.core import ROOT, deep_merge, load_config, read_jsonl
from src.validation.splits import make_folds

REPRO = ROOT / "data/repro/round2"


def main():
    REPRO.mkdir(parents=True, exist_ok=True)
    # 1. features
    subprocess.run([sys.executable, "-m", "src.features.r2_ships", "--version", "v1", "--out", str(REPRO)],
                   cwd=ROOT, check=True)
    for s in ("train", "test", "unl"):
        pd.testing.assert_frame_equal(pd.read_parquet(REPRO / f"r2_{s}_v1.parquet"),
                                      pd.read_parquet(ROOT / f"data/processed/r2_{s}_v1.parquet"))
    print("[ok] v1 features rebuilt from raw are identical to data/processed (train, test, unl)")

    # 2. folds
    cfg = load_config("experiments/configs/r2_e001_lgbm_base.yaml")
    v, d = cfg["validation"], cfg["data"]
    tr = pd.read_parquet(REPRO / "r2_train_v1.parquet")
    folds = make_folds(tr, d["train_target_col"], cfg["task"]["type"], v["scheme"], v["n_splits"],
                       v.get("n_repeats", 1), cfg["seed"], d.get("group_col"), d.get("time_col"))
    rec0 = [r for r in read_jsonl(run_cv.REGISTRY) if r["exp_id"] == "r2_e001_lgbm_base"][-1]
    saved = pd.read_parquet(ROOT / f"artifacts/oof/folds_{rec0['fold_key']}.parquet")
    assert folds.reset_index(drop=True).equals(saved.reset_index(drop=True)), "fold mismatch"
    print("[ok] folds regenerated from the config seed are identical to the saved fold file")

    # 3-4. model + nested class weights, in a separate registry
    run_cv.REGISTRY = REPRO / "registry.jsonl"
    if run_cv.REGISTRY.exists():
        run_cv.REGISTRY.unlink()
    rcfg = deep_merge(cfg, {"exp_id": "repro_r2_e001",
                            "paths": {"train": "../../repro/round2/r2_train_v1.parquet",
                                      "test": "../../repro/round2/r2_test_v1.parquet"}})
    r = run_cv.run(rcfg)
    print(f"[..] repro e001 OOF {r['oof_score']:.6f} (registered {rec0['oof_score']:.6f})")
    classweights.run("repro_r2_e003", "repro_r2_e001")

    def labels(path, classes):
        p = pd.read_parquet(path)
        return p.iloc[:, 0].to_numpy(), np.array(classes)[p[[c for c in p.columns if c.startswith("p_")]].to_numpy().argmax(1)]

    ids, lab = labels(ROOT / "experiments/predictions/repro_r2_e003_test.parquet", rec0["classes"])
    sub = pd.read_csv(ROOT / "submissions/round2/submission002.csv").set_index("id").label
    same = (sub.reindex(ids).to_numpy() == lab).mean()
    o_new = pd.read_parquet(ROOT / "artifacts/oof/repro_r2_e001.parquet")
    o_old = pd.read_parquet(ROOT / "artifacts/oof/r2_e001_lgbm_base.parquet")
    pc = [c for c in o_old.columns if c.startswith("p_")]
    print(f"[..] max |OOF prob diff| e001 vs repro: {np.abs(o_new[pc].to_numpy() - o_old[pc].to_numpy()).max():.2e}")
    print(f"[{'ok' if same == 1 else '!!'}] labels identical to submission002.csv: {same * 100:.2f}% of {len(ids):,}")


if __name__ == "__main__":
    main()

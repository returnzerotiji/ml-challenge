"""Clean reproduction of Round 2 submission003 (r2_e014_blend_seq_cw) from the raw files.

Usage:  python -m research.modelling.r2_reproduce_sub003

Everything is rebuilt into data/repro/round2 (gitignored) with repro3_* experiment ids in a SEPARATE registry:
  1. v1 features from raw (src.features.r2_ships --version v1)          == data/processed/r2_*_v1.parquet
  2. sequence tensors from raw (src.models.r2_seqnet build)              == data/interim/r2_seq_*.npz
  3. CV folds regenerated from the config seed                          == saved fold file
  4. GBDT r2_e001 re-run                                                 == registered OOF / test probabilities
  5. sequence net r2_e012 re-trained on the GPU (deterministic)          == registered OOF / test probabilities
  6. nested blend + class weights (alpha / weights fitted on all OOF)     -> labels == submission003.csv
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd

from src import run_cv
from src.ensemble import nested_blend_cw
from src.models import r2_seqnet
from src.utils.core import ROOT, deep_merge, load_config, read_jsonl
from src.validation.splits import make_folds

REPRO = ROOT / "data/repro/round2"


def same_probs(a: str, b: str) -> float:
    x, y = pd.read_parquet(ROOT / a), pd.read_parquet(ROOT / b)
    pc = [c for c in x.columns if c.startswith("p_")]
    assert (x.iloc[:, 0].values == y.iloc[:, 0].values).all(), "row order differs"
    return float(np.abs(x[pc].to_numpy() - y[pc].to_numpy()).max())


def main():
    (REPRO / "seq").mkdir(parents=True, exist_ok=True)
    orig = {r["exp_id"]: r for r in read_jsonl(run_cv.REGISTRY)}
    # 1. features
    subprocess.run([sys.executable, "-m", "src.features.r2_ships", "--version", "v1", "--out", str(REPRO)],
                   cwd=ROOT, check=True, capture_output=True)
    for s in ("train", "test", "unl"):
        pd.testing.assert_frame_equal(pd.read_parquet(REPRO / f"r2_{s}_v1.parquet"),
                                      pd.read_parquet(ROOT / f"data/processed/r2_{s}_v1.parquet"))
    print("[ok] 1. v1 features rebuilt from raw are identical")
    # 2. sequence tensors
    r2_seqnet.CACHE = REPRO / "seq"
    r2_seqnet.build()
    for s in ("train", "test"):
        a, b = np.load(REPRO / f"seq/r2_seq_{s}.npz"), np.load(ROOT / f"data/interim/r2_seq_{s}.npz")
        for k in ("S", "lens", "ids", "static", "channels"):
            assert np.array_equal(a[k], b[k]), f"{s}:{k} differs"
    print("[ok] 2. sequence tensors rebuilt from raw are identical (train, test)")
    # 3. folds
    cfg = load_config("experiments/configs/r2_e001_lgbm_base.yaml")
    v, d = cfg["validation"], cfg["data"]
    tr = pd.read_parquet(REPRO / "r2_train_v1.parquet")
    folds = make_folds(tr, d["train_target_col"], "multiclass", v["scheme"], v["n_splits"], 1, cfg["seed"],
                       d["group_col"], d.get("time_col"))
    saved = pd.read_parquet(ROOT / f"artifacts/oof/folds_{orig['r2_e001_lgbm_base']['fold_key']}.parquet")
    assert folds.reset_index(drop=True).equals(saved.reset_index(drop=True))
    print("[ok] 3. folds regenerated from the config seed are identical")
    # 4-6 in a separate registry
    run_cv.REGISTRY = REPRO / "registry_sub003.jsonl"
    if run_cv.REGISTRY.exists():
        run_cv.REGISTRY.unlink()
    run_cv.run(deep_merge(cfg, {"exp_id": "repro3_r2_e001",
                                "paths": {"train": "../../repro/round2/r2_train_v1.parquet",
                                          "test": "../../repro/round2/r2_test_v1.parquet"}}))
    o, n = orig["r2_e001_lgbm_base"]["artifacts"], {"oof": "artifacts/oof/repro3_r2_e001.parquet",
                                                    "test": "experiments/predictions/repro3_r2_e001_test.parquet"}
    print(f"[..] 4. GBDT e001: max |prob diff| OOF {same_probs(o['oof'], n['oof']):.2e}, "
          f"test {same_probs(o['test'], n['test']):.2e}")
    r2_seqnet.cv("repro3_r2_e012", epochs=14, base_exp="repro3_r2_e001")
    o = orig["r2_e012_seqnet"]["artifacts"]
    print(f"[..] 5. seqnet e012 (GPU): max |prob diff| OOF "
          f"{same_probs(o['oof'], 'artifacts/oof/repro3_r2_e012.parquet'):.2e}, test "
          f"{same_probs(o['test'], 'experiments/predictions/repro3_r2_e012_test.parquet'):.2e}")
    nested_blend_cw.run("repro3_r2_e014", "repro3_r2_e001", "repro3_r2_e012", bar=0.3752, register=True,
                        override="reproduction of submission003")
    rec = [r for r in read_jsonl(run_cv.REGISTRY) if r["exp_id"] == "repro3_r2_e014"][-1]
    te = pd.read_parquet(ROOT / rec["artifacts"]["test"])
    pc = [c for c in te.columns if c.startswith("p_")]
    lab = np.array(rec["classes"])[te[pc].to_numpy().argmax(1)]
    sub = pd.read_csv(ROOT / "submissions/round2/submission003.csv").set_index("id").label
    same = (sub.reindex(te.id).to_numpy() == lab).mean()
    print(f"[..] 6. blend alpha {rec['alpha']} (registered {orig['r2_e014_blend_seq_cw']['alpha']}), "
          f"nested {rec['nested_score']:.6f} (registered {orig['r2_e014_blend_seq_cw']['nested_score']:.6f})")
    print(f"[{'ok' if same == 1 else '!!'}] labels identical to submission003.csv: {same * 100:.2f}% of {len(te):,}")


if __name__ == "__main__":
    main()

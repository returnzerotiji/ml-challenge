"""Clean reproduction of submission004 (e024 = equal average of e021 + e023 x2) from the RAW files.

Everything is written under data/repro/sub004/ (gitignored); nothing existing is read except the raw data and,
at the end, the originals it is compared against. The script refuses to run if that folder already exists.
  1. rebuild v1..v4 and v5 features from data/raw/round1 -> data/repro/sub004/processed/
  2. compare them with data/processed/r1_{train,test}_v5.parquet
  3. regenerate the folds from the config seed (not copied) and compare with the saved fold file
  4. re-run the three CV configs (same exp_ids, separate registry) and average them
  5. compare OOF score, test probabilities and all 10,000 labels with e024 / submission004.csv

Usage: python -m research.modelling.r1_reproduce_sub004
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import src.run_cv as run_cv
from src.features.r1_vibration import build, build_v5
from src.utils.core import ROOT, load_config

REPRO = ROOT / "data/repro/sub004"
CFGS = ["r1_e021_combo_g1g4", "r1_e023_combo_g1g4_seeds45", "r1_e023_combo_g1g4_seeds48"]
FKEY = "round1_stratified_kfold_k5_r1_s42_h0.0"
PC = [f"p_{i}" for i in range(5)]
CL = np.array(["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"])


def main():
    if REPRO.exists():
        raise SystemExit(f"{REPRO} exists; refusing to overwrite. Remove it deliberately to re-run.")
    proc = REPRO / "processed"
    proc.mkdir(parents=True)
    L = [f"# Reproduction of submission004 ({time.strftime('%Y-%m-%d %H:%M')})\n"]

    # 1-2. features from raw
    t = time.time()
    for split in ("train", "test"):
        build(split, chunk=500, version="v4").to_parquet(proc / f"r1_{split}_v4.parquet", index=False)
        F5 = build_v5(split, src_dir=proc)
        F5.to_parquet(proc / f"r1_{split}_v5.parquet", index=False)
        O5 = pd.read_parquet(ROOT / f"data/processed/r1_{split}_v5.parquet")
        assert list(F5.columns) == list(O5.columns), f"{split}: column mismatch"
        num = [c for c in F5.columns if pd.api.types.is_numeric_dtype(F5[c])]
        oth = [c for c in F5.columns if c not in num]
        a, b = F5[num].to_numpy(float), O5[num].to_numpy(float)
        same_nan = (np.isnan(a) == np.isnan(b)).all()
        maxdiff = float(np.nanmax(np.abs(a - b)))
        exact = bool(same_nan and np.array_equal(np.nan_to_num(a), np.nan_to_num(b)) and F5[oth].equals(O5[oth]))
        L.append(f"- features {split}: {F5.shape}, identical={exact}, max |diff| {maxdiff:.3g}, NaN pattern same={same_nan}")
    L.append(f"- feature rebuild {time.time() - t:.0f}s")

    # 3-4. CV re-runs into the repro tree (run_cv writes everything under its ROOT)
    run_cv.ROOT = REPRO
    run_cv.REGISTRY = REPRO / "experiments/results/registry.jsonl"
    rel = "../../repro/sub004/processed"            # relative to raw_dir data/raw/round1
    t = time.time()
    for e in CFGS:
        cfg = load_config(f"experiments/configs/{e}.yaml")
        cfg["paths"]["train"], cfg["paths"]["test"] = f"{rel}/r1_train_v5.parquet", f"{rel}/r1_test_v5.parquet"
        run_cv.run(cfg)
    L.append(f"- 3 CV runs {time.time() - t:.0f}s")
    fn, fo_ = (pd.read_parquet(p / f"artifacts/oof/folds_{FKEY}.parquet") for p in (REPRO, ROOT))
    L.append(f"- folds regenerated from seed identical to saved: {fn.sort_values(['repeat', 'row_idx']).reset_index(drop=True).equals(fo_.sort_values(['repeat', 'row_idx']).reset_index(drop=True))}")

    # 5. average and compare
    O = [pd.read_parquet(REPRO / f"artifacts/oof/{e}.parquet") for e in CFGS]
    T = [pd.read_parquet(REPRO / f"experiments/predictions/{e}_test.parquet") for e in CFGS]
    Po, Pt = np.mean([f[PC].to_numpy() for f in O], 0), np.mean([f[PC].to_numpy() for f in T], 0)
    y = O[0].y.to_numpy()
    oof = f1_score(y, Po.argmax(1), average="macro")
    ref_o = pd.read_parquet(ROOT / "artifacts/oof/r1_e024_g1g4_9seeds.parquet")
    ref_t = pd.read_parquet(ROOT / "experiments/predictions/r1_e024_g1g4_9seeds_test.parquet")
    assert (ref_t.id.values == T[0].id.values).all() and (ref_o.id.values == O[0].id.values).all()
    sub = pd.read_csv(ROOT / "submissions/round1/submission004.csv").set_index("id").label.loc[T[0].id].to_numpy()
    lab = CL[Pt.argmax(1)]
    for e, f in zip(CFGS, O):
        L.append(f"- {e}: OOF macro-F1 {f1_score(y, f[PC].to_numpy().argmax(1), average='macro'):.6f}")
    L.append(f"- 9-seed OOF macro-F1 {oof:.6f} (e024 0.970269); max |OOF prob diff| vs e024 {np.abs(Po - ref_o[PC].to_numpy()).max():.3g}")
    L.append(f"- max |test prob diff| vs e024 {np.abs(Pt - ref_t[PC].to_numpy()).max():.3g}")
    L.append(f"- **labels identical to submission004.csv: {int((lab == sub).sum())} / {len(sub)}**")
    (REPRO / "REPRO_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

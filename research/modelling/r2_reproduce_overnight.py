"""Bit-exact reproduction of an overnight ensemble submission from the raw files.

Usage:  python -m research.modelling.r2_reproduce_overnight <ensemble_exp_id> <submissionNNN> [<simplex step>]

Everything is rebuilt under data/repro/round2_overnight (gitignored) with a SEPARATE registry:
  1. v1 features from raw                         == data/processed/r2_*_v1.parquet
  2. v1 + seq2 sequence tensors from raw          == data/interim/r2_seq*_{train,test}.npz
  3. GBDT r2_e001 re-run                          == registered OOF / test probabilities
  4. every sequence member retrained (GPU, deterministic, recorded params) == registered OOF / test probabilities
  5. the ensemble rule (nested member weights + class weights) refitted -> labels == submissions/round2/<sub>.csv
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd

from src import run_cv
from src.ensemble import nested_blend_cw as nb
from src.models import r2_seqnet, r2_seqnet2
from src.utils.core import ROOT, deep_merge, load_config, read_jsonl

REPRO = ROOT / "data/repro/round2_overnight"


def maxdiff(a: str, b: str) -> float:
    x, y = pd.read_parquet(ROOT / a), pd.read_parquet(ROOT / b)
    pc = [c for c in x.columns if c.startswith("p_")]
    assert (x.iloc[:, 0].values == y.iloc[:, 0].values).all(), "row order differs"
    return float(np.abs(x[pc].to_numpy() - y[pc].to_numpy()).max())


def main(ens_id: str, sub: str, step: float = 0.1):
    orig = {r["exp_id"]: r for r in read_jsonl(run_cv.REGISTRY)}
    ens = orig[ens_id]
    members = ens["members"]
    (REPRO / "seq").mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "src.features.r2_ships", "--version", "v1", "--out", str(REPRO)],
                   cwd=ROOT, check=True, capture_output=True)
    for s in ("train", "test", "unl"):
        pd.testing.assert_frame_equal(pd.read_parquet(REPRO / f"r2_{s}_v1.parquet"),
                                      pd.read_parquet(ROOT / f"data/processed/r2_{s}_v1.parquet"))
    print("[ok] 1. v1 features identical")
    r2_seqnet.CACHE = REPRO / "seq"
    r2_seqnet.build()
    r2_seqnet2.build()                      # uses r2_seqnet.CACHE (patched)
    for pre in ("r2_seq", "r2_seq2"):
        for s in ("train", "test"):
            a, b = np.load(REPRO / f"seq/{pre}_{s}.npz"), np.load(ROOT / f"data/interim/{pre}_{s}.npz")
            for k in ("S", "lens", "ids", "static", "channels"):
                assert np.array_equal(a[k], b[k]), f"{pre}_{s}:{k} differs"
    print("[ok] 2. sequence tensors (v1 + seq2) identical")
    run_cv.REGISTRY = REPRO / "registry.jsonl"
    if run_cv.REGISTRY.exists():
        run_cv.REGISTRY.unlink()
    cfg = load_config("experiments/configs/r2_e001_lgbm_base.yaml")
    rid = {}
    run_cv.run(deep_merge(cfg, {"exp_id": "ro_r2_e001"}))
    rid["r2_e001_lgbm_base"] = "ro_r2_e001"
    o = orig["r2_e001_lgbm_base"]["artifacts"]
    print(f"[..] 3. GBDT e001 max |diff| OOF {maxdiff(o['oof'], 'artifacts/oof/ro_r2_e001.parquet'):.2e}, "
          f"test {maxdiff(o['test'], 'experiments/predictions/ro_r2_e001_test.parquet'):.2e}")
    for m in members:
        if m == "r2_e001_lgbm_base":
            continue
        rec, new = orig[m], f"ro_{m}"
        p = rec["config"]["model"]["params"]
        if rec["model"] == "seqnet":
            r2_seqnet.cv(new, epochs=p["epochs"], seed=p.get("seed", 42), base_exp="ro_r2_e001",
                         arch=p.get("arch", "strided"), width=p.get("width", 96))
        else:
            r2_seqnet2.cv(new, p["model"], p["tensors"], p["drop_groups"], p["loss"], p["epochs"], p["seed"],
                          base_exp="ro_r2_e001")
        rid[m] = new
        print(f"[..] 4. {m}: max |diff| OOF {maxdiff(rec['artifacts']['oof'], f'artifacts/oof/{new}.parquet'):.2e}, "
              f"test {maxdiff(rec['artifacts']['test'], f'experiments/predictions/{new}_test.parquet'):.2e}")
    exps = [rid[m] for m in members]
    recs, Ps, Ts, y, fold_of, ids, t0, pc = nb.load_members(exps)
    combos = nb.simplex(len(exps), step)
    wts, w = nb.fit_full(Ps, y, len(pc), combos)
    lab = np.array(recs[0]["classes"])[(sum(wj * Tj for wj, Tj in zip(wts, Ts)) * w).argmax(1)]
    s = pd.read_csv(ROOT / f"submissions/round2/{sub}.csv").set_index("id").label
    same = (s.reindex(t0.iloc[:, 0]).to_numpy() == lab).mean()
    print(f"[..] 5. member weights {tuple(round(float(x), 2) for x in wts)} (registered {ens.get('member_weights')})")
    print(f"[{'ok' if same == 1 else '!!'}] labels identical to {sub}.csv: {same * 100:.2f}% of {len(lab):,}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.1)

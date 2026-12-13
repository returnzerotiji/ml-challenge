"""Export OOF / test probability matrices for ensembling elsewhere (aggregates only, no raw rows).

Usage:  python -m research.modelling.tab1_export <exp> [<exp> ...]
Writes artifacts/tab1_gpu/<exp>_oof.npy (25000 x 18, rows in oof_ids.npy order) and <exp>_test.npy (15000 x 18, rows
in test_ids.npy order) plus oof_ids.npy, oof_y.npy, test_ids.npy, classes.json, folds.npy (persisted fold per OOF row).
"""
from __future__ import annotations

import json
import sys

import numpy as np

from src.ensemble.nested_blend_cw import load_members
from src.utils.core import ROOT

OUT = ROOT / "artifacts/tab1_gpu"


def main(exps):
    OUT.mkdir(parents=True, exist_ok=True)
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members(list(exps))
    np.save(OUT / "oof_ids.npy", ids.astype(str))
    np.save(OUT / "oof_y.npy", y)
    np.save(OUT / "folds.npy", fold_of)
    np.save(OUT / "test_ids.npy", t0.iloc[:, 0].to_numpy().astype(str))
    (OUT / "classes.json").write_text(json.dumps(recs[0]["classes"]), encoding="utf-8")
    for e, P, T in zip(exps, Ps, Ts):
        np.save(OUT / f"{e}_oof.npy", P.astype(np.float32))
        np.save(OUT / f"{e}_test.npy", T.astype(np.float32))
        print(f"exported {e}: oof {P.shape}, test {T.shape}")


if __name__ == "__main__":
    main(sys.argv[1:])

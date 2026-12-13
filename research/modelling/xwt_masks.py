"""Tab 3 hard-evidence masks ('tells') for the cross-worktree ensemble, computed with Tab 3's own code and data in the
../hack4hack-wt-shift worktree (read-only) and stored here as artifacts/xwt/evidence_masks.npz. No label is read: a rule
only says WHICH ships it covers (identity_swap: hull dimensions change mid-track; mpa_fishing: fishing-type track that
starts within 10 km of a protected zone). Reliabilities are estimated later, inside the training folds.

Run it as a script from a directory outside this repo, so that `research` resolves to the Tab 3 worktree:
    cd <scratch dir> && <repo>/.venv/Scripts/python.exe <repo>/research/modelling/xwt_masks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2]
SHIFT = MAIN.parent / "hack4hack-wt-shift"
sys.path.insert(0, str(SHIFT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from research.tab3_shift import evidence as ev  # noqa: E402  (Tab 3 worktree)

if not Path(ev.__file__).resolve().is_relative_to(SHIFT.resolve()):
    raise SystemExit(f"imported the wrong evidence module: {ev.__file__}")

out = {}
for split in ("train", "test"):
    ids = pd.read_parquet(SHIFT / f"data/processed/r2_{split}_v1.parquet", columns=["id"]).id.to_numpy().astype(str)
    out[f"{split}_ids"] = ids
    for c, m in ev.rules(split).items():
        out[f"{split}__{c}"] = np.asarray(m, dtype=bool)
        print(f"{split}: rule {c} covers {int(m.sum())} of {len(ids)} ships")
(MAIN / "artifacts/xwt").mkdir(parents=True, exist_ok=True)
np.savez(MAIN / "artifacts/xwt/evidence_masks.npz", **out)
print("wrote artifacts/xwt/evidence_masks.npz")

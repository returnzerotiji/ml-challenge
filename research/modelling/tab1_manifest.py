"""Manifest for the Tab-1 probability exports (artifacts/tab1_gpu/MANIFEST.md): per exported model its standalone
OOF macro-F1, fold scores, test argmax research_survey / max-class share, mean p(research) on OOF vs test, the tab1
gate verdict of its blend, and an alignment check of every matrix against oof_ids.npy / test_ids.npy.

Usage:  python -m research.modelling.tab1_manifest
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import run_cv
from src.utils.core import ROOT, read_jsonl

OUT = ROOT / "artifacts/tab1_gpu"


def _md(rows: list[dict]) -> str:
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main():
    cl = json.loads((OUT / "classes.json").read_text(encoding="utf-8"))
    r = cl.index("research_survey")
    y, folds = np.load(OUT / "oof_y.npy"), np.load(OUT / "folds.npy")
    oof_ids, test_ids = np.load(OUT / "oof_ids.npy"), np.load(OUT / "test_ids.npy")
    reg = {x["exp_id"]: x for x in read_jsonl(run_cv.REGISTRY)}
    gate_lines = {}                                # last decision per Tab-1 gate / model id
    for d in read_jsonl(ROOT / "experiments/results/decisions.jsonl"):
        e = d.get("exp_id", "")
        if e.startswith(("r2_e033_blend_g1", "r2_e034_blend_g2", "r2_e035_g3")) or "_t1_" in e:
            gate_lines[e] = f"{d.get('status')}: {d.get('reason', '')}"
    rows = []
    for f in sorted(OUT.glob("*_oof.npy")):
        e = f.name[:-len("_oof.npy")]
        P, T = np.load(f), np.load(OUT / f"{e}_test.npy")
        rec = reg.get(e, {})
        ok = P.shape == (len(oof_ids), len(cl)) and T.shape == (len(test_ids), len(cl))
        if rec.get("artifacts", {}).get("oof"):
            ids = pd.read_parquet(ROOT / rec["artifacts"]["oof"], columns=[rec.get("config", {}).get("data", {}).get(
                "id_col", "id")]).iloc[:, 0].astype(str).to_numpy()
            ok &= bool((ids == oof_ids).all())
        f1 = rec.get("oof_score")
        mix = pd.Series(T.argmax(1)).value_counts(normalize=True) * 100
        rows.append({"exp": e, "standalone OOF": f"{f1:.4f}" if f1 else "-",
                     "folds": ", ".join(f"{s['score']:.3f}" for s in rec.get("fold_scores", [])) or "-",
                     "test research % (argmax)": f"{mix.get(r, 0):.1f}", "test max class %": f"{mix.iloc[0]:.1f}",
                     "mean p(research) OOF -> test": f"{P[:, r].mean():.3f} -> {T[:, r].mean():.3f}",
                     "rows aligned": "yes" if ok else "NO"})
    lines = ["# Tab-1 GPU exports (artifacts/tab1_gpu)", "",
             "Every `<exp>_oof.npy` is 25,000 x 18 in `oof_ids.npy` row order (labels `oof_y.npy`, persisted fold per row "
             "`folds.npy`, class order `classes.json`); every `<exp>_test.npy` is 15,000 x 18 in `test_ids.npy` order. "
             "OOF rows are out-of-fold predictions on the exact 5 r2 folds; test = mean of the 5 fold models.", "",
             _md(rows), "", "## Tab-1 gate verdicts (e001 + e012 + e023 + e025 + member, "
             "nested member + class weights; bar nested >= 0.3715, >= 4/5 folds, max class <= 17%, research <= 15%)", ""]
    lines += [f"- `{k}`: {v}" for k, v in sorted(gate_lines.items())] or ["- (none yet)"]
    (OUT / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Why did submission005 (nested 0.3831) score 0.3924 public, below submission003 (0.3963) / submission004 (0.3961)?
Aggregates only: test class shares, sub004 -> sub005 label transitions, the submission005 pipeline with one component
removed at a time (evidence rules, smoothing), and which member families move the classes in question between the
Arabian Sea (OOF) and the Bay of Bengal (test). Submission files are only read.

  python -m research.modelling.xwt_diag
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json

import numpy as np
import pandas as pd

from research.modelling import xwt_ensemble as X
from research.modelling import xwt_submit as S
from src.utils import core

KEY = ["unlicensed_fishing", "purse_seining", "sanctions_tanker", "research_survey", "longlining", "trawling",
       "mpa_fishing", "identity_swap", "at_anchor", "cargo_transit", "tanker_transit", "rendezvous_wait"]


def main():
    D = X._data()
    cl = np.array([str(c) for c in D["classes"]])
    y = D["y"]
    sample = pd.read_csv(core.ROOT / "data/raw/round2/sample_submission.csv", dtype=str)
    subs = {}
    for n in ("003", "004", "005"):
        s = pd.read_csv(core.ROOT / f"submissions/round2/submission{n}.csv", dtype=str)
        assert (s.id.to_numpy() == sample.id.to_numpy()).all()
        subs[f"sub{n}"] = s.label.to_numpy()
    out = {}
    # 1. test class shares (+ Tab 3's evidence-based Bay of Bengal / Arabian Sea class ratios applied to the AS prior)
    prior = pd.Series(cl[y]).value_counts(normalize=True)
    ratio = json.loads((X.WT_SHIFT / "research/tab3_shift/RESULTS.json").read_text())["class_ratio_BB_over_AS"]
    est = prior * pd.Series(ratio)
    tab = pd.DataFrame({"AS_prior": prior * 100, "BB_est_tab3": est / est.sum() * 100})
    for k, v in subs.items():
        tab[k] = pd.Series(v).value_counts(normalize=True) * 100
    tab = tab.fillna(0).round(2).sort_values("sub004", ascending=False)
    print("== test class shares (%) ==")
    print(tab.to_string())
    out["shares"] = tab.to_dict()
    # 2. transitions submission004 -> submission005
    t = pd.crosstab(pd.Series(subs["sub004"], name="sub004"), pd.Series(subs["sub005"], name="sub005"))
    moves = t.stack()
    moves = moves[[a != b for a, b in moves.index]].sort_values(ascending=False)
    print(f"\n== sub004 -> sub005: {int(moves.sum())} of 15000 labels change; largest moves ==")
    print(moves.head(15).to_string())
    out["moves"] = {f"{a} -> {b}": int(v) for (a, b), v in moves.head(30).items()}
    # 3. submission005's pipeline, one component at a time (same members, equal thirds, nested class weights)
    print("\n== submission005 pipeline, component ablation ==")
    rows = []
    for name in ("D_x6_norules", "D_x6_identity", "D_x6_mpa", "X6_eq_seq6_rules", "X6_eq_seq6_rules+ps"):
        R = X.summarise(S.evaluate(name))
        _, lab = S.labels_in_sample_order(R)
        sh = pd.Series(lab).value_counts(normalize=True) * 100
        rows.append({"variant": name, "nested": round(R["score"], 4), "folds>sub4": R["better4"],
                     "changed_vs_sub004": int((lab != subs["sub004"]).sum()),
                     "changed_vs_sub005": int((lab != subs["sub005"]).sum()),
                     **{c: round(float(sh.get(c, 0)), 2) for c in KEY[:8]}})
    abl = pd.DataFrame(rows).set_index("variant")
    print(abl.to_string())
    out["ablation"] = abl.to_dict()
    # 4. member families: mean probability of each key class, Arabian Sea OOF vs Bay of Bengal test
    fams = {"e001 (GBDT)": ["e001"], "t3_gbdt (aligned)": ["t3_gbdt"], "t3_nets (MLP)": ["t3_nets"],
            "seq3 e012/e023/e025": ["e012", "e023", "e025"], "new seq e032/e043/e055": ["e032", "e043", "e055"],
            "tab2 lgbm5 + cat": ["t2_lgbm5", "t2_cat"]}
    ix = {c: i for i, c in enumerate(cl)}
    rows = []
    for f, ms in fams.items():
        o = sum(D[f"{m}__oof"] for m in ms) / len(ms)
        te = sum(D[f"{m}__test"] for m in ms) / len(ms)
        r = {"family": f}
        for c in KEY[:5]:
            r[f"{c[:10]} OOF"] = round(float(o[:, ix[c]].mean()) * 100, 2)
            r[f"{c[:10]} test"] = round(float(te[:, ix[c]].mean()) * 100, 2)
        rows.append(r)
    fam = pd.DataFrame(rows).set_index("family")
    print("\n== mean predicted probability (%) per family: Arabian Sea OOF vs Bay of Bengal test ==")
    print(fam.to_string())
    out["families"] = fam.to_dict()
    (X.OUT / "diag_sub005.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

"""Round 2 S1 / S2 gate: submission003's architecture (e001-type GBDT + e012-type sequence net, sequence weight 0.7,
nested class weights) with the shift-adapted members, judged against submission003 (r2_e014_blend_seq_cw).

Designs (declared before any S1 / S2 model was trained):
  ref_sub3        e001 + e012, blend weight chosen per fold on the grid 0..1 (submission003's exact procedure; must
                  re-derive its nested 0.364454)
  ref_sub3_fixed  e001 + e012 at 0.3 / 0.7, nested class weights (the protocol of the S designs)
  s1 / s1_grid    e001 + S1 e012 (pretrained backbone): 0.3 / 0.7 fixed, or the per-fold grid
  s2 / s2_grid    S2a e001 student + S2a e012 student (pseudo-labels: posterior >= 0.6, <= 250 per class)
  s2b / s2b_grid  S2b students (pseudo-labels: top 20% of each predicted class, <= 250 per class; declared after the
                  S2a pick turned out lopsided, before any student was trained)
  s12b / grid     S2b e001 student + S1 pretrained e012 (declared after the S1 blend was scored, before any S2
                  blend: both members improved raw OOF on 5/5 folds)
  s2b_seq / grid  e001 + S2b e012 student; s12b_seq / grid: e001 + e012 student initialised from the S1 backbone and
                  trained with the S2b pseudo-labels (both declared after s12b showed the S2b e001 student floods
                  research_survey, before any s2b blend was scored)
  s2c* / s12c*    as s2b* / s12b*, pseudo-labels from the blend WITHOUT class weights (declared after every s2b blend
                  flooded research_survey, before any S2c model was trained)
Class weights: same coordinate ascent and grid as submission003, chosen on the four training folds; test = the rule
fitted on all OOF rows. Gate sub7 (PASS = all): nested > 0.364454 and better than submission003 on >= 4/5 folds;
research_survey 11-15% and cargo_transit 12-17% of test; largest class <= 17%; no rare-class blow-up: every class with
an Arabian Sea prior < 5% (research_survey excepted) at most 1.5 x its submission003 share + 0.5 pp, and
unlicensed_fishing <= 3.0%. Pick = highest nested score among PASS designs.

  python -m research.modelling.r2_shift_gate score <design> ...
  python -m research.modelling.r2_shift_gate write <design> <exp_id> --note "..."
  python -m research.modelling.r2_shift_gate repro <design> <submission csv>
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
import json

import numpy as np
import pandas as pd

from src import run_cv
from src.ensemble.fastcw import fit_w_fast
from src.ensemble.nested_blend_cw import ALPHAS, fast_f1, load_members
from src.evaluation.decisions import record_decision
from src.utils import core

E001, E012, SUB3 = "r2_e001_lgbm_base", "r2_e012_seqnet", "r2_e014_blend_seq_cw"
S1, S2_001, S2_012 = "r2_e062_s1_ssl_e012", "r2_e064_s2_pl_e001", "r2_e063_s2_pl_e012"
S2B_001, S2B_012 = "r2_e066_s2b_pl_e001", "r2_e065_s2b_pl_e012"
S12B_012 = "r2_e067_s12b_pl_e012"
S2C_001, S2C_012, S12C_012 = "r2_e068_s2c_pl_e001", "r2_e069_s2c_pl_e012", "r2_e070_s12c_pl_e012"
DESIGNS = {"ref_sub3": (E001, E012, "grid"), "ref_sub3_fixed": (E001, E012, 0.7),
           "s1": (E001, S1, 0.7), "s1_grid": (E001, S1, "grid"),
           "s2": (S2_001, S2_012, 0.7), "s2_grid": (S2_001, S2_012, "grid"),
           "s2b": (S2B_001, S2B_012, 0.7), "s2b_grid": (S2B_001, S2B_012, "grid"),
           "s12b": (S2B_001, S1, 0.7), "s12b_grid": (S2B_001, S1, "grid"),
           "s2b_seq": (E001, S2B_012, 0.7), "s2b_seq_grid": (E001, S2B_012, "grid"),
           "s12b_seq": (E001, S12B_012, 0.7), "s12b_seq_grid": (E001, S12B_012, "grid"),
           "s2c": (S2C_001, S2C_012, 0.7), "s2c_grid": (S2C_001, S2C_012, "grid"),
           "s2c_seq": (E001, S2C_012, 0.7), "s2c_seq_grid": (E001, S2C_012, "grid"),
           "s12c_seq": (E001, S12C_012, 0.7), "s12c_seq_grid": (E001, S12C_012, "grid"),
           "s12d_seq": (E001, "r2_e071_s12d_pl_e012", 0.7), "s12d_seq_grid": (E001, "r2_e071_s12d_pl_e012", "grid"),
           "s12e_seq": (E001, "r2_e072_s12e_pl_e012", 0.7), "s12e_seq_grid": (E001, "r2_e072_s12e_pl_e012", "grid")}
OUT = core.ROOT / "artifacts/semi"


def evaluate(design, oof_override=None):
    """Nested evaluation. oof_override = {exp: (oof, test)} replaces registered predictions (reproduction runs)."""
    a_exp, b_exp, alpha = DESIGNS[design]
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members([a_exp, b_exp])
    for i, e in enumerate((a_exp, b_exp)):
        if oof_override and e in oof_override:
            Ps[i], Ts[i] = oof_override[e]
    PA, PB = Ps
    alphas = ALPHAS if alpha == "grid" else [alpha]

    def fit(rows):
        best = (-1.0, None, None)
        for a in alphas:
            w, s = fit_w_fast((1 - a) * PA[rows] + a * PB[rows], y[rows], 18)
            if s > best[0] + 1e-12:
                best = (s, a, w)
        return best[1], best[2]

    pred, adj, per, al = np.zeros(len(y), dtype=int), np.zeros_like(PA), [], []
    for k in range(5):
        va = fold_of == k
        a, w = fit(fold_of != k)
        M = ((1 - a) * PA[va] + a * PB[va]) * w
        adj[va], pred[va] = M / M.sum(1, keepdims=True), M.argmax(1)
        per.append(fast_f1(y[va], pred[va], 18))
        al.append(float(a))
    a, w = fit(np.ones(len(y), dtype=bool))
    MT = ((1 - a) * Ts[0] + a * Ts[1]) * w
    return {"design": design, "members": [a_exp, b_exp], "score": fast_f1(y, pred, 18), "per": np.array(per),
            "fold_alpha": al, "alpha": float(a), "cw": w, "pred": pred, "adj": adj, "ids": ids, "y": y,
            "test_adj": MT / MT.sum(1, keepdims=True), "test_pred": MT.argmax(1),
            "tids": t0.iloc[:, 0].to_numpy().astype(str), "classes": np.array(recs[0]["classes"]), "recs": recs, "pc": pc}


def labels(R):
    sample = pd.read_csv(core.ROOT / "data/raw/round2/sample_submission.csv", dtype=str)
    lab = pd.Series(R["classes"][R["test_pred"]], index=R["tids"])
    return sample.id.to_numpy(), lab.reindex(sample.id).to_numpy()


def gate(R):
    reg = {r["exp_id"]: r for r in core.read_jsonl(run_cv.REGISTRY)}
    s3 = float(reg[SUB3]["nested_score"])
    f3 = np.array([f["score"] for f in reg[SUB3]["fold_scores"]])
    sid, lab = labels(R)
    sub3 = pd.read_csv(core.ROOT / "submissions/round2/submission003.csv", dtype=str)
    assert (sub3.id.to_numpy() == sid).all()
    cl = [str(c) for c in R["classes"]]
    sh = (pd.Series(lab).value_counts(normalize=True) * 100).reindex(cl).fillna(0)
    sh3 = (sub3.label.value_counts(normalize=True) * 100).reindex(cl).fillna(0)
    prior = pd.Series(np.bincount(R["y"], minlength=18) / len(R["y"]) * 100, index=cl)
    rare = [c for c in cl if prior[c] < 5 and c != "research_survey"]
    blow = {c: round(float(sh[c]), 2) for c in rare if sh[c] > 1.5 * sh3[c] + 0.5}
    better = int((R["per"] > f3 + 1e-12).sum())
    checks = {"nested > submission003": R["score"] > s3, ">= 4/5 folds better": better >= 4,
              "research 11-15%": 11 <= sh["research_survey"] <= 15, "cargo 12-17%": 12 <= sh["cargo_transit"] <= 17,
              "max class <= 17%": sh.max() <= 17, "no rare-class blow-up": not blow,
              "unlicensed <= 3.0%": sh["unlicensed_fishing"] <= 3.0}
    R.update(better=better, d3=R["score"] - s3, shares=sh.round(2).to_dict(), blowups=blow, checks=checks,
             passed=all(checks.values()), agree_sub3=float((lab == sub3.label.to_numpy()).mean()))
    print(f"RESULT|{R['design']}|{'+'.join(R['members'])}|nested {R['score']:.4f}|vs sub3 {R['d3']:+.4f} "
          f"folds>{better}/5 {np.round(R['per'], 4).tolist()}|alpha full {R['alpha']} per fold {R['fold_alpha']}|"
          f"research {sh['research_survey']:.1f}% cargo {sh['cargo_transit']:.1f}% max {sh.idxmax()} {sh.max():.1f}% "
          f"unlicensed {sh['unlicensed_fishing']:.1f}%|blow-ups {blow}|agree sub3 {R['agree_sub3'] * 100:.1f}%|"
          f"GATE {'PASS' if R['passed'] else 'FAIL'} {[k for k, v in checks.items() if not v]}", flush=True)
    keep = {k: R[k] for k in ("design", "members", "score", "alpha", "fold_alpha", "better", "d3", "shares", "blowups",
                              "passed", "agree_sub3")}
    keep.update(per=R["per"].tolist(), cw=np.round(R["cw"], 6).tolist(), checks={k: bool(v) for k, v in checks.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"gate_{R['design']}.json").write_text(json.dumps(keep, indent=1, default=float))
    return R


def write(design, exp_id, note):
    reg = core.read_jsonl(run_cv.REGISTRY)
    if any(r["exp_id"] == exp_id for r in reg):
        raise SystemExit(f"{exp_id} already registered")
    R = gate(evaluate(design))
    reason = (f"sub7 gate: nested {R['score']:.4f} ({R['d3']:+.4f} vs submission003, {R['better']}/5 folds), research "
              f"{R['shares']['research_survey']:.1f}%, cargo {R['shares']['cargo_transit']:.1f}%")
    if not R["passed"]:
        record_decision(exp_id, "KILLED", reason, "round2")
        raise SystemExit("gate FAILED: nothing written")
    rec0 = R["recs"][0]
    oof_path = core.ROOT / f"artifacts/oof/{exp_id}.parquet"
    of = pd.concat([pd.DataFrame({"id": R["ids"]}), pd.DataFrame(R["adj"], columns=R["pc"])], axis=1)
    of["y"] = R["y"]
    of.to_parquet(oof_path, index=False)
    te_path = core.ROOT / f"experiments/predictions/{exp_id}_test.parquet"
    pd.concat([pd.DataFrame({"id": R["tids"]}), pd.DataFrame(R["test_adj"], columns=R["pc"])], axis=1).to_parquet(
        te_path, index=False)
    sub3 = [r for r in reg if r["exp_id"] == SUB3][-1]
    rec = copy.deepcopy({k: sub3[k] for k in ("round", "metric", "greater_is_better", "fold_key", "classes",
                                              "validation", "config")})
    rec.update({"exp_id": exp_id, **core.run_metadata(), "model": "blend+cw", "design": design,
                "members": R["members"], "alpha": R["alpha"], "fold_alpha": R["fold_alpha"],
                "class_weights": np.round(R["cw"], 4).tolist(), "gate": {k: bool(v) for k, v in R["checks"].items()},
                "fold_scores": [{"repeat": 0, "fold": i, "score": float(s)} for i, s in enumerate(R["per"])],
                "oof_score": float(R["score"]), "nested_score": float(R["score"]), "cv_mean": float(np.mean(R["per"])),
                "cv_std": float(np.std(R["per"], ddof=1)), "holdout_score": None,
                "artifacts": {"oof": str(oof_path.relative_to(core.ROOT)), "test": str(te_path.relative_to(core.ROOT))}})
    rec["config"]["exp_id"] = exp_id
    core.append_jsonl(run_cv.REGISTRY, rec)
    record_decision(exp_id, "KEPT", reason, "round2")
    from src.submission.make import build
    path = build(exp_id, note)
    sid, lab = labels(R)
    same = int((pd.read_csv(path, dtype=str).label.to_numpy() == lab).sum())
    print(f"WRITTEN|{path.relative_to(core.ROOT)}|labels equal to the in-memory decision: {same}/{len(lab)}")


def repro(design, csv, override=None):
    R = evaluate(design, override)
    sid, lab = labels(R)
    sub = pd.read_csv(core.ROOT / csv, dtype=str)
    same = int((sub.label.to_numpy() == lab).sum()) if (sub.id.to_numpy() == sid).all() else -1
    print(f"REPRO|{design}|{csv}|{same}/{len(lab)} labels identical|{'PASS' if same == len(lab) else 'FAIL'}")
    return same == len(lab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "write", "repro"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.cmd == "score":
        for d in a.args:
            gate(evaluate(d))
    elif a.cmd == "write":
        write(a.args[0], a.args[1], a.note)
    else:
        repro(a.args[0], a.args[1])


if __name__ == "__main__":
    main()

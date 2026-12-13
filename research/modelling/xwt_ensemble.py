"""Cross-worktree nested ensemble (Round 2): Tab 1 GPU sequence nets + submission004 members (this repo, registry
predictions), Tab 2 CPU tabular models (../hack4hack-wt-tab/artifacts/tab2_cpu) and Tab 3 shift-aligned GBDT / MLP
families (../hack4hack-wt-shift/artifacts/tab3_shift).

For every outer fold, family weights (simplex grid) and the 18 per-class multipliers are chosen jointly on the other
four folds (exact fast fitter src.ensemble.fastcw, bit-identical to nested_blend_cw.fit_w). With `rules`, Tab 3's
evidence rules (identity_swap hull change, mpa_fishing start-in-zone; masks from xwt_masks.py, no labels) are applied
before the class weights, their reliabilities estimated on the training folds only (`rules` = True for both, or a list).
With `damp` = d < 1 the fitted class weights are shrunk toward 1 inside the training folds (w ** d; the member weights
are chosen with the damped weights). Test = the same rule fitted on all 25,000 OOF rows. Nothing is tuned on test rows
or public scores.

  python -m research.modelling.xwt_ensemble verify             align + check every source -> artifacts/xwt/aligned.npz
  python -m research.modelling.xwt_ensemble single [m ...]     members alone + nested class weights
  python -m research.modelling.xwt_ensemble run <design> ...   declared designs (DESIGNS), gate verdict per design
  python -m research.modelling.xwt_ensemble write <design> <exp_id>   registry record + numbered submission (PASS only)
  python -m research.modelling.xwt_ensemble repro <design> <csv>      recompute in a fresh process, compare labels

Gates (PASS = all), chosen per design with `gate`:
  xwt   nested >= 0.3715; better than submission004 (r2_e029_final_c) on >= 4/5 folds; largest test class <= 17%;
        research_survey <= 15% of test                                                   (submission005 round)
  sub6  nested > 0.3698 and better than submission004 on >= 4/5 folds; largest test class <= 17%; research_survey
        10-14.5% of test; unlicensed_fishing <= 3.0% of test                            (after submission005's 0.3924)
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # elementwise numpy only; BLAS pools cost ~700 MB commit per worker

import copy
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import run_cv
from src.ensemble.fastcw import fit_w_fast
from src.ensemble.nested_blend_cw import fast_f1, load_members, simplex
from src.utils import core

ROOT = core.ROOT
WT_TAB, WT_SHIFT = ROOT.parent / "hack4hack-wt-tab", ROOT.parent / "hack4hack-wt-shift"
T2, T3 = WT_TAB / "artifacts/tab2_cpu", WT_SHIFT / "artifacts/tab3_shift"
OUT = ROOT / "artifacts/xwt"
ALIGNED = OUT / "aligned.npz"
BAR, MAX_SHARE, MAX_RESEARCH = 0.3715, 17.0, 15.0
SUB4, SUB3 = "r2_e029_final_c", "r2_e014_blend_seq_cw"

T1_EXPS = {   # this repo's registry (float64 predictions; the canonical row order)
    "e001": "r2_e001_lgbm_base", "e012": "r2_e012_seqnet", "e023": "r2_e023_msres_kin",
    "e025": "r2_e025_msres_shiftinv", "e026": "r2_e026_msres_kin_cb", "e030": "r2_e030_g1_tcnattn_spec_focal",
    "e031": "r2_e031_g2_msres_geom_shiftinv", "e032": "r2_e032_g1b_tcnattn_shiftinv_focal",
    "e043": "r2_e043_t1_g1ce_tcnattn_ce", "e044": "r2_e044_t1_g1d_dtcn_stft_shiftinv_ce",
    "e048": "r2_e048_t1_g1c2_dtcn2_stft_ce", "e050": "r2_e050_t1_g1e_tcnattn_shiftinv_focalls",
    "e051": "r2_e051_t1_g1f_tcnattn_shiftinv_gce", "e054": "r2_e054_t1_g1g_dtcn2_shiftinv_focalls",
    "e055": "r2_e055_t1_g1h_tcnattn_shiftinv_trim", "s12b": "r2_e067_s12b_pl_e012",
    "s12d": "r2_e071_s12d_pl_e012", "s12e": "r2_e072_s12e_pl_e012",
    "tb074": "r2_e074_tb_e025_s2d", "tb076": "r2_e076_tb_g1ce_s2d"}
R2T = {"r2t_g1ce": "r2_e080_r2t_g1ce", "r2t_e025": "r2_e081_r2t_e025",   # Round-2 distillation students
       "xgb_v7": "r2_e087_xgb_v7", "rank_v7": "r2_e088_lgbm_v7_searank"}  # final-sprint tabular members (V7)
_REG_IDS = {r["exp_id"] for r in core.read_jsonl(run_cv.REGISTRY)}
T1_EXPS.update({k: e for k, e in R2T.items() if e in _REG_IDS})
T2_EXPS = {   # Tab 2 exports: rows in ../hack4hack-wt-tab data/processed/r2_{train,test}_v1 id order
    "t2_lgbm": "r2_e030_tab2_lgbm", "t2_lgbm5": "r2_e033_tab2_lgbm_fixed5", "t2_v7lgbm": "r2_e035_v7_lgbm_e001proto",
    "t2_cat": "r2_e036_tab2_cat_fast", "t2_catsq": "r2_e037_tab2_cat_sqrtbal"}
T3_FILES = {  # Tab 3 exports: rows in tab3_{oof,test}_ids.npy order, columns in tab3_classes.npy order
    "t3_gbdt": "proba_gbdt", "t3_nets": "proba_nets", "t3_norules": "proba_norules", "t3_final": "proba"}

# Declared 11 Dec 2026 ~19:10 IST, before any cross-tab blend was scored. A design = families (equal-weight mean of
# their members, fixed); family weights from a simplex grid chosen with the class weights on macro-F1 (`step`), fixed
# (`fixed`), or fitted by log-loss (`fit="ll"`, see em_weights); evidence rules on/off.
SEQ3, NEWSEQ3, CAT2 = ["e012", "e023", "e025"], ["e032", "e043", "e055"], ["t2_cat", "t2_catsq"]
RAW = ["e001", "e012", "e023", "e025", "e026", "e030", "e031", "e032", "e043", "e044", "e048", "e050", "e051", "e054",
       "e055", "t2_lgbm", "t2_lgbm5", "t2_v7lgbm", "t2_cat", "t2_catsq", "t3_gbdt", "t3_nets"]   # every model, no mixes
DESIGNS = {
    "self": dict(fam=[["e001"], ["e012"], ["e023"], ["e025"]], step=0.1, rules=False),   # must re-derive r2_e029
    "X0_t3v3_cw": dict(fam=[["t3_gbdt"], SEQ3, ["t3_nets"]], fixed=(1 / 3, 1 / 3, 1 / 3), rules=True),
    "X1_fam4": dict(fam=[["e001"], ["t3_gbdt"], SEQ3, ["t3_nets"]], step=0.1, rules=False),
    "X1_fam4_rules": dict(fam=[["e001"], ["t3_gbdt"], SEQ3, ["t3_nets"]], step=0.1, rules=True),
    "X2_fam6_rules": dict(fam=[["e001"], ["t3_gbdt"], SEQ3, ["t3_nets"], NEWSEQ3, CAT2], step=0.1, rules=True),
    "X3_ind6_rules": dict(fam=[["e001"], ["t3_gbdt"], ["e012"], ["e023"], ["e025"], ["t3_nets"]], step=0.1,
                          rules=True),
    # Added ~19:25 IST after X0 (0.3810) and X1_fam4_rules (0.3790, F1-grid weights unstable across folds) were seen,
    # before any of these was scored: convex log-loss weights instead of an F1 grid; the a-priori extension of X0 with
    # the new Tab 1 sequence nets.
    "X4_ll_fam6_rules": dict(fam=[["e001"], ["t3_gbdt"], SEQ3, ["t3_nets"], NEWSEQ3, CAT2], fit="ll", rules=True),
    "X5_ll_raw_rules": dict(fam=[[m] for m in RAW], fit="ll", rules=True),
    "X6_eq_seq6_rules": dict(fam=[["t3_gbdt"], SEQ3 + NEWSEQ3, ["t3_nets"]], fixed=(1 / 3, 1 / 3, 1 / 3), rules=True),
    # Diagnosis of submission005 (public 0.3924): its posterior with single components removed
    "D_x6_norules": dict(fam=[["t3_gbdt"], SEQ3 + NEWSEQ3, ["t3_nets"]], fixed=(1 / 3, 1 / 3, 1 / 3), rules=False),
    "D_x6_identity": dict(fam=[["t3_gbdt"], SEQ3 + NEWSEQ3, ["t3_nets"]], fixed=(1 / 3, 1 / 3, 1 / 3),
                          rules=["identity_swap"]),
    "D_x6_mpa": dict(fam=[["t3_gbdt"], SEQ3 + NEWSEQ3, ["t3_nets"]], fixed=(1 / 3, 1 / 3, 1 / 3), rules=["mpa_fishing"]),
}

# submission006 designs, declared ~20:00 IST on 11 Dec after submission005's public 0.3924 and before any of them was
# scored: rule-light (no evidence rules, no smoothing), class weights damped toward 1 inside the training folds,
# members from the user's list only; pick = highest nested score among the designs that pass the sub6 gate.
SEQ6, GB3 = ["e012", "e023", "e025", "e032", "e043", "e055"], ["e001", "t2_lgbm5", "t2_cat"]
POOL11 = SEQ6 + GB3 + ["t3_gbdt", "t3_nets"]
for _d in (0.5, 0.75):
    _t = f"d{int(_d * 100)}"
    DESIGNS.update({
        f"S1_e001_seq6_{_t}": dict(fam=[["e001"], SEQ6], step=0.1, damp=_d, rules=False, gate="sub6"),
        f"S2_gb3_seq6_{_t}": dict(fam=[GB3, SEQ6], step=0.1, damp=_d, rules=False, gate="sub6"),
        f"S3_gb3_al_seq6_{_t}": dict(fam=[GB3, ["t3_gbdt"], SEQ6], step=0.1, damp=_d, rules=False, gate="sub6"),
        f"S4_gb3_al_seq6_nn_{_t}": dict(fam=[GB3, ["t3_gbdt"], SEQ6, ["t3_nets"]], step=0.1, damp=_d, rules=False,
                                        gate="sub6"),
        f"S5_mix_seq6_{_t}": dict(fam=[["t3_norules"], SEQ6], step=0.1, damp=_d, rules=False, gate="sub6"),
        f"S6_ll_pool11_{_t}": dict(fam=[[m] for m in POOL11], fit="ll", damp=_d, rules=False, gate="sub6"),
    })
# Round 2, declared ~20:05 IST after round 1 (d 0.5 / 0.75): every damped design failed, research_survey collapsed to
# 0.5-11% and longlining rose to 19-23% of test. Same six structures with light damping d = 0.9, plus undamped (d = 1)
# references that are never eligible for submission006 (they only measure what the damping costs).
# submission007 (Track A), declared 11 Dec ~23:25 IST before any was scored: no e001, no rules; the pretrained + S2b
# sequence net (r2_e067), five sequence nets and Tab 3's aligned GBDT; class weights damped w ** a inside the training
# folds, optionally with marginal control (marg = 1: multipliers rescaled on the application set until its predicted
# class mix matches the mix the training-fold rule predicts on the training folds); pick = best nested among PASS.
SEQ5 = ["e012", "e023", "e025", "e043", "e032"]
# marg = 2 (band control, the user's requested marginal damping; added ~23:31 after marg 0 / 1 were scored)
for _a in (1.0, 0.7, 0.55):
    DESIGNS[f"T1_grid_a{int(_a * 100)}_m2"] = dict(fam=[["t3_gbdt"], ["s12b"], SEQ5], step=0.1, damp=_a, marg=2,
                                                   rules=False, gate="sub7b")
for _a in (1.0, 0.7):
    DESIGNS[f"T2_ll_a{int(_a * 100)}_m2"] = dict(fam=[["t3_gbdt"], ["s12b"]] + [[m] for m in SEQ5], fit="ll",
                                                 damp=_a, marg=2, rules=False, gate="sub7b")
# marg = 3: band control on TEST only (added ~23:36 after every in-fold band design lost CV: the bands are Bay of
# Bengal test targets and bite on genuine Arabian Sea classes, e.g. cargo 17.8%); not checkable on Arabian Sea labels
DESIGNS["T1_grid_a70_m3"] = dict(fam=[["t3_gbdt"], ["s12b"], SEQ5], step=0.1, damp=0.7, marg=3, rules=False,
                                 gate="sub7b")
# Track B member r2_e071 (pretrained + debiased S2d pseudo-labels), declared ~23:45 before its blends were scored:
# Track A's structure and damping grid with r2_e071 in place of r2_e067 (no marginal step), plus test-only bands at 0.7
for _a in (0.25, 0.4, 0.55, 0.7, 1.0):
    DESIGNS[f"T3_grid_a{int(_a * 100)}_m0"] = dict(fam=[["t3_gbdt"], ["s12d"], SEQ5], step=0.1, damp=_a, marg=0,
                                                   rules=False, gate="sub7b")
DESIGNS["T3_grid_a70_m3"] = dict(fam=[["t3_gbdt"], ["s12d"], SEQ5], step=0.1, damp=0.7, marg=3, rules=False,
                                 gate="sub7b")
# r2_e072 (pretrained e012 + S2e labels, no research_survey pseudo-labels), declared ~00:00 before its blends
for _a in (1.0, 0.7, 0.55):
    DESIGNS[f"T4_grid_a{int(_a * 100)}_m0"] = dict(fam=[["t3_gbdt"], ["s12e"], SEQ5], step=0.1, damp=_a, marg=0,
                                                   rules=False, gate="sub7b")
# Track C (12 Dec ~06:40 IST, declared before any was scored): finished Track B students r2_e074 (e025 + S2d) and
# r2_e076 (G1-CE + S2d) join r2_e071 in one averaged "pretrained student" family (averaging three architectures should
# dilute any single student's rare-class flood). Gate sub7c (user, final sprint): nested >= 0.3710, >= 4/5 folds better
# than submission004, research_survey <= 14.5%, every class <= 16.5%, going_dark 1.5-4.5%, rare recall >= 0.8 x sub4.
STU3 = ["s12d", "tb074", "tb076"]
for _a in (1.0, 0.7, 0.55):
    DESIGNS[f"C1_grid_a{int(_a * 100)}_m0"] = dict(fam=[["t3_gbdt"], STU3, SEQ5], step=0.1, damp=_a, marg=0,
                                                   rules=False, gate="sub7c")
    DESIGNS[f"C2_grid_a{int(_a * 100)}_m0"] = dict(fam=[["e001"], STU3, SEQ5], step=0.1, damp=_a, marg=0,
                                                   rules=False, gate="sub7c")
DESIGNS["C1_grid_a70_m3"] = dict(fam=[["t3_gbdt"], STU3, SEQ5], step=0.1, damp=0.7, marg=3, rules=False, gate="sub7c")
# added ~07:00 AFTER the eight above were scored (C1 a 1.0 m0 best nested 0.3812 5/5 but research 23.3%): test-only bands
# leave the CV numbers unchanged, so only the test class mix and rare recall are new information here
DESIGNS["C1_grid_a100_m3"] = dict(fam=[["t3_gbdt"], STU3, SEQ5], step=0.1, damp=1.0, marg=3, rules=False, gate="sub7c")
# C1_grid_a100_m3 under gate sub7d = the user's final-sprint brief verbatim (nested >= 0.3710, >= 4/5 vs submission004,
# research <= 14.5%, max class <= 16.5%) plus going_dark 1.5-4.5%; it drops sub7c's extra rare-recall guard, which
# C1_grid_a100_m3 misses only on unlicensed_fishing (recall 0.165 vs 0.8 x 0.212 = 0.170)
DESIGNS["C1_brief"] = dict(DESIGNS["C1_grid_a100_m3"], gate="sub7d")
DESIGNS["C2_grid_a100_m3"] = dict(fam=[["e001"], STU3, SEQ5], step=0.1, damp=1.0, marg=3, rules=False, gate="sub7c")
# submission008 (12 Dec ~07:00 IST, after submission007 scored 0.4126 public; declared before any was scored).
# Structures, all undamped, F1 grid step 0.1 unless fixed: P0 = submission007's [t3_gbdt | STU3 | SEQ5]; P1 = [t3_gbdt |
# STU3] (SEQ5 dropped); P2 = P0 with the STU3 weight >= 0.4; P3 = [t3_gbdt | s12d | tb074 | tb076]; P4 = P0 fixed at
# (0.3, 0.5, 0.2). Each with Tab 2 pair smoothing lam 0 / 0.3 / 0.5 on the final class-weighted probabilities BEFORE a
# test-only band cap (research_survey <= 9.5 / 9.0 / 8.0%, going_dark 1.5-4.5%, every class <= 15.5%); see
# xwt_submit.evaluate. Gate sub8: >= 4/5 folds better than submission004 and (nested > submission007's 0.381218, or
# nested >= 0.3787 with STU3 weight >= 0.4); test research <= 9.5%, going_dark 1.5-4.5%, max class <= 15.5%, all 18
# classes >= 0.3%. Pick: highest nested among PASS (ties -> higher STU3 weight), cap 9.0 unless only another cap passes.
SUB7 = "r2_e078_trackc_c1_brief"
P8 = {"P0": dict(fam=[["t3_gbdt"], STU3, SEQ5], step=0.1),
      "P1": dict(fam=[["t3_gbdt"], STU3], step=0.1),
      "P2": dict(fam=[["t3_gbdt"], STU3, SEQ5], step=0.1, minw={1: 0.4}),
      "P3": dict(fam=[["t3_gbdt"], ["s12d"], ["tb074"], ["tb076"]], step=0.1),
      "P4": dict(fam=[["t3_gbdt"], STU3, SEQ5], fixed=(0.3, 0.5, 0.2))}
for _p, _s in P8.items():
    for _l in (0.0, 0.3, 0.5):
        for _c in (9.5, 9.0, 8.0):
            DESIGNS[f"{_p}_l{int(_l * 10)}_c{int(_c * 10)}"] = dict(
                _s, damp=1.0, marg=0, rules=False, lam=_l, cap={"research_survey": (6.0, _c), "going_dark": (1.5, 4.5)},
                max_class=15.5, gate="sub8")
# Round-2 distillation blends (declared 12 Dec ~07:06 IST, before either Round-2 student existed): r2t_g1ce = r2_e080
# (G1-CE student of the fold-internal submission007-recipe teacher, research/modelling/r2_distill.py), r2t_e025 =
# r2_e081 (same labels, e025 msres backbone). All with submission008's settings (lam 0.5 before the cap) and the cap
# at 9.0 (= submission008, so the public comparison isolates the new students) or 13.0 (= submission007's bands, used
# instead if submission008 scores below 0.4126 public). Gate sub9: nested > submission008's 0.3821, >= 4/5 folds
# better than submission004, test mix as sub8 (research <= cap + 0.5, going_dark 1.5-4.5%, max class <= the cap's
# max, all 18 classes >= 0.3%). Pick: highest nested among PASS.
SUB8 = "r2_e079_sub8_p0_l5_c90"
Q9 = {"Q1": dict(fam=[["t3_gbdt"], STU3 + ["r2t_g1ce"], SEQ5], step=0.1),
      "Q2": dict(fam=[["t3_gbdt"], STU3, ["r2t_g1ce"], SEQ5], step=0.1),
      "Q3": dict(fam=[["t3_gbdt"], STU3 + ["r2t_g1ce", "r2t_e025"], SEQ5], step=0.1),
      "Q4": dict(fam=[["t3_gbdt"], STU3, ["r2t_g1ce", "r2t_e025"], SEQ5], step=0.1)}
# added 12 Dec ~07:15 at the user's request after submission008 scored 0.4138 public (> 0.4126, so the cap stays 9.0
# for the picks): a sharper research cap (6.0-7.0%, test-only, so nested CV is unchanged; reported, not picked), and
# the user's literal submission010 recipe without SEQ5: Q5 = [t3_gbdt | STU3 + both Round-2 students], Q6 = [t3_gbdt |
# STU3 | both Round-2 students]. submission009 pick: Q1 / Q2 c90; submission010 pick: Q3-Q6 c90 (highest nested PASS).
Q9.update({"Q5": dict(fam=[["t3_gbdt"], STU3 + ["r2t_g1ce", "r2t_e025"]], step=0.1),
           "Q6": dict(fam=[["t3_gbdt"], STU3, ["r2t_g1ce", "r2t_e025"]], step=0.1)})
for _q, _s in Q9.items():
    DESIGNS[f"{_q}_l5_c70"] = dict(_s, damp=1.0, marg=0, rules=False, lam=0.5, max_class=15.5, gate="sub9",
                                   cap={"research_survey": (6.0, 7.0), "going_dark": (1.5, 4.5)})
    DESIGNS[f"{_q}_l5_c90"] = dict(_s, damp=1.0, marg=0, rules=False, lam=0.5, max_class=15.5, gate="sub9",
                                   cap={"research_survey": (6.0, 9.0), "going_dark": (1.5, 4.5)})
    DESIGNS[f"{_q}_l5_c130"] = dict(_s, damp=1.0, marg=0, rules=False, lam=0.5, max_class=16.0, gate="sub9",
                                    cap={"research_survey": (6.0, 13.0), "going_dark": (1.5, 4.5)})
# submission009 probe (user, 12 Dec ~08:00, after submission008 scored 0.4138 and no Round-2 blend passed): submission008's
# exact probability matrix (P0 + lam 0.5) with a sharper test-only cap: research_survey 6.3-6.5%, unlicensed_fishing
# <= 3.5% (so the removed research ships do not flood it), going_dark 3.5-4.5%, every class <= 15.0%. A public-LB probe:
# its nested CV is submission008's by construction; gate probe9 checks that and the mix.
# The default band step (0.3) cycles under these interacting caps (research ends at 4.6%); step 0.1 / 3000 iterations
# converges inside every band on submission008's matrix (checked 08:04 before writing).
DESIGNS["P0_l5_probe9"] = dict(P8["P0"], damp=1.0, marg=0, rules=False, lam=0.5, max_class=15.0, gate="probe9",
                               cap_step=0.1, cap_iters=3000,
                               cap={"research_survey": (6.3, 6.5), "unlicensed_fishing": (0.0, 3.5),
                                    "going_dark": (3.5, 4.5)})
# CPU comparison (user, ~08:00, declared before scoring): submission008's members and settings (P0 families, lam 0.5,
# cap 9.0) blended geometrically (G1: exp(sum_j w_j log P_j) over the family posteriors) or power-scaled before the linear
# blend (G2: P_j ** 0.5, G3: P_j ** 2, each renormalised). sub8 without SEQ5 = P1_l5_c90 (sub8 sweep: nested 0.3796).
for _n, _c in (("G1_geo", "geo"), ("G2_pow50", 0.5), ("G3_pow200", 2.0)):
    DESIGNS[f"{_n}_l5_c90"] = dict(P8["P0"], damp=1.0, marg=0, rules=False, lam=0.5, comb=_c, max_class=15.5,
                                   gate="sub9", cap={"research_survey": (6.0, 9.0), "going_dark": (1.5, 4.5)})
# Candidate A (user, 12 Dec ~08:15, after submission009 scored 0.4143; declared before scoring): combination method
# lin / geo / power 0.5 / power 0.75 / logit (per-class binary logit average, sigmoid, renormalised) x structure W =
# [t3_gbdt | STU3 | SEQ5] or N = [t3_gbdt | STU3] (no SEQ5), lam 0.5 before submission009's caps (research 6.3-6.5%,
# unlicensed <= 3.5%, going_dark 3.5-4.5%, max class 15.0%). The Round-2 e025 student joins only if a Q3-Q6 design beats
# 0.3821. Gate subA: nested > submission009's 0.3821 (A_lin_W is that matrix), >= 4/5 folds better than submission004,
# probe9's test-mix checks. Pick: highest nested among PASS -> submission010. If none passes, Candidate B is applied to
# submission009's matrix.
SUB9_CAP = {"research_survey": (6.3, 6.5), "unlicensed_fishing": (0.0, 3.5), "going_dark": (3.5, 4.5)}
for _cn, _c in (("lin", None), ("geo", "geo"), ("pow50", 0.5), ("pow75", 0.75), ("logit", "logit")):
    for _sn, _f in (("W", [["t3_gbdt"], STU3, SEQ5]), ("N", [["t3_gbdt"], STU3])):
        DESIGNS[f"A_{_cn}_{_sn}"] = dict(fam=_f, step=0.1, damp=1.0, marg=0, rules=False, lam=0.5, comb=_c,
                                         max_class=15.0, cap=SUB9_CAP, cap_step=0.1, cap_iters=3000, gate="subA")
# Candidate B (user, ~08:15; declared ~08:22 before it was applied): full 18-class damped prior alignment of submission009's
# matrix (Candidate A did not beat 0.3821). Target: submission009's test shares s9 (its own caps on the same matrix), moved
# halfway in log space toward Tab 3's Bay of Bengal evidence estimates (research_survey ~5%, going_dark ~5%: the only
# classes with an estimate in the logs), clipped to the user's ranges (research 5.5-6.5%, going_dark 4.0-5.0%); rare tail
# classes (s9 < 2%) and unlicensed_fishing (submission009's cap) keep s9; no class above 14.5%; the other classes absorb
# the difference in proportion. Iterative prior scaling (marginal_control, step 0.1, 3000 iterations) of all 18 class
# columns toward that target. Gate subB: same matrix as submission009, mix inside those ranges, every tail class >= 0.9 x
# its s9 share, max |share - target| <= 0.15 pp.
EVIDENCE = {"research_survey": 5.0, "going_dark": 5.0}
EVIDENCE_RANGE = {"research_survey": (5.5, 6.5), "going_dark": (4.0, 5.0)}


def prior_target(s9, cl, alpha=0.5, max_class=14.5, tail=2.0):
    t, fixed = s9.astype(float).copy(), np.zeros(len(cl), dtype=bool)
    for c, e in EVIDENCE.items():
        j = cl.index(c)
        t[j] = float(np.clip(np.exp((1 - alpha) * np.log(s9[j]) + alpha * np.log(e)), *EVIDENCE_RANGE[c]))
        fixed[j] = True
    fixed |= (s9 < tail) | (np.array(cl) == "unlicensed_fishing")
    for _ in range(50):
        over = ~fixed & (t > max_class)
        t[over], fixed = max_class, fixed | over
        t[~fixed] *= (100.0 - t[fixed].sum()) / t[~fixed].sum()
        if not (~fixed & (t > max_class + 1e-9)).any():
            break
    return t


DESIGNS["B_align_sub9"] = dict(P8["P0"], damp=1.0, marg=0, rules=False, lam=0.5, max_class=15.0, cap=SUB9_CAP,
                               cap_step=0.1, cap_iters=3000, align=dict(step=0.1, iters=3000), gate="subB")
# submission011 (user, ~08:35; declared before running): EM label shift + expected macro-F1 decisions on submission009's
# raw blend (research/modelling/r2_em_f1.py). Gate em11: every class 0.3-15.0% of test, 18 classes; its nested score is
# the same unsupervised rule run on each held-out fold (reported, not gated: the user asked for this rule as a probe).
DESIGNS["EM11"] = dict(P8["P0"], damp=1.0, marg=0, rules=False, lam=0.5, em=True, gate="em11")
# submission012 (user, ~08:35; declared before running): per-class L2 meta-stacker (research/modelling/r2_stack.py) over
# t3_gbdt, e071, e074, e076 and SEQ5, rho 0.1 (strong) or 0.01, then submission009's smoothing and caps. Gate sub12:
# nested > 0.3821 and >= 4/5 folds better than submission009's fold scores, probe9's test-mix checks; pick: higher nested.
SUB9 = "r2_e084_probe9_sub8_r65_u35"
for _n, _r in (("ST_r10", 0.1), ("ST_r01", 0.01)):
    DESIGNS[_n] = dict(fam=[["t3_gbdt"], ["s12d"], ["tb074"], ["tb076"]] + [[m] for m in SEQ5], damp=1.0, marg=0,
                       rules=False, lam=0.5, stack=dict(rho=_r), max_class=15.0, cap=SUB9_CAP, cap_step=0.1,
                       cap_iters=3000, gate="sub12")
# Final sprint (user, 12 Dec ~08:45; declared before either new member was scored): new tabular members on Tab 3's exact
# V7 features (research/modelling/r2_tabdiv.py) in their own family next to Tab 3's GBDT, family weights grid-searched
# inside the folds, then submission009's exact recipe (lam 0.5 before its caps). X12 = [t3_gbdt | xgb_v7 | STU3 | SEQ5]
# -> submission012 if it passes; R13 = [t3_gbdt | rank_v7 | STU3 | SEQ5] -> submission013 if it beats the best so far.
# Gate sub12: nested > 0.3821 and >= 4/5 folds better than submission009's fold scores, probe9's test-mix checks.
for _n, _m in (("X12", "xgb_v7"), ("R13", "rank_v7")):
    DESIGNS[_n] = dict(fam=[["t3_gbdt"], [_m], STU3, SEQ5], step=0.1, damp=1.0, marg=0, rules=False, lam=0.5,
                       max_class=15.0, cap=SUB9_CAP, cap_step=0.1, cap_iters=3000, gate="sub12")
# Declared ~08:49 before X12 / R13 were scored: if X12 passes (-> submission012 = SUB12X), the rank model is judged on top
# of it: R13b = [t3_gbdt + xgb_v7 | rank_v7 | STU3 | SEQ5]; gate sub13: nested > submission012's and >= 4/5 folds better
# than submission012's fold scores, same test-mix checks. If X12 fails, R13 is judged against submission009 (gate sub12).
SUB12X = "r2_e089_sub12_xgb_v7"
DESIGNS["R13b"] = dict(fam=[["t3_gbdt", "xgb_v7"], ["rank_v7"], STU3, SEQ5], step=0.1, damp=1.0, marg=0, rules=False,
                       lam=0.5, max_class=15.0, cap=SUB9_CAP, cap_step=0.1, cap_iters=3000, gate="sub13")
# submission012 probe (user, 12 Dec ~08:58): the within-sea rank LightGBM blended INTO submission009's matrix: families
# [t3_gbdt | STU3 | SEQ5 | rank_v7] restricted to ((1-b) * (0.2, 0.2, 0.6), b), b in 0..0.5 step 0.1, chosen inside the
# folds; submission009's exact recipe. Gate probe12 checks the test mix only (a public-LB probe); nested is reported.
DESIGNS["S12_probe"] = dict(fam=[["t3_gbdt"], STU3, SEQ5, ["rank_v7"]], damp=1.0, marg=0, rules=False, lam=0.5,
                            combos=[tuple(np.round([0.2 * (1 - b), 0.2 * (1 - b), 0.6 * (1 - b), b], 10))
                                    for b in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)],
                            max_class=15.0, cap=SUB9_CAP, cap_step=0.1, cap_iters=3000, gate="probe12")
# S12_probe's final fit gives the rank model weight 0 (test = submission009, a duplicate), so the probe is R13 itself (the
# 0.3818 blend the user cited), under gate probe12.
DESIGNS["R13_probe"] = dict(DESIGNS["R13"], gate="probe12")
# Final cascade stage 2 (user, ~09:05): one-vs-rest rare-class specialists (research/modelling/r2_ovr.py) blended into
# submission009's matrix column by column, then submission009's exact recipe. Gate ovr13 (see summarise).
DESIGNS["OVR13"] = dict(P8["P0"], damp=1.0, marg=0, rules=False, lam=0.5, ovr=True, max_class=15.0, cap=SUB9_CAP,
                        cap_step=0.1, cap_iters=3000, gate="ovr13")
# Final cascade stage 3 (user, ~09:05): submission009's multipliers re-fitted on Bay-of-Bengal importance weights
# (research/modelling/r2_adv.py), then submission009's exact recipe. Gate adv14: rare-class counts within 0.5-2x of
# submission009's, probe9's test-mix checks (the user ruled that Arabian Sea CV does not block this probe).
DESIGNS["ADV14"] = dict(P8["P0"], damp=1.0, marg=0, rules=False, lam=0.5, adv=True, max_class=15.0, cap=SUB9_CAP,
                        cap_step=0.1, cap_iters=3000, gate="adv14")
# Final big swings (user, 12 Dec ~09:20; declared before scoring). Gate self15 / ovr16: probe9's test mix, purse_seining
# 7.5-10.5% (the purse collapse cost submission012/013 ~0.02 publicly), rare counts <= 2x submission009's.
# Swing 1: fold-safe self-training student (research/modelling/r2_self.py) blended into submission014's matrix (sub9 blend
# + fuel 0.3 / sanctions 0.5 specialists) at b in {0.15, 0.2, 0.3, 0.5}; nested must be >= 0.3805; pick: highest nested.
SPEC14 = {"fuel_transfer": 0.3, "sanctions_tanker": 0.5}
for _b in (0.15, 0.2, 0.3, 0.5):
    DESIGNS[f"S15_b{int(_b * 100)}"] = dict(P8["P0"], damp=1.0, marg=0, rules=False, lam=0.5, ovr=True,
                                            ovr_classes=tuple(SPEC14), ovr_fixed=SPEC14, max_class=15.0,
                                            extra=dict(npz=str(ROOT / "artifacts/tabdiv/st15.npz"), b=_b),
                                            cap=SUB9_CAP, cap_step=0.1, cap_iters=3000, gate="self15")
# Swing 2 fallback (Tab 3's V7 already has encounter features): one-vs-rest specialists for the 12 smallest classes.
RARE12 = ("identity_swap", "fuel_transfer", "rescue_assist", "catch_transshipment", "gps_spoofing", "sanctions_tanker",
          "mpa_fishing", "drifting_breakdown", "unlicensed_fishing", "going_dark", "rendezvous_wait", "research_survey")
DESIGNS["OVR16"] = dict(P8["P0"], damp=1.0, marg=0, rules=False, lam=0.5, ovr=True, ovr_classes=RARE12,
                        max_class=15.0, cap=SUB9_CAP, cap_step=0.1, cap_iters=3000, gate="ovr16")
# Final shot (user, 12 Dec ~09:37; declared before scoring): k-NN manifold smoothing of submission016's matrix (stored alphas,
# no re-search), after pair smoothing and before the caps; V7 numeric features standardised within the Arabian Sea and
# within the 40,000-row Bay of Bengal pool; OOF neighbours from the same fold, test neighbours among the test ships (the
# unlabelled ships have no submission016 probabilities). k 10 / 20 x beta 0.05 / 0.10 / 0.20; gate knn17: nested >=
# 0.3825 + self15's checks; pick: highest nested. Fallback (none passes): 50/50 blend of submission014's and
# submission016's class-weighted matrices, then smoothing and caps (gate knn17fb: test-mix checks only).
SPEC16 = {"fuel_transfer": 0.3, "sanctions_tanker": 0.5, "mpa_fishing": 0.5, "drifting_breakdown": 0.5,
          "unlicensed_fishing": 0.5, "going_dark": 0.15, "rendezvous_wait": 0.5, "research_survey": 0.15}
BASE16 = dict(P8["P0"], damp=1.0, marg=0, rules=False, lam=0.5, ovr=True, ovr_classes=RARE12, ovr_fixed=SPEC16,
              max_class=15.0, cap=SUB9_CAP, cap_step=0.1, cap_iters=3000)
for _k in (10, 20):
    for _bt in (0.05, 0.1, 0.2):
        DESIGNS[f"K17_k{_k}_b{int(_bt * 100)}"] = dict(BASE16, knn=dict(k=_k, beta=_bt), gate="knn17")
DESIGNS["OVR14_fixed"] = dict(BASE16, ovr_fixed=SPEC14, gate="knn17fb")
DESIGNS["K17_fallback"] = dict(BASE16, avg14=True, gate="knn17fb")
# submission018 (user, 12 Dec ~09:45): 0.9 x submission016's smoothed pre-cap test matrix + 0.1 x session 2's focal-loss GPU
# MLP test probabilities (tmp_parallel/, re-indexed by id; its OOF is not available here, so the nested score shown is
# submission016's without the MLP), renormalised, then submission016's caps (gate knn17fb: test-mix checks).
DESIGNS["B18"] = dict(BASE16, mlp=dict(path=str(ROOT / "tmp_parallel/mlp_test_aligned_sub16order.parquet"), w=0.1),
                      gate="knn17fb")
# self-check: the same path with submission007's bands must reproduce submission007.csv label for label
DESIGNS["P0_sub7check"] = dict(P8["P0"], damp=1.0, marg=0, rules=False, lam=0.0,
                               cap={"research_survey": (6.0, 13.0), "going_dark": (1.5, 4.5)}, max_class=16.0,
                               gate="sub7d")
for _a in (0.25, 0.4, 0.55, 0.7):
    for _m in (0, 1):
        _t = f"a{int(_a * 100)}_m{_m}"
        DESIGNS[f"T1_grid_{_t}"] = dict(fam=[["t3_gbdt"], ["s12b"], SEQ5], step=0.1, damp=_a, marg=_m, rules=False,
                                        gate="sub7b")
        DESIGNS[f"T2_ll_{_t}"] = dict(fam=[["t3_gbdt"], ["s12b"]] + [[m] for m in SEQ5], fit="ll", damp=_a, marg=_m,
                                      rules=False, gate="sub7b")
for _n, _spec in list(DESIGNS.items()):
    if _n.startswith("S") and _n.endswith("_d75"):
        DESIGNS[_n[:-4] + "_d90"] = dict(_spec, damp=0.9)
        DESIGNS[_n[:-4] + "_d100"] = dict(_spec, damp=1.0)


def em_weights(Fs, y, iters=5000, tol=1e-12):
    """Linear-pool weights maximising the mean log-likelihood of the true class (convex; EM fixed-point updates, which
    increase the likelihood monotonically from equal weights). Deterministic."""
    L = np.maximum(np.stack([f[np.arange(len(y)), y] for f in Fs], 1), 1e-12)
    w = np.full(L.shape[1], 1.0 / L.shape[1])
    prev = -np.inf
    for _ in range(iters):
        mix = L @ w
        ll = float(np.log(mix).mean())
        if ll - prev < tol:
            break
        prev = ll
        w = w * (L / mix[:, None]).mean(0)
        w /= w.sum()
    return tuple(float(x) for x in w)


# ---------------------------------------------------------------- alignment
def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _where(p):
    """Source path relative to the folder holding the three worktrees (no absolute user paths in records)."""
    return p.resolve().relative_to(ROOT.parent.resolve()).as_posix()


def _align(src_ids, ref_ids, what):
    src_ids, ref_ids = np.asarray(src_ids).astype(str), np.asarray(ref_ids).astype(str)
    if len(src_ids) != len(ref_ids) or len(set(src_ids)) != len(src_ids) or set(src_ids) != set(ref_ids):
        raise SystemExit(f"{what}: id set differs from the canonical ids")
    idx = pd.Index(src_ids).get_indexer(ref_ids)
    assert (idx >= 0).all()
    return idx


def _cols(src_classes, classes, what):
    src_classes = [str(c) for c in src_classes]
    if sorted(src_classes) != sorted(classes):
        raise SystemExit(f"{what}: class set differs")
    return [src_classes.index(c) for c in classes]


def _check(name, P, n, rows):
    if P.shape != (n, 18) or not np.isfinite(P).all() or P.min() < 0:
        raise SystemExit(f"{name}: bad matrix {P.shape}, finite {np.isfinite(P).all()}, min {P.min()}")
    s = P.sum(1)
    rows.append((name, P.shape, float(s.min()), float(s.max())))
    if np.abs(s - 1).max() > 1e-3:
        raise SystemExit(f"{name}: rows are not probability vectors (sum {s.min():.4f}..{s.max():.4f})")
    return P                      # used as stored (no renormalisation), so the incumbent re-derives bit-exactly


def evidence_apply(Q, masks, rel, ix):
    """Tab 3 evidence.apply (identical arithmetic): floor identity_swap where the hull evidence is absent; covered
    ships get Q' = (1 - r) * Q_rest + r * onehot(class)."""
    Q = Q.copy()
    if "identity_swap" in masks:
        Q[~masks["identity_swap"], ix["identity_swap"]] = 1e-4
    for c, m in masks.items():
        if not m.any():
            continue
        j, r = ix[c], rel[c]
        rest = Q[m].copy()
        rest[:, j] = 0
        rest /= np.maximum(rest.sum(1, keepdims=True), 1e-9)
        Q[m] = (1 - r) * rest
        Q[m, j] = r
    return Q / Q.sum(1, keepdims=True)


def reliability(mask, y, j):
    return (np.sum(y[mask] == j) + 1) / (mask.sum() + 2)


def verify():
    t0 = time.time()
    recs, Ps, Ts, y, fold_of, ids, tframe, pc = load_members(list(T1_EXPS.values()))
    classes = [str(c) for c in recs[0]["classes"]]
    ids, tids = ids.astype(str), tframe.iloc[:, 0].to_numpy().astype(str)
    sample_ids = pd.read_csv(ROOT / "data/raw/round2/sample_submission.csv", usecols=["id"]).id.astype(str).to_numpy()
    if set(sample_ids) != set(tids) or len(sample_ids) != len(tids):
        raise SystemExit("test ids differ from sample_submission ids")
    folds_main = ROOT / f"artifacts/oof/folds_{recs[0]['fold_key']}.parquet"
    report, rows, arrays, src = [], [], {}, {}
    for wt in (WT_TAB, WT_SHIFT):
        same = _sha(folds_main) == _sha(wt / f"artifacts/oof/folds_{recs[0]['fold_key']}.parquet")
        report.append(f"fold file identical in {wt.name}: {same}")
        if not same:
            raise SystemExit("fold files differ")
    t1 = ROOT / "artifacts/tab1_gpu"
    same_ids = np.array_equal(np.load(t1 / "oof_ids.npy").astype(str), ids) and np.array_equal(
        np.load(t1 / "test_ids.npy").astype(str), tids) and np.array_equal(np.load(t1 / "folds.npy"), fold_of)
    report.append(f"artifacts/tab1_gpu ids / folds in our canonical order: {same_ids}")
    for (k, e), P, T in zip(T1_EXPS.items(), Ps, Ts):
        arrays[f"{k}__oof"], arrays[f"{k}__test"] = _check(k, P, 25000, rows), _check(k + "/test", T, 15000, rows)
        src[k] = {"registry": e}
        if (t1 / f"{e}_oof.npy").exists():   # the tab1_gpu .npy exports are float32 copies of these predictions
            d = max(np.abs(np.load(t1 / f"{e}_oof.npy") - P).max(), np.abs(np.load(t1 / f"{e}_test.npy") - T).max())
            report.append(f"artifacts/tab1_gpu/{e}: float32 export vs registry float64 max |diff| {d:.1e}")
    # Tab 2
    t2cl = json.loads((T2 / "classes.json").read_text())
    t2_ids = pd.read_parquet(WT_TAB / "data/processed/r2_train_v1.parquet", columns=["id"]).id
    t2_tids = pd.read_parquet(WT_TAB / "data/processed/r2_test_v1.parquet", columns=["id"]).id
    i2, it2, c2 = _align(t2_ids, ids, "tab2 oof"), _align(t2_tids, tids, "tab2 test"), _cols(t2cl, classes, "tab2")
    for k, e in T2_EXPS.items():
        fo, ft = T2 / f"{e}_oof.npy", T2 / f"{e}_test.npy"
        arrays[f"{k}__oof"] = _check(k, np.load(fo)[i2][:, c2].astype(np.float64), 25000, rows)
        arrays[f"{k}__test"] = _check(k + "/test", np.load(ft)[it2][:, c2].astype(np.float64), 15000, rows)
        src[k] = {"oof": _where(fo), "test": _where(ft), "sha_oof": _sha(fo), "sha_test": _sha(ft)}
    # exactness check of the Tab 2 row order: their Final C mix must equal 0.2/0.3/0.2/0.3 of our members
    mix = np.load(T2 / "finalc_mix_oof.npy")[i2][:, c2]
    ours = sum(w * Ps[list(T1_EXPS).index(m)] for w, m in zip((0.2, 0.3, 0.2, 0.3), ("e001", "e012", "e023", "e025")))
    report.append(f"tab2 finalc_mix vs our 0.2/0.3/0.2/0.3 mix of e001/e012/e023/e025: max |diff| "
                  f"{np.abs(mix - ours).max():.2e}")
    # Tab 3
    t3cl = list(np.load(T3 / "tab3_classes.npy").astype(str))
    i3, it3 = _align(np.load(T3 / "tab3_oof_ids.npy"), ids, "tab3 oof"), _align(np.load(T3 / "tab3_test_ids.npy"),
                                                                                 tids, "tab3 test")
    c3 = _cols(t3cl, classes, "tab3")
    y3 = np.array([classes.index(t3cl[v]) for v in np.load(T3 / "tab3_oof_y.npy")[i3]])
    report.append(f"tab3 labels equal ours after id alignment: {np.array_equal(y3, y)}")
    if not np.array_equal(y3, y):
        raise SystemExit("tab3 labels differ")
    for k, f in T3_FILES.items():
        fo, ft = T3 / f"tab3_oof_{f}.npy", T3 / f"tab3_test_{f}.npy"
        arrays[f"{k}__oof"] = _check(k, np.load(fo)[i3][:, c3].astype(np.float64), 25000, rows)
        arrays[f"{k}__test"] = _check(k + "/test", np.load(ft)[it3][:, c3].astype(np.float64), 15000, rows)
        src[k] = {"oof": _where(fo), "test": _where(ft), "sha_oof": _sha(fo), "sha_test": _sha(ft)}
    # exactness check of the Tab 3 row order: norules = (gbdt + mean(e012, e023, e025) + nets) / 3
    for s, n in (("oof", 25000), ("test", 15000)):
        seq = sum(arrays[f"{m}__{s}"] for m in SEQ3) / 3
        rec3 = (arrays[f"t3_gbdt__{s}"] + seq + arrays[f"t3_nets__{s}"]) / 3
        report.append(f"tab3 norules vs (gbdt + our seq3 + nets)/3 [{s}]: max |diff| "
                      f"{np.abs(rec3 - arrays[f't3_norules__{s}']).max():.2e}")
    # evidence masks (xwt_masks.py) and a check that our rule arithmetic reproduces Tab 3's final posterior
    ev = np.load(OUT / "evidence_masks.npz")
    im, itm = _align(ev["train_ids"], ids, "masks train"), _align(ev["test_ids"], tids, "masks test")
    ix = {c: classes.index(c) for c in ("identity_swap", "mpa_fishing")}
    mA = {c: ev[f"train__{c}"][im] for c in ix}
    mT = {c: ev[f"test__{c}"][itm] for c in ix}
    for c in ix:
        arrays[f"maskA__{c}"], arrays[f"maskT__{c}"] = mA[c], mT[c]
    Qo = np.zeros((25000, 18))
    for k in range(5):
        va = fold_of == k
        rel = {c: reliability(m & ~va, y, ix[c]) for c, m in mA.items()}
        Qo[va] = evidence_apply(arrays["t3_norules__oof"][va], {c: m[va] for c, m in mA.items()}, rel, ix)
    relA = {c: reliability(m, y, ix[c]) for c, m in mA.items()}
    Qt = evidence_apply(arrays["t3_norules__test"], mT, relA, ix)
    report.append(f"tab3 final posterior re-derived from norules + rules: max |diff| oof "
                  f"{np.abs(Qo - arrays['t3_final__oof']).max():.2e}, test {np.abs(Qt - arrays['t3_final__test']).max():.2e}")
    report.append(f"rule sizes AS {[int(m.sum()) for m in mA.values()]} BB {[int(m.sum()) for m in mT.values()]}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(ALIGNED, ids=ids, y=y, fold=fold_of, tids=tids, classes=np.array(classes), **arrays)
    (OUT / "aligned.json").write_text(json.dumps({"sources": src, "checks": report, "aligned_sha": _sha(ALIGNED)},
                                                 indent=1))
    print("\n".join(report))
    print(f"{'member':14s} {'shape':12s} rowsum min/max")
    for n, sh, a, b in rows:
        if not n.endswith("/test"):
            print(f"{n:14s} {str(sh):12s} {a:.6f} / {b:.6f}")
    print(f"aligned {len(T1_EXPS) + len(T2_EXPS) + len(T3_FILES)} members -> {ALIGNED.relative_to(ROOT)} "
          f"({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------- nested evaluation
class _Lazy(dict):
    """aligned.npz arrays, read on first use (a worker holds only the members of its design)."""

    def __init__(self, path):
        super().__init__()
        self.z = np.load(path, allow_pickle=False)
        cl = [str(c) for c in self.z["classes"]]
        self["ix"] = {c: cl.index(c) for c in ("identity_swap", "mpa_fishing")}

    def __missing__(self, k):
        v = self.z[k]
        self[k] = v
        return v


_D: dict = {}


def _data():
    if "d" not in _D:
        _D["d"] = _Lazy(ALIGNED)
    return _D["d"]


def _fams(design, split):
    D = _data()
    F = [sum(D[f"{m}__{split}"] for m in fam) / len(fam) for fam in DESIGNS[design]["fam"]]
    c = DESIGNS[design].get("comb")
    if c == "geo":                                    # combined linearly in log space by _blend
        return [np.log(np.clip(f, 1e-12, None)) for f in F]
    if c == "logit":                                  # per-class binary logits, combined linearly by _blend
        return [np.log(np.clip(f, 1e-9, 1 - 1e-9)) - np.log(np.clip(1 - f, 1e-9, 1)) for f in F]
    if c is not None:                                 # power scaling, renormalised per row
        F = [f ** float(c) for f in F]
        return [f / f.sum(1, keepdims=True) for f in F]
    return F


def _blend(design, wts, F):
    B = sum(wj * fj for wj, fj in zip(wts, F))
    if DESIGNS[design].get("comb") == "geo":          # weighted geometric mean of the family posteriors
        B = np.exp(B - B.max(1, keepdims=True))
        B = B / B.sum(1, keepdims=True)
    elif DESIGNS[design].get("comb") == "logit":      # sigmoid of the averaged logits, renormalised per row
        B = 1.0 / (1.0 + np.exp(-B))
        B = B / B.sum(1, keepdims=True)
    return B


def _combos(design):
    d = DESIGNS[design]
    if d.get("fit") == "ll":
        return [None]                                  # weights fitted per fold by em_weights
    if "fixed" in d:
        return [tuple(d["fixed"])]
    if "combos" in d:                                 # explicit candidate list (e.g. sub9's weights + one member)
        return [tuple(c) for c in d["combos"]]
    out = simplex(len(d["fam"]), d["step"])
    if "minw" in d:                                   # e.g. {1: 0.4}: family 1 keeps at least 0.4
        out = [c for c in out if all(c[int(i)] >= m - 1e-9 for i, m in d["minw"].items())]
    return out


def _rule_names(design):
    r = DESIGNS[design].get("rules", False)
    return ["identity_swap", "mpa_fishing"] if r is True else (list(r) if r else [])


def _post(B, rows_mask, rel, split="A", names=("identity_swap", "mpa_fishing")):
    """Evidence rules `names` on blended rows (split A = OOF rows selected by rows_mask, T = test)."""
    D = _data()
    masks = {c: (D[f"mask{split}__{c}"][rows_mask] if rows_mask is not None else D[f"mask{split}__{c}"])
             for c in names}
    return evidence_apply(B, masks, rel, D["ix"])


def _rel(rows):
    D = _data()
    return {c: reliability(D[f"maskA__{c}"] & rows, D["y"], j) for c, j in D["ix"].items()}


def _task(args):
    design, k, lo, hi = args
    D = _data()
    y, fo = D["y"], D["fold"]
    F = _fams(design, "oof")
    rows = fo != k if k >= 0 else np.ones(len(y), dtype=bool)
    rules = _rule_names(design)
    damp = float(DESIGNS[design].get("damp", 1.0))
    rel = _rel(rows) if rules else None
    Fr = [f[rows] for f in F]
    best = (-1.0, None, None)
    for wts in _combos(design)[lo:hi]:
        if wts is None:
            wts = em_weights(Fr, y[rows])
        B = _blend(design, wts, Fr)
        if rules:
            B = _post(B, rows, rel, "A", rules)
        w, s = fit_w_fast(B, y[rows], 18)
        if damp != 1.0:                                # shrink toward 1, score the damped rule in-sample
            w = w ** damp
            s = fast_f1(y[rows], (B * w).argmax(1), 18)
        if s > best[0] + 1e-12:
            best = (s, wts, w)
    return k, lo, best


def evaluate(design, workers=6):
    t0 = time.time()
    D = _data()
    y, fo = D["y"], D["fold"]
    n = len(_combos(design))
    chunk = max(1, -(-n // max(1, (workers * 4) // 6)))
    tasks = [(design, k, lo, min(n, lo + chunk)) for k in (-1, 0, 1, 2, 3, 4) for lo in range(0, n, chunk)]
    if len(tasks) == 1 or workers == 1:
        out = [_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            out = list(ex.map(_task, tasks))
    best = {}
    for k, lo, b in sorted(out, key=lambda r: (r[0], r[1])):     # serial-scan order: first strict best wins
        if k not in best or b[0] > best[k][0] + 1e-12:
            best[k] = b
    rules = _rule_names(design)
    F, FT = _fams(design, "oof"), _fams(design, "test")
    marg = float(DESIGNS[design].get("marg", 0))
    pred, adj, per = np.zeros(len(y), dtype=int), np.zeros((len(y), 18)), []
    for k in range(5):
        va = fo == k
        _, wts, w = best[k]
        B = _blend(design, wts, [f[va] for f in F])
        if rules:
            B = _post(B, va, _rel(~va), "A", rules)
        M = B * w
        if marg == 1:
            Btr = sum(wj * f[~va] for wj, f in zip(wts, F))
            M = marginal_control(M, np.bincount((Btr * w).argmax(1), minlength=18) / (~va).sum())
        elif marg == 2:
            M = band_control(M)
        adj[va], pred[va] = M / M.sum(1, keepdims=True), M.argmax(1)
        per.append(fast_f1(y[va], pred[va], 18))
    _, wts, w = best[-1]
    BT = _blend(design, wts, FT)
    if rules:
        BT = _post(BT, None, _rel(np.ones(len(y), dtype=bool)), "T", rules)
    MT = BT * w
    if marg == 1:
        Ball = sum(wj * f for wj, f in zip(wts, F))
        MT = marginal_control(MT, np.bincount((Ball * w).argmax(1), minlength=18) / len(y))
    elif marg in (2, 3):                               # 3 = test-only band control (folds keep the fitted rule)
        MT = band_control(MT)
    return {"design": design, "score": fast_f1(y, pred, 18), "per": np.array(per), "pred": pred, "adj": adj,
            "test_adj": MT / MT.sum(1, keepdims=True), "test_pred": MT.argmax(1), "weights": wts, "cw": w,
            "fold_weights": [best[k][1] for k in range(5)], "n_combos": n, "secs": time.time() - t0}


def marginal_control(M, target, iters=300, step=0.3):
    """Rescale class columns of M until its argmax class shares approach `target` (multiplicative updates on the
    shares, damped by `step`); classes the target gives no mass keep their column. Deterministic."""
    v = np.ones(M.shape[1])
    t = np.maximum(target, 1e-4)
    for _ in range(iters):
        sh = np.bincount((M * v).argmax(1), minlength=M.shape[1]) / len(M)
        v = v * (t / np.maximum(sh, 1e-4)) ** step
        v = v / np.exp(np.log(v).mean())
    return M * v


BANDS = {"research_survey": (6.0, 13.0), "going_dark": (1.5, 4.5)}     # % of the application set (user, 11 Dec)
MAX_CLASS = 16.0


def band_control(M, iters=400, step=0.3, bands=None, max_class=None):
    """Marginal band control: only classes whose argmax share leaves its band (BANDS; any class above MAX_CLASS) get
    their column rescaled, toward the nearest edge (aiming 2% inside). Same transform on held-out folds and test."""
    cl = [str(c) for c in _data()["classes"]]
    lo, hi = np.zeros(18), np.full(18, MAX_CLASS if max_class is None else max_class)
    for c, (a, b) in (BANDS if bands is None else bands).items():
        lo[cl.index(c)], hi[cl.index(c)] = a, b
    v = np.ones(18)
    for _ in range(iters):
        sh = np.bincount((M * v).argmax(1), minlength=18) / len(M) * 100
        over, under = sh > hi, sh < lo
        if not (over.any() or under.any()):
            break
        v[over] *= (0.98 * hi[over] / sh[over]) ** step
        v[under] *= (1.02 * lo[under] / np.maximum(sh[under], 0.01)) ** step
    return M * v


def _ref(exp):
    r = [r for r in core.read_jsonl(run_cv.REGISTRY) if r["exp_id"] == exp][-1]
    return float(r["nested_score"]), np.array([f["score"] for f in r["fold_scores"]])


def gate_ok(gate, score, ref_score, better4, max_share, research, unlicensed, damp=1.0):
    """Gate verdict (see module docstring); shares in % of test, ref_score = submission004's nested score."""
    if gate == "sub7b":    # better4 = folds better than submission003 here; going_dark / rare recall in summarise
        return bool(score >= 0.3720 and better4 >= 4 and max_share <= 16.0 and 6.0 <= research <= 13.0)
    if gate == "sub7c":    # better4 = folds better than submission004; going_dark / rare recall in summarise
        return bool(score >= 0.3710 and better4 >= 4 and max_share <= 16.5 and research <= 14.5)
    if gate == "sub7d":
        return bool(score >= 0.3710 and better4 >= 4 and max_share <= 16.5 and research <= 14.5)
    if gate == "sub6":                                   # undamped references are never eligible
        return bool(score > ref_score and better4 >= 4 and max_share <= MAX_SHARE and 10.0 <= research <= 14.5
                    and unlicensed <= 3.0 and damp < 1.0)
    return bool(score >= BAR and better4 >= 4 and max_share <= MAX_SHARE and research <= MAX_RESEARCH)


RARE = ("identity_swap", "mpa_fishing", "rescue_assist", "unlicensed_fishing")


def rare_recall(pred):
    from src.ensemble.nested_blend_cw import load
    D = _data()
    cl = [str(c) for c in D["classes"]]
    y = D["y"]
    if "sub4_pred" not in _D:
        _, o, _ = load(SUB4)
        pc = [c for c in o.columns if c.startswith("p_")]
        _D["sub4_pred"] = o.set_index(o["id"].astype(str)).loc[D["ids"].astype(str), pc].to_numpy().argmax(1)
    out = {}
    for c in RARE:
        j = cl.index(c)
        m = y == j
        out[c] = {"cand": float((pred[m] == j).mean()), "sub4": float((_D["sub4_pred"][m] == j).mean())}
    return out


def summarise(R):
    D = _data()
    cl = np.array([str(c) for c in D["classes"]])
    (s4, f4), (s3, f3) = _ref(SUB4), _ref(SUB3)
    sh = pd.Series(cl[R["test_pred"]]).value_counts(normalize=True) * 100
    better4, better3 = int((R["per"] > f4 + 1e-12).sum()), int((R["per"] > f3 + 1e-12).sum())
    res, unl = float(sh.get("research_survey", 0)), float(sh.get("unlicensed_fishing", 0))
    gate = DESIGNS.get(R["design"], {}).get("gate", "xwt")
    ok = gate_ok(gate, R["score"], s4, better3 if gate == "sub7b" else better4, float(sh.iloc[0]), res, unl,
                 float(DESIGNS.get(R["design"], {}).get("damp", 1.0)))
    if gate in ("sub7b", "sub7c", "sub7d"):                     # going_dark 1.5-4.5%; rare-class recall >= 0.8 x submission004
        gd = float(sh.get("going_dark", 0))
        rec = rare_recall(R["pred"])
        R["rare_recall"] = rec
        ok = ok and 1.5 <= gd <= 4.5 and (gate == "sub7d" or all(v["cand"] >= 0.8 * v["sub4"] for v in rec.values()))
    if gate == "adv14":
        gd, mn = float(sh.get("going_dark", 0)), float(sh.min())
        n = len(R["test_pred"])
        s9 = pd.read_csv(ROOT / "submissions/round2/submission009.csv", dtype=str).label.value_counts()
        rare9 = {c: int(v) for c, v in s9.items() if v / n < 0.02}
        sane = all(0.5 * v <= float(sh.get(c, 0)) * n / 100 <= 2.0 * v for c, v in rare9.items())
        R.update(min_share=mn, rare_counts_sane=bool(sane))
        ok = bool(sane and 6.25 <= res <= 6.55 and unl <= 3.5 and 3.5 <= gd <= 4.5 and float(sh.iloc[0]) <= 15.0
                  and len(sh) == 18 and mn >= 0.3)
        print(f"ADV14|rare counts within 0.5-2x of submission009: {sane}", flush=True)
    if gate in ("self15", "ovr16", "knn17", "knn17fb"):
        gd, mn, pu = float(sh.get("going_dark", 0)), float(sh.min()), float(sh.get("purse_seining", 0))
        n9 = R.get("rare_sub9_counts", {})
        sane = all(float(sh.get(c, 0)) * len(R["test_pred"]) / 100 <= 2.0 * n9[c] for c in n9)
        ok = bool(sane and 6.25 <= res <= 6.55 and unl <= 3.5 and 3.5 <= gd <= 4.5 and float(sh.iloc[0]) <= 15.0
                  and len(sh) == 18 and mn >= 0.3 and 7.5 <= pu <= 10.5)
        ok = ok and (R["score"] >= 0.3805 if gate == "self15" else R["score"] >= 0.3825 if gate == "knn17" else
                     True if gate == "knn17fb" else (R.get("n_improved", 0) >= 1 and R["score"] >= _ref(SUB8)[0] - 0.001))
        print(f"{gate.upper()}|nested {R['score']:.4f}|purse {pu:.2f}%|rare counts sane {sane}|alphas {R.get('alphas')}",
              flush=True)
    if gate in ("probe12", "ovr13"):
        gd, mn = float(sh.get("going_dark", 0)), float(sh.min())
        R.update(min_share=mn)
        ok = bool(6.25 <= res <= 6.55 and unl <= 3.5 and 3.5 <= gd <= 4.5 and float(sh.iloc[0]) <= 15.0
                  and len(sh) == 18 and mn >= 0.3)
        if gate == "ovr13":                           # user rule (09:05): >= 1 class improved, nested within 0.001 of
            n9 = R.get("rare_sub9_counts", {})        # submission009, no rare class above 2x its submission009 count
            sane = all(float(sh.get(c, 0)) * len(R["test_pred"]) / 100 <= 2.0 * n9[c] for c in n9)
            ok = bool(ok and sane and R.get("n_improved", 0) >= 1 and R["score"] >= _ref(SUB8)[0] - 0.001)
            print(f"OVR13|alphas {R.get('alphas')}|rare counts sane {sane}|nested {R['score']:.4f}", flush=True)
    if gate == "sub13":
        gd, mn = float(sh.get("going_dark", 0)), float(sh.min())
        s12, f12 = _ref(SUB12X)
        b12 = int((R["per"] > f12 + 1e-12).sum())
        R.update(min_share=mn, folds_better_sub12=b12)
        ok = bool(R["score"] > s12 + 1e-6 and b12 >= 4 and 6.25 <= res <= 6.55 and unl <= 3.5
                  and 3.5 <= gd <= 4.5 and float(sh.iloc[0]) <= 15.0 and len(sh) == 18 and mn >= 0.3)
        print(f"SUB13|{R['design']}|folds better than submission012 {b12}/5", flush=True)
    if gate == "sub12":
        gd, mn = float(sh.get("going_dark", 0)), float(sh.min())
        f9 = _ref(SUB9)[1]
        b9 = int((R["per"] > f9 + 1e-12).sum())
        R.update(min_share=mn, folds_better_sub9=b9)
        ok = bool(R["score"] > _ref(SUB8)[0] + 1e-6 and b9 >= 4 and 6.25 <= res <= 6.55 and unl <= 3.5
                  and 3.5 <= gd <= 4.5 and float(sh.iloc[0]) <= 15.0 and len(sh) == 18 and mn >= 0.3)
        print(f"SUB12|{R['design']}|folds better than submission009 {b9}/5", flush=True)
    if gate == "em11":
        mn = float(sh.min())
        R.update(min_share=mn)
        ok = bool(float(sh.iloc[0]) <= 15.0 + 1e-9 and len(sh) == 18 and mn >= 0.3 - 1e-9)
    if gate == "subA":
        gd, mn = float(sh.get("going_dark", 0)), float(sh.min())
        R.update(min_share=mn)
        ok = bool(R["score"] > _ref(SUB8)[0] + 1e-6 and better4 >= 4 and 6.25 <= res <= 6.55 and unl <= 3.5
                  and 3.5 <= gd <= 4.5 and float(sh.iloc[0]) <= 15.0 and len(sh) == 18 and mn >= 0.3)
    if gate == "subB":
        cl_ = [str(c) for c in D["classes"]]
        t = np.asarray(R["prior_target"])
        s = np.array([float(sh.get(c, 0)) for c in cl_])
        s9 = np.asarray(R["s9"])
        gd, mn = float(sh.get("going_dark", 0)), float(sh.min())
        dev = float(np.abs(s - t).max())
        tail_ok = bool(all(s[j] >= 0.9 * s9[j] for j in range(18) if s9[j] < 2.0))
        same = abs(R["score"] - _ref(SUB8)[0]) < 1e-9
        R.update(min_share=mn, max_dev_pp=dev, tail_ok=tail_ok, same_matrix_as_sub9=bool(same))
        ok = bool(same and 5.5 <= res <= 6.5 and 4.0 <= gd <= 5.0 and float(sh.iloc[0]) <= 14.55 and unl <= 3.55
                  and tail_ok and dev <= 0.15 and len(sh) == 18 and mn >= 0.3)
        print(f"SUBB|target {dict(zip(cl_, np.round(t, 2)))}|max |share - target| {dev:.3f} pp|tail protected "
              f"{tail_ok}|same matrix {same}", flush=True)
    if gate == "probe9":                              # same matrix as submission008, only the test-side cap differs
        gd, mn = float(sh.get("going_dark", 0)), float(sh.min())
        same = abs(R["score"] - _ref(SUB8)[0]) < 1e-9
        R.update(min_share=mn, same_matrix_as_sub8=bool(same))
        ok = bool(same and 6.25 <= res <= 6.55 and unl <= 3.5 and 3.5 <= gd <= 4.5 and float(sh.iloc[0]) <= 15.0
                  and len(sh) == 18 and mn >= 0.3)
        print(f"PROBE9|nested equals submission008: {same}|research {res:.2f}%|unlicensed {unl:.2f}%|going_dark "
              f"{gd:.2f}%|max {sh.index[0]} {float(sh.iloc[0]):.2f}%|min {sh.index[-1]} {mn:.2f}%|classes {len(sh)}",
              flush=True)
    if gate == "sub9":
        spec = DESIGNS[R["design"]]
        gd, mn = float(sh.get("going_dark", 0)), float(sh.min())
        rec = rare_recall(R["pred"])
        new = float(sum(w for w, f in zip(R["weights"], spec["fam"]) if any(m.startswith("r2t_") for m in f)))
        R.update(rare_recall=rec, min_share=mn, r2t_family_weight=new)
        clean = (res <= spec["cap"]["research_survey"][1] + 0.5 and 1.5 <= gd <= 4.5
                 and float(sh.iloc[0]) <= spec["max_class"] and len(sh) == 18 and mn >= 0.3)
        ok = bool(clean and better4 >= 4 and R["score"] > _ref(SUB8)[0] + 1e-6)
        print(f"SUB9|{R['design']}|weight of families with a Round-2 student {new:.2f}|min class {sh.index[-1]} "
              f"{mn:.2f}%|unlicensed recall {rec['unlicensed_fishing']['cand']:.3f}", flush=True)
    if gate == "sub8":
        spec = DESIGNS[R["design"]]
        aw = float(sum(w for w, f in zip(R["weights"], spec["fam"]) if set(f) <= set(STU3)))
        gd, mn = float(sh.get("going_dark", 0)), float(sh.min())
        rec = rare_recall(R["pred"])
        R.update(rare_recall=rec, stu_weight=aw, min_share=mn)
        clean = res <= 9.5 and 1.5 <= gd <= 4.5 and float(sh.iloc[0]) <= 15.5 and len(sh) == 18 and mn >= 0.3
        s7 = _ref(SUB7)[0]
        ok = bool(clean and better4 >= 4 and (R["score"] > s7 + 1e-6 or (R["score"] >= 0.3787 and aw >= 0.4)))
        print(f"SUB8|{R['design']}|STU3 weight {aw:.2f}|min class {sh.index[-1]} {mn:.2f}%|classes {len(sh)}|"
              f"unlicensed recall {rec['unlicensed_fishing']['cand']:.3f} (sub4 {rec['unlicensed_fishing']['sub4']:.3f})"
              f"|rescue {rec['rescue_assist']['cand']:.3f}|mpa {rec['mpa_fishing']['cand']:.3f}", flush=True)
    R.update({"better4": better4, "better3": better3, "max_class": sh.index[0], "max_share": float(sh.iloc[0]),
              "research": res, "unlicensed": unl, "purse": float(sh.get("purse_seining", 0)),
              "shares": sh.round(2).to_dict(), "pass": bool(ok), "gate": gate, "d4": R["score"] - s4,
              "d3": R["score"] - s3})
    print(f"RESULT|{R['design']}|nested {R['score']:.4f}|vs sub4 {R['d4']:+.4f} folds>{better4}/5|vs sub3 "
          f"{R['d3']:+.4f} folds>{better3}/5|folds {np.round(R['per'], 4).tolist()}|max {R['max_class']} "
          f"{R['max_share']:.1f}%|research {R['research']:.1f}%|unlicensed {R['unlicensed']:.1f}%|purse {R['purse']:.1f}%|going_dark {R['shares'].get('going_dark', 0):.1f}%|weights {tuple(round(float(x), 2) for x in R['weights'])}"
          f"|fold weights {[tuple(round(float(x), 2) for x in fw) for fw in R['fold_weights']]}|combos {R['n_combos']}"
          f"|{R['secs']:.0f}s|GATE[{gate}] {'PASS' if ok else 'FAIL'}", flush=True)
    keep = {k: v for k, v in R.items() if k not in ("pred", "adj", "test_adj", "test_pred")}
    keep.update(per=R["per"].tolist(), weights=[float(x) for x in R["weights"]], cw=np.round(R["cw"], 6).tolist(),
                fold_weights=[[float(x) for x in fw] for fw in R["fold_weights"]], design_spec=DESIGNS[R["design"]],
                aligned_sha=_sha(ALIGNED))
    (OUT / f"{R['design']}.json").write_text(json.dumps(keep, indent=1, default=float))
    np.savez(OUT / f"{R['design']}_pred.npz", pred=R["pred"], test_pred=R["test_pred"])
    return R


def single(names):
    D = _data()
    y, fo = D["y"], D["fold"]
    names = names or [k[:-5] for k in D.z.files if k.endswith("__oof")]
    for m in names:
        DESIGNS[f"single_{m}"] = dict(fam=[[m]], fixed=(1.0,), rules=False)
        raw = fast_f1(y, D[f"{m}__oof"].argmax(1), 18)
        R = summarise(evaluate(f"single_{m}", workers=1))
        print(f"  {m}: raw argmax OOF {raw:.4f}", flush=True)


def main(argv):
    cmd = argv[0]
    if cmd == "verify":
        verify()
    elif cmd == "single":
        single(argv[1:])
    elif cmd == "run":
        for d in argv[1:]:
            R = summarise(evaluate(d))
            if d == "self":
                s4, f4 = _ref(SUB4)
                diff = max(abs(R["score"] - s4), float(np.abs(R["per"] - f4).max()))
                print(f"SELFCHECK|{'OK' if diff < 1e-12 else 'MISMATCH'}|max |diff| vs {SUB4} = {diff:.2e}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

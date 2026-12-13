# Experiment log: Round 1 (Factory Doctor)

All on identical stratified 5-fold splits (fold_key `round1_stratified_kfold_k5_r1_s42_h0.0`). Metric: OOF macro-F1.

## r1_e001_lgbm_physics_v1 (3 Dec 13:37)
- H: physics features (order-tracked 0.5-10X amplitudes and ratios, hum guards, 400-1000 Hz envelope at bearing fault orders, time-domain impulsiveness and asymmetry) + LightGBM.
- Result: **0.96568** (folds 0.9593 / 0.9655 / 0.9709 / 0.9666 / 0.9661, std 0.0042), 47 s.
- Errors: imbalance→healthy 215, bearing→healthy 159, healthy→imbalance 91. Error rate doubles when 1X/2X sit on 50/100 Hz hum and on motor_base mounts.
- Verdict: strong baseline → **submission001**.

## r1_e002_lgbm_physics_v2 (13:41)
- H: precise 8x zero-padded order amplitudes (removes scalloping error), orders to 16X, multi-band squared envelope + band kurtosis.
- Result: **0.96736** (+0.0017; per-fold Δ +0.0000/+0.0019/+0.0007/+0.0033/+0.0024), 91 s.
- Verdict: supported (small, consistent) → **submission002**. 257 of 705 remaining errors are confident (p_true < 0.02), consistent with the ~1% label noise.

## r1_e003_xgb_physics_v2 / r1_e003_catboost_physics_v2 (13:43-13:49)
- H: a different GBDT implementation adds diversity.
- Result: XGB 0.96680, CatBoost 0.96658. Error overlap with LGBM (Jaccard) 0.90 / 0.77.
- Probability averages: LGBM+Cat 0.96771 (+0.0004), all three 0.96750.
- Verdict: individually no better; blend gain within noise. GBDTs on the same features are not diverse enough.

## r1_e004_lgbm_physics_v3 (13:45)
- H: sharper bearing detector (4x zero-padded squared-envelope spectrum, local-floor SNR, comb over 5 harmonics, BPFI sidebands) recovers weak motor_base knocks.
- Result: 0.96722 (Δ vs e002 −0.0001; per-fold −0.0013…+0.0008).
- Verdict: **not supported**. Missed bearing faults look noise-limited, not detector-limited.

## Decision-rule study (no exp_id; analysis on e002 OOF)
- H: per-class log-prior offsets tuned for macro-F1 beat argmax.
- Nested (fit on 4 folds, score the 5th): 0.96668 vs 0.96736 argmax (worse in 4/5 folds). For LGBM+Cat: 0.96759 vs 0.96771.
- Verdict: **rejected**. Offsets fitted in-sample overfit.

## Public LB feedback (3 Dec)
- submission001 0.9763, submission002 0.9773 (OOF 0.96568 / 0.96736). Leader 0.9921; our rank 96.
- **LB ≈ OOF + 0.010 is explained by label noise.** Train labels are ~1% wrong and test labels are clean, so OOF is capped near 0.99.
  ~250-270 OOF errors are confident (p_true < 0.02), i.e. mostly correct predictions on mislabelled rows. Our clean error rate is ~2.3% against ~0.8% for the leader: real headroom.

## r1_e005_cnn1d_spectra (13:53-15:04, CPU: Smart App Control blocks CUDA torch)
- H: 1D CNN on order-tracked amplitude + envelope spectra + Hz spectrum.
- Result: 0.94013 (folds .9349-.9457), 70 min. Weak alone, but errors overlap LGBM only 40% (Jaccard) against 74-90% between GBDTs.

## Diagnostic: shaft-speed error
- Measured 1X / tachometer: 1-99% quantiles 0.990-1.010 (the statement says ±0.5%). Bearing fault lines show the same drift.

## r1_e006_lgbm_physics_v4: estimated shaft speed + ±2% fault-line search
- Single-feature AUCs improved (bearing vs healthy 0.955→0.976; imbalance 0.957→0.972), but OOF 0.96734 (Δ −0.00002 vs e002). **Not supported**: the trees had already rebuilt this information from v2.

## Diagnostic: hidden per-machine level
- Healthy 1X residual (after metadata) correlates 0.68 with broadband floor/high bands → each machine has a hidden scale factor.
- Fold-safe "healthy-level" residuals: imbalance 1X AUC 0.948→0.986, ring band 0.922→0.981, misalignment 2X 0.985→0.992.
- 1X phasor stability (clean sine hypothesis): coherence 0.999 for both classes; AUC on the hard cases 0.53. **Rejected.**
- LGBM instead of ridge for the level model: 1X R² 0.693→0.755, AUC 0.9856→0.9881. Marginal, not adopted.

## r1_e007_lgbm_v4_levelresid
- Result: **0.96873** (+0.0014 vs e006; per fold +.0027/+.0019/−.0003/+.0028/−.0002). Non-confident errors 453→402.
- Verdict: supported. The largest remaining errors are imbalance→healthy 193 and bearing→healthy 137.

## r1_e009 / e010 / e011: regularisation (e007 features)
- e009 lr 0.01: 0.96894 (noise). **e010 15 leaves, min_child 60, L2 5: 0.96930**, fold std 0.0033. e011 7 leaves: 0.96921 (plateau).
## r1_e012 = e010 × 3 seeds: 0.96903 (seed noise about ±0.0003)
## r1_e008 xgb / catboost (e007 features): 0.96867 / 0.96740

## Ensemble study (nested, same folds; baseline e012 0.96902)
- GBDT averages: −0.0002…−0.0004 (correlated errors). LR stacking: −0.0004…−0.0005 (overfits).
- **e012 + CNN, weight chosen in nested CV: 0.96957, positive in 5/5 folds.** Nested weight 0.10 in 4/5 folds.

## r1_e013_blend_lgb3_cnn10 → submission003
- 0.90 × e012 + 0.10 × e005. OOF 0.96970, nested 0.96957. vs submission002: +0.0022 (+.0040/+.0037/+.0017/+.0018/0.000). 119 test labels change.

## Validation check
- Adversarial AUC train vs test on all 283 features: **0.5005**. Predicted class mix and mean confidence match between OOF and test. Stratified 5-fold is representative.

## Public LB feedback (3 Dec, evening)
- submission003 (e013) **0.9830** (OOF 0.96970, nested 0.96957): +0.0057 over submission002. Rank 49. LB − OOF gap 0.013 (it was 0.010 for submission002; the public 30% is ~3,000 rows, SE ≈ 0.0024).

## Slice diagnosis (`research/modelling/R1_SLICE_DIAGNOSIS.md`, on e013 OOF)
- imbalance→healthy 188: compressor 49/819, conveyor 53/896. Missed cases have 1X ≈ 1.35× the machine's healthy level (healthy p90 1.32×). Hum is not the cause.
- bearing→healthy 139: motor_base 95/1116 (79 not confident), bearing_housing 44/2559 (36 confident → label noise). BSF-dominant 37/95 of the motor_base misses.
- All 6 bearing models are in bearings.csv, each 16-17% of rows.

## Exploration before feature work (motor_base bearing misses)
- Missed faults ring weakly in the **same** 500-900 Hz band (+0.35-0.42 log energy vs healthy; caught +1.1-1.6). **No lower ringing band** (150-400 Hz +0.16-0.25). Envelope fault lines in any demodulation band separate missed from healthy at AUC ≤ 0.62.
- Temperature cannot be predicted from metadata (healthy validation R² −0.03), so a "temperature residual" is just raw temperature.
- **Bug found:** `_local_snr` (v3) sizes the excluded peak window from the chunk's maximum frequency. Harmonics ≥ 3 were NaN for the whole chunk and values depended on the chunk. It affected only the rejected e004. v5 uses the per-row `_local_snr_rows`; the old helper is left unchanged for reproducibility.

## r1_e014-e018: one group at a time on top of e012 (same folds and model, seeds 42-44)
Groups:
- G1 `level_gbm`: ridge + regularised LightGBM healthy-level residuals.
- G2: imbalance contrasts plus load indicators.
- G3: temperature residual.
- G4: v5 bearing bands, comb, hump and band residuals.
- G5: v5 knock guard.

| exp | group | OOF F1 | log loss | imb→h | bear→h |
|---|---|---|---|---|---|
| e012 (base) | – | 0.96903 | 0.13570 | 187 | 138 |
| e014 | G1 | 0.96967 | 0.13466 | 186 | 137 |
| e015 | G1+G2 | 0.97002 | 0.13475 | 181 | 136 |
| e016 | G3 | 0.96972 | 0.13568 | 186 | 138 |
| e017 | G4 | 0.96974 | 0.13519 | 185 | 134 |
| e018 | G5 | 0.96945 | 0.13605 | 187 | 135 |

## r1_e019 null controls: the e012 config on seeds 45-47 and 48-50 (no change)
- 0.96942 and 0.96940, log loss 0.13550 and 0.13570. **3-seed OOF macro-F1 moves ±0.0004 from realisation noise alone; e012 was a low draw.** My pre-set +0.0003 threshold was too lax. Log loss is far more stable (±0.0001), so decisions use both.
- Verdicts against the null: G1 real (log loss −0.001). G4 real but modest (log loss −0.0004, bear→h −4). **G3 noise** (log loss = null). **G5 rejected** (F1 inside noise, log loss worse).

## r1_e020-e024: combination, ablation, reproducibility
- e020 G1+G2+G4: 0.97012 / 0.13439. **e021 ablation without G2: 0.97048 / 0.13425** → G2 dropped (9-seed: +0.00009, nothing).
- Paired against the nulls (same seeds), G1+G4 gains +0.00145 / +0.00065 / +0.00049 on seeds 42-44 / 45-47 / 48-50 (5/5, 5/5, 4/5 folds), and log loss improves by about 0.0012 each time.
- **r1_e024_g1g4_9seeds** = equal average of e021 + e023 ×2 (seeds 42-50): **OOF 0.97027**, log loss 0.13420, 642 errors. The 9-seed null (e012 + e019 ×2) has 0.96933, 0.13552 and 662. Δ +0.00094, positive in 5/5 folds (+.0002/+.0005/+.0010/+.0013/+.0016).
- Slices, null → combination (consistent across all 4 combination runs):
  - bearing→healthy 137-139 → 133-134, all on motor_base (93-95 → 89-91);
  - BSF-dominant misses on motor_base 36-37 → 33;
  - imbalance→healthy 186-188 → 179-184, spread thinly (compressor 49-50 → 46-50, conveyor 53-55 → 50-54: within noise per type).

## CNN blend and stacking on e024 (`r1_nested_blend.py`, `r1_stack_check.py`; strict nested CV)
- Linear blend with e005, weight chosen in nested CV: **0.96995 < 0.97027 (GBDT alone)**. The new features absorbed what the CNN added (on e012 the blend still gave +0.00074).
- Pre-declared LR stacker (log-probabilities plus CNN-vs-GBDT difference × mount and machine type), C chosen by inner log loss: nested **0.97012**. That beats the old best nested (0.96977) but is **below the GBDT alone** (worse on 3/5 folds). Rejected; no CNN retrain.

## submission004 (not uploaded)
- From e024: honest OOF 0.97027 vs submission003's nested 0.96957 (+0.0007), no OOF-tuned weights. 35 of 10,000 test labels change versus submission003, mostly healthy↔imbalance. Expected public change is inside LB noise.

## Housekeeping (3 Dec)
- `tests/test_pipeline_e2e.py::test_tbd_config_refused` assumed default.yaml still had TBD values. Once Round 1 was configured, it ran a real CV and wrote an `x` record into the registry (16:44 IST). Fixed: the test now injects a TBD value itself. The stray record and its 4 artifact files were removed; a registry backup was kept outside the repo.

## Public LB feedback (3 Dec, 18:00)
- **submission004 (e024) 0.9818**: −0.0012 vs submission003 (0.9830), which stays the best public score and is the upload that currently counts.
- That is the bottom edge of the band predicted before upload: 35 labels changed vs submission003, about 10 of them in the public 30%, ±~0.0003 per row → expected +0.0004 ± 0.0010. It means about 4 of those public rows flipped the wrong way. The evidence is too thin to overrule CV either way; the two files differ on about 25 private rows.
- The live platform allows **10 uploads/day** in Round 1 (the public page said 5). The manager, RULES.md and COMPETITION_NOTES.md are updated. 4 used on 3 Dec.
- Upload policy: no more uploads for small or unvalidated healthy↔mild-imbalance changes.

## Mislabelled-row check (e024 OOF, before choosing the next experiment)
- 243 rows (1.21%) get p < 0.02 on their own label, consistent with the stated ~1% noise. Only 32 are labelled healthy.
- Fitting the 1X level model without them changes nothing (healthy residual sd 0.2287 → 0.2282; imbalance-vs-healthy AUC on clean rows 0.99236 → 0.99241). **Removing mislabelled rows is not worth an experiment.**
- About 59% of the real (non-mislabelled) errors are healthy↔imbalance (~237 of ~400).

## Healthy-1X ceiling experiment (pre-declared gates; `level_gbm_wide`, `r1_healthy1x_ceiling.py`)
- H: a healthy-level model whose LightGBM stage sees all 208 columns free of the 1X line (time-domain stats, bands < 120 Hz, anything named *1x*, hum50 and f0_fit_sharp excluded) estimates the healthy 1X baseline more tightly and sharpens healthy vs mild imbalance.
- **Gate 0 PASS:** strict out-of-fold healthy R² 0.7536 → **0.8093** (bar 0.80; folds 0.798-0.834); residual sd 0.213 → 0.187. Warning sign: imbalance-vs-healthy AUC flat (0.98803 → 0.98784).
- **Gate 1 FAIL → KILLED** (r1_e025_wide1x, seeds 42-44, e021 + lgw_ columns): OOF macro-F1 **0.97010** (bar ≥ 0.9710; e021 0.97048; 1/5 folds better), log loss 0.13383 (bar ≤ 0.1340, passed). imbalance→healthy unchanged at 181; 637 → 644 errors. Gate 2 not run; no submission.
- Lesson: a better fit of *healthy* 1X is not the same as better separation. The wide model also raises its baseline estimate for imbalanced machines (features that move with imbalance), so the excess does not grow.
- **Finding:** `hum50` (the 50 Hz bin) is one of the existing level references (LevelResidual/LevelGBM REFS). For the ~20% of compressors with 1X within 1 Hz of 50 Hz it partly *is* the 1X line, so the level model explains away some imbalance there. This fits the diagnosis (compressor miss rate 6.6% near 50 Hz vs 5.7%). Not changed mid-experiment; a candidate fix for a future run.

## Clean reproduction of submission004 (`research/modelling/r1_reproduce_sub004.py`, 3 Dec 18:24-18:37)
- From the raw files into `data/repro/sub004/` (gitignored, separate registry; nothing existing overwritten): v1-v5 features rebuilt (86 s), folds regenerated from the config seed, e021 + e023 ×2 re-run (650 s), then averaged.
- Features train/test **identical** to `data/processed` v5 (max |diff| 0). Regenerated folds **identical** to the saved fold file. The 3 runs give OOF 0.970481 / 0.970074 / 0.969886, as registered. 9-seed OOF 0.970269 = e024; OOF and test probabilities identical (max |diff| 0).
- **All 10,000 labels identical to submission004.csv.** The pipeline is deterministic end to end on this machine. This code state is the initial git commit.

---

# Round 2: Dark Fleet (10 Dec 2026)

Data `dark-fleet-round2.zip` (Google Drive, downloaded 10:30 IST, sha256 prefix bd578e78) was extracted into
`data/raw/round2`. The copies in the repo root are byte-identical and gitignored. Problem: 18-class ship
behaviour from AIS, macro-F1; train is the Arabian Sea (Jun–Aug, 25k ships, ~10% wrong labels), test is the
Bay of Bengal (Oct–Nov, 15k ships), plus 25k unlabelled Bay of Bengal ships.
Validation: `research/modelling/VALIDATION_round2.md`.
Audit: `research/data_audit/AUTO_AUDIT_round2.md` (adversarial AUC 0.998).

| exp | what | OOF / nested macro-F1 | vs | delta | folds | decision |
|---|---|---|---|---|---|---|
| r2_e001_lgbm_base | v1 per-ship features, LightGBM | 0.3230 | — | — | — | baseline → submission001 |
| r2_e003_e001_cw | H2: nested per-class probability weights for macro-F1 | 0.3552 (nested) | e001 | **+0.0322** | 5/5 | **KEPT** → submission002 |
| r2_e002_lgbm_enc | H1: multi-ship encounter features (raw windows + interpolated 10-min grid) | 0.3263 | e001 | +0.0033 | 3/5 | **KILLED** (bar +0.005, 4/5) |
| r2_e004_lgbm_v3 / r2_e005_e004_cw | H3: unix-time join fix (licence validity, registry recency) + protected-zone distance; then class weights | 0.3286 raw / 0.3542 nested | e003 | −0.0011 | 3/5 | **KILLED** (bar +0.005, 4/5) |

Notes
- Error analysis after H2: the worst classes are identity_swap 0.00, research_survey 0.03, rescue_assist 0.07,
  rendezvous_wait 0.10, mpa_fishing 0.15 and unlicensed_fishing 0.19 (OOF F1, e001). rendezvous_wait goes to
  at_anchor 58% of the time; mpa/unlicensed fishing go to research_survey and longlining.
- **Bug found in v1:** pandas 3 parses date strings as `datetime64[us]`, and `astype(int64) // 10**9` gives
  1000× too small timestamps. Licence validity was therefore 0 for every ship, and registry recency was wrong
  (port calls were unaffected). v3 fixes it via `to_unix` (pinned by a test). The fix lifts the raw model
  (+0.0056 OOF) but not the class-weighted one, so v1 stays the incumbent. `--version v1` reproduces v1
  exactly.
- H1 encounter coverage is the bottleneck: with a ~12-min median ping interval, only ~30% of
  fuel_transfer/transshipment/rescue ships get any partner in 15-min windows; interpolation on a 10-min grid
  gives 338 ships with a long partner in train. Not enough to move macro-F1.
- **Shift warning:** submission002 predicts research_survey for 28.6% of test ships (OOF share after
  weighting: 10.6%; train label share: 4.4%). See VALIDATION_round2.md.
- **Reproduction (11:21 IST, `research/modelling/r2_reproduce_sub002.py`):** v1 features rebuilt from raw
  are identical to data/processed (train/test/unl); regenerated folds are identical; repro e001 OOF 0.323038
  (max |prob diff| 0); nested weights give 0.355234; **all 15,000 labels match submission002.csv.**

## Public LB + emergency audit (10 Dec, ~11:30 IST)
- **submission001 (e001) public 0.2955** (team rank #33) vs OOF 0.3230: −0.0275 sea-shift gap.
- Forensics (`research/modelling/r2_forensics.py`): 12,099 OOF errors split into a fishing-pattern cluster (~5,000:
  research→trawling 821, longlining→trawling 766, longlining→purse 625), a transit cluster (cargo↔tanker 3,286) and a
  stationary cluster (~2,050: rendezvous/drifting/fuel→at_anchor). **cargo vs tanker transit is effectively
  inseparable**: AUC ≤ 0.56 for destination, start/end position, antenna position, draught, tonnage/length,
  speed CV; registry vessel_type is inverted-majority (58.5% of cargo_transit ships are registered tankers).
- Nested post-processing on e001 OOF: per-class weights +0.0322 (5/5, = submission002); one-parameter prior power
  p/prior^alpha +0.0179 (5/5, alpha 0.45; test mix research 8.1% / trawling 13.7% vs 28.6% / 4.5% for weights).
- **L1 Gate 1 KILLED** (r2_e006_lgbm_patterns, v4 = v1 + 29 phase/pattern features on a 10-min grid): OOF 0.3173,
  −0.0058 vs e001, 1/5 folds (bar +0.020, 4/5). Univariate pair separation was real (longlining vs trawling
  AUC 0.89, vs purse 0.977) but the model got worse overall: redundant with v1 sog statistics, and early stopping
  at ~70 rounds on 10%-noisy labels.

## Lever A: label-noise robustness (10 Dec, 11:59-12:12 IST): KILLED, all 3 pre-declared variants
Gate 1 bar vs e001 (raw): OOF >= 0.3430 (+0.020), >= 4/5 folds, bootstrap P >= 0.80. `src/models/zoo.py::_lgbm_cl`
flags suspect labels using an inner 4-fold OOF on the TRAINING fold only (per-class self-confidence thresholds,
<= 15% per class); validation labels are untouched.

| variant | raw OOF | delta vs e001 | folds | P | gate | nested cw | cw vs e003 | test research% raw / cw |
|---|---|---|---|---|---|---|---|---|
| e007 stronger regularization | 0.3179 | −0.0051 | 1/5 | 0.02 | KILLED | 0.3582 | +0.0030 | 0.2 / 23.3 |
| e008 confident learning, prune | 0.3336 | **+0.0106** | 5/5 | 1.00 | KILLED (delta < 0.020) | 0.3516 | −0.0037 | 3.6 / 27.6 |
| e009 confident learning, weight 0.3 | 0.3277 | +0.0047 | 4/5 | 0.98 | KILLED | 0.3504 | −0.0048 | 3.0 / 29.6 |

- e008 is a real but sub-bar raw gain (90% CI [+0.006, +0.015], 5/5 folds); the class weights absorb it
  (nested 0.3516 < 0.3552).
- **research_survey over-prediction lives in the class-weight step, not the model**: raw test share 0.2–3.6%,
  weighted 23–30% for every variant. Lever A does not fix it. Weighted versions are logged KILLED as diagnostics.

## Public LB: submission002 (10 Dec 11:32 IST upload)
- **submission002 (e003, nested per-class weights) public 0.3158** vs submission001 0.2955: **+0.0203** (the nested
  OOF gain was +0.0322, so ~63% transferred to the Bay of Bengal). Team rank #37 at 12:00 IST; 2/10 uploads used today.
- The OOF→public gap widened: baseline −0.0275 (0.3230 → 0.2955), weighted −0.0394 (0.3552 → 0.3158). Despite the
  28.6% research_survey share on test, the weighting is net positive on the new sea. submission002 is the last and
  best upload; keep it last.

## Lever C: fold-internal pseudo-labelling of the 25k unlabelled Bay of Bengal ships (10 Dec, ~19:00 IST): KILLED
- Leak-free design: per outer fold, a teacher (e001 params, 80 fixed rounds) is trained on that fold's TRAINING rows
  only and labels the unlabelled ships. Accept if confidence >= 0.70, per-class cap 0.5 x fold prior x 25,000;
  accepted rows are appended at weight 0.5. Validation folds stay purely labelled Arabian Sea
  (`src/models/zoo.py::_lgbm_pl`, dry run `research/modelling/r2_pl_dryrun.py`).
- Consistency check: unlabelled ships (29 Sep–29 Nov) and test ships (1 Oct–29 Nov) get the same teacher class mix
  (every class within 0.4 pp), so unlabelled is a faithful proxy for test. The raw teacher puts research_survey at
  4.7% on unlabelled and 4.6% on test, so the 28.6% flood in submission002 comes only from the class-weight step.
- Accepted per fold: 3,454 / 3,926 / 4,665 / 3,617 / 4,135. Fold-0 shares: trawling 26.1%, purse_seining 24.9%
  (capped at 861), at_anchor 18.5%, cargo 9.4%, drifting 8.0%, others <= 3.2%; **0 research_survey**.
- r2_e010_lgbm_pl raw OOF 0.3226 (e001 0.3230, −0.0005). **CV gate: nested class-weighted OOF 0.3480 < 0.3502**
  (−0.0073 vs e003, 1/5 folds, P 0.01) → **KILLED, no submission built.**
- Distribution, for the record: weighted test mix max class cargo_transit 24.3% (research_survey 17.8%), versus
  submission002's research_survey 28.6%.

## Lever D: class weights for an EM-estimated Bay of Bengal class mix (10 Dec, ~19:20 IST): KILLED
User-approved one-time override of the plain-CV rule. `src/ensemble/shiftweights.py`:
- The fold models of e001 were refit exactly (identity check: test probabilities max |diff| 0.00e+00) and scored
  15,000 test + 25,000 unlabelled Bay of Bengal ships.
- EM label-shift prior (Saerens 2002) over all 40,000, 3,330 iterations. Test-only vs unlabelled-only estimates agree
  within 0.81 pp. **Estimate is degenerate:** trawling 0.00%, tanker_transit 0.00%, longlining 0.00%, research_survey
  30.7%, cargo 21.4%, purse 11.5%, drifting 8.4%, catch_transshipment 6.9%. The raw model's own mean probabilities on
  the same ships are trawling 14.6%, tanker 10.0%, longlining 9.2%, research 6.8%. Covariate shift (adversarial AUC
  0.998) breaks the label-shift assumption, and EM moves the mass of confusable classes (trawling→research_survey)
  to whichever class "explains" the new sea best. The EM code is correct when the assumption holds (unit test
  recovers a synthetic prior within 0.02).
- Weights fitted for that mix: nested Arabian Sea macro-F1 0.2704 (e003 0.3552); under the EM mix 0.3300 vs e003 0.2794.
- **Distribution gate FAILED: research_survey 36.9% of test predictions (> 20%)** (submission002: 28.6%); also
  cargo 26.4%; trawling 0.0%, tanker 0.07%, longlining 0.03%. **KILLED, no submission built.**
- Observation (not acted on): public LB favoured the research-heavy submission002 (28.6% research, +0.0203 over
  001's 3.1%), and EM also points to many research_survey ships in the Bay of Bengal. It is unclear whether
  research_survey is truly common there or the model systematically mistakes Bay of Bengal trawlers for surveys.

## Lever B: GPU sequence network + nested blend with the GBDT (10 Dec, ~20:05 IST): KILLED
- Environment: torch 2.14.0+cu130 was blocked by Smart App Control (`c10_cuda.dll`, WinError 4551); **torch
  2.5.1+cu124 loads**, and CUDA runs on the RTX 3050 (sympy pinned to 1.13.1). Both pinned in requirements.lock.txt.
- `src/models/r2_seqnet.py`: 51 hand-scaled per-ping channels (no fitted statistics) + 27 static features;
  sequences of up to 512 pings (uniform subsampling beyond that). Strided 1D-CNN (5 conv blocks, 2x downsampling to
  32 steps, masked mean+max pooling), label smoothing 0.1, AdamW + OneCycle, **14 fixed epochs, no early
  stopping**, same persisted folds as r2_e001, seeds 42-46. Deterministic: cuDNN deterministic +
  `use_deterministic_algorithms`; two identical runs gave identical outputs. The dilated variant was 21x slower
  under determinism (0.77 vs 0.036 s/batch), so the strided net was used.
- **r2_e012_seqnet standalone OOF macro-F1 0.2962** (folds 0.2948 / 0.2903 / 0.3036 / 0.3045 / 0.2843), **421.6 s on GPU**.
- Nested evaluation (`src/ensemble/nested_blend_cw.py`; alpha and class weights fitted jointly on the other 4 folds;
  the evaluator reproduces e003 = 0.3552 exactly with alpha fixed to 0):

| rule | nested macro-F1 | folds |
|---|---|---|
| GBDT e001 + cw (= e003, incumbent) | 0.3552 | 0.3479 / 0.3530 / 0.3826 / 0.3488 / 0.3369 |
| seqnet + cw | 0.3565 | 0.3424 / 0.3546 / 0.3604 / 0.3546 / 0.3645 |
| blend, no cw (alpha chosen 0) | 0.3230 | = e001 |
| **blend + cw (alpha 0.7-0.8 seq)** | **0.3645** | 0.3473 / 0.3664 / 0.3885 / 0.3592 / 0.3522 |

- **Gate: 0.3645 < 0.3752 → KILLED** (vs incumbent +0.0093, better on 4/5 folds; fold 0 −0.0006). Not registered,
  no submission built.

## submission003 (Lever B blend, built under a one-time user override, 10 Dec ~20:30 IST)
- `r2_e014_blend_seq_cw` = GBDT r2_e001 + seqnet r2_e012, alpha 0.7 (seq) + per-class weights, both fitted on all
  OOF rows; nested 0.3645 (gate 0.3752 FAILED and recorded in the registry record together with the override reason).
  Decision KEPT (override) for **one public test vs >= 0.3258**; the incumbent stays submission002 until then.
- **submission003** validated: 15,000 rows, `id,label`, sample ID order, 0 NaN, all 18 labels valid and predicted;
  4,368 labels differ from submission002. Test mix (002 → 003): research_survey 28.59 → 13.59%, trawling
  4.53 → 9.73%, cargo 18.67 → 14.91% (max class), tanker 7.71 → 12.40%, longlining 4.78 → 12.25%,
  at_anchor 13.13 → 11.95%, purse 7.58 → 8.83%, rendezvous 4.65 → 5.80%.
- **Reproduction (`research/modelling/r2_reproduce_sub003.py`), every step from raw:** v1 features identical;
  sequence tensors identical; folds identical; GBDT OOF/test max |diff| 0.00e+00; GPU seqnet OOF/test max |diff|
  0.00e+00; alpha 0.7 and nested 0.364454 identical; **labels 100.00% identical to submission003.csv**.

## Public LB: submission003 = 0.3963 (10 Dec 20:58 IST upload), rank #26
- +0.0805 over submission002 (0.3158); public now ABOVE nested CV (0.3645). The GPU sequence net transfers to the
  new sea far better than the GBDT. The live leaderboard states "each team's best upload" counts (RULES.md updated).

## Audit of the 0.3645 blend (`research/modelling/r2_blend_audit.py`, reproduces 0.3645 exactly)
- Lowest OOF F1: identity_swap 0.092, mpa_fishing 0.166, research_survey 0.179, rescue_assist 0.212,
  unlicensed_fishing 0.232, going_dark 0.275, drifting_breakdown 0.287, catch_transshipment 0.309, longlining 0.326.
- 12,758 errors. Within-group: fishing 5,851 (trawling→longlining 661, trawling→research 541, longlining→purse 541,
  longlining→research 429), transit 3,912 (cargo↔tanker 3,180), stationary 2,508 (at_anchor→rendezvous 917,
  drifting→at_anchor 554, rendezvous→at_anchor 462, fuel→at_anchor 454).
- Test/OOF predicted-share ratio: identity_swap 12.8x, going_dark 3.0x, drifting 2.4x, sanctions 2.3x, rescue 2.2x,
  research 1.7x. High precision / low recall on gps_spoofing (0.92/0.20), catch_transshipment (0.87/0.19),
  fuel_transfer (0.83/0.22), sanctions_tanker (0.82/0.22), going_dark (0.73/0.17), drifting (0.71/0.18).
- Note: the r2_e014 registry record's `oof` artifact points to the e001 GBDT OOF (bug in the first nested_blend_cw
  `--register`; records are immutable). `register_multi` now writes each blend's own nested OOF.

## Two candidates over the 0.3645 blend: both KILLED, no submission004
| candidate | nested macro-F1 | delta vs 0.3645 | bar | folds | test max share | verdict |
|---|---|---|---|---|---|---|
| C1: 3-way blend GBDT + CNN + BiGRU (r2_e015_gru, OOF 0.2761, 788.5 s GPU) | 0.3631 | −0.0014 | 0.3725 | 0.3445 / 0.3645 / 0.3866 / 0.3592 / 0.3522 | cargo 13.95% | KILLED |
| C2: refined nested class weights (grid 0.1-30 x 49, 8 passes, 3 restarts) | 0.3629 | −0.0016 | 0.3695 | 0.3477 / 0.3626 / 0.3816 / 0.3599 / 0.3570 | cargo 14.21% | KILLED |
- The GRU got 0.0-0.2 blend weight (folds chose (GBDT, CNN, GRU) = (0.2,0.6,0.2), (0.3,0.5,0.2), (0.2,0.7,0.1),
  (0.3,0.7,0), (0.3,0.7,0)). The refined search fits the training folds better but scores worse nested.
- Reproducibility after these code changes: retraining e012 fold 0 with the current code gives max |diff| 0.0 vs the
  registered OOF, and two separate processes are identical. (A first check reported 0.777; that was a bug in the
  check script, which selected r2_e014's record because it lists e012 as a member.)

## 3-seed CNN average as a drop-in for e012 (10 Dec, 21:55-22:15 IST): KILLED
- Same strided CNN, 14 epochs, same folds; seeds 42 (= e012, deterministic), 142 (r2_e018, OOF 0.2998, 434.2 s GPU) and
  242 (r2_e019, OOF 0.2998, 438.9 s GPU). Equal-weight average r2_e020_seqnet_avg3: OOF 0.2974
  (`src/ensemble/average.py`).
- GBDT e001 + avg3 + standard nested class weights (no GRU, no widened search): **nested 0.3657**, delta **+0.0012**
  vs 0.3645, folds 0.3531 / 0.3682 / 0.3925 / 0.3592 / 0.3452 (incumbent 0.3473 / 0.3664 / 0.3885 / 0.3592 / 0.3522),
  CNN weight 0.8-0.9. **Bar 0.3685 → KILLED (r2_e021), no submission.**
- Bottom classes, OOF F1 incumbent → 3-seed: identity_swap 0.092 → 0.093, mpa_fishing 0.166 → 0.167, research_survey
  0.179 → 0.196, rescue_assist 0.212 → 0.235, unlicensed_fishing 0.232 → 0.213.
- Test-to-OOF predicted-share ratios (3-seed rule): identity_swap 13.96, sanctions_tanker 4.15, going_dark 2.79,
  rescue_assist 2.56, drifting 2.29, research_survey 1.81 (test 19.47%, close to the 20% guard; submission003 13.59%);
  under-predicted on test: mpa_fishing 0.30, unlicensed 0.71, cargo 0.71, longlining 0.74.

## Wave 1 (parallel, 10 Dec 22:35-23:00 IST): 6 candidates, all KILLED (bar nested >= 0.3665 and no test class > 18%)
`research/modelling/r2_wave1.py` (all rules nested; test rule fitted on all OOF). Track B: r2_e022_xgb_v4 (XGBoost GPU
on v1 + 29 pattern features, regularised) OOF 0.3228, 252 s.

| candidate | nested | delta vs 0.3645 | top-3 test shares | verdict |
|---|---|---|---|---|
| B2 CNN + XGB (XGB replaces LightGBM) + cw | 0.3650 | +0.0005 | research_survey 21.3, tanker 13.1, at_anchor 12.9 | KILL (score + 21% blowup) |
| B3 GBDT + CNN + XGB (0.1/0.7/0.2) + cw | 0.3647 | +0.0002 | research_survey 14.8, cargo 13.9, tanker 13.2 | KILL |
| A2 temperature (T_gbdt 0.7, T_cnn 1.0) + cw | 0.3644 | −0.0001 | research_survey 17.8, cargo 14.6, tanker 12.4 | KILL |
| A3 geometric blend (0.8 CNN) + cw | 0.3606 | −0.0039 | longlining 14.5, tanker 13.5, cargo 13.3 | KILL |
| A1 capped multipliers [0.5, 2] | 0.3584 | −0.0061 | research_survey 19.3, cargo 14.6, at_anchor 12.9 | KILL |
| A4 prior matching to the training mix | 0.3333 | −0.0312 | trawling 12.1, cargo 11.9, research_survey 10.6 | KILL |

## Overnight autonomous run (10 Dec 23:05 → 11 Dec ~06:45 IST)
Bars: every candidate judged by nested blend + nested class weights vs 0.3645. Submission gate: nested ≥ 0.3685,
better than the incumbent on ≥ 4/5 folds, max test class ≤ 18%, research_survey ≤ 16%, bit-exact reproducible.

**Block 1, forensics** (`research/modelling/r2_forensics_cnn_gbdt.py`):
- The CNN never predicts research_survey, rendezvous_wait or rescue_assist (recall 0) and almost never mpa_fishing
  (0.006). The GBDT carries all rare-class signal.
- CNN gains are on tanker_transit (F1 +0.080), purse_seining (+0.026), trawling recall (0.93 vs 0.81) and
  at_anchor recall (0.99 vs 0.94). The models agree on 80.2% of rows; either is right on 59.1% (best single 52.6%).
- CNN fold-0 permutation importance (macro-F1 drop): kinematics 0.145, licence/MPA 0.049, static 0.039,
  nav_status 0.027; geography 0.001, destination 0.0003, environment −0.003 (the sea-specific groups carry nothing).

**Wave 2 runs** (`src/models/r2_seqnet2.py`: 69-channel seq2 = 51 v1 + 18 kinematic/trajectory-delta channels;
multi-scale residual CNN k = 3/7/15; deterministic):

| exp | what | standalone OOF | GPU time | nested + GBDT | nested + GBDT + CNN | test research% (best blend) |
|---|---|---|---|---|---|---|
| r2_e023_msres_kin | 2A: kinematic channels + msres, CE-LS | 0.3011 | 1298 s | **0.3671** (+0.0026, 4/5) | 0.3629 | 19.6 / 12.4 |
| r2_e024_lgbm_v5_shiftrobust | 3 GBDT: v5 = v1 − 24 sea/bug cols + 26 registry/port-call dynamics | 0.3204 | 59 s | 0.3600 (as GBDT replacement) | 0.3637 | 13.2 / 18.4 |
| r2_e025_msres_shiftinv | 3 seq: seq2 − geography/environment/destination/receiver (15 ch) | 0.2982 | 1668 s | 0.3628 | **0.3690** (+0.0045, 5/5) | 15.3 / **20.7** |
| r2_e026_msres_kin_cb | 4: e023 representation + class-balanced CE (fold-internal weights) | **0.3212** | 20315 s* | 0.3636 | 0.3641 | 21.4 / 14.5 |

*Fold 3 took 18,830 s (00:19 → 05:33), while other folds took 260–417 s. Most likely the laptop slept or suspended
the GPU job; ~5 h of the window were lost. The result is intact: retraining fold 0 of e026 and e025 bit-exactly
reproduces the registered OOF (max |diff| 0.00e+00).

**Block 5 finals** (`research/modelling/r2_gate2.py --final`, member weights on a simplex grid + standard nested cw):
- A = e001 + e012 + e025 + e026 (step 0.2): 0.3656, 3/5 folds → FAIL
- B = A + e023 (step 0.2): 0.3657, 3/5 folds, research 17.1% → FAIL
- C = e001 + e012 + e023 + e025 (the two models that improved CV; standard step 0.1, 286 member-weight combos):
  the serial gate was killed by its own 40-min safety timeout at 06:43 with no verdict; the parallel rerun
  (`research/modelling/r2_gate2_parallel.py`, identical computation) was still running at the 07:00 lock-in, so its
  verdict is appended separately. Strongest evidence before it: e001 + e012 + e025 = 0.3690 (5/5 folds) but
  research_survey 20.7% → blocked by the distribution gate.
- No submission004 at lock-in; submission003 (0.3963 public) untouched.
- **Final C verdict (parallel gate finished 07:19): PASS.** e001 + e012 + e023 + e025, full-OOF member weights
  0.2/0.3/0.2/0.3 + nested class weights: **nested 0.3698 (+0.0053)**, better on **5/5 folds**
  (0.3481 / 0.3706 / 0.3983 / 0.3639 / 0.3615 vs 0.3473 / 0.3664 / 0.3885 / 0.3592 / 0.3522); test max class
  tanker_transit 13.7%, research_survey 12.8%. Registered r2_e029_final_c (KEPT; members e023, e025 KEPT).
- **submission004** built and validated: `id,label`, 15,000 rows, sample ID order, 0 NaN, all 18 classes;
  1,190 labels differ from submission003. Mix: tanker 13.69, at_anchor 13.10, research 12.79, longlining 12.32,
  cargo 12.03, trawling 9.99, purse 9.51, rendezvous 4.69, sanctions 2.65, others < 2.3%.
- Full bit-exact reproduction from raw (`research/modelling/r2_reproduce_overnight.py r2_e029_final_c submission004 0.1`)
  started 07:21; result appended when finished.

- **submission004 reproduction (finished 08:42, `research/modelling/r2_reproduce_overnight.py r2_e029_final_c submission004 0.1`):
  PASS, bit-exact from raw.** v1 features identical; sequence tensors (v1 + seq2) identical; GBDT e001 max |diff| OOF/test
  0.00e+00; CNNs e012 / e023 / e025 max |diff| OOF/test 0.00e+00; member weights re-derived 0.2/0.3/0.2/0.3 (= registered);
  **labels identical to submission004.csv on 15,000 / 15,000 rows (100.00%).** submission004 is upload-ready.
- **submission004 public LB: 0.3961** (uploaded by the user 11 Dec; submission003 0.3963). Public difference −0.0002 is
  noise-level; nested CV favours submission004 (+0.0053, 5/5 folds). User decision: submission003 stays the best
  public upload; submission004.csv untouched. Recorded with `src.submission.manager record round2 submission004 0.3961`.

## Tab 1 GPU worker (11 Dec 2026, from 08:45 IST): distinct sequence models G1 / G2 / G3

**Setup.** `src/models/r2_seqnet3.py` builds seq3 tensors: 79 per-ping channels = seq2 (51 v1 + 18 kinematic) + 10
geometric (curvature, 32-ping tortuosity, 16-ping PCA aspect, course relative to the track axis, lateral offset, axis
alignment, stationary flag, stationary micro-drift, |turn|); 82 statics = 27 base + 45 spectral (12 log-spaced FFT
band powers + log power + centroid + dominant period of speed / turn rate / acceleration on the 10-min grid) + 10
geometric (PCA ratio, bbox aspect, hull fill / area, axis alignment, reversal rate, tortuosity, stationary drift /
share, radius of gyration). Fixed transforms only. Low-RAM build; the first 69 channels are byte-identical to seq2.
Gate `research/modelling/tab1_gate.py`: e001 + e012 + e023 + e025 + new member, step-0.1 simplex member weights and class
weights chosen jointly on the other 4 folds (nested), test rule on all OOF; PASS = nested >= 0.3715, better than
r2_e029's exact fold scores on >= 4/5 folds, test max class <= 17%, research_survey <= 15%. Self-check (no new member)
re-derives r2_e029 exactly (max |diff| 0.00e+00). `fit_w_fast` is identical to `fit_w` (unit test) and 4.4x faster;
gate workers pin OPENBLAS_NUM_THREADS=1 (820 -> 113 MB commit per process). Exports: `artifacts/tab1_gpu/`.

| exp | what | standalone OOF | gate nested | vs 0.3698 | folds > | test research % | verdict |
|---|---|---|---|---|---|---|---|
| r2_e030_g1_tcnattn_spec_focal | G1: multi-scale conv stem + 2 self-attention layers, seq3, focal | 0.3236 | 0.3655 | -0.0043 | 2/5 | 19.4 | KILLED |
| r2_e031_g2_msres_geom_shiftinv | G2: msres on shift-invariant seq3 (geometric), CE-LS | 0.2964 | 0.3695 | -0.0003 | 2/5 | 13.8 | KILLED |
| r2_e032_g1b_tcnattn_shiftinv_focal | G1 on shift-invariant seq3 | **0.3274** | (pending) | | | | |
| r2_e035_g3_tcnattn_shiftinv_focal_dann | G1b + DANN (lambda 0.5) vs 25k unlabelled Bay of Bengal ships | fold 0 **0.0168** (collapse), fold 1 0.2994 | - | | | | KILLED (stopped after 2 folds) |

Findings:
- G1/G1b (focal) are the only sequence models with signal on identity_swap (raw F1 0.12-0.14 vs 0 for all others),
  rescue_assist (0.24-0.28 vs <= 0.11) and mpa_fishing (0.15-0.16), but the blend's class weights already reach these
  levels (0.140 / 0.247 / 0.177) and G1 loses drifting_breakdown (0.22 vs 0.33). Hence no blend gain.
- research_survey flood: no sequence model predicts research_survey by argmax (0.0% of OOF and test); their mean
  p(research) moves 0.045 -> 0.052 from OOF to test, the GBDT's 0.042 -> 0.069 (+64%; argmax 0.6% -> 3.1%). The flood is
  the GBDT's sea shift amplified by OOF-fitted class weights; focal members add research mass (mean p 0.061) -> 19.4%.
- No lawnmower geometry exists in this data: at the median, research_survey, trawling, longlining and cargo tracks are
  equally straight and axis-aligned with zero reversals (PCA ratio ~0). One-vs-rest AUC of the new statics: research
  <= 0.81 (straight vs stationary), rendezvous_wait up to 0.92, drifting_breakdown up to 0.87.
- Class-rebalanced losses (cb e026, focal G1) never helped a blend; CE-LS members (e023, e025) did. The remaining Tab-1
  runs use label-smoothed CE: G1c = exact dilated TCN (dilation 1..32 by space-to-batch folding) + per-ping
  short-time FFT magnitude channels of speed / turn rate / acceleration; G1-CE = the G1 architecture with CE-LS;
  G1d = G1c on the shift-invariant subset.
- torch 2.5.1's CPU float64 dilated conv1d is wrong for batch > 1 with several channels (checked against the explicit
  definition); the folded implementation is exact (`tests/test_r2_seq_models.py`). Training uses float32 CUDA kernels.

### Tab 1 afternoon (11 Dec, 11:42 -> 14:53 GPU; gates to 15:11): all single-member additions KILLED

| exp | what | standalone OOF | gate nested | vs 0.3698 | folds > | research % | verdict |
|---|---|---|---|---|---|---|---|
| r2_e032_g1b_tcnattn_shiftinv_focal | G1 on shift-invariant seq3, focal | **0.3274** | 0.3683 | -0.0014 | 2/5 | 13.9 | KILLED |
| r2_e043_t1_g1ce_tcnattn_ce | G1 architecture, CE-LS | 0.3062 | **0.3703** | +0.0005 | 3/5 | 10.8 | KILLED (< 0.3715) |
| r2_e044_t1_g1d_dtcn_stft_shiftinv_ce | exact dilated TCN + per-ping STFT channels (cuFFT), shift-inv, CE-LS | 0.2935 | 0.3656 | -0.0042 | 1/5 | 12.8 | KILLED |
| r2_e048_t1_g1c2_dtcn2_stft_ce | dilated TCN + spectral channels (DFT basis), full seq3, CE-LS | 0.2930 | 0.3699 | +0.0001 | 0/5 | 12.8 | KILLED |
| r2_e050_t1_g1e_tcnattn_shiftinv_focalls | G1b with 0.9 focal + 0.1 smoothing | 0.3271 | 0.3662 | -0.0036 | 1/5 | 13.6 | KILLED |
| r2_e051_t1_g1f_tcnattn_shiftinv_gce | G1b with generalized CE (q 0.7) | 0.2956 | 0.3683 | -0.0015 | 2/5 | 16.9 | KILLED |
| r2_e054_t1_g1g_dtcn2_shiftinv_focalls | dilated TCN, shift-inv, focal + smoothing | 0.3151 | 0.3660 | -0.0038 | 0/5 | 13.8 | KILLED |
| r2_e055_t1_g1h_tcnattn_shiftinv_trim | G1b with CE-LS + loss truncation (top 10% dropped after 3 epochs) | 0.2989 | 0.3697 | -0.0001 | **4/5** | 12.8 | KILLED (< 0.3715) |

- r2_e041 (dilated TCN on cuFFT, full seq3) crashed with a raw CUDA out-of-memory in fold 1 (fold 0 0.2950), REJECTED;
  rerun as r2_e048 with a fixed Hann-weighted DFT basis on cuBLAS (|rfft| identical to 1e-4, unit test).
- **G1b fold-0 reproduction: PASS** (`research/modelling/tab1_repro_fold0.py`, max |diff| 0.00e+00 on 5,000 rows).
- Closest to the bar: G1-CE (+0.0005, 3/5, research 10.8%) and G1h (-0.0001, 4/5, research 12.8%). Focal / class-
  rebalanced variants are the strongest standalone models (0.315-0.327) but always lose in the nested blend. No blend
  met nested >= 0.3715 -> no cand_gpu_best.csv. Probability exports for every model: `artifacts/tab1_gpu/` (MANIFEST.md).
- Process failure: the GPU sat idle 14:53 -> 17:14 because no further queue was chained after queue 8.

### Cross-worktree ensemble (11 Dec, 19:05-19:30 IST) -> submission005 (r2_e060_xwt_x6_ps), KEPT
Code: `research/modelling/xwt_ensemble.py` (alignment + nested designs), `xwt_submit.py` (partner smoothing, registry
record, numbered submission, fresh-process repro, comparison), `xwt_masks.py` (Tab 3 evidence masks, no labels read).
Tab 2's exact fast class-weight fitter (`src/ensemble/fastcw.py`, bit-identical to `fit_w`, `tests/test_fastcw.py`)
was brought over from exp/wt-tab.

Alignment of 24 members (Tab 1 registry predictions, Tab 2 `artifacts/tab2_cpu/*.npy`, Tab 3
`artifacts/tab3_shift/tab3_*proba*.npy`), all exact:
- the fold parquet is byte-identical in all three worktrees; Tab 3's labels equal ours after joining on IDs;
- Tab 2 row order: their `finalc_mix` equals our 0.2/0.3/0.2/0.3 mix of e001/e012/e023/e025 (max |diff| 0);
- Tab 3 row and column order: their `proba_norules` equals (their GBDT + our mean(e012, e023, e025) + their MLPs) / 3
  (max |diff| 0, OOF and test); their final posterior is re-derived from it plus the evidence rules with
  training-fold reliabilities to 5e-12;
- self-check: the four submission004 members at step 0.1 re-derive r2_e029_final_c exactly (|diff| 0, every fold).

Designs (nested: family weights + 18 class weights chosen on the other four folds; evidence rules = Tab 3's
identity_swap hull-change floor and mpa_fishing start-in-zone rule, reliabilities from the training folds; X0-X3
declared before any cross-tab blend was scored, X4-X6 after X0 / X1_fam4_rules were seen):

| design | families (members averaged inside) | weights | rules | nested | vs 0.3698 | folds > sub4 | max class | research % | gate |
|---|---|---|---|---|---|---|---|---|---|
| X0_t3v3_cw | Tab 3 GBDT / seq3 / Tab 3 MLPs | equal | yes | 0.3810 | +0.0112 | 4/5 | 14.2 | 12.2 | PASS |
| X1_fam4_rules | e001 / Tab 3 GBDT / seq3 / MLPs | F1 grid 0.1 | yes | 0.3790 | +0.0092 | 3/5 | 13.4 | 11.9 | FAIL (folds) |
| X1_fam4 | same | F1 grid 0.1 | no | 0.3828 | +0.0130 | 5/5 | 21.5 research | 21.5 | FAIL (research) |
| X4_ll_fam6_rules | + new seq3 (e032/e043/e055) + CatBoost x2 | log-loss | yes | 0.3790 | +0.0092 | 4/5 | 18.3 longlining | 7.0 | FAIL (max class) |
| X5_ll_raw_rules | all 22 raw models | log-loss | yes | 0.3790 | +0.0092 | 5/5 | 15.8 | 11.2 | PASS |
| X6_eq_seq6_rules | Tab 3 GBDT / seq6 (e012 e023 e025 e032 e043 e055) / MLPs | equal | yes | 0.3818 | +0.0120 | 4/5 | 14.2 | 12.6 | PASS |
| **X6 + partner smoothing** | X6, then Tab 2's smoothing (lam 0.5, same-fold partners) | equal | yes | **0.3831** | **+0.0133** | **5/5** | 14.2 | 12.5 | **PASS** |
| X0 + partner smoothing | X0, then smoothing | equal | yes | 0.3825 | +0.0127 | 5/5 | 14.2 | 12.2 | PASS |

Single members with nested class weights (no rules): Tab 3 MLPs 0.3711 (longlining 20.7% of test), Tab 3 aligned
GBDT 0.3663, Tab 3 equal thirds 0.3783; e001 0.3552 (research 28.6%); all sequence nets 0.346-0.361; CatBoost
sqrt-balanced 0.3602. Weights chosen on macro-F1 are unstable across folds (X1: e001 / GBDT / seq / MLP from
(0.2, 0, 0.7, 0.1) to (0.1, 0.3, 0, 0.6)); log-loss weights are stable (X5: GBDT 0.29-0.33, MLPs 0.16-0.20, G1b
0.17-0.20) but score lower than equal family weights. Our port of Tab 2's smoothing reproduces their 0.371613 on
submission004's nested OOF exactly.

submission005 = X6 + partner smoothing: nested 0.3831, folds [0.3699, 0.3721, 0.4007, 0.3796, 0.3834]
(submission004 [0.3481, 0.3706, 0.3983, 0.3639, 0.3615]: 5/5 better; submission003 nested 0.3645: 5/5 better).
Paired bootstrap over ships (2000): vs submission004 +0.0133, P(gain > 0) 1.000, 90% CI [+0.0075, +0.0190]; vs
submission003 (its nested predictions re-derived exactly, 0.364454) +0.0186, 90% CI [+0.0115, +0.0259].
Test mix: max tanker_transit 14.2%, research_survey 12.5% (submission004 12.8%), longlining 13.5%, purse_seining 5.8%
(submission004 9.5%), unlicensed_fishing 4.3% (2.3%), sanctions_tanker 0.8% (2.7%); all 18 classes predicted. Test
labels identical to submission003 78.8%, submission004 78.1%, Tab 3 cand_shift_best 90.3%. Validation: 15,000 rows,
exact sample IDs and order, no NaN, labels in the 18 classes. Reproduction: inputs re-aligned from the three
worktrees' source files and the decision recomputed in a fresh process -> 15,000/15,000 labels identical.
Caveats: the equal-thirds family weighting is Tab 3's Amendment 3, chosen after its family scores were seen (Tab 3
puts the optimism at 0.0004-0.004); the mpa rule was found on Arabian Sea labels; 8 designs were scored before the
pick, so a little selection optimism remains. Not uploaded.
- The two remaining grid designs (X2_fam6_rules, X3_ind6_rules; 3,003 combinations each) were stopped unfinished at
  19:43 once submission005's public score was known; they are not part of any decision.

### submission005 public score and diagnosis (11 Dec, 19:37-20:05 IST)
**submission005 public LB 0.3924** (-0.0039 vs submission003 0.3963, -0.0037 vs submission004 0.3961), recorded in
submission_log.csv and as a KILLED decision for r2_e060_xwt_x6_ps (not the incumbent; submission003 stays best). A
nested gain of +0.0133 (5/5 folds) did not transfer to the Bay of Bengal. `python -m research.modelling.xwt_diag`:
- Evidence rules and partner smoothing are NOT what moved the class mix: removing both rules changes 38 test labels,
  identity-only 24, mpa-only 36, smoothing 22. Test shares are identical to +-0.1 pp across those variants.
- The posterior did: 3,288 of 15,000 labels differ from submission004. Largest moves longlining -> research_survey 683,
  purse_seining -> longlining 580, research_survey -> longlining 508, sanctions_tanker -> cargo_transit 287,
  longlining -> unlicensed_fishing 222, at_anchor -> rendezvous_wait 198. Shares vs submission004: purse_seining
  9.5 -> 5.8%, sanctions_tanker 2.7 -> 0.8%, unlicensed_fishing 2.3 -> 4.3%, going_dark 1.3 -> 2.3%, rescue_assist
  0.5 -> 0.2%.
- Mean predicted probability, Arabian Sea OOF -> Bay of Bengal test: e001 research 4.3 -> 6.9%, sanctions 1.4 -> 2.1%,
  purse 7.1 -> 7.7%; Tab 3 aligned GBDT research 4.3 -> 4.8%, sanctions 1.7 -> 1.7%, unlicensed 2.8 -> 3.1%; sequence
  nets unlicensed 3.1-3.3 -> 3.9-4.1%. The aligned tabular members are steadier between seas, but the blend that weights
  them 2/3 lost on public. Sequence nets carried submission003 / 004 (sequence weight 0.7-0.8 there, 1/3 in 005).
- Hypothesis for submission006 (rule-light): keep submission004's class balance (unlicensed <= 3%, research 10-14.5%),
  drop the Arabian-Sea-fitted rules, damp the class weights toward 1 inside the training folds.

### submission006: rule-light, damped class weights (11 Dec, 20:00-20:40 IST) -> r2_e061_xwt_s4_d90, KEPT
Spec (user): members from tab1_gpu (e012 e023 e025 e032 e043 e055), exp/wt-tab (e001, r2_e033 LGBM, r2_e036
CatBoost) and exp/wt-shift (aligned GBDT, MLPs, their no-rules mix); no Arabian-Sea-fitted evidence rules, no
smoothing; class weights shrunk toward 1 inside the training folds (w ** d, member weights chosen with the damped
weights); gate: nested > 0.3698 and > submission004 on >= 4/5 folds, max test class <= 17%, research_survey 10-14.5%,
unlicensed_fishing <= 3.0%, damped (d < 1). The tab1_gpu .npy exports equal the registry predictions to 3e-8
(float32); the float64 registry versions are used. Families: GB3 = mean(e001, e033, e036); SEQ6 = mean of the six
sequence nets; designs declared before scoring (round 1 d 0.5 / 0.75; round 2 d 0.9 + undamped references, declared
after round 1 failed). Pick = highest nested among PASS designs.

| design (family weights: F1 grid 0.1 unless noted) | d | nested | folds > sub4 | max class % | research % | unlicensed % | purse % | gate |
|---|---|---|---|---|---|---|---|---|
| S1 e001 / SEQ6 | 0.5 / 0.75 / 0.9 / 1.0 | 0.3484 / 0.3637 / 0.3681 / 0.3676 | 0 / 1 / 1 / 1 | 18.0 / 17.3 / 16.7 / 16.5 | 10.2 / 6.3 / 11.7 / 13.9 | 1.2-2.1 | 8.1-9.5 | FAIL (CV) |
| S2 GB3 / SEQ6 | 0.5 / 0.75 / 0.9 / 1.0 | 0.3473 / 0.3660 / 0.3680 / 0.3677 | 0 / 2 / 2 / 1 | 18.6 / 15.8 / 17.2 / 17.2 | 3.3 / 11.0 / 17.2 / 17.2 | 1.0-2.5 | 5.6-8.8 | FAIL |
| S5 Tab 3 no-rules mix / SEQ6 | 0.5 / 0.75 / 0.9 / 1.0 | 0.3564 / 0.3752 / 0.3783 / 0.3782 | 0 / 3 / 3 / 4 | 18.8 / 19.9 / 15.7 / 14.4 | 0.6 / 4.8 / 9.5 / 12.2 | 1.5 / 2.6 / 3.6 / 4.0 | 7.8-9.5 | FAIL |
| S6 11 models, log-loss weights | 0.5 / 0.75 / 0.9 / 1.0 | 0.3621 / 0.3741 / 0.3773 / 0.3753 | 2 / 2 / 4 / 3 | 22.9 / 21.9 / 19.8 / 18.1 | 1.0 / 2.9 / 5.0 / 6.8 | 1.1-2.2 | 8.1-9.1 | FAIL |
| S3 GB3 / aligned GBDT / SEQ6 | 0.5 / 0.75 / 0.9 / 1.0 | 0.3659 / 0.3735 / 0.3734 / 0.3737 | 2 / 3 / 3 / 3 | 23.3 / 19.8 / 14.5 / 18.5 | 0.5 / 7.7 / 13.3 / 7.1 | 1.5-2.5 | 5.8-9.7 | FAIL |
| **S4 GB3 / aligned GBDT / SEQ6 / MLPs** | 0.5 / 0.75 / **0.9** / 1.0 | 0.3670 / 0.3745 / **0.3774** / 0.3757 | 2 / 4 / **4** / 4 | 23.0 / 19.2 / **15.1** / 18.1 | 0.5 / 6.1 / **13.5** / 18.1 | 1.8 / 3.1 / **1.9** / 2.2 | 9.7 / 7.5 / **6.7** / 5.6 | **PASS at d 0.9 only** |

- Damping is costly here: research_survey lives on its x2 multiplier (sequence nets never predict it by argmax), so
  d <= 0.75 collapses it to 0.5-11% of test and longlining absorbs the ships (17-23%). Undamped references show the
  research flood instead (17-18% in S2 / S4). The CV gain over submission004 comes from the Tab 3 members (S1 / S2
  without them stay below 0.3698).
- **submission006 = S4 at d 0.9 (r2_e061_xwt_s4_d90):** full-OOF family weights GB3 0.2 / aligned GBDT 0.1 / SEQ6 0.3
  / MLPs 0.4 (per fold: GBDT 0-0.2, aligned 0.1-0.3, SEQ6 0.2-0.6, MLPs 0.3-0.4); damped multipliers identity_swap 5.7,
  research / unlicensed 2.0, gps_spoofing 0.48. Nested 0.3774, folds [0.3664, 0.3617, 0.3985, 0.3793, 0.3714] (fold 1
  below submission004's 0.3706); bootstrap vs submission004 +0.0077, P 0.982, 90% CI [+0.0016, +0.0134]; vs
  submission003 +0.0129. Test: at_anchor 15.1, tanker 14.3, cargo 13.5, research 13.5, longlining 13.5, trawling 9.9,
  purse 6.7, going_dark 2.9, rendezvous 2.7, unlicensed 1.9, sanctions_tanker 0.7%; all 18 classes. Labels identical
  to submission003 82.6%, submission004 83.6%, submission005 87.0%.
- Verification: official validator (15,000 rows, sample IDs and order, no NaN, valid labels), inputs re-aligned from
  the three worktrees and the decision recomputed in a fresh process -> 15,000/15,000 identical; submission003 / 004 /
  005 prediction hashes unchanged. Not uploaded.
- Risk: like submission005 it weights tabular models 0.7 and keeps sanctions_tanker low (0.7% vs 2.7% in
  submission004); it passed only 1 of 24 scored designs, so selection optimism applies.

### submission006 public score (11 Dec, ~20:50 IST)
**submission006 public LB 0.3924** (-0.0039 vs submission003 0.3963), the same as submission005. Recorded in
submission_log.csv and as a KILLED decision for r2_e061_xwt_s4_d90. Both Tab-3-weighted blends (tabular weight 0.67-0.7)
lost 0.0037-0.0039 on public despite nested gains of +0.008 / +0.013. Decision (user): stop multi-tab ensembling, drop
Tab 3 members and post-hoc rules, return to submission003's architecture (0.3 e001 + 0.7 e012 + nested class weights)
and attack the sea shift with the 25,000 unlabelled Bay of Bengal ships (S1 pretraining, S2 pseudo-labels).

### S1 / S2: attacking the Arabian Sea -> Bay of Bengal shift with the 25,000 unlabelled ships (11 Dec, 20:55-22:30 IST)
Architecture fixed to submission003's: e001-type GBDT + e012-type sequence net (0.3 / 0.7, or the per-fold grid of
submission003) + nested class weights. Code: `src/models/r2_shift.py` (tensors for the unlabelled split, S1
pretraining / fine-tuning, e012 teacher and students), `research/modelling/r2_s2_pseudo.py` (e001 teacher, pseudo-label
selection, e001 students), `research/modelling/r2_shift_gate.py` (designs + sub7 gate), `r2_shift_repro.py`
(full-chain re-training check). Exactness checks: the e012 and e001 fold models were re-trained to score the
unlabelled ships and reproduce the registered r2_e012_seqnet / r2_e001_lgbm_base bit-for-bit (|diff| 0; e001 test
2e-16 from summation order); submission003's nested rule re-derived exactly (0.364454, 100% identical test labels).
- **S1** (self-supervised target pretraining): e012's backbone (input conv + 5 strided blocks) reconstructs the window
  means of 9 kinematic channels in 25% masked 16-ping windows over all 65,000 tracks (train + unlabelled + test
  inputs, no labels); 20 epochs, masked-window MSE 1.02 (mean predictor) -> 0.32. Fine-tuned with e012's exact recipe.
- **S2** (fold-internal pseudo-labels, never test rows): fold k's teacher = submission003's rule without fold k
  (fold-k e001 / e012 models, alpha_k and class weights from the other folds). S2a: posterior >= 0.6, <= 250 per
  class (declared; turned out lopsided: ~5% of ships, no majority classes); S2b: top 20% of each predicted class,
  <= 250; S2c: as S2b but from the blend without class weights. Students at weight 0.5.

| model | raw OOF | vs base | folds better |
|---|---|---|---|
| e012 (base) / e001 (base) | 0.2962 / 0.3230 | | |
| r2_e062 S1 pretrained e012 | 0.3182 | +0.0220 | 5/5 |
| r2_e063 / r2_e064 S2a e012 / e001 student | 0.2989 / 0.3268 | +0.0027 / +0.0038 | |
| r2_e065 / r2_e066 S2b e012 / e001 student | 0.3225 / 0.3309 | +0.0263 / +0.0079 | 5/5 / 5/5 |
| r2_e067 S1 backbone + S2b labels e012 | **0.3371** | **+0.0409** | 5/5 |
| r2_e068 / r2_e069 S2c e001 / e012 student | 0.3218 / 0.3022 | -0.0012 / +0.0060 | |
| r2_e070 S1 backbone + S2c labels e012 | 0.3115 | +0.0153 | |

Blends (sub7 gate: nested > 0.364454 with >= 4/5 folds better than submission003, research_survey 11-15%,
cargo_transit 12-17%, max class <= 17%, every rare class <= 1.5 x its submission003 share + 0.5 pp, unlicensed <= 3%):

| design | members | nested | vs sub3 | folds > | research % | failed checks |
|---|---|---|---|---|---|---|
| ref_sub3 / ref_sub3_fixed | e001 + e012 | 0.3645 / 0.3644 | 0 | - | 13.6 | (reference) |
| s1 / s1_grid | e001 + S1 | 0.3649 / 0.3638 | +0.0005 / -0.0006 | 2 / 2 | 13.7 | folds; going_dark 3.3% |
| s2 / s2_grid | S2a students | 0.3607 / 0.3601 | -0.004 | 1 / 1 | 15.1 | CV; research |
| s2b / s2b_grid | S2b students | 0.3598 / 0.3629 | -0.005 / -0.002 | 2 / 2 | 27.5 / 28.9 | CV; research flood |
| s2b_seq / grid | e001 + S2b e012 | 0.3622 / 0.3646 | -0.002 / +0.0002 | 1 / 2 | 20.4 / 25.3 | folds; research flood |
| s12b / grid | S2b e001 + S1 | 0.3622 / 0.3660 | -0.002 / +0.0015 | 1 / 2 | 24.3 / 18.1 | folds; research flood |
| **s12b_seq** / grid | e001 + S1+S2b e012 | **0.3681** / 0.3668 | **+0.0036** / +0.0023 | **4** / 3 | **32.6** / 32.9 | research flood, max class |
| s2c / s2c_grid | S2c students | 0.3597 / 0.3605 | -0.005 / -0.004 | 1 / 2 | 7.6 / 13.2 | CV; longlining 19-23% |
| s2c_seq / grid | e001 + S2c e012 | 0.3607 / 0.3603 | -0.004 | 2 / 1 | 17.4 / 12.6 | CV; mpa 3.1% |
| s12c_seq / grid | e001 + S1+S2c e012 | 0.3655 / 0.3652 | +0.0010 / +0.0007 | 3 / 2 | 14.4 | folds; going_dark 3.7% |

**No design passes -> no submission007.** Findings:
- Pretraining on the target sea helps the sequence net a lot on its own (+0.022 raw; +0.041 with S2b labels), but
  inside submission003's blend the nested class weights already recover most of it: the blend gains +0.0005 to
  +0.0036 at best.
- Pseudo-labels inherit the teacher's decision bias. submission003's class weights push research_survey to ~13.6% of
  Bay of Bengal predictions (Tab 3's evidence-based estimate of the true share is ~5%); students trained on those
  labels learn "Bay of Bengal research_survey" and the class weights boost it again -> 18-33% of test. Without the
  class weights in the teacher (S2c) the rare-class labels vanish and the CV gain with them.
- S1-initialised models raise going_dark on test (3.3-3.7% vs 1.6% in submission003; Tab 3's evidence estimate ~5%),
  which the rare-class rule rejects.
- 18 designs were scored for this gate (all declared before their own scores; S2b, s12b*, s2b_seq*, s12b_seq*, S2c*
  were added after earlier results, as noted in r2_shift_gate.py).

### Track A (11 Dec, 23:20-23:40 IST): damped / marginal-controlled blends with the pretrained + S2b net -> no submission007
Members (no e001, no evidence rules): Tab 3 aligned GBDT, r2_e067 (pretrained + S2b e012, raw OOF 0.3371), five
sequence nets (e012 e023 e025 G1-CE e043 G1b e032). Families T1 = [aligned GBDT | r2_e067 | mean of the five] with
F1-grid weights (66 combinations), T2 = all seven with log-loss weights. Class weights fitted inside the training folds
and damped w ** a (a 0.25 / 0.4 / 0.55 / 0.7 / 1). Marginal control: m1 = multipliers rescaled on the application set
until its class mix matches the training folds' predicted mix; m2 = band control (research_survey 6-13%, going_dark
1.5-4.5%, every class <= 16%) on held-out folds and test; m3 = band control on test only. Gate (user): nested >= 0.3720,
>= 4/5 folds better (submission003 for m3; submission004 declared for the others), research 6-13%, going_dark 1.5-4.5%,
max class <= 16%, rare-class recall (identity_swap, mpa_fishing, rescue_assist, unlicensed_fishing) >= 0.8 x
submission004's.

| design | nested | folds > sub4 / sub3 | research % | other test shares | verdict |
|---|---|---|---|---|---|
| T2 log-loss, a 0.25 / 0.4 / 0.55 / 0.7, m0 | 0.3497 / 0.3573 / 0.3670 / 0.3698 | 1-2 / 1-4 | 1.0 / 2.4 / 4.9 / 8.1 | longlining 16-21% | FAIL |
| T2 log-loss, m1 | 0.3235-0.3607 | 0-1 | 0-18.9 | going_dark 0.3-0.6% | FAIL |
| **T1 grid, a 0.7, m0** | **0.3757** | 3 / **5** | **28.3** | purse 3.0% | FAIL (research flood) |
| T1 grid, a 0.55 / 0.4 / 0.25, m0 | 0.3735 / 0.3673 / 0.3584 | 3 / 2 / 1 | 24-28 | | FAIL |
| T1 grid, m1 (a 0.7 ... 0.25) | 0.3645 / 0.3595 / 0.3378 / 0.3326 | 0-1 | 1.8-15.1 | cargo 18-20%, going_dark 0.5% | FAIL |
| T1 grid m2 (a 1 / 0.7 / 0.55), T2 m2 (a 1 / 0.7) | 0.3604 / 0.3639 / 0.3645, 0.3587 / 0.3590 | 1-2 | 8.3-13.0 | unlicensed 2.8-4.3% | FAIL (CV) |
| T1 grid a 0.7 m3 (test-only bands) | 0.3757 | 3 / 5 | 12.9 | purse 3.0%, unlicensed 4.3%, mpa 3.2% | FAIL: rescue recall 0.13 vs 0.19, unlicensed 0.15 vs 0.21 |

- The research_survey flood comes with the pretrained + S2b net (grid weight 0.6); every control that removes it either
  costs 0.011-0.04 nested (m1 / m2: the bands are Bay of Bengal targets and bite on genuine Arabian Sea classes, e.g.
  cargo 17.8%) or, applied to test only (m3), leaves rare-class recall below the bar and purse_seining at 3.0% of test.
- Damping alone (a < 1) lowers nested CV monotonically here as before. No design passes -> **no submission007**.
- Track B started at 23:38: r2_e071 = pretrained e012 + S2d pseudo-labels (teacher research_survey scaled down to
  <= 8% of its labels on the unlabelled ships; factors 0.74-0.95).
- **r2_e071 (pretrained e012 + S2d debiased pseudo-labels): raw OOF 0.3416** (folds 0.3406 / 0.3317 / 0.3416 / 0.3490 /
  0.3370), the best sequence model so far. Blends still flood research_survey: e001 + r2_e071 nested 0.3736 (4/5 folds
  vs submission003) with 26.8% research; Track A structure with r2_e071 (T3 grid): a 1.0 / 0.7 / 0.55 / 0.4 / 0.25 ->
  0.3770 / 0.3761 / 0.3734 / 0.3667 / 0.3586, research 24-26%; with test-only bands (a 0.7) research 13.0%, going_dark
  2.7%, max 14.2%, but unlicensed_fishing recall 0.12 vs 0.21 (submission004) and purse_seining 3.0% of test -> FAIL.
  Capping the teacher's research share does not stop the flood: class-balanced selection still adds 250 research
  pseudo-labels per fold, and the class weights amplify what the student learns from them.
- **r2_e072 (pretrained e012 + S2e: S2d without research_survey pseudo-labels): raw OOF 0.3373.** The flood moves to
  another rare class instead of disappearing: e001 + r2_e072 nested 0.3712 (3/5 vs submission003) with research 2.0%
  but mpa_fishing 18.2%, unlicensed 5.0%; Track A structure (T4 grid) a 1.0 / 0.7 / 0.55 -> 0.3783 (4/5 vs
  submission004) / 0.3760 / 0.3735 with research 3.0 / 1.3 / 0.8%, longlining 17-25%, mpa 2.3-9.4%, unlicensed recall
  0.61-0.67x submission004 -> FAIL. The target-adapted students place many Bay of Bengal fishing tracks in an ambiguous
  rare-class region; the Arabian-Sea-fitted class weights then inflate whichever rare class wins there.
- Track B (started 23:52): seq2 unlabelled tensors built; e025 (msres, shift-invariant seq2) and G1-CE (tcnattn, seq3)
  exported; src/models/r2_shift2.py pretrains each backbone on all 65,000 tracks (streamed chunks), then a pretrained
  fine-tune and a pretrained + S2d student per architecture (r2_e073-r2_e076), queued on the GPU.

### Track B results + Track C (12 Dec, 06:25-07:20 IST) -> submission007 (not uploaded)
Overnight Track B finished (raw OOF): r2_e073 e025 pretrained 0.3175, **r2_e074 e025 + S2d 0.3370**, r2_e075 G1-CE
pretrained 0.3166, **r2_e076 G1-CE + S2d 0.3419** (best sequence model). r2_e077 sea-normalised e001 (within-sea
quantile mapping of test features, research/modelling/r2_seanorm.py): OOF 0.3230 (= e001 by construction), not blended.
Track C designs (declared before scoring): families [Tab 3 aligned GBDT or e001 | mean of the three pretrained + S2d
students (r2_e071 e074 e076) | SEQ5], F1 grid step 0.1, class weights damped w ** a, gate sub7c = user brief (nested >=
0.3710, >= 4/5 folds vs submission004, research <= 14.5%, max class <= 16.5%) + going_dark 1.5-4.5% + rare recall >=
0.8 x submission004.

| design | nested | folds > sub4 | research % | notes | verdict |
|---|---|---|---|---|---|
| C1 (aligned GBDT) a 1.0 / 0.7 / 0.55, m0 | **0.3812** / 0.3767 / 0.3758 | **5** / 3 / 3 | 23.3 / 25.0 / 24.5 | | FAIL (flood) |
| C1 a 0.7 m3 | 0.3767 | 3 | 12.9 | | FAIL |
| C2 (e001) a 1.0 / 0.7 / 0.55 m0, a 1.0 m3 | 0.3741 / 0.3749 / 0.3698 / 0.3741 | 3 | 24-26 / 12.9 | | FAIL |
| C1 a 1.0 m3 (added after the above; m3 leaves CV unchanged) | 0.3812 | 5 (5 vs sub3) | 12.8 | max tanker 14.0%, going_dark 2.5%, purse 6.8%, unlicensed 2.8%; unlicensed recall 0.165 vs bar 0.170 | sub7c FAIL (rare recall only) |

- The averaged three-student family keeps the CV gain of the target-adapted students (+0.0114 vs submission004, 5/5
  folds; +0.0168 vs submission003, 5/5) and the test-only bands remove the research flood without touching CV.
- **submission007 = r2_e078_trackc_c1_brief** = C1_grid_a100_m3 under gate sub7d (the user's brief verbatim + going_dark,
  without the self-imposed rare-recall guard). Family weights 0.2 / 0.2 / 0.6 (fold 4: 0.2 / 0.4 / 0.4). Fresh-process
  repro 15,000/15,000 labels identical; 15,000 rows, sample ids in order, 0 NaN, 18 classes. Agreement with
  submission003 84.5%, submission004 84.8%. Caveats: the m3 variant was declared after the m0 results, and
  unlicensed_fishing OOF recall is 0.78 x submission004's.

### submission007 public 0.4126 (12 Dec ~06:50 IST, rank #36)
**submission007 (r2_e078_trackc_c1_brief) scored 0.4126 public**, +0.0163 over submission003 (0.3963) and +0.0165 over
submission004 (0.3961). This is the first public gain that follows a nested gain (+0.0114 vs submission004, 5/5 folds):
the target-adapted students (pretrained + S2d) and the test-only band cap transfer to the Bay of Bengal. Recorded with
`src.submission.manager record` and as `public_lb` in the r2_e078 registry record.

### submission008 sweep (12 Dec, 06:58-07:02 IST) -> submission008 (not uploaded)
45 variants declared before scoring (xwt_ensemble P8 block, gate sub8): structures P0 = submission007's [aligned GBDT |
STU3 (e071 e074 e076) | SEQ5] grid; P1 = [aligned GBDT | STU3]; P2 = P0 with STU3 weight >= 0.4; P3 = [aligned GBDT | e071 |
e074 | e076]; P4 = P0 fixed (0.3, 0.5, 0.2); each with Tab 2 pair smoothing lam 0 / 0.3 / 0.5 applied BEFORE a test-only
band cap (research_survey <= 9.5 / 9.0 / 8.0%, going_dark 1.5-4.5%, every class <= 15.5%). The cap is test-only, so it
never changes CV. Self-check: the new path with submission007's bands reproduces submission007.csv 15,000/15,000.

| structure | STU3 weight | nested lam 0 / 0.3 / 0.5 | folds > sub4 (lam 0.5) | sub8 gate |
|---|---|---|---|---|
| **P0 (sub7 structure)** | 0.2 | 0.3812 / 0.3817 / **0.3821** | 5/5 | lam 0: FAIL (only matches sub7); lam 0.3 / 0.5: PASS |
| P4 fixed (0.3, 0.5, 0.2) | 0.5 | 0.3793 / 0.3801 / 0.3804 | 5/5 | PASS |
| P2 (STU3 >= 0.4) | 0.4 | 0.3791 / 0.3800 / 0.3802 | 5/5 | PASS |
| P1 (no SEQ5) | 0.8 | 0.3785 / 0.3794 / 0.3796 | 5/5 | lam 0: FAIL (< 0.3787); else PASS |
| P3 (students separate) | 0.6-0.8 | 0.3753 / 0.3761 / 0.3769 | 4/5 | FAIL (< 0.3787) |

- Pair smoothing helps every structure (+0.0005 to +0.0011 nested) while changing few labels (P0: 17 OOF, 18 test).
- More weight on the adapted students costs 0.002-0.003 nested on Arabian Sea CV; the grid keeps SEQ5 at 0.6.
- **submission008 = r2_e079_sub8_p0_l5_c90** (declared pick: highest nested among PASS, cap 9.0): nested 0.3821
  (+0.0009 vs submission007, +0.0123 vs submission004, 5/5 folds; folds 0.3673 / 0.3730 / 0.4051 / 0.3839 / 0.3725).
  Test shares: longlining 14.65, tanker 13.95, cargo 13.54, at_anchor 12.56, trawling 9.94, research_survey 8.90,
  purse_seining 8.37, rendezvous 5.19, unlicensed 3.59, going_dark 2.95, drifting 1.76, sanctions 0.81, mpa 0.79,
  gps_spoofing 0.74, catch_transshipment 0.67, rescue 0.63, fuel_transfer 0.57, identity_swap 0.39 (%).
  925 test labels differ from submission007: research_survey -> longlining 478, then the 15.5% max-class cap moves
  longlining -> purse_seining 230 / unlicensed 68; research -> unlicensed 58 / going_dark 47. Fresh-process repro
  15,000/15,000; 15,000 rows, sample ids in order, 0 NaN, 18 classes. Unlicensed recall 0.165 (submission004 0.212).
  The research cap (12.8% -> 8.9%) is untested by CV: the public score of submission008 vs 0.4126 is the probe.

### submission008 public 0.4138 (12 Dec ~07:10 IST, rank #32)
**submission008 (r2_e079_sub8_p0_l5_c90) scored 0.4138 public**, +0.0012 over submission007 (0.4126) and +0.0175 over
submission003 (0.3963). The two differ in pair smoothing (18 test labels) and the test-only research cap (12.8% ->
8.9%, 925 labels including the longlining -> purse_seining cascade from the 15.5% max-class cap). The gain is small
(within public-LB noise) but does not contradict the tighter cap, so the Round-2 picks keep cap 9.0 as declared.
Recorded with `src.submission.manager record` and as `public_lb` in the r2_e079 registry record.

### Round-2 distillation (12 Dec, from 06:58 IST): queue and declared blends
- GPU queue (artifacts/semi/logs/chain_r2t.sh): `r2_shift2 rerun_unl g1ce r2_e076_tb_g1ce_s2d` (re-trains e076 and
  keeps every fold model's scores on the 25,000 unlabelled ships) -> `r2_distill teacher` (fold-internal
  submission007-recipe teacher: 0.2 e001 + 0.2 e076 + 0.6 e012, nested class weights, submission007's bands on the
  unlabelled ships; S2b / S2d selection) -> Round-2 students r2_e080 (G1-CE) and r2_e081 (e025 msres) from the
  pretrained backbones.
- Blends (declared before either student existed; gate sub9: nested > submission008's 0.3821, >= 4/5 folds vs
  submission004, sub8 test-mix checks): submission009 = best of Q1 [t3_gbdt | STU3 + r2t_g1ce | SEQ5] / Q2 [t3_gbdt |
  STU3 | r2t_g1ce | SEQ5]; submission010 = best of Q3 / Q4 (+ r2t_e025) and the user's literal recipe without SEQ5,
  Q5 [t3_gbdt | STU3 + both] / Q6 [t3_gbdt | STU3 | both]. All lam 0.5 before the cap, cap 9.0 (submission008 beat
  submission007 publicly); the 6-7% cap variants (c70) are reported only, since a test-only cap cannot change CV.
- e076 re-run (06:58-07:26): OOF identical to the registered r2_e076 (max |diff| 0), fold scores 0.3318 / 0.3257 /
  0.3671 / 0.3495 / 0.3286; unlabelled scores saved (artifacts/semi/r2_e076_tb_g1ce_s2d_unl.npz).
- Teacher (07:26, artifacts/semi/pl_r2t.npz): research_survey 17.6-22.5% of the unlabelled argmax before the bands,
  12.8-13.0% after; max class longlining 14.4-15.9% (fold 3: cargo 14.1%); 2,520-2,710 pseudo-labels per fold (250
  cap reached by 7-9 classes). Teacher nested OOF macro-F1 on the Arabian Sea 0.3715 (reference only).
- **r2_e080 (Round-2 G1-CE student, 07:27-07:53): raw OOF 0.3369** (folds 0.3161 / 0.3370 / 0.3512 / 0.3446 / 0.3292),
  below its Round-1 counterpart r2_e076 (0.3419).
- **submission009 pick (07:54-07:58): nothing written** (gate sub9: nested > 0.3821).

| design | nested | folds > sub4 | Round-2 family weight | test research / unlicensed / purse / going_dark | verdict |
|---|---|---|---|---|---|
| Q1 [t3_gbdt \| STU3 + r2t_g1ce \| SEQ5] c90 | 0.3792 | 4/5 | 0.40 (whole student family) | 9.0 / 5.9 / 3.7 / 3.7 | FAIL |
| Q2 [t3_gbdt \| STU3 \| r2t_g1ce \| SEQ5] c90 | 0.3821 | 5/5 | **0.0 in every fold** (= submission008) | 8.9 / 3.6 / 8.4 / 3.0 | FAIL (no gain) |
| Q1 c70 (report) | 0.3792 | 4/5 | 0.40 | 6.9 / 7.2 / 4.0 / 4.1 | - |
| Q2 c70 (report; = submission008 with a 7% cap) | 0.3821 | 5/5 | 0.0 | 6.3 / 5.2 / 9.5 / 3.5 | - |

  The distilled student is weaker on Arabian Sea labels and inflates unlicensed_fishing on the Bay of Bengal (the
  teacher's band-capped labels give unlicensed 117-200 pseudo-labels per fold). The sharper 7% cap moves research
  ships into unlicensed_fishing (3.6 -> 5.2%) and purse_seining (8.4 -> 9.5%); a test-only cap cannot be scored on CV.

### submission009: controlled public-LB probe on submission008's matrix (12 Dec, 08:00-08:06 IST)
User request after no Round-2 blend passed: submission008's exact probability matrix (P0 + pair smoothing lam 0.5) with
a sharper test-only cap: research_survey 6.3-6.5%, unlicensed_fishing <= 3.5%, going_dark 3.5-4.5%, every class <=
15.0%. The default band step (0.3) cycles under these interacting caps (research ends at 4.56% after 400 or 2,000
iterations); step 0.1 / 3,000 iterations converges inside every band (design option cap_step / cap_iters, used by this
design only; submission008's path is unchanged and still reproduces). The saved pre-cap matrix with submission008's own cap
reproduces submission008.csv 15,000/15,000.
- **submission009 = r2_e084_probe9_sub8_r65_u35**: nested 0.3821 (= submission008 by construction, checked by gate
  probe9), test shares longlining 14.85, tanker 13.95, cargo 13.54, at_anchor 12.56, trawling 9.95, purse_seining 9.09,
  **research_survey 6.50**, rendezvous 5.19, **going_dark 4.50**, **unlicensed 3.49**, drifting 1.76, mpa 0.84,
  sanctions 0.81, gps_spoofing 0.74, catch_transshipment 0.67, rescue 0.63, fuel_transfer 0.57, identity_swap 0.39 (%).
  603 labels differ from submission008: research -> longlining 236 / going_dark 109 / unlicensed 15, longlining ->
  purse_seining 107 / going_dark 96, unlicensed -> going_dark 26. going_dark 4.5% sits near Tab 3's evidence estimate
  (~5%). Fresh-process repro 15,000/15,000; 15,000 rows, sample ids in order, 0 NaN, 18 classes.

### CPU comparison on submission008's members (12 Dec, 08:06-08:09 IST; declared before scoring)
All with submission008's settings (lam 0.5 before the cap, cap 9.0); nested / folds better than submission004:
linear (submission008) **0.3821** 5/5; geometric mean of the family posteriors 0.3815 5/5; power 2.0 per family
0.3806 5/5; power 0.5 per family 0.3799 5/5 (grid drops SEQ5: 0.3 / 0.7 / 0.0); without SEQ5 (P1, sub8 sweep) 0.3796
5/5. Linear blending stays best; the five older sequence nets still carry 0.6 of the weight.

### submission009 public 0.4143 (12 Dec ~08:12 IST)
**submission009 (r2_e084_probe9_sub8_r65_u35) scored 0.4143 public**, +0.0005 over submission008 (0.4138), +0.0180
over submission003. Third consecutive small public gain from moving test predictions out of research_survey (12.8 ->
8.9 -> 6.5%) and into going_dark (2.5 -> 3.0 -> 4.5%), all on the same nested-CV matrix family (0.3812 / 0.3821 /
0.3821). Recorded with `src.submission.manager record` and as `public_lb` in the r2_e084 registry record.

### Round-2 e025 student, Q3-Q6, Candidates A and B (12 Dec, 08:15-08:30 IST)
- The r2t driver was stopped before its submission010 step so the auto-pick could not take the number planned for Candidate A
  (Q3-Q6 scored with `score`, no write).
- **r2_e081 (Round-2 e025 student, 07:54-08:19): raw OOF 0.3319** (folds 0.3128 / 0.3285 / 0.3457 / 0.3353 / 0.3301),
  below its Round-1 counterpart r2_e074 (0.3370). Both Round-2 students are weaker than the Round-1 students.
- Q3-Q6 (gate sub9, nested > 0.3821): Q3 [t3_gbdt | STU3 + both Round-2 | SEQ5] 0.3782 (4/5); Q5 [t3_gbdt | STU3 + both]
  0.3792; Q6 [t3_gbdt | STU3 | both] 0.3799 with the Round-2 family at weight 0.0; Q4 [t3_gbdt | STU3 | both |
  SEQ5] 0.3821 = submission008/009 (Round-2 family at weight 0.0 in the final fit). **Round-2
  distillation adds nothing on CV.**
- **Candidate A: nothing written** (gate subA: nested > 0.3821). Nested by combination x structure (W = with SEQ5, N =
  without):

| combination | W (with SEQ5) | N (no SEQ5) |
|---|---|---|
| linear | **0.3821** (submission008/009 matrix) | 0.3796 |
| geometric | 0.3815 | 0.3795 |
| power 0.5 | 0.3799 | 0.3808 |
| power 0.75 | 0.3790 (4/5) | 0.3817 |
| logit | 0.3809 | 0.3799 |

  All others 5/5 folds better than submission004. Closest: power 0.75 without SEQ5 (0.3817, -0.0004).
- **Candidate B -> submission010 = r2_e085_B_prior_align_sub9** (number 010 because Candidate A was not written): full
  18-class damped prior alignment of submission009's matrix. Target = submission009's shares moved halfway in log space
  toward Tab 3's evidence estimates (research ~5%, going_dark ~5%, the only estimates in the logs): research 5.70%,
  going_dark 4.74%; tail classes (< 2%) and unlicensed kept; longlining capped at 14.5%; the rest in proportion.
  Iterative prior scaling of all 18 columns (step 0.1 x 3000; step 0.3 diverges) reaches the target within 0.01 pp.
  Nested 0.3821 (same matrix). Test shares: longlining 14.50, tanker 14.15, cargo 13.73, at_anchor 12.75, trawling
  10.09, purse_seining 9.21, research_survey 5.69, rendezvous 5.26, going_dark 4.75, unlicensed 3.49, drifting 1.75,
  mpa 0.84, sanctions 0.81, gps_spoofing 0.75, catch_transshipment 0.67, rescue 0.63, fuel_transfer 0.57, identity_swap
  0.39 (%). Agreement with submission009 97.62% (357 labels): research -> longlining 56 / going_dark 20 / rendezvous 13,
  longlining -> purse 33 / going_dark 31 / trawling 11; because every column is re-scaled, some tail ships swap at
  unchanged tail shares (gps_spoofing -> tanker 22, sanctions -> cargo 12, rendezvous -> at_anchor 21). Fresh-process
  repro 15,000/15,000; 15,000 rows, sample ids in order, 0 NaN, 18 classes.

### submission010 public 0.4078 (12 Dec ~08:35 IST)
**submission010 (r2_e085_B_prior_align_sub9) scored 0.4078 public**, -0.0065 vs submission009 (0.4143) on the same
matrix. The user's diagnosis: the full 18-class re-scaling swapped rare-class ships (gps_spoofing -> tanker 22,
sanctions -> cargo 12) and pushed going_dark to 4.75%. Lesson: test-side re-scaling of all columns perturbs the tail
even when tail shares are held; only targeted caps (submission008/009) gained publicly. Recorded with
`src.submission.manager record` and as `public_lb` in the r2_e085 registry record.

### submission011 (EM + expected macro-F1) and the per-class stacker (12 Dec, 08:33-08:40 IST)
- **submission011 = r2_e086_em11_expf1** (research/modelling/r2_em_f1.py): submission009's raw blend; damped MAP-EM label
  shift (lam 1, ratio clip 1/4-4, 45 iterations; test prior vs source: research 6.53/4.72%, going_dark 3.74/2.59%,
  cargo 14.25/16.50%, tanker 11.76/13.10%); pair smoothing 0.5; expected macro-F1 coordinate ascent (shares 0.3-15%).
  The same unsupervised rule on each held-out fold scores **nested 0.3572** (folds 0.3537 / 0.3498 / 0.3761 / 0.3523 /
  0.3505; 1/5 better than submission004) vs 0.3821 for submission009's label-fitted multipliers. Test shares:
  research_survey 14.91, tanker 13.92, cargo 13.64, at_anchor 12.84, trawling 9.94, longlining 7.65, unlicensed 5.80,
  rendezvous 4.90, purse 4.09, mpa_fishing 3.51, going_dark 3.35, drifting 1.49, rescue 0.89, sanctions 0.82, catch
  0.67, gps 0.59, fuel 0.59, identity 0.39 (%). Agreement with submission009 80.34% (2,949 labels: longlining ->
  research 1,131, purse -> longlining 750, longlining -> unlicensed 359 / mpa 335). User guard (12 Dec ~08:37: going_dark
  <= ~3.6%, sub9's high-confidence rare predictions kept): going_dark 3.35%; all 524 rare-class ships with submission009
  posterior >= 0.5 keep their label (93.2% of all 959 rare-class ships); but mpa_fishing grows 126 -> 527 ships and
  rescue 94 -> 134. Fresh-process repro 15,000/15,000; 15,000 rows, sample ids in order, 0 NaN, 18 classes. Expected
  to score below submission009 (weak rule on CV, research back at 14.9%, rare-class inflation).
- **Per-class L2 meta-stacker (research/modelling/r2_stack.py): no file** (gate sub12: nested > 0.3821 and >= 4/5 folds
  better than submission009). rho 0.1: nested 0.3796 (folds 0.3673 / 0.3666 / 0.4032 / 0.3819 / 0.3717, 0/5 better than
  submission009); rho 0.01: 0.3798 (0.3697 / 0.3689 / 0.4036 / 0.3814 / 0.3666, 1/5). Class-specific weights stay close
  to uniform under strong L2 and lose to the grid-searched family weights; under submission009's caps both put
  mpa_fishing at 2.6-3.4% of test.

### Final sprint: tabular model diversity on Tab 3's exact V7 features (12 Dec, 08:45-08:55 IST) -> no submission012/013
- Features: Tab 3's exact V7 matrix (research.tab3_shift.t43_gbdt7.prep7 on canonical replica r0; 169 columns,
  vessel_type / arche as category codes), exported read-only from ../hack4hack-wt-shift (PYTHONDONTWRITEBYTECODE=1;
  their worktree stayed clean) into artifacts/tabdiv/ (gitignored). Tab 3's labels and folds were asserted identical to
  the canonical ones after aligning ids. CatBoost was skipped for time (XGBoost first, as allowed).
- **r2_e087_xgb_v7** (XGBoost hist, CPU 6 threads, seed 42, eta 0.1, depth 6, early stopping on the held-out fold as
  e001): raw OOF **0.3407** (folds 0.3386 / 0.3156 / 0.3663 / 0.3459 / 0.3325; 64-74 rounds).
- **r2_e088_lgbm_v7_searank** (LightGBM with Tab 3's V7A parameters, 130 rounds, seed 42, on within-sea percentile ranks
  of the 130 continuous V7 columns: train among the 25,000 Arabian Sea rows, test among the 40,000 Bay of Bengal rows =
  25,000 unlabelled + 15,000 test inputs, no labels): raw OOF **0.3357** (0.3377 / 0.3104 / 0.3578 / 0.3381 / 0.3322).
- Blends (declared before scoring; each new member as its own family next to Tab 3's GBDT, grid inside the folds,
  submission009's exact recipe; gate sub12: nested > 0.3821 and >= 4/5 folds better than submission009):
  X12 [t3_gbdt | xgb_v7 | STU3 | SEQ5] **0.3781** (0/5 folds better than submission009; final weights 0.2 / 0.0 / 0.2 /
  0.6, fold weights unstable) FAIL; R13 [t3_gbdt | rank_v7 | STU3 | SEQ5] **0.3818** (2/5; final weights 0.0 / 0.3 /
  0.5 / 0.2) FAIL. R13b (declared for the case X12 passed) not run.
- Conclusion for Round 2: submission009 (nested 0.3821, public 0.4143) remains the best candidate.

### Final cascade (12 Dec, 09:00-09:15 IST): submission012-014 (user: Arabian Sea CV does not block domain-shift probes)
- Stage 1 -> **submission012 = r2_e090_sub12_rank_probe**: the literal blend into submission009's matrix ((1-b) x
  submission009's weights + b x rank_v7, b chosen in the folds) gave b = 0 on the final fit (a duplicate of
  submission009), so the probe is R13 [t3_gbdt | rank_v7 | STU3 | SEQ5] (final 0.0 / 0.3 / 0.5 / 0.2): nested 0.3818
  (2/5 folds better than submission009). Agreement with submission009 83.35% (2,498 labels: purse -> longlining 840,
  longlining -> trawling 538, longlining -> research 183); purse_seining 9.09 -> 3.47%, mpa_fishing 126 -> 240 ships.
- Stage 2 -> **submission014 = r2_e091_sub13_ovr_rare** (numbered 014: stage 3 finished first and took 013):
  one-vs-rest LightGBM specialists for the six rarest classes (V7 + within-sea ranks, is_unbalance, Platt inside the
  folds; calibrated OOF F1 at 0.5: identity 0.000, fuel 0.290, rescue 0.020, catch 0.261, gps 0.266, sanctions 0.157).
  Kept: fuel_transfer a 0.3 (class F1 0.3295 -> 0.3346), sanctions_tanker a 0.5 (0.3268 -> 0.3303); identity / rescue /
  catch / gps did not improve. Nested **0.3822** (+0.0001 vs submission009, 5/5 vs submission004). Agreement with
  submission009 **99.79%** (32 labels: research -> longlining 20, sanctions -> cargo 6); rare counts unchanged except
  sanctions 121 -> 115, fuel 85 -> 84.
- Stage 3 -> **submission013 = r2_e092_sub14_adv_weights**: adversarial LightGBM AS vs the 40,000-row Bay of Bengal pool on
  V7 features, AUC 0.981; w = P(BB|x)/P(AS|x) clipped 0.2-5 (57.7% of Arabian Sea ships at the floor, 0.9% at the cap);
  submission009's multipliers re-fitted by weighted macro-F1 per fold. Nested 0.3810 (4/5 vs submission004). Agreement
  with submission009 87.45% (1,882 labels: purse -> longlining 781, longlining -> trawling 571); purse_seining 3.87%,
  rescue 94 -> 60 ships, drifting 264 -> 299.
- Stage 4 (rank-average fallback) skipped: its condition (stages 2 and 3 both fail to match submission009) did not hold.

### Public scores of the final cascade (12 Dec ~09:16 IST)
submission012 (rank-LGBM blend, 83% = sub9) **0.3929**; submission013 (importance-weighted multipliers, 87% = sub9)
**0.3952**; **submission014 (rare-class OvR specialists, 99.8% = sub9) 0.4144, new best** (+0.0001 over submission009,
matching its +0.0001 nested gain). Large departures from submission009's matrix lose 0.019-0.021 publicly.

### Final big swings (12 Dec, 09:23-09:40 IST)
- **Swing 1 -> submission015 = r2_e093_sub15_self_v7** (research/modelling/r2_self.py): submission014's exact ensemble
  has no fold-safe scores on the unlabelled ships (most members never scored them), so the teacher uses submission014's
  family weights on the members whose fold-k models did: 0.2 e001 + 0.2 e076 + 0.6 e012, raw (no class weights / caps).
  Pseudo-labels per fold: max prob >= 0.70, >= 20 (top-K) and <= 800 per class, weight 0.5 (2,256-2,376 per fold;
  trawling at the 800 cap, purse ~765, eleven classes at the 20 minimum). Student: LightGBM (Tab 3 V7A parameters) on V7
  features, raw OOF **0.3429** (0.3365 / 0.3296 / 0.3615 / 0.3458 / 0.3341). Blended into submission014's matrix (sub9
  blend + fuel 0.3 / sanctions 0.5 specialists) at b = 0.15 / 0.2 / 0.3 / 0.5: nested 0.3790 / **0.3807** / 0.3799 /
  0.3760; pick b = 0.2 (>= 0.3805, 5/5 vs submission004, purse 8.41%). Agreement with submission014 93.73% (940 labels:
  longlining -> research 138, purse -> longlining 121, research -> longlining 99); rare counts sub14 -> sub15:
  catch 100 -> 175, drifting 264 -> 300, gps 111 -> 83, rescue 94 -> 59, identity 58 -> 62, mpa 126 -> 137 (the gate
  only checked fuel / sanctions counts; all stay within 2x).
  Fresh-process repro: the student retrains bit-exactly (max |diff| 0) and submission015 is rebuilt 15,000/15,000.
- **Swing 2 -> submission016 = r2_e094_sub16_ovr12** (fallback: Tab 3's V7 matrix already holds encounter / pair
  features, e.g. enc_max_slow_off, x_enc_slow and its pairs tables): submission014's one-vs-rest rule extended to the 12
  smallest classes. Kept (own OOF F1 up, nested within 0.001): fuel 0.3, sanctions 0.5, mpa 0.5, drifting 0.5,
  unlicensed 0.5, rendezvous 0.5, going_dark 0.15, research 0.15 (identity / rescue / catch / gps: 0). Nested **0.3828**
  (+0.0007 vs submission009, +0.0006 vs submission014; folds 0.3681 / 0.3733 / 0.4073 / 0.3810 / 0.3763; 5/5 vs
  submission004). Agreement with submission014 94.68% (798 labels: longlining <-> unlicensed 132 / 129, longlining ->
  research 105, at_anchor -> rendezvous 75); rare counts essentially unchanged (mpa 126 -> 129, rescue 94 -> 91,
  drifting 264 -> 266, the others equal); purse_seining 8.76%. Test shares: longlining 14.95, tanker 13.95, cargo
  13.59, at_anchor 12.13, trawling 10.20, purse 8.76, research 6.45, rendezvous 5.63, going_dark 4.49, unlicensed 3.48,
  drifting 1.77, mpa 0.86, sanctions 0.77, gps 0.74, catch 0.67, rescue 0.61, fuel 0.56, identity 0.39 (%).
  Fresh-process repro (retrains all 12 specialists): submission016 rebuilt 15,000/15,000.

### Public scores of the final swings (12 Dec ~09:33 IST)
submission015 (self-trained V7 LightGBM, 93.7% = sub14) **0.4000**; submission016 (12-class OvR, nested 0.3828) **0.4143**
(vs submission014 0.4144, the best).

### Final shot (12 Dec, 09:37-09:45 IST) -> submission017 (fallback)
- k-NN manifold smoothing of submission016's matrix (V7 numeric features standardised within each sea; OOF neighbours
  in the same fold, test neighbours among the test ships, since the unlabelled ships have no submission016
  probabilities): k 10 x beta 0.05 / 0.10 / 0.20 -> nested 0.3810 / 0.3806 / 0.3804; k 20 -> 0.3811 / 0.3802 / 0.3801. All
  below the 0.3825 floor (gate knn17), so the declared fallback ran.
- **submission017 = r2_e095_sub17_fallback_avg14_16**: 50/50 blend of submission014's and submission016's class-weighted
  matrices, then pair smoothing and submission016's caps. Nested **0.3825** (folds 0.3715 / 0.3697 / 0.4053 / 0.3831 /
  0.3757; 4/5 vs submission004). Agreement 97.33% with submission014 (401 labels) and 97.27% with submission016 (410);
  rare counts equal to submission014's except mpa 126 -> 118 and rescue 94 -> 93; purse_seining 9.05%, research 6.50%,
  unlicensed 3.48%, going_dark 4.50%, max longlining 14.89%.
  Fresh-process repro (retrains the 12 specialists): submission017 rebuilt 15,000/15,000.

### submission018 (12 Dec, 09:45-09:50 IST): submission016 + session 2's focal-loss GPU MLP (test-side 0.1)
- Input: tmp_parallel/mlp_test_aligned_sub16order.parquet (another session's file, not committed): 15,000 rows, ids in
  sample order (re-indexed by id to the canonical test order), p_0..p_17, rows sum to 1, no NaN. Session 2 reports MLP
  OOF 0.3539 and 0.3838 blended with submission016 at w = 0.10; its OOF is not available here, so that claim is
  unverified and the nested score in the registry record (0.3828) is submission016's without the MLP.
- **submission018 = r2_e096_sub18_mlp10**: 0.9 x submission016's smoothed pre-cap test matrix + 0.1 x MLP,
  renormalised, submission016's caps. Agreement with submission016 96.73% (490 labels: going_dark <-> longlining 61 /
  59, longlining <-> research 54 / 48, research -> going_dark 32); rare counts as submission016 except gps_spoofing
  111 -> 129; purse 8.66%, research 6.47%, unlicensed 3.49%, going_dark 4.49%, max longlining 15.00%.
  Fresh-process repro: submission018 rebuilt 15,000/15,000.

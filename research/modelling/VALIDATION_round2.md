# Validation design: Round 2 (Dark Fleet)

**Scheme: stratified-group 5-fold, seed 42, one persisted split**
(`artifacts/oof/folds_round2_stratified_group_kfold_k5_r1_s42_h0.0.parquet`), shared by every experiment,
so differences are paired comparisons. Keep/kill decisions use `python -m src.evaluation.gate` with bars
declared in each experiment's hypothesis before it runs.

Why:
- 18 imbalanced classes scored by macro-F1 (identity_swap has 78 ships and rescue_assist 97), so every fold
  must keep the class mix → stratified.
- Pair behaviours (fuel_transfer, catch_transshipment, rescue_assist, identity_swap) label BOTH ships. Ships
  that stayed within 1 km for ≥ 1 h (4 × 15-min windows) form an encounter component `grp`; a component never
  straddles folds, so a partner's label cannot leak. There are 168 two-ship groups and no larger ones, so
  grouping costs nothing in stratification.
- No time axis inside train that resembles the test gap, and no repeated entities: train/test ID overlap is
  0 and there are 0 duplicate feature vectors.

Known limitation (it matters): **test is a different sea and season.** Adversarial validation on the v1
per-ship features gives **AUC 0.998** (train vs test nearly perfectly separable; top drift features are
reporting cadence `dt_q90`, `gap_dt_ratio` and registry recency). Local CV measures only same-sea
generalisation. Evidence that this matters: the H2 class weights move research_survey from 0.6% to 10.6% of
OOF predictions but to **28.6% of test predictions**, with trawling falling from 25.6% to 4.5%, although the
test vessel-type mix resembles train. So:
- CV stays the gate for keep/kill (it is the only labelled signal);
- the public LB (≈ 30% of test = about 4,500 Bay of Bengal ships) is the only check of shift behaviour. A
  public gap between candidates that differ mainly in their predicted class mix carries real information
  here, unlike small public gains on same-mix files.

Noise: fold std of macro-F1 is about 0.010 (e001), so the standard error of the 5-fold mean is about 0.0045.
Training labels are ~10% wrong (problem statement), and validation folds score against those noisy labels too.

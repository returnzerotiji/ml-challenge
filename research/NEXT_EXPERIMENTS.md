# Next experiments: Round 2 (Dark Fleet)

Decision rule: pre-declare the bar in the hypothesis, then `python -m src.evaluation.gate <cand> <incumbent>
--min-delta D --record` (OOF delta ≥ D, ≥ 4/5 paired folds better, bootstrap P ≥ 0.8). Incumbent:
**r2_e003_e001_cw (nested 0.3552) = submission002**. Budget: 900 s per run (config `budget`).

1. **Public-LB A/B of submission001 vs submission002 (no compute).** They differ mainly in predicted class
   mix (002: research_survey 28.6%, trawling 4.5%; 001: 3.1% / 25.6%). With ~4,500 public ships the gap is
   informative about the shift. If 002 is not clearly ahead, the class-weight transfer is broken under shift.
2. **Shift-robust decision rule (highest ROI next).** Fit class weights on OOF as now, but then match each
   class's predicted share on test (or test + unlabelled) to its share on weighted OOF (rank/quantile
   assignment). Alternative: estimate the Bay of Bengal prior by EM (Saerens) on test+unlabelled and re-fit
   the weights under that prior. CV cannot score this (same sea), so it needs a pre-declared public-LB
   check against the better of 001/002.
3. Reporting-cadence-invariant features: the top drift features are `dt_q90`, `gap_dt_ratio` and `dt_q50`.
   Resample tracks to a fixed cadence before computing turn/speed statistics, and drop raw cadence stats.
4. Label noise (~10%): fold-safe cleaning (drop training rows whose inner-OOF p(label) < 0.05) or
   bootstrapped loss; validate on the same folds.
5. Domain adaptation with the 25k unlabelled Bay of Bengal ships: pseudo-labels for confident predictions
   from a shift-robust model; adversarial reweighting of training ships.
6. Diversity: CatBoost/XGB on v1 + nested blend, and seed averaging (round 1: +0.001 to +0.002).

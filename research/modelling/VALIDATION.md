# Validation design: Round 1

**Scheme: stratified 5-fold, seed 42, one persisted split** (`artifacts/oof/folds_round1_stratified_kfold_k5_r1_s42_h0.0.parquet`),
shared by every experiment (GBDT and CNN), so differences are paired comparisons.

Why: machines are iid (no entity repeats, no time axis). Train and test distributions match on every
metadata field and signal level. Classes are mildly imbalanced, so stratifying keeps every fold's class mix,
which matters for macro-F1. No holdout: with 20k rows and only a few dozen experiments, 5-fold OOF on 20k
rows is a lower-variance estimate than a smaller CV plus a holdout.

Noise level: fold std of macro-F1 is about 0.004-0.005, so the standard error of the 5-fold mean is about 0.002.
An improvement is accepted only if the paired per-fold deltas are mostly positive. A gain under about 0.001
that isn't consistent across folds is treated as noise. The public LB (30% of 10k = 3,000 machines) has a
macro-F1 standard error of about 0.003, larger than most of our improvements, so it is not used for model selection.

# Leakage analysis: Round 1

| Check | Result |
|---|---|
| Train-only columns besides the target | none (`label` only) |
| ID encodes label/order | no: prefixes are constant per split; numeric part has the same median across classes |
| Row order | no label autocorrelation (0.2113 vs 0.2115 random) |
| Train/test duplicate signals | 0 |
| Metadata near-perfect for target | no. Only temperature is mildly shifted for bearing_fault (a legitimate physical effect) |
| Pipeline leakage | features are per-row deterministic transforms of the row's own signal and metadata; no cross-row statistics. LightGBM categorical encoding is learned per fold |
| Early stopping on the validation fold | slightly optimistic per-fold scores (best_iter 136-184). Equal across all GBDT experiments, so comparisons stay fair |

No exploitable leakage found. None is used.

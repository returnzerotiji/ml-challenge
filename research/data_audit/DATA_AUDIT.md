# Data audit: Round 1 "Factory Doctor"

Source: `factory_doctor_round1.zip` (downloaded 3 Dec 13:30 from Google Drive; SHA-256 6E5FC36D…5A42),
extracted to `data/raw/round1/`. The CRCs check out; no path traversal, symlinks or executables. The
`starter_notebook.ipynb` was read as text and never executed. The `.npy` files are loaded with `allow_pickle=False`.

| Item | Value |
|---|---|
| Task | 5-class classification: healthy, imbalance, misalignment, bearing_fault, looseness |
| Metric | Macro-F1 over the 5 labels (PROBLEM_STATEMENT s.5) |
| Train | 20,000 machines × 2,048 samples (1 s @ 2,048 Hz, float16, in g) + 9 metadata columns + label |
| Test | 10,000 × 2,048 + metadata. Public LB 30% / private 70%; **final = private score of the team's best public upload** |
| Submission | CSV `id,label`, 10,000 rows, labels spelled exactly |
| Missing / inf | none (tables and signals) |
| IDs | unique; train `FD…`, test `FX…`, no overlap; test order == sample order |
| Duplicates | no duplicate signals within/between train and test; no duplicate metadata rows |
| Label distribution | healthy 29.1%, imbalance 19.7%, bearing_fault 18.4%, misalignment 17.8%, looseness 15.0% |
| Label noise | stated ~1% of train labels wrong between look-alike classes; test labels clean |
| Train vs test | machine_type, bearing_model, sensor_mount, rpm, load, power, age, temperature and signal-RMS quantiles all match |
| Group / time structure | none: one row per machine, no repeated entity, no timestamps |
| Row-order leakage | none: label lag-1 agreement 0.2113 vs 0.2115 expected by chance; ID number not related to label |
| Metadata vs label | label mix identical across machine_type and sensor_mount; temperature ~4 °C higher for bearing_fault (a physical signal) |
| Signal level | median RMS: healthy 0.050 g, looseness 0.056, bearing 0.074, misalignment 0.095, imbalance 0.138 |

Conclusion: an iid, well-balanced synthetic dataset → **stratified 5-fold CV** (see `research/modelling/VALIDATION.md`).

# Data

The official competition files are **not included** in this repository. Nothing under `data/raw/`, `data/interim/`, `data/processed/` or `data/repro/` is ever committed (see `.gitignore`). Registered participants received the files from the Hack4Hack organisers.

## Round 1, "Factory Doctor": `data/raw/round1/`

`train_vibration.npy`, `train_machines.csv`, `test_vibration.npy`, `test_machines.csv`, `bearings.csv`, `sample_submission.csv`

## Round 2, "Dark Fleet": `data/raw/round2/`

`train_pings.parquet`, `train_labels.csv`, `unlabelled_pings.parquet`, `test_pings.parquet`, `vessels.csv`, `registry_history.csv`, `port_calls.csv`, `licences.csv`, `ports.csv`, `protected_zones.csv`, `sectors.csv`, `sample_submission.csv`

## Derived data

The code rebuilds everything derived from the raw files, and all of it stays local (git-ignored):

- feature tables (`data/processed/`)
- sequence tensors (`data/interim/`)
- reproduction outputs (`data/repro/`)
- out-of-fold and test predictions (`artifacts/oof/`, `experiments/predictions/`)
- submission files

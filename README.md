# Hack4Hack ML Challenge 2026: solution pipeline

Experiment pipeline and modelling code for an entry to the **Hack4Hack ML Challenge 2026**:

- **Round 1, "Factory Doctor":** machine-fault classification from vibration signals.
- **Round 2, "Dark Fleet":** ship-behaviour classification from AIS tracks. The training and test ships come from different seas.

The focus is honest validation: persisted folds, nested scoring, keep/kill rules declared in advance, and an auditable record of every experiment.

> **Independent participant solution.** This repository is not affiliated with, or endorsed by, the Hack4Hack organisers, and is not an official resource. **Competition data is not included** (see [Data](#data)).

## Contents

- [Competition overview](#competition-overview)
- [Results](#results)
- [Approach](#approach)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Data](#data)
- [Usage](#usage)
- [Reproducibility](#reproducibility)
- [AI assistance](#ai-assistance)
- [Security](#security)
- [Licence](#licence)

## Competition overview

| | Round 1: Factory Doctor | Round 2: Dark Fleet |
|---|---|---|
| Task | 5-class machine condition: healthy, imbalance, misalignment, bearing fault, looseness | 18-class ship behaviour, e.g. transits, anchoring, fishing gears, illegal fishing, ship-to-ship transfers, GPS spoofing, identity swaps, switching AIS off |
| Input | A 1-second accelerometer signal (2,048 samples) plus machine metadata | AIS position reports plus side tables (vessel registry, registry history, port calls, fishing licences, protected zones, fishing sectors) |
| Size | 20,000 training and 10,000 test machines | 25,000 labelled training ships, 15,000 test ships, 25,000 unlabelled ships from the test sea |
| Metric | Macro-F1 | Macro-F1 over the 18 classes |
| Main difficulty | Look-alike fault classes | Domain shift: training ships from one sea and season, test ships from another. Also about 10% noisy training labels, rare classes, and behaviours that only show when ships are viewed together. |

The organisers state that the Round 2 data is synthetic. In both rounds, the public leaderboard scored about 30% of the test set and the final ranking used the remaining 70%.

## Results

These scores are copied from the committed submission logs, [`submissions/round1/submission_log.csv`](submissions/round1/submission_log.csv) and [`submissions/round2/submission_log.csv`](submissions/round2/submission_log.csv).

- **CV** is macro-F1 over the shared cross-validation folds. It is *nested* where blend weights or class weights were fitted, and out-of-fold (*OOF*) otherwise.
- **Public LB** is the public-leaderboard score recorded after each manual upload, on about 30% of the test set.
- **—** means no public score was recorded.

Final private-leaderboard results are not reported here.

**Round 1**

| Submission | Experiment | CV | Public LB |
|---|---|---|---|
| submission001 | `r1_e001_lgbm_physics_v1` | 0.9657 (OOF) | 0.9763 |
| submission002 | `r1_e002_lgbm_physics_v2` | 0.9674 (OOF) | 0.9773 |
| submission003 | `r1_e013_blend_lgb3_cnn10` | 0.9696 (nested) | **0.9830** |
| submission004 | `r1_e024_g1g4_9seeds` | 0.9703 (OOF) | 0.9818 |

**Round 2**

| Submission | Experiment | CV | Public LB |
|---|---|---|---|
| submission001 | `r2_e001_lgbm_base` | 0.3230 (OOF) | 0.2955 |
| submission002 | `r2_e003_e001_cw` | 0.3552 (nested) | 0.3158 |
| submission003 | `r2_e014_blend_seq_cw` | 0.3645 (nested) | 0.3963 |
| submission004 | `r2_e029_final_c` | 0.3698 (nested) | 0.3961 |
| submission005 | `r2_e060_xwt_x6_ps` | 0.3831 (nested) | 0.3924 |
| submission006 | `r2_e061_xwt_s4_d90` | 0.3774 (nested) | 0.3924 |
| submission007 | `r2_e078_trackc_c1_brief` | 0.3812 (nested) | 0.4126 |
| submission008 | `r2_e079_sub8_p0_l5_c90` | 0.3821 (nested) | 0.4138 |
| submission009 | `r2_e084_probe9_sub8_r65_u35` | 0.3821 (nested) | 0.4143 |
| submission010 | `r2_e085_B_prior_align_sub9` | 0.3821 (nested) | 0.4078 |
| submission011 | `r2_e086_em11_expf1` | 0.3572 (nested)¹ | — |
| submission012 | `r2_e090_sub12_rank_probe` | 0.3818 (nested) | 0.3929 |
| submission013 | `r2_e092_sub14_adv_weights` | 0.3810 (nested) | 0.3952 |
| submission014 | `r2_e091_sub13_ovr_rare` | 0.3822 (nested) | **0.4144** |
| submission015 | `r2_e093_sub15_self_v7` | 0.3807 (nested) | 0.4000 |
| submission016 | `r2_e094_sub16_ovr12` | 0.3828 (nested) | 0.4143 |
| submission017 | `r2_e095_sub17_fallback_avg14_16` | 0.3825 (nested) | — |
| submission018 | `r2_e096_sub18_mlp10` | 0.3828 (nested)² | — |

¹ Scored with an unsupervised decision rule (EM label-shift with expected macro-F1), so it is not directly comparable with the other rows.
² The MLP blended into submission018 had no out-of-fold predictions. The CV shown is that of its base blend, submission016.

The evidence for the following observations is in [`research/EXPERIMENT_LOG.md`](research/EXPERIMENT_LOG.md):

- **Class weights:** macro-F1 class weights fitted with nested CV lifted the GBDT baseline from 0.3230 (OOF) to 0.3552 (nested), and the public score from 0.2955 to 0.3158 (submissions 001 → 002).
- **Sequence model:** adding a GPU sequence model to the blend raised the public score to 0.3963 (submission003).
- **Larger ensembles:** combining models from all three workstreams raised nested CV to 0.3831 (submission005) without raising the public score (0.3924). Under the sea shift, the class mix predicted for the test sea mattered more than in-sea CV.
- **Test-only caps:** capping the test-set shares of over-predicted classes gave the best public scores, 0.4126–0.4144 (submissions 007–009, 014 and 016). Re-weighting all 18 class priors at once lowered the score to 0.4078 (submission010).

## Approach

### Validation

- **Persisted folds:** folds are generated once per round from a fixed seed and saved, so every experiment is scored on identical splits (`src/validation/splits.py`).
- **Round 1:** stratified 5-fold. The data audit found no group or time structure (`research/data_audit/`, `research/modelling/VALIDATION.md`).
- **Round 2:** stratified *group* 5-fold. A group is an encounter component, so ships that interacted (transfers, rescues, identity swaps) never straddle folds (`configs/round2/validation.yaml`, `research/modelling/VALIDATION_round2.md`).
- **Sea shift:** an adversarial classifier separates Round 2 training ships from test ships with AUC 0.998 (`research/data_audit/AUTO_AUDIT_round2.md`). CV within the training sea is therefore an imperfect proxy, and the public leaderboard served as a secondary check.

### Experiment discipline

- **One config per experiment:** each experiment is a YAML config with a written hypothesis (`experiments/configs/`). `src/run_cv.py` runs it and records the result in `experiments/results/registry.jsonl`, with per-fold scores, environment and timings.
- **Keep/kill gates:** a candidate and the incumbent are compared on the same folds against bars declared in advance: minimum OOF gain, wins on paired folds, and a bootstrap probability (`src/evaluation/gate.py`). Each verdict is logged in `experiments/results/decisions.jsonl`.
- **Nested scoring:** blend weights and class weights are fitted on inner folds only (`src/ensemble/`).
- **Submissions:** each candidate is validated against the sample format, numbered, and never overwritten (`src/submission/make.py`, `src/submission/manager.py`). Per-submission reports are in `submissions/reports/`. Every upload was made manually.

### Models

**Round 1**

- Physics-informed vibration features (`src/features/r1_vibration.py`).
- Gradient-boosted trees: LightGBM, XGBoost and CatBoost (`src/models/zoo.py`).
- A 1-D CNN on spectra (`src/models/r1_cnn.py`).
- Seed averaging and nested blends.

**Round 2**

- **Tabular features:** per-ship features built from AIS pings and the side tables (`src/features/r2_*.py`), modelled with gradient-boosted trees. They cover kinematics, reporting gaps, receiver and position consistency, identity consistency, region-relative geography, licences, the registry and port calls.
- **Sequence models over ordered pings:** strided and dilated 1-D CNNs, multi-scale residual CNNs and a bidirectional GRU (`src/models/r2_seqnet*.py`). They use a GPU when one is available and fall back to the CPU otherwise.
- **Target-sea adaptation:** self-supervised pretraining on the unlabelled Bay of Bengal ships, and pseudo-labelling of those ships inside each fold (`src/models/r2_shift*.py`).
- **Class weights:** macro-F1 class weights (`src/ensemble/classweights.py`, `fastcw.py`, `nested_blend_cw.py`).
- **Final ensembles** (`research/modelling/xwt_ensemble.py`, `xwt_submit.py`):
  - family-weighted blends with nested class weights;
  - smoothing between ships in sustained contact;
  - class-share caps applied to the test set only;
  - one-vs-rest specialists for rare classes (`research/modelling/r2_ovr.py`).

## Repository layout

| Path | Contents |
|---|---|
| `src/data/` | Raw-data I/O and the automated data audit (aggregate statistics only) |
| `src/features/` | Round 1 vibration features; Round 2 per-ship, encounter, pattern and side-table features |
| `src/validation/splits.py` | Fold generation: k-fold, stratified, group, stratified-group, time-series, holdout |
| `src/models/` | Model zoo (GBDTs, linear models, forests), the Round 1 CNN, Round 2 sequence models and shift-adaptation models |
| `src/ensemble/` | Averaging, OOF blending with nested estimates, macro-F1 class weights, shift weights |
| `src/evaluation/` | Metrics, keep/kill gate, decision log, results report |
| `src/submission/` | Building, validating, numbering and logging submissions |
| `src/run_cv.py` | Cross-validated experiment runner |
| `configs/` | Base configs and validation schemes for each round |
| `experiments/configs/` | One YAML per experiment, each with a hypothesis |
| `experiments/results/` | Experiment registry and keep/kill decisions |
| `research/` | Experiment log, results tables, data audits, validation notes |
| `research/modelling/` | Analysis, ensembling and reproduction scripts |
| `artifacts/reports/` | Feature-importance tables |
| `submissions/` | Submission logs and per-submission reports (metrics and file hashes; no predictions) |
| `tests/` | Unit and end-to-end tests on synthetic data |

## Setup

You need Python 3.12 (`pyproject.toml` allows 3.11–3.12) and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv

# Windows
uv pip install --python .venv/Scripts/python.exe -r requirements.lock.txt --index-strategy unsafe-best-match
# Linux
uv pip install --python .venv/bin/python -r requirements.lock.txt --index-strategy unsafe-best-match

# Tests: synthetic fixtures, no competition data needed
.venv/Scripts/python.exe -m pytest        # Windows (Linux: .venv/bin/python -m pytest)
```

- **Exact versions:** `requirements.lock.txt` pins the versions used during the competition. That includes `torch==2.5.1+cu124` from the PyTorch CUDA 12.4 index, which the file declares itself. That build is published for Windows and Linux x86-64; on other platforms, replace the torch pin with a build for your system.
- **Direct dependencies:** `requirements.txt` lists them without versions.
- **GPU settings:** XGBoost and CatBoost are configured for a CUDA GPU in `src/models/zoo.py` (`device="cuda"`, `task_type="GPU"`); change these on a machine without one. LightGBM runs on the CPU, and the PyTorch models fall back to the CPU, more slowly.
- **Verified:** on the publication copy, the test suite passes with Python 3.12 on Windows (`80 passed`).

## Data

The official competition files are **not included**: the competition rules grant no right to redistribute them. Registered participants obtained them from the organisers. Place them as described in [`data/README.md`](data/README.md).

Derived data, model outputs, predictions and submission files are rebuilt by the code and are git-ignored.

## Usage

Run all commands from the repository root. They need the official data in `data/raw/<round>/`.

```bash
# Automated data audit (writes aggregate statistics only)
python -m src.data.audit configs/default.yaml configs/validation.yaml

# Round 2 features -> data/processed/r2_{train,test,unl}_<version>.parquet
python -m src.features.r2_ships --version v1
python -m src.features.r2_encounters                 # v2 = v1 + encounter features

# Run one experiment: CV, OOF + test predictions, registry record.
# The shipped registry already lists the published experiment IDs, so --force is needed to re-run one.
python -m src.run_cv experiments/configs/r2_e001_lgbm_base.yaml --force

# Fit macro-F1 class weights on an experiment's OOF predictions (nested)
python -m src.ensemble.classweights <new_exp_id> <source_exp_id>

# Keep/kill a candidate against the incumbent, with a bar declared in advance
python -m src.evaluation.gate <candidate_exp> <incumbent_exp> --min-delta 0.002 --record

# Results table -> research/BEST_RESULTS_<round>.md
python -m src.evaluation.report --round round2

# Build and validate a numbered submission candidate (never uploads anything)
python -m src.submission.make <exp_id> --note "why it is worth submitting"

# After a manual upload, record the public score
python -m src.submission.manager record round2 submissionNNN <public_score>
```

## Reproducibility

### Recorded reproductions

During the competition, these scripts rebuilt earlier submissions from the raw files on the original machine. The outcomes are recorded in `research/EXPERIMENT_LOG.md`.

| Command | Rebuilds | Recorded outcome |
|---|---|---|
| `python -m research.modelling.r1_reproduce_sub004` | Round 1 submission004 | All 10,000 labels identical |
| `python -m research.modelling.r2_reproduce_sub002` | Round 2 submission002 | All 15,000 labels identical |
| `python -m research.modelling.r2_reproduce_sub003` | Round 2 submission003 (needs the CUDA torch build) | Labels 100% identical |
| `python -m research.modelling.r2_reproduce_overnight r2_e029_final_c submission004 0.1` | Round 2 submission004 | Bit-exact from raw; 15,000/15,000 labels |

These runs were **not repeated for this publication**, and bit-exact results on other hardware or library builds are not guaranteed. Each script ends by comparing its output with the original submission file. Those files are not distributed, because they contain test-set predictions.

### Limitations

- **No data.** Nothing here can be re-run without the official competition files.
- **The final Round 2 ensembles (submissions 005–018) cannot be rebuilt from this repository alone.**
  - `research/modelling/xwt_ensemble.py` and related scripts read probability exports and ship-pair tables made by two parallel workstreams. Those workstreams were developed on separate branches that are not part of this repository.
  - The scripts expect those exports in sibling folders (`../hack4hack-wt-tab`, `../hack4hack-wt-shift`).
  - submission018 also used test-set probabilities from a separately trained MLP whose script is not included.
- **Test-only class-share caps** were chosen with public-leaderboard feedback and cannot be checked by cross-validation.
- **Platform pins.** The lock file targets Windows with CUDA 12.4 (`torch 2.5.1+cu124`), because newer CUDA builds could not be installed on the development machine. GPU results may differ on other hardware.
- **Commit references.** Records cite commit hashes from the private development repository (the `git_commit` field). Those commits are not part of this repository's history.
- **Reused experiment IDs.** Parallel workstreams reused IDs `r2_e030`–`r2_e037`, so one ID can refer to different experiments in different notes.
- **Research notes are verbatim working logs** written under time pressure. Some refer to files that are not published: data exports, predictions and internal notes.

## AI assistance

This project was developed primarily with an AI coding assistant, which wrote most of the code and the research notes under the repository owner's direction. The owner:

- set the objectives and selection rules;
- made the submission decisions;
- uploaded every submission manually;
- is responsible for this publication.

The research logs were written during the competition and are kept verbatim; "the user" in them means the repository owner. The competition rules available to the owner contain no AI-disclosure requirement, so this statement is voluntary.

## Security

Credentials and data are never committed. See [`SECURITY.md`](SECURITY.md) for:

- how to report a vulnerability;
- the known advisories in the pinned `torch` and `filelock` versions;
- why checkpoints should only be loaded if you trained them yourself.

## Licence

No licence has been chosen yet. Until one is added, all rights are reserved.

## Acknowledgements

Thanks to the Hack4Hack organisers for the challenge and its datasets.

# Research findings

Durable conclusions only, each backed by an experiment ID.

## Infrastructure (2 Dec 2026)
- Windows Smart App Control blocks DLLs from newly released wheels (pandas 3.1.2).
  Pinned versions that already load on this machine (pandas 3.0.5, numpy 2.3.5). See `requirements.lock.txt`.
- XGBoost and CatBoost run on CUDA on the RTX 3050 (6 GB). LightGBM uses the CPU.

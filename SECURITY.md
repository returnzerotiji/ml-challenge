# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private vulnerability reporting ("Report a vulnerability" on the repository's **Security** tab) if it is enabled, or contact the repository owner privately.

## What this repository does not contain

- **No credentials:** no API keys, tokens, passwords or environment files. Every published file was checked with two independent secret scanners before release.
- **No competition data, and nothing derived from it:** no test-set identifiers, labels, predictions, submission files or model checkpoints.

These paths are git-ignored (see `.gitignore`). Please do not add them in pull requests.

## Known dependency advisories

`requirements.lock.txt` pins the exact versions used during the competition, so that recorded results can be reproduced. Some of these versions have published advisories:

| Package | Pinned version | Advisories | Notes |
|---|---|---|---|
| torch | 2.5.1+cu124 | CVE-2025-32434 (critical), CVE-2026-24747 (high), plus lower-severity issues | Both the critical and the high issue concern loading untrusted checkpoint files. Fixed in 2.6.0 and 2.10.0 respectively. |
| filelock | 4.2.4 | 30 low/moderate advisories | Fixed in 4.3.0 |

If you don't need bit-exact reproduction, install patched versions.

## Loading checkpoints

Three files load PyTorch checkpoints with `torch.load(..., weights_only=False)`:

- `src/models/r2_shift.py`
- `src/models/r2_shift2.py`
- `research/modelling/r2_shift_repro.py`

That setting can execute arbitrary code from a malicious file, so only load checkpoints you trained yourself.

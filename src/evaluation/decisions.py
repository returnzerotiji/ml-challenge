"""Append-only decision registry: what happened to each experiment.

    experiments/results/decisions.jsonl   one JSON line per decision (committed to git)

Statuses: KEPT (cleared its pre-declared bar and became the incumbent), KILLED (did not clear it),
KILLED_BUDGET (aborted by the runtime / memory budget before finishing), REJECTED (invalid for
another reason, e.g. leakage found). The latest decision per exp_id wins; nothing is ever deleted.
Experiment records in registry.jsonl stay immutable, so decisions live in their own file.

CLI (manual decisions, e.g. REJECTED for leakage):
    python -m src.evaluation.decisions <exp_id> <STATUS> --reason "..." [--round round2]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

from src.utils import core

STATUSES = ("KEPT", "KILLED", "KILLED_BUDGET", "REJECTED")


def decisions_path():
    return core.ROOT / "experiments/results/decisions.jsonl"


def record_decision(exp_id: str, status: str, reason: str, round_: str | None = None, **details) -> dict:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    if not reason:
        raise ValueError("a decision needs a reason")
    rec = {"exp_id": exp_id, "status": status, "reason": reason, "round": round_,
           "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **details}
    core.append_jsonl(decisions_path(), rec)
    return rec


def latest_status() -> dict[str, dict]:
    """exp_id -> its most recent decision record."""
    out: dict[str, dict] = {}
    for r in core.read_jsonl(decisions_path()):
        out[r["exp_id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("status", choices=STATUSES)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--round", default=None)
    a = ap.parse_args()
    print(record_decision(a.exp_id, a.status, a.reason, a.round))


if __name__ == "__main__":
    main()

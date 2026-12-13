"""Config loading, logging, seeding and run metadata."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- config
def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(*paths: str | Path) -> dict:
    """Merge YAML files left-to-right. Relative paths resolve against ROOT.
    An experiment YAML may declare `base: [file, ...]` to inherit."""
    cfg: dict = {}
    for p in paths:
        p = Path(p)
        if not p.is_absolute():
            p = ROOT / p
        layer = load_yaml(p)
        for b in layer.pop("base", []) or []:
            cfg = deep_merge(cfg, load_config(b))
        cfg = deep_merge(cfg, layer)
    return cfg


def find_tbd(cfg: Any, prefix: str = "") -> list[str]:
    """List config keys still set to the placeholder 'TBD'."""
    if isinstance(cfg, dict):
        return [k for key, v in cfg.items() for k in find_tbd(v, f"{prefix}{key}.")]
    return [prefix.rstrip(".")] if cfg == "TBD" else []


def require_complete(cfg: dict) -> None:
    missing = find_tbd(cfg)
    if missing:
        raise ValueError(
            "Config has unresolved TBD values (fill from the official problem "
            f"statement / data dictionary): {missing}"
        )


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


# ---------------------------------------------------------------- logging
def get_logger(name: str = "h4h", log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers and log_file is None:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# ---------------------------------------------------------------- reproducibility
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (out.stdout.strip() + ("-dirty" if dirty else "")) or None
    except Exception:
        return None


def run_metadata() -> dict:
    import importlib
    libs = {}
    for m in ("numpy", "pandas", "sklearn", "lightgbm", "xgboost", "catboost"):
        try:
            libs[m] = importlib.import_module(m).__version__
        except Exception:
            libs[m] = None
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git_commit(),
        "libs": libs,
    }


def append_jsonl(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=_json_default) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

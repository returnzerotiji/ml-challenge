"""First-contact inspection of a round's raw folder: files, sizes, and for
tabular files the shape, columns, dtypes and missingness. Never prints rows.

Usage:
    python -m src.data.inspect_raw data/raw/round1
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.data.io import read_table

TABULAR = {".csv", ".parquet", ".pq", ".tsv", ".xlsx", ".xls"}


def main(folder: str) -> None:
    folder = Path(folder)
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != ".gitkeep")
    print(f"{folder}: {len(files)} files")
    for p in files:
        print(f"\n== {p.relative_to(folder)}  ({p.stat().st_size / 2**20:.2f} MB)")
        if p.suffix.lower() not in TABULAR:
            continue
        try:
            df = read_table(p)
        except Exception as e:
            print("   unreadable:", e)
            continue
        print(f"   shape {df.shape}")
        summary = pd.DataFrame({"dtype": df.dtypes.astype(str), "n_unique": df.nunique(),
                                "missing_%": (df.isna().mean() * 100).round(2)})
        with pd.option_context("display.max_rows", 500, "display.width", 160):
            print(summary.to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/round1")

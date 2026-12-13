"""Automated data audit -> research/data_audit/AUTO_AUDIT_<round>.md

Usage:
    python -m src.data.audit configs/default.yaml

Only aggregate statistics are written: no raw rows are printed or stored.
Works before the target/task are known (train_target_col may be TBD); in
that case target-dependent sections are skipped.

Sections: shapes/schema, ID checks, duplicates, missingness, cardinality,
numeric distributions, train-vs-test drift (per-feature KS / category overlap),
adversarial validation (can a model tell train from test?), target
distribution and single-feature target association (leakage screen).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data.io import raw_path, read_table
from src.utils.core import ROOT, load_config


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4g}") -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda x: "" if pd.isna(x) else floatfmt.format(x))
    head = "| " + " | ".join(map(str, [df.index.name or ""] + list(df.columns))) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join(map(str, [i] + list(r))) + " |" for i, r in zip(df.index, df.values)]
    return "\n".join([head, sep, *rows])


def adversarial_auc(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], seed=42, max_rows=200_000):
    import lightgbm as lgb
    a = train[cols].sample(min(len(train), max_rows), random_state=seed)
    b = test[cols].sample(min(len(test), max_rows), random_state=seed)
    X = pd.concat([a, b], ignore_index=True)
    for c in X.columns:
        if X[c].dtype == object or str(X[c].dtype) in ("string", "str"):
            X[c] = X[c].astype("category")
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    oof = np.zeros(len(X))
    imp = pd.Series(0.0, index=cols)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, n_jobs=6)
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        imp += pd.Series(m.booster_.feature_importance("gain"), index=cols)
    return roc_auc_score(y, oof), imp.sort_values(ascending=False)


def _multiclass_assoc(train: pd.DataFrame, cols: list[str], y: pd.Series) -> pd.DataFrame:
    """Multiclass (string labels): max one-vs-rest AUC of each single feature over all classes.
    Categoricals use the in-sample level frequency of each class (optimistic, screen only)."""
    rows = []
    classes = sorted(y.unique())
    for c in cols:
        s = train[c]
        is_cat = s.dtype == object or str(s.dtype) in ("category", "string", "str", "bool")
        best = 0.5
        for k in classes:
            yk = (y == k).astype(int)
            x = yk.groupby(s.astype(str)).transform("mean") if is_cat else s
            ok = x.notna()
            if ok.sum() < 10 or x[ok].nunique() < 2 or yk[ok].nunique() < 2:
                continue
            auc = roc_auc_score(yk[ok], x[ok])
            best = max(best, auc, 1 - auc)
        rows.append((c, best))
    name = "max_one_vs_rest_auc (cat: in-sample level mean!)"
    return pd.DataFrame(rows, columns=["feature", name]).set_index("feature").sort_values(name, ascending=False)


def single_feature_assoc(train: pd.DataFrame, cols: list[str], y: pd.Series) -> pd.DataFrame:
    """Per-feature association with target; extreme values flag potential leakage."""
    rows = []
    binary = y.nunique() == 2
    if not binary and not pd.api.types.is_numeric_dtype(y):
        return _multiclass_assoc(train, cols, y)
    yb = (y == sorted(y.unique())[1]).astype(int) if binary else None
    for c in cols:
        s = train[c]
        if s.dtype == object or str(s.dtype) in ("category", "string", "str", "bool"):
            x = (yb if binary else y).groupby(s.astype(str)).transform("mean")
        else:
            x = s
        ok = x.notna()
        if ok.sum() < 10 or x[ok].nunique() < 2:
            continue
        if binary:
            auc = roc_auc_score(yb[ok], x[ok])
            rows.append((c, max(auc, 1 - auc)))
        else:
            rows.append((c, abs(np.corrcoef(x[ok].astype(float), y[ok].astype(float))[0, 1])))
    name = "single_feature_auc (cat: in-sample level mean!)" if binary else "abs_pearson (cat: level mean)"
    return pd.DataFrame(rows, columns=["feature", name]).set_index("feature").sort_values(name, ascending=False)


def audit(cfg: dict) -> str:
    d = cfg["data"]
    train = read_table(raw_path(cfg, "train"))
    test = read_table(raw_path(cfg, "test"))
    sample = read_table(raw_path(cfg, "sample_submission"))
    id_col = d["id_col"]
    tcol = d.get("train_target_col")
    tcol = tcol if tcol and tcol != "TBD" and tcol in train.columns else None
    L = [f"# Automated data audit — {cfg['round']}\n",
         "_Generated by `src/data/audit.py`. Aggregates only; no raw records._\n"]

    L.append("## 1. Shapes and schema\n")
    L.append(f"- train: {train.shape[0]:,} rows x {train.shape[1]} cols, {train.memory_usage(deep=True).sum()/2**20:.1f} MB")
    L.append(f"- test: {test.shape[0]:,} rows x {test.shape[1]} cols")
    L.append(f"- sample submission: {sample.shape[0]:,} rows, columns {list(sample.columns)}")
    only_tr = [c for c in train.columns if c not in test.columns]
    only_te = [c for c in test.columns if c not in train.columns]
    L.append(f"- columns only in train: {only_tr}  <- target candidate(s) + possible leakage")
    L.append(f"- columns only in test: {only_te}\n")
    sch = pd.DataFrame({"dtype": train.dtypes.astype(str),
                        "n_unique_train": train.nunique(),
                        "missing_train_%": train.isna().mean() * 100,
                        "missing_test_%": test.reindex(columns=train.columns).isna().mean() * 100})
    sch.index.name = "column"
    L.append(md_table(sch) + "\n")

    L.append("## 2. Identifier checks\n")
    for name, df in (("train", train), ("test", test)):
        if id_col in df.columns:
            L.append(f"- {name}: {id_col} unique={df[id_col].is_unique}, n={df[id_col].nunique():,}")
    if id_col in train.columns and id_col in test.columns:
        L.append(f"- train/test ID overlap: {len(set(train[id_col]) & set(test[id_col])):,}")
    if id_col in test.columns:
        L.append(f"- test IDs == sample IDs (as sets): {set(test[id_col].astype(str)) == set(sample[id_col].astype(str))}")
        L.append(f"- test order == sample order: {list(test[id_col].astype(str)) == list(sample[id_col].astype(str))}\n")

    feats = [c for c in train.columns if c not in (id_col, tcol) and c in test.columns]
    L.append("## 3. Duplicates\n")
    L.append(f"- exact duplicate rows in train (excluding ID): {train[feats + ([tcol] if tcol else [])].duplicated().sum():,}")
    L.append(f"- duplicate feature vectors in train (excl. ID, target): {train[feats].duplicated().sum():,}")
    if tcol:
        g = train.groupby(feats, dropna=False)[tcol].nunique()
        L.append(f"- feature vectors with CONFLICTING targets: {(g > 1).sum():,}")
    both = pd.concat([train[feats].drop_duplicates(), test[feats].drop_duplicates()])
    L.append(f"- distinct test feature vectors also present in train: {both.duplicated().sum():,}\n")

    L.append("## 4. Numeric distributions (train | test)\n")
    num = [c for c in feats if pd.api.types.is_numeric_dtype(train[c])]
    if num:
        rows = []
        for c in num:
            a, b = train[c].dropna(), test[c].dropna()
            ks = ks_2samp(a, b).statistic if len(a) and len(b) else np.nan
            rows.append((c, a.mean(), b.mean(), a.std(), a.min(), a.quantile(.5), a.max(), b.min(), b.max(),
                         (a == 0).mean(), a.skew(), ks))
        nd = pd.DataFrame(rows, columns=["col", "mean_tr", "mean_te", "std_tr", "min_tr", "med_tr", "max_tr",
                                         "min_te", "max_te", "zero_frac_tr", "skew_tr", "KS_tr_vs_te"]).set_index("col")
        L.append(md_table(nd.sort_values("KS_tr_vs_te", ascending=False)) + "\n")

    L.append("## 5. Categorical columns\n")
    cat = [c for c in feats if c not in num]
    if cat:
        rows = []
        for c in cat:
            tr_l, te_l = set(train[c].dropna().astype(str)), set(test[c].dropna().astype(str))
            unseen = test[c].dropna().astype(str).isin(te_l - tr_l).mean()
            top = train[c].astype(str).value_counts(normalize=True).iloc[0]
            rows.append((c, len(tr_l), len(te_l), len(te_l - tr_l), unseen, top))
        cd = pd.DataFrame(rows, columns=["col", "levels_tr", "levels_te", "levels_only_te", "test_rows_unseen_frac",
                                         "top_level_frac_tr"]).set_index("col")
        L.append(md_table(cd) + "\n")

    L.append("## 6. Adversarial validation (train vs test)\n")
    try:
        auc, imp = adversarial_auc(train, test, feats, cfg["seed"])
        L.append(f"- **AUC = {auc:.4f}** (0.5 = indistinguishable; >0.6 = meaningful shift; >0.8 = strong shift)")
        L.append("- top drift features (gain): " + ", ".join(f"{k} ({v:.0f})" for k, v in imp.head(10).items()) + "\n")
    except Exception as e:  # pragma: no cover
        L.append(f"- failed: {e}\n")

    if tcol:
        L.append(f"## 7. Target `{tcol}`\n")
        y = train[tcol]
        L.append(f"- dtype {y.dtype}, missing {y.isna().sum():,}, unique {y.nunique():,}")
        if y.nunique() <= 50:
            vc = pd.DataFrame({"count": y.value_counts(dropna=False), "frac": y.value_counts(normalize=True, dropna=False)})
            vc.index.name = "value"
            L.append(md_table(vc) + "\n")
        else:
            L.append(f"- describe: {y.describe().round(4).to_dict()}  skew={y.skew():.3f}\n")
        L.append("## 8. Single-feature target association (leakage screen)\n")
        L.append("Values near 1.0 AUC / |r| from a single raw column demand investigation.\n")
        L.append(md_table(single_feature_assoc(train[train[tcol].notna()], feats, y.dropna()).head(25)) + "\n")
    else:
        L.append("## 7-8. Target sections skipped (train_target_col not set yet)\n")

    out = ROOT / f"research/data_audit/AUTO_AUDIT_{cfg['round']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    a = ap.parse_args()
    print("audit written ->", audit(load_config(*a.configs)))


if __name__ == "__main__":
    main()

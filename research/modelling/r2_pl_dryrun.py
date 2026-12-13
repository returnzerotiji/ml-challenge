"""Lever C dry run: what would fold-internal pseudo-labelling accept? (no student fit, aggregates only)

For each outer fold, a teacher (r2_e001 params, fixed 80 rounds) is trained on that fold's TRAINING rows only
and scores the 25k unlabelled Bay of Bengal ships. Prints confidence quantiles, acceptance counts per
threshold, per-class caps and resulting class shares, plus a consistency check: the teacher's predicted mix on
unlabelled vs test (both Bay of Bengal).

Usage:  python -m research.modelling.r2_pl_dryrun [--tau 0.7] [--cap-factor 0.5]
"""
from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.io import categorical_columns, feature_columns, load_round, prepare_frames
from src.models.zoo import pl_accept, align_unlabelled
from src.run_cv import encode_target
from src.utils.core import ROOT, load_config


def main(tau: float, cap_factor: float):
    cfg = load_config("experiments/configs/r2_e001_lgbm_base.yaml")
    train, test, _ = load_round(cfg)
    y, classes = encode_target(train[cfg["data"]["train_target_col"]], "multiclass")
    cols = feature_columns(train, test, cfg)
    cat = categorical_columns(train, cols, cfg)
    X, Xt = prepare_frames(train, test, cols, cat)
    Xu = align_unlabelled(pd.read_parquet(ROOT / "data/processed/r2_unl_v1.parquet"), X)
    raw = {n: pd.read_parquet(ROOT / f"data/raw/round2/{f}.parquet", columns=["ts"]).ts
           for n, f in (("test", "test_pings"), ("unl", "unlabelled_pings"))}
    for n, s in raw.items():
        print(f"{n} pings time range: {pd.to_datetime(s.min(), unit='s')} .. {pd.to_datetime(s.max(), unit='s')}")
    folds = pd.read_parquet(ROOT / "artifacts/oof/folds_round2_stratified_group_kfold_k5_r1_s42_h0.0.parquet")
    p = {"objective": "multiclass", "num_class": len(classes), "learning_rate": 0.05, "num_leaves": 31,
         "min_child_samples": 20, "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1,
         "lambda_l2": 1.0, "verbose": -1, "seed": cfg["seed"], "n_jobs": 6}
    rows = []
    for k in range(5):
        tr = folds[(folds.repeat == 0) & (folds.fold != k)].row_idx.to_numpy()
        m = lgb.train(p, lgb.Dataset(X.iloc[tr], y.iloc[tr], categorical_feature=cat), 80)
        Pu, Pt = m.predict(Xu), m.predict(Xt)
        conf = Pu.max(1)
        if k == 0:
            print(f"\nfold0 teacher max-prob quantiles on unlabelled: "
                  f"{dict(zip(['q10', 'q25', 'q50', 'q75', 'q90'], np.round(np.quantile(conf, [.1, .25, .5, .75, .9]), 3)))}")
            print("accepted (before caps) by threshold:", {t: int((conf >= t).sum()) for t in (0.5, 0.6, 0.7, 0.8, 0.9)})
            mix = pd.DataFrame({"unl_teacher_%": pd.Series(classes[Pu.argmax(1)]).value_counts(normalize=True) * 100,
                                "test_teacher_%": pd.Series(classes[Pt.argmax(1)]).value_counts(normalize=True) * 100,
                                "train_label_%": pd.Series(classes[y.iloc[tr]]).value_counts(normalize=True) * 100})
            print("\nconsistency check, teacher argmax mix (unlabelled vs test, both Bay of Bengal):")
            print(mix.fillna(0).round(2).sort_values("train_label_%", ascending=False).to_string())
        acc, info = pl_accept(Pu, y.iloc[tr].to_numpy(), len(classes), tau, cap_factor)
        sh = pd.Series(classes[Pu[acc].argmax(1)]).value_counts()
        rows.append(sh.rename(f"fold{k}"))
        print(f"fold {k}: accepted {acc.sum():,} of {len(Xu):,} pseudo-labels (tau {tau}, cap factor {cap_factor}); "
              f"capped classes: {[classes[c] for c in info['capped']]}")
    t = pd.concat(rows, axis=1).fillna(0).astype(int)
    t["share_%_fold0"] = (t["fold0"] / t["fold0"].sum() * 100).round(2)
    print("\naccepted pseudo-label counts per class:")
    print(t.sort_values("fold0", ascending=False).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--cap-factor", type=float, default=0.5)
    a = ap.parse_args()
    main(a.tau, a.cap_factor)

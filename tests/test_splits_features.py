import numpy as np
import pandas as pd
import pytest

from src.features.registry import FrequencyEncoding, TargetEncoding
from src.validation.splits import carve_holdout, make_folds, train_idx_for


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 1000
    return pd.DataFrame({"y": (rng.random(n) < 0.2).astype(int), "g": rng.integers(0, 100, n),
                         "t": rng.permutation(n), "v": rng.normal(size=n)})


@pytest.mark.parametrize("scheme", ["kfold", "stratified_kfold", "group_kfold", "stratified_group_kfold"])
def test_folds_partition_and_deterministic(df, scheme):
    f1 = make_folds(df, "y", "binary", scheme, 5, 1, 42, group_col="g")
    f2 = make_folds(df, "y", "binary", scheme, 5, 1, 42, group_col="g")
    assert (f1.fold.values == f2.fold.values).all()
    assert set(f1.fold) == set(range(5))  # every row validated exactly once
    for k in range(5):
        tr, va = train_idx_for(f1, 0, k, scheme)
        assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(df)
        if "group" in scheme:
            assert not set(df.g.iloc[tr]) & set(df.g.iloc[va])


def test_stratification_preserves_rate(df):
    f = make_folds(df, "y", "binary", "stratified_kfold", 5, 1, 42)
    rates = df.y.groupby(f.fold.values).mean()
    assert (rates - df.y.mean()).abs().max() < 0.01


def test_time_series_trains_on_past_only(df):
    f = make_folds(df, "y", "binary", "time_series", 4, 1, 42, time_col="t")
    for k in range(4):
        tr, va = train_idx_for(f, 0, k, "time_series")
        if len(va):
            assert df.t.iloc[tr].max() < df.t.iloc[va].min()


def test_repeats_differ(df):
    f = make_folds(df, "y", "binary", "stratified_kfold", 5, 2, 42)
    a, b = f[f.repeat == 0].fold.values, f[f.repeat == 1].fold.values
    assert (a != b).any()


def test_holdout_stratified(df):
    m = carve_holdout(df, 0.2, 42, "y", "binary")
    assert abs(m.mean() - 0.2) < 0.01 and abs(df.y[m].mean() - df.y.mean()) < 0.01


def test_target_encoding_no_self_leak():
    # each level appears once -> in-sample TE would equal the label exactly.
    n = 500
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"c": pd.Categorical([f"l{i}" for i in range(n)])})
    y = pd.Series(rng.integers(0, 2, n))
    te = TargetEncoding(["c"], [], "binary", 0, smoothing=1.0).fit_transform_train(X, y)
    # with inner OOF, unseen levels fall back to the prior -> no correlation with y
    assert abs(np.corrcoef(te["c__te"].astype(float), y)[0, 1]) < 0.15


def test_frequency_encoding_fit_on_train_only():
    tr = pd.DataFrame({"c": ["a", "a", "b", "b"]})
    te = pd.DataFrame({"c": ["a", "z"]})
    enc = FrequencyEncoding(["c"], [], "binary", 0).fit(tr, None)
    out = enc.transform(te)["c__freq"].tolist()
    assert out == [0.5, 0.0]

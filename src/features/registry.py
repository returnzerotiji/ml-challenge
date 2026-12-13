"""Fold-safe feature families.

Every family is a transformer with fit(X_train, y_train) / transform(X).
The runner fits it on the TRAINING part of each fold only and applies it
to that fold's validation rows, the holdout and the test set. This is what
makes target/frequency statistics leakage-safe.

Add a family = add a class + register it in FAMILIES. Each family must be
evaluated in its own experiment (see research/NEXT_EXPERIMENTS.md).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


class FeatureFamily:
    name = "base"

    def __init__(self, cat_cols: list[str], num_cols: list[str], task_type: str, seed: int, **kw):
        self.cat_cols, self.num_cols, self.task_type, self.seed, self.kw = cat_cols, num_cols, task_type, seed, kw

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FeatureFamily":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def fit_transform_train(self, X, y):
        """Transform for the training rows themselves (overridden by target encoding
        to use inner out-of-fold statistics)."""
        return self.fit(X, y).transform(X)


class MissingIndicators(FeatureFamily):
    """H: missingness is informative (data-generation process), not random."""
    name = "missing_ind"

    def fit(self, X, y):
        self.cols_ = [c for c in X.columns if X[c].isna().any()]
        return self

    def transform(self, X):
        out = pd.DataFrame({f"{c}__isna": X[c].isna().astype(np.int8) for c in self.cols_}, index=X.index)
        out["n_missing"] = X.isna().sum(axis=1).astype(np.int16)
        return out


class FrequencyEncoding(FeatureFamily):
    """H: rarity of a category level carries signal beyond its identity."""
    name = "freq_enc"

    def fit(self, X, y):
        self.maps_ = {c: X[c].astype(object).value_counts(normalize=True) for c in self.cat_cols}
        return self

    def transform(self, X):
        return pd.DataFrame({f"{c}__freq": X[c].astype(object).map(m).astype(float).fillna(0.0)
                             for c, m in self.maps_.items()}, index=X.index)


class TargetEncoding(FeatureFamily):
    """H: smoothed per-level target means help where cardinality is high.
    Training rows get INNER out-of-fold encodings to avoid self-leakage.
    Binary/regression only (multiclass would need one column per class)."""
    name = "target_enc"

    def _stats(self, X, y):
        prior = float(y.mean())
        m = self.kw.get("smoothing", 20.0)
        maps = {}
        for c in self.cat_cols:
            g = pd.DataFrame({"k": X[c].astype(object), "y": y.values}).groupby("k", dropna=False)["y"].agg(["sum", "count"])
            maps[c] = (g["sum"] + prior * m) / (g["count"] + m)
        return prior, maps

    def fit(self, X, y):
        if self.task_type == "multiclass":
            raise ValueError("target_enc not implemented for multiclass")
        self.prior_, self.maps_ = self._stats(X, y)
        return self

    def _apply(self, X, prior, maps):
        return pd.DataFrame({f"{c}__te": X[c].astype(object).map(maps[c]).astype(float).fillna(prior)
                             for c in self.cat_cols}, index=X.index)

    def transform(self, X):
        return self._apply(X, self.prior_, self.maps_)

    def fit_transform_train(self, X, y):
        self.fit(X, y)
        out = pd.DataFrame(index=X.index, columns=[f"{c}__te" for c in self.cat_cols], dtype=float)
        for tr, va in KFold(5, shuffle=True, random_state=self.seed).split(X):
            prior, maps = self._stats(X.iloc[tr], y.iloc[tr])
            out.iloc[va] = self._apply(X.iloc[va], prior, maps).values
        return out


class LevelResidual(FeatureFamily):
    """Round 1 (r1_e007): each machine has a hidden overall vibration scale. On HEALTHY machines the
    1X level correlates 0.68 with the broadband floor/high bands after metadata. Fit, on healthy rows
    of the training fold only, ridge models target ~ metadata design + level references; the residual
    ("excess over this machine's healthy level") is the feature. Training rows get inner-OOF residuals."""
    name = "level_resid"
    TARGETS = ["h_ord_1x", "h_ord_2x", "h_ord_3x", "h_ord_0.5x", "h_ord_1.5x", "h_ord_4x",
               "band_400_1000", "band_250_400", "log_rms", "kurtosis", "bk_max", "h_frac_1x"]
    REFS = ["spec_floor", "band_400_1000", "band_1000_1024", "band_250_400", "band_120_250",
            "h_ord_5x", "h_ord_6x", "h_ord_7x", "h_ord_8x", "h_ord_9x", "h_ord_10x",
            "z_ord_11x", "z_ord_12x", "hum50", "hum100"]

    def _design(self, X):
        Z = pd.get_dummies(X[["machine_type", "sensor_mount", "bearing_model"]].astype(str)).astype(float)
        Z = Z.reindex(columns=self.dcols_, fill_value=0.0) if hasattr(self, "dcols_") else Z
        base = Z[[c for c in Z.columns if c.startswith(("machine_type", "sensor_mount"))]]
        for k, v in {"ll": np.log(X["load_pct"].astype(float)), "lp": np.log(X["power_kw"].astype(float)),
                     "lr": np.log(X["rpm"].astype(float))}.items():
            Z[k] = v.values
            for c in base.columns:
                Z[f"{c}*{k}"] = base[c].values * v.values
        return Z

    def _fit_models(self, X, y):
        from sklearn.linear_model import Ridge
        Zb = self._design(X)
        hmask = (np.asarray(y) == self.kw["healthy_code"])
        models = {}
        for t in self.TARGETS:
            refs = [r for r in self.REFS if r != t]
            Zt = pd.concat([Zb, X[refs].astype(float).fillna(-20.0)], axis=1)
            yt = X[t].astype(float).fillna(-20.0)
            models[t] = (refs, Ridge(alpha=1.0).fit(Zt[hmask], yt[hmask]))
        return models

    def _apply(self, X, models):
        Zb = self._design(X)
        out = {}
        for t, (refs, m) in models.items():
            Zt = pd.concat([Zb, X[refs].astype(float).fillna(-20.0)], axis=1)
            out[f"lr_{t}"] = X[t].astype(float).fillna(-20.0).values - m.predict(Zt)
        return pd.DataFrame(out, index=X.index)

    def fit(self, X, y):
        self.dcols_ = list(pd.get_dummies(X[["machine_type", "sensor_mount", "bearing_model"]].astype(str)).columns)
        self.models_ = self._fit_models(X, y)
        return self

    def transform(self, X):
        return self._apply(X, self.models_)

    def fit_transform_train(self, X, y):
        self.fit(X, y)
        out = pd.DataFrame(index=X.index, columns=[f"lr_{t}" for t in self.TARGETS], dtype=float)
        yv = np.asarray(y)
        for tr, va in KFold(5, shuffle=True, random_state=self.seed).split(X):
            m = self._fit_models(X.iloc[tr], yv[tr])
            out.iloc[va] = self._apply(X.iloc[va], m).values
        return out


def _band_range(name: str):
    """'band_400_1000' / 'v5b_band_150_400' -> (400, 1000); else None."""
    p = name.split("_")
    try:
        i = p.index("band")
        return float(p[i + 1]), float(p[i + 2])
    except (ValueError, IndexError):
        return None


class LevelGBM(FeatureFamily):
    """Round 1 (r1_e014+, slice diagnosis 2026-12-03): tighter healthy-level model. Stage 1 = the LevelResidual
    ridge design; stage 2 = a regularised LightGBM (15 leaves, min_child 50) on the ridge residual using
    machine_type / sensor_mount / bearing_model, load/power/rpm/age and the level references. Fitted ONLY on
    healthy rows of the training fold; training rows get inner-OOF residuals. Outputs lg_<target>
    (healthy-level R2 for 1X: 0.693 ridge -> 0.755). Options (config params):
      targets      level targets (default 1X/2X/3X + 400-1000 band); absent columns are skipped
      zscore       lgz_h_ord_1x = lg_h_ord_1x / healthy residual sd of its machine_type x sensor_mount
      contrasts    imbalance-vs-healthy contrasts (1X excess vs 2X/3X excess) + load interactions
      temperature  lg_temperature_c on metadata only (machine_type, sensor_mount, load, power, age)"""
    name = "level_gbm"
    DEF_TARGETS = ["h_ord_1x", "h_ord_2x", "h_ord_3x", "band_400_1000"]
    META_CAT, META_NUM = ["machine_type", "sensor_mount", "bearing_model"], ["load_pct", "power_kw", "rpm", "age_years"]
    T_CAT, T_NUM = ["machine_type", "sensor_mount"], ["load_pct", "power_kw", "age_years"]
    GBM = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_child_samples=50, lambda_l2=5.0,
               feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=4)
    ROUNDS = 400

    def _targets(self, X):
        ts = [t for t in self.kw.get("targets", self.DEF_TARGETS) if t in X.columns]
        return ts + (["temperature_c"] if self.kw.get("temperature") else [])

    def _refs(self, t, X):
        tb = _band_range(t)
        refs = []
        for r in LevelResidual.REFS:
            rb = _band_range(r)
            if r == t or r not in X.columns or (tb and rb and rb[0] < tb[1] and rb[1] > tb[0]):
                continue                                   # never let an overlapping band explain the target
            refs.append(r)
        return refs

    def _frames(self, X, t):
        if t == "temperature_c":
            Z = pd.get_dummies(X[self.T_CAT].astype(str)).astype(float).reindex(columns=self.tcols_, fill_value=0.0)
            for k, v in {"ll": np.log(X["load_pct"].astype(float)), "lp": np.log(X["power_kw"].astype(float)),
                         "age": X["age_years"].astype(float)}.items():
                Z[k] = v.values
                for c in self.tcols_:
                    Z[f"{c}*{k}"] = Z[c].values * v.values
            cats, nums = self.T_CAT, self.T_NUM
        else:
            refs = self._refs(t, X)
            Z = pd.concat([self._lr._design(X), X[refs].astype(float).fillna(-20.0)], axis=1)
            cats, nums = self.META_CAT, self.META_NUM + refs
        D = pd.DataFrame({c: pd.Categorical(X[c].astype(str), categories=self.cats_[c]) for c in cats}, index=X.index)
        for c in nums:
            D[c] = X[c].astype(float).values
        return Z, D, X[t].astype(float).fillna(-20.0).to_numpy()

    def _fit_models(self, X, y):
        import lightgbm as lgb
        from sklearn.linear_model import Ridge
        h = np.asarray(y) == self.kw["healthy_code"]
        models = {}
        for t in self._targets(X):
            Z, D, yt = self._frames(X, t)
            r0 = Ridge(alpha=1.0).fit(Z[h], yt[h])
            g = lgb.train({**self.GBM, "seed": self.seed}, lgb.Dataset(D[h], yt[h] - r0.predict(Z[h])), self.ROUNDS)
            models[t] = (r0, g)
        return models

    def _raw(self, X, models):
        out = {}
        for t, (r0, g) in models.items():
            Z, D, yt = self._frames(X, t)
            out[f"lg_{t}"] = yt - r0.predict(Z) - g.predict(D)
        return pd.DataFrame(out, index=X.index)

    def _grp(self, X):
        return (X["machine_type"].astype(str) + "|" + X["sensor_mount"].astype(str)).to_numpy()

    def _post(self, X, R):
        R = R.copy()
        if self.kw.get("zscore") and "lg_h_ord_1x" in R:
            sd = pd.Series(self._grp(X)).map(self.sd_).fillna(self.sd_.median()).to_numpy()
            R["lgz_h_ord_1x"] = R["lg_h_ord_1x"].to_numpy() / sd
        if self.kw.get("contrasts") and {"lg_h_ord_1x", "lg_h_ord_2x", "lg_h_ord_3x"} <= set(R.columns):
            l1, l2, l3 = (R[f"lg_h_ord_{k}x"].to_numpy() for k in (1, 2, 3))
            load, mt = X["load_pct"].astype(float).to_numpy(), X["machine_type"].astype(str).to_numpy()
            low_conv = ((mt == "conveyor_motor") & (load <= 30)).astype(float)
            mid_comp = ((mt == "compressor") & (load >= 45) & (load <= 60)).astype(float)
            R["lgc_1x_minus_2x"], R["lgc_1x_minus_3x"] = l1 - l2, l1 - l3
            R["lgc_1x_minus_max23"] = l1 - np.maximum(l2, l3)
            R["lgc_1x_x_logload"] = l1 * np.log(load)
            R["lgc_lowload_conv"], R["lgc_midload_comp"] = low_conv, mid_comp
            R["lgc_1x_lowload_conv"], R["lgc_1x_midload_comp"] = l1 * low_conv, l1 * mid_comp
        return R

    def fit(self, X, y):
        self._lr = LevelResidual([], [], self.task_type, self.seed, **self.kw)
        self._lr.dcols_ = list(pd.get_dummies(X[["machine_type", "sensor_mount", "bearing_model"]].astype(str)).columns)
        self.tcols_ = list(pd.get_dummies(X[self.T_CAT].astype(str)).columns)
        self.cats_ = {c: sorted(X[c].astype(str).unique()) for c in self.META_CAT}
        self.models_ = self._fit_models(X, y)
        if not hasattr(self, "sd_"):                      # fallback: in-sample healthy residual sd
            h = np.asarray(y) == self.kw["healthy_code"]
            R = self._raw(X, self.models_)
            self.sd_ = R.loc[h, "lg_h_ord_1x"].groupby(self._grp(X)[h]).std() if "lg_h_ord_1x" in R else pd.Series(dtype=float)
        return self

    def transform(self, X):
        return self._post(X, self._raw(X, self.models_))

    def fit_transform_train(self, X, y):
        yv = np.asarray(y)
        self.fit(X, y)
        R = pd.DataFrame(index=X.index, columns=[f"lg_{t}" for t in self._targets(X)], dtype=float)
        for tr, va in KFold(5, shuffle=True, random_state=self.seed).split(X):
            R.iloc[va] = self._raw(X.iloc[va], self._fit_models(X.iloc[tr], yv[tr])).values
        h = yv == self.kw["healthy_code"]
        if "lg_h_ord_1x" in R:                            # sd from inner-OOF healthy residuals (honest scale)
            self.sd_ = R.loc[h, "lg_h_ord_1x"].groupby(self._grp(X)[h]).std()
        return self._post(X, R)


# Columns whose value contains the 1X spectral line itself (or the waveform it dominates): never allowed to
# "explain" a machine's healthy 1X level. hum50 is the 50 Hz bin, which IS the 1X line for compressors near 50 Hz.
ONE_X_CONTAMINATED = {"rms", "log_rms", "peak", "crest", "kurtosis", "skew", "p99_p01_asym", "max_min_asym",
                      "clip_frac_hi", "clip_frac_lo", "band_1_20", "band_20_50", "band_50_120", "band_ring_rel",
                      "frac_power_orders", "hum50", "f0_fit_sharp", "v5b_ring_minus_low"}


def clean_for_1x(columns) -> list[str]:
    """Numeric feature columns free of the 1X line (conservative: anything named *1x* is excluded too)."""
    skip = ONE_X_CONTAMINATED | set(LevelGBM.META_CAT) | {"id", "label"}
    return [c for c in columns if c not in skip and "1x" not in c.lower() and not c.startswith(("lr_", "lg"))]


class LevelGBMWide(LevelGBM):
    """Healthy-1X ceiling experiment (3 Dec, Gates 0-2): same two-stage healthy-level model as LevelGBM, but the
    LightGBM stage sees EVERY column free of the 1X line (clean_for_1x, ~200) instead of the 25 level references,
    and hum50 is removed from both stages. Outputs lgw_<target> (+ lgwz_h_ord_1x with zscore)."""
    name = "level_gbm_wide"
    DEF_TARGETS = ["h_ord_1x"]

    def _refs(self, t, X):
        return [r for r in super()._refs(t, X) if r not in ONE_X_CONTAMINATED]

    def _frames(self, X, t):
        Z, D, yt = super()._frames(X, t)
        if t != "temperature_c":
            extra = [c for c in clean_for_1x(X.columns) if c not in D.columns]
            D = pd.concat([D, X[extra].astype(float).set_axis(D.index)], axis=1)
        return Z, D, yt

    @staticmethod
    def _rename(R):
        return R.rename(columns={c: ("lgw_" + c[3:] if c.startswith("lg_") else "lgwz_" + c[4:] if c.startswith("lgz_") else c)
                                 for c in R.columns})

    def transform(self, X):
        return self._rename(super().transform(X))

    def fit_transform_train(self, X, y):
        return self._rename(super().fit_transform_train(X, y))


FAMILIES = {cls.name: cls for cls in (MissingIndicators, FrequencyEncoding, TargetEncoding, LevelResidual, LevelGBM,
                                      LevelGBMWide)}


def apply_families(names, X_tr, y_tr, others: list[pd.DataFrame], cat_cols, num_cols, task_type, seed, params=None):
    """Fit families on X_tr; return augmented (X_tr, [others...])."""
    params = params or {}
    add_tr, add_others = [], [[] for _ in others]
    for n in names or []:
        fam = FAMILIES[n](cat_cols, num_cols, task_type, seed, **params.get(n, {}))
        add_tr.append(fam.fit_transform_train(X_tr, y_tr))
        for i, o in enumerate(others):
            add_others[i].append(fam.transform(o))
    X_tr = pd.concat([X_tr, *add_tr], axis=1)
    others = [pd.concat([o, *a], axis=1) for o, a in zip(others, add_others)]
    return X_tr, others

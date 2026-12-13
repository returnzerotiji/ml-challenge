"""Unified model interface.

fit_predict(...) trains on one fold and returns predictions for the
validation rows and any number of extra frames (holdout, test):
  binary     -> P(class 1), shape (n,)
  multiclass -> class probabilities, shape (n, k)
  regression -> values, shape (n,)

Early stopping (GBDTs) monitors the validation fold. This makes fold scores
slightly optimistic; best_iteration is recorded so a fixed-round refit can
be checked against it when a model becomes a final candidate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _lgbm(task, params, n_class, seed, nbr, es, cat_cols, X, y, Xv, yv, extra, weight=None):
    import lightgbm as lgb
    obj = {"binary": "binary", "multiclass": "multiclass", "regression": "regression"}[task]
    p = {"objective": obj, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 20,
         "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
         "verbose": -1, "seed": seed, "n_jobs": 6}
    if task == "multiclass":
        p["num_class"] = n_class
    p.update(params)
    dtr = lgb.Dataset(X, y, weight=weight, categorical_feature=cat_cols or "auto", free_raw_data=False)
    dva = lgb.Dataset(Xv, yv, reference=dtr)
    m = lgb.train(p, dtr, nbr, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(es, verbose=False), lgb.log_evaluation(0)])
    pred = lambda Z: m.predict(Z, num_iteration=m.best_iteration)
    imp = pd.Series(m.feature_importance("gain"), index=X.columns)
    return pred(Xv), [pred(Z) for Z in extra], {"best_iteration": m.best_iteration, "importance": imp}


def _xgb(task, params, n_class, seed, nbr, es, cat_cols, X, y, Xv, yv, extra):
    import xgboost as xgb
    obj = {"binary": "binary:logistic", "multiclass": "multi:softprob", "regression": "reg:squarederror"}[task]
    p = {"objective": obj, "eta": 0.03, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8,
         "min_child_weight": 1, "lambda": 1.0, "tree_method": "hist", "device": "cuda", "seed": seed}
    if task == "multiclass":
        p["num_class"] = n_class
    p.update(params)
    mk = lambda Z, lab=None: xgb.DMatrix(Z, label=lab, enable_categorical=True)
    dtr, dva = mk(X, y), mk(Xv, yv)
    m = xgb.train(p, dtr, nbr, evals=[(dva, "va")], early_stopping_rounds=es, verbose_eval=False)
    rng = (0, m.best_iteration + 1)
    pred = lambda D: m.predict(D, iteration_range=rng)
    imp = pd.Series(m.get_score(importance_type="gain")).reindex(X.columns).fillna(0)
    return pred(dva), [pred(mk(Z)) for Z in extra], {"best_iteration": m.best_iteration, "importance": imp}


def _catboost(task, params, n_class, seed, nbr, es, cat_cols, X, y, Xv, yv, extra):
    from catboost import CatBoostClassifier, CatBoostRegressor, Pool

    def prep(Z):  # catboost needs string categories, no NaN
        Z = Z.copy()
        for c in cat_cols:
            Z[c] = Z[c].astype(str).fillna("__nan__")
        return Z

    p = {"learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3, "random_seed": seed, "iterations": nbr,
         "od_type": "Iter", "od_wait": es, "verbose": 0, "task_type": "GPU", "allow_writing_files": False}
    p.update(params)
    Model = CatBoostRegressor if task == "regression" else CatBoostClassifier
    if task == "multiclass":
        p.setdefault("loss_function", "MultiClass")
    m = Model(**p)
    m.fit(Pool(prep(X), y, cat_features=cat_cols), eval_set=Pool(prep(Xv), yv, cat_features=cat_cols),
          use_best_model=True)

    def pred(Z):
        Z = prep(Z)
        if task == "regression":
            return m.predict(Z)
        pr = m.predict_proba(Z)
        return pr[:, 1] if task == "binary" else pr

    imp = pd.Series(m.get_feature_importance(), index=X.columns)
    return pred(Xv), [pred(Z) for Z in extra], {"best_iteration": m.get_best_iteration(), "importance": imp}


def _sklearn(kind):
    def run(task, params, n_class, seed, nbr, es, cat_cols, X, y, Xv, yv, extra):
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                                      RandomForestClassifier, RandomForestRegressor)
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        num = [c for c in X.columns if c not in cat_cols]
        linear = kind == "linear"
        num_pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                 *( [StandardScaler()] if linear else []))
        cat_pipe = make_pipeline(SimpleImputer(strategy="constant", fill_value="__nan__"),
                                 OneHotEncoder(handle_unknown="ignore", min_frequency=10,
                                               sparse_output=False))
        pre = ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat_cols)])
        if kind == "linear":
            est = Ridge(**{"alpha": 1.0, **params}) if task == "regression" else \
                LogisticRegression(**{"C": 1.0, "max_iter": 2000, **params})
        else:
            base = {"n_estimators": 500, "min_samples_leaf": 2, "n_jobs": 6, "random_state": seed, **params}
            cls = {("rf", True): RandomForestRegressor, ("rf", False): RandomForestClassifier,
                   ("et", True): ExtraTreesRegressor, ("et", False): ExtraTreesClassifier}[(kind, task == "regression")]
            est = cls(**base)
        to_obj = lambda Z: Z.assign(**{c: Z[c].astype(object).where(Z[c].notna(), None) for c in cat_cols})
        m = make_pipeline(pre, est).fit(to_obj(X), y)

        def pred(Z):
            Z = to_obj(Z)
            if task == "regression":
                return m.predict(Z)
            pr = m.predict_proba(Z)
            return pr[:, 1] if task == "binary" else pr

        return pred(Xv), [pred(Z) for Z in extra], {"best_iteration": None, "importance": None}
    return run


def _lgbm_cl(task, params, n_class, seed, nbr, es, cat_cols, X, y, Xv, yv, extra):
    """LightGBM with fold-internal confident learning against label noise (classification only).

    Only the TRAINING fold (X, y) is used to find suspect labels: an inner stratified K-fold gives
    inner-OOF probabilities; per-class thresholds t_c = mean p_c over rows labelled c; a row is flagged
    if the most probable class among {j : p_j >= t_j} differs from its label. At most `cl_cap` of each
    class is flagged (lowest self-confidence first) so hard rare classes are not wiped out.
    cl_mode 'prune' drops flagged rows, 'weight' gives them weight `cl_weight`. Validation and test rows
    are never touched, and validation labels stay as given.
    """
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    if task not in ("binary", "multiclass"):
        raise ValueError("lgbm_cl is for classification")
    p = dict(params)
    k_in, r_in = p.pop("cl_inner_folds", 4), p.pop("cl_inner_rounds", 80)
    cap, mode, w_low = p.pop("cl_cap", 0.15), p.pop("cl_mode", "prune"), p.pop("cl_weight", 0.3)
    k = n_class if task == "multiclass" else 2
    base = {"objective": "multiclass" if task == "multiclass" else "binary", "learning_rate": 0.05,
            "num_leaves": 31, "min_child_samples": 20, "feature_fraction": 0.8, "bagging_fraction": 0.8,
            "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "seed": seed, "n_jobs": 6}
    if task == "multiclass":
        base["num_class"] = n_class
    base.update(p)
    yy = np.asarray(y)
    P = np.zeros((len(X), k))
    for tr, va in StratifiedKFold(k_in, shuffle=True, random_state=seed).split(np.zeros(len(yy)), yy):
        m = lgb.train(base, lgb.Dataset(X.iloc[tr], yy[tr], categorical_feature=cat_cols or "auto"), r_in)
        pv = m.predict(X.iloc[va])
        P[va] = pv if pv.ndim == 2 else np.c_[1 - pv, pv]
    t = np.array([P[yy == c, c].mean() if (yy == c).any() else 1.0 for c in range(k)])
    cand = np.where(P >= t, P, -1.0)
    conf = cand.argmax(1)
    flag = (cand.max(1) >= 0) & (conf != yy)
    self_conf = P[np.arange(len(yy)), yy]
    for c in range(k):                                   # per-class cap, lowest self-confidence first
        idx = np.where(flag & (yy == c))[0]
        lim = int(cap * (yy == c).sum())
        if len(idx) > lim:
            flag[idx[np.argsort(self_conf[idx])[lim:]]] = False
    print(f"    lgbm_cl: flagged {flag.mean():.3%} of {len(yy):,} training rows ({mode})")
    if mode == "prune":
        keep = ~flag
        return _lgbm(task, p, n_class, seed, nbr, es, cat_cols, X.iloc[np.where(keep)[0]],
                     y.iloc[np.where(keep)[0]] if hasattr(y, "iloc") else yy[keep], Xv, yv, extra)
    return _lgbm(task, p, n_class, seed, nbr, es, cat_cols, X, y, Xv, yv, extra,
                 weight=np.where(flag, w_low, 1.0))


_UNL_CACHE: dict = {}


def align_unlabelled(U: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Unlabelled frame with exactly X's columns and X's categorical dtypes (train vocabulary)."""
    Xu = U.reindex(columns=X.columns).copy()
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            Xu[c] = U[c].astype(str).where(U[c].notna()).astype(X[c].dtype)
    return Xu


def pl_accept(Pu: np.ndarray, y_tr: np.ndarray, n_class: int, tau: float, cap_factor: float):
    """Accept unlabelled rows whose top class probability >= tau; per class keep at most
    cap_factor * prior_c * n_unlabelled rows (most confident first), prior_c from the TRAINING fold,
    so no class can flood the training set. Returns (mask, info)."""
    lab, conf = Pu.argmax(1), Pu.max(1)
    prior = np.bincount(y_tr, minlength=n_class) / len(y_tr)
    acc, capped = np.zeros(len(Pu), dtype=bool), []
    for c in range(n_class):
        idx = np.where((lab == c) & (conf >= tau))[0]
        cap = int(cap_factor * prior[c] * len(Pu))
        if len(idx) > cap:
            idx = idx[np.argsort(-conf[idx], kind="stable")[:cap]]
            capped.append(c)
        acc[idx] = True
    return acc, {"capped": capped}


def _lgbm_pl(task, params, n_class, seed, nbr, es, cat_cols, X, y, Xv, yv, extra):
    """LightGBM with FOLD-INTERNAL pseudo-labelling of unlabelled rows (multiclass).

    Teacher: fixed-round LightGBM on the training fold (X, y) only -> scores the unlabelled frame at
    `pl_path`. Accepted rows (pl_accept: confidence >= pl_tau, per-class cap) are appended with their
    pseudo-label at weight `pl_weight`. Student: _lgbm on training fold + pseudo rows, early-stopped on the
    validation fold exactly like the baseline. Validation rows never enter the teacher, so no label leaks.
    """
    import lightgbm as lgb
    from src.utils.core import ROOT
    if task != "multiclass":
        raise ValueError("lgbm_pl is implemented for multiclass")
    p = dict(params)
    path, tau = p.pop("pl_path"), p.pop("pl_tau", 0.7)
    capf, w_pl, r_t = p.pop("pl_cap_factor", 0.5), p.pop("pl_weight", 0.5), p.pop("pl_teacher_rounds", 80)
    if path not in _UNL_CACHE:
        _UNL_CACHE[path] = pd.read_parquet(ROOT / path)
    Xu = align_unlabelled(_UNL_CACHE[path], X)
    base = {"objective": "multiclass", "num_class": n_class, "learning_rate": 0.05, "num_leaves": 31,
            "min_child_samples": 20, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
            "lambda_l2": 1.0, "verbose": -1, "seed": seed, "n_jobs": 6}
    base.update(p)
    yy = np.asarray(y)
    teacher = lgb.train(base, lgb.Dataset(X, yy, categorical_feature=cat_cols or "auto"), r_t)
    Pu = teacher.predict(Xu)
    acc, info = pl_accept(Pu, yy, n_class, tau, capf)
    print(f"    lgbm_pl: accepted {acc.sum():,}/{len(Xu):,} pseudo-labels (tau {tau}, cap {capf}), "
          f"capped classes {info['capped']}")
    Xs = pd.concat([X, Xu[acc]], ignore_index=True)
    ys = np.r_[yy, Pu[acc].argmax(1)]
    ws = np.r_[np.ones(len(X)), np.full(int(acc.sum()), w_pl)]
    return _lgbm(task, p, n_class, seed, nbr, es, cat_cols, Xs, ys, Xv, yv, extra, weight=ws)


MODELS = {"lgbm": _lgbm, "lgbm_cl": _lgbm_cl, "lgbm_pl": _lgbm_pl, "xgb": _xgb, "catboost": _catboost,
          "linear": _sklearn("linear"), "rf": _sklearn("rf"), "et": _sklearn("et")}


def fit_predict(name, task, params, n_class, seed, nbr, es, cat_cols, X, y, Xv, yv, extra):
    if name not in MODELS:
        raise KeyError(f"Unknown model {name}; known {list(MODELS)}")
    return MODELS[name](task, params or {}, n_class, seed, nbr, es, cat_cols, X, y, Xv, yv, extra)

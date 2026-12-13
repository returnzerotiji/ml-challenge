"""Budget guard, keep/kill gate and decision registry, on SYNTHETIC data in a temp root."""
import pytest

from tests.test_pipeline_e2e import cfg_for, tmp_root  # noqa: F401  (fixture re-export)


def test_budget_kills_and_records(tmp_root):  # noqa: F811
    from src.evaluation.decisions import latest_status
    from src.run_cv import REGISTRY, BudgetExceeded, run
    from src.utils.core import read_jsonl
    with pytest.raises(BudgetExceeded, match="projected runtime"):
        run(cfg_for(exp_id="t_slow", model={"name": "lgbm"}, budget={"max_runtime_s": 1e-6}))
    assert latest_status()["t_slow"]["status"] == "KILLED_BUDGET"
    import src.run_cv as rc
    assert not any(r["exp_id"] == "t_slow" for r in read_jsonl(rc.REGISTRY))  # nothing registered
    r = run(cfg_for(exp_id="t_ok", model={"name": "lgbm"}, budget={"max_runtime_s": 600, "max_rss_mb": 1e6}))
    assert r["oof_score"] > 0.7


def test_gate_verdicts_and_report(tmp_root):  # noqa: F811
    from src.evaluation.decisions import latest_status, record_decision
    from src.evaluation.gate import gate
    from src.evaluation.report import write
    from src.run_cv import run
    run(cfg_for(exp_id="t_inc", model={"name": "linear"}, validation={"holdout_frac": 0.0}))
    run(cfg_for(exp_id="t_cand", model={"name": "lgbm"}, validation={"holdout_frac": 0.0}))
    # a bar nobody can clear -> KILLED, recorded
    out = gate("t_cand", "t_inc", min_delta=1.0, record=True, reason="test")
    assert out["verdict"] == "KILLED" and not out["checks"]["oof_delta"]
    assert latest_status()["t_cand"]["status"] == "KILLED"
    # self-comparison: zero delta can never be KEPT with a positive bar
    assert gate("t_inc", "t_inc", min_delta=1e-9)["verdict"] == "KILLED"
    # direction: deltas are oriented so positive = candidate better
    o2 = gate("t_inc", "t_cand", min_delta=-1.0, min_folds=0, min_boot_p=0.0)
    assert o2["verdict"] == "KEPT" and abs(o2["oof_delta"] + out["oof_delta"]) < 1e-12
    with pytest.raises(ValueError):
        record_decision("x", "MAYBE", "r")
    write("round1")
    text = (tmp_root / "research/BEST_RESULTS_round1.md").read_text(encoding="utf-8")
    assert "KILLED" in text


def test_gate_refuses_different_folds(tmp_root):  # noqa: F811
    from src.evaluation.gate import gate
    from src.run_cv import run
    run(cfg_for(exp_id="t_a", model={"name": "lgbm"}, validation={"holdout_frac": 0.0}))
    run(cfg_for(exp_id="t_b", model={"name": "lgbm"}, validation={"holdout_frac": 0.0, "n_splits": 4}))
    with pytest.raises(SystemExit, match="different folds"):
        gate("t_a", "t_b", min_delta=0.0)


def test_to_unix_resolution_independent():
    """Regression: pandas parses date strings as datetime64[us]; `astype(int64) // 10**9` was 1000x off."""
    import pandas as pd
    from src.features.r2_ships import to_unix
    s = pd.Series(["2026-07-01", "2025-08-06"])
    want = [1782864000, 1754438400]
    assert to_unix(s).tolist() == want
    for unit in ("datetime64[ns]", "datetime64[us]", "datetime64[s]"):
        assert to_unix(pd.to_datetime(s).astype(unit)).tolist() == want


def test_lgbm_cl_fold_internal(tmp_root):  # noqa: F811
    """Confident-learning model trains on synthetic data in both modes (uses only the training fold)."""
    from src.run_cv import run
    for mode in ("prune", "weight"):
        r = run(cfg_for(exp_id=f"t_cl_{mode}", validation={"holdout_frac": 0.0},
                        model={"name": "lgbm_cl", "params": {"cl_inner_rounds": 20, "cl_mode": mode}}))
        assert r["oof_score"] > 0.7


def test_pl_accept_threshold_and_cap():
    """Pseudo-label acceptance: confidence threshold + per-class cap from the training-fold prior."""
    import numpy as np
    import pandas as pd
    from src.models.zoo import align_unlabelled, pl_accept
    rng = np.random.default_rng(0)
    Pu = rng.dirichlet(np.ones(3) * 0.3, size=1000)
    y_tr = np.r_[np.zeros(80), np.ones(10), np.full(10, 2)].astype(int)   # prior 0.8 / 0.1 / 0.1
    acc, info = pl_accept(Pu, y_tr, 3, tau=0.6, cap_factor=0.5)
    lab = Pu.argmax(1)
    assert (Pu[acc].max(1) >= 0.6).all()
    for c, prior in enumerate((0.8, 0.1, 0.1)):
        assert (acc & (lab == c)).sum() <= int(0.5 * prior * 1000)
    assert set(info["capped"]) <= {0, 1, 2} and 1 in info["capped"]
    X = pd.DataFrame({"a": [1.0, 2.0], "c": pd.Categorical(["x", "y"])})
    U = pd.DataFrame({"c": ["y", "z"], "a": [3.0, 4.0], "extra": [0, 0]})
    Xu = align_unlabelled(U, X)
    assert list(Xu.columns) == ["a", "c"] and Xu.c.dtype == X.c.dtype and Xu.c.isna().tolist() == [False, True]


def test_em_prior_recovers_label_shift():
    """EM (Saerens et al.) recovers a known target prior when the label-shift assumption holds."""
    import numpy as np
    from src.ensemble.shiftweights import em_prior
    rng = np.random.default_rng(1)
    mu = np.array([-2.0, 0.0, 2.0])
    pi_s, pi_t = np.array([0.6, 0.3, 0.1]), np.array([0.1, 0.3, 0.6])
    yt = rng.choice(3, size=20000, p=pi_t)
    x = rng.normal(mu[yt], 1.0)
    lik = np.exp(-0.5 * (x[:, None] - mu[None, :]) ** 2)
    P = lik * pi_s
    P /= P.sum(1, keepdims=True)                       # exact source-calibrated posteriors
    est, _ = em_prior(P, pi_s)
    assert np.abs(est - pi_t).max() < 0.02


def test_seqnet_ignores_padding():
    """Strided sequence net: output is invariant to whatever sits in padded (masked) positions."""
    import numpy as np
    import torch
    from src.models.r2_seqnet import make_model
    torch.manual_seed(0)
    m = make_model(5, 3, 18, width=16).eval()
    x = torch.randn(4, 64, 5)
    lens = torch.tensor([64, 40, 17, 3])
    mask = (torch.arange(64)[None, :] < lens[:, None]).float()
    s = torch.randn(4, 3)
    x2 = x.clone()
    x2[mask == 0] = 1e3 * torch.randn(int((mask == 0).sum()), 5)
    with torch.no_grad():
        a, b = m(x, mask, s), m(x2, mask, s)
    assert a.shape == (4, 18) and np.allclose(a.numpy(), b.numpy(), atol=1e-5)


def test_fast_f1_matches_sklearn():
    import numpy as np
    from sklearn.metrics import f1_score
    from src.ensemble.nested_blend_cw import fast_f1
    rng = np.random.default_rng(3)
    y = np.r_[np.arange(18), rng.integers(0, 18, 3000)]
    p = np.where(rng.random(len(y)) < 0.4, y, rng.integers(0, 18, len(y)))
    assert abs(fast_f1(y, p, 18) - f1_score(y, p, average="macro")) < 1e-12


def test_simplex_grid():
    import numpy as np
    from src.ensemble.nested_blend_cw import ALPHAS, simplex
    two = simplex(2)
    assert [b for _, b in two] == list(ALPHAS) and all(abs(a + b - 1) < 1e-12 for a, b in two)
    three = simplex(3)
    assert len(three) == 66 and all(abs(sum(t) - 1) < 1e-9 for t in three) and len(set(three)) == 66
    assert min(min(t) for t in three) >= 0


def test_fit_w_fast_identical_to_fit_w():
    """The vectorised fitter must reproduce fit_w exactly (weights and score) so gates stay comparable."""
    import numpy as np
    from src.ensemble.nested_blend_cw import fit_w, fit_w_fast
    rng = np.random.default_rng(5)
    for K, n in ((6, 1500), (18, 4000)):
        y = np.r_[np.arange(K), rng.integers(0, K, n)]
        P = rng.dirichlet(np.ones(K) * 0.7, size=len(y))
        P[np.arange(len(y)), y] += rng.random(len(y)) * 0.3
        P /= P.sum(1, keepdims=True)
        w1, s1 = fit_w(P, y, K)
        w2, s2 = fit_w_fast(P, y, K)
        assert np.array_equal(w1, w2) and s1 == s2

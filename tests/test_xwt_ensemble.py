"""Cross-worktree ensemble pieces on synthetic data (no data files needed)."""
import numpy as np
import pandas as pd

from research.modelling.xwt_ensemble import DESIGNS, _task, em_weights, evidence_apply, gate_ok, reliability
from research.modelling.xwt_submit import adjacency, smooth


def test_gate_sub6_requires_damping_and_share_bounds():
    ok = dict(score=0.3774, ref_score=0.3698, better4=4, max_share=15.1, research=13.5, unlicensed=1.9, damp=0.9)
    assert gate_ok("sub6", **ok)
    for k, v in (("score", 0.3698), ("better4", 3), ("max_share", 17.1), ("research", 9.9), ("research", 14.6),
                 ("unlicensed", 3.01), ("damp", 1.0)):
        assert not gate_ok("sub6", **dict(ok, **{k: v})), k
    assert gate_ok("xwt", 0.3715, 0.3698, 4, 17.0, 15.0, 9.0) and not gate_ok("xwt", 0.3714, 0.3698, 5, 10, 10, 1)


def test_damping_shrinks_class_weights_toward_one(monkeypatch):
    """_task with damp d returns w ** d of the undamped fit for the same (fixed) member weights."""
    import research.modelling.xwt_ensemble as X
    rng = np.random.default_rng(0)
    n, k = 600, 18
    y = rng.integers(0, k, n)
    P = np.exp(rng.normal(size=(n, k)) + 1.2 * np.eye(k)[y])
    P /= P.sum(1, keepdims=True)
    fake = {"y": y, "fold": np.arange(n) % 5, "ix": {"identity_swap": 7, "mpa_fishing": 9}, "m__oof": P}
    monkeypatch.setattr(X, "_data", lambda: fake)
    monkeypatch.setitem(DESIGNS, "t_full", dict(fam=[["m"]], fixed=(1.0,), rules=False))
    monkeypatch.setitem(DESIGNS, "t_damp", dict(fam=[["m"]], fixed=(1.0,), rules=False, damp=0.5))
    _, _, (s1, _, w1) = _task(("t_full", 0, 0, 1))
    _, _, (s2, _, w2) = _task(("t_damp", 0, 0, 1))
    assert np.allclose(w2, w1 ** 0.5) and np.all(np.abs(np.log(w2)) <= np.abs(np.log(w1)) + 1e-12)
    assert np.any(w1 != 1.0)                       # the fit moved some multipliers, so the check above is not vacuous


def _members(seed=0, n=2000, k=5):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    out = []
    for strength in (2.0, 0.0, 0.8):            # informative, pure noise, weakly informative
        logits = rng.normal(size=(n, k)) + strength * np.eye(k)[y]
        p = np.exp(logits)
        out.append(p / p.sum(1, keepdims=True))
    return out, y


def _loglik(Fs, y, w):
    return float(np.log(sum(wj * f[np.arange(len(y)), y] for wj, f in zip(w, Fs))).mean())


def test_em_weights_maximise_the_pooled_loglik():
    Fs, y = _members()
    w = np.array(em_weights(Fs, y))
    assert np.all(w >= 0) and abs(w.sum() - 1) < 1e-12
    best = _loglik(Fs, y, w)
    rng = np.random.default_rng(1)
    for v in list(np.eye(3)) + list(rng.dirichlet(np.ones(3), 300)):
        assert _loglik(Fs, y, v) <= best + 1e-9
    assert w[0] > w[2] > w[1]                     # the informative member dominates, noise gets the least
    assert em_weights(Fs, y) == em_weights(Fs, y)  # deterministic


def test_evidence_apply_follows_the_rule_definition():
    rng = np.random.default_rng(0)
    Q = rng.random((40, 18))
    Q /= Q.sum(1, keepdims=True)
    ix = {"identity_swap": 7, "mpa_fishing": 9}
    m_id, m_mpa = np.zeros(40, bool), np.zeros(40, bool)
    m_id[:3], m_mpa[3:6] = True, True
    rel = {"identity_swap": 0.9, "mpa_fishing": 0.8}
    out = evidence_apply(Q, {"identity_swap": m_id, "mpa_fishing": m_mpa}, rel, ix)
    assert np.allclose(out.sum(1), 1)
    assert np.allclose(out[:3, 7], 0.9) and np.allclose(out[3:6, 9], 0.8)
    rest = Q[3:6].copy()
    rest[:, 7] = 1e-4                             # identity floor applies before the mpa rule
    rest[:, 9] = 0
    rest /= rest.sum(1, keepdims=True)
    assert np.allclose(np.delete(out[3:6], 9, 1), 0.2 * np.delete(rest, 9, 1))
    free = ~(m_id | m_mpa)                        # uncovered rows: identity floored at 1e-4, then renormalised
    q = Q[free].copy()
    q[:, 7] = 1e-4
    assert np.allclose(out[free], q / q.sum(1, keepdims=True))
    assert np.allclose(Q.sum(1), 1)               # input untouched


def test_reliability_is_beta11_smoothed():
    y = np.array([3, 3, 1, 3, 0])
    m = np.array([True, True, True, False, False])
    assert reliability(m, y, 3) == (2 + 1) / (3 + 2)


def test_partner_smoothing_uses_same_fold_partners_only():
    ids = np.array(["a", "b", "c", "d"])
    pairs = pd.DataFrame({"a": ["a", "a", "c"], "b": ["b", "c", "d"]})
    fold = np.array([0, 0, 1, 1])
    A = adjacency(ids, pairs, fold)
    assert A.nnz == 4 and A[0, 1] == 1 and A[0, 2] == 0 and A[2, 3] == 1
    P = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    S = smooth(P, adjacency(ids, pairs), 0.5)       # without folds: a has partners b and c
    assert np.allclose(S[0], 0.5 * P[0] + 0.5 * (P[1] + P[2]) / 2)
    assert np.allclose(S[1], 0.5 * P[1] + 0.5 * P[0])

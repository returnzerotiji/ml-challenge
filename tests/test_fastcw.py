import numpy as np

from src.ensemble.fastcw import fit_w_fast
from src.ensemble.nested_blend_cw import fit_w


def _data(seed, n=3000, k=7, ties=False):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    logits = rng.normal(size=(n, k)) + 1.5 * np.eye(k)[y] * rng.random((n, 1))
    P = np.exp(logits)
    P /= P.sum(1, keepdims=True)
    if ties:  # coarse values force exact ties between classes
        P = np.round(P, 1) + 1e-3
    return P, y, k


def test_fit_w_fast_is_bit_identical_to_fit_w():
    for seed in range(4):
        for ties in (False, True):
            P, y, k = _data(seed, ties=ties)
            w_ref, s_ref = fit_w(P, y, k)
            w_new, s_new = fit_w_fast(P, y, k)
            assert np.array_equal(w_ref, w_new)
            assert s_ref == s_new

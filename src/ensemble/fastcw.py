"""Exact, fast drop-in for `src.ensemble.nested_blend_cw.fit_w` (per-class multipliers for macro-F1).

`fit_w` re-scores the full matrix `(P * w2).argmax(1)` for every (class, grid value). Changing one multiplier w_c
only decides, per row, between class c and the best OTHER class a (first argmax among j != c), and because the grid
is increasing the decision flips to c at most once along the grid. So per class we compute the other classes'
max / first argmax once, the grid index at which each row flips (from the same float products and the same
tie rule as numpy's argmax), and every candidate confusion matrix by cumulative integer counts. Each candidate's
F1 is then computed with the same float formula as `fast_f1`, so the accepted weights and the score are
bit-identical to `fit_w` (pinned by tests/test_fastcw.py).
"""
from __future__ import annotations

import numpy as np

from src.ensemble.classweights import GRID
from src.ensemble.nested_blend_cw import fast_f1


def _f1_from_cm(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean())


def fit_w_fast(P: np.ndarray, y: np.ndarray, K: int, n_pass: int = 3, grid: np.ndarray = GRID):
    """Same coordinate ascent as nested_blend_cw.fit_w (same grid, order, tolerance) -> (weights, in-sample F1)."""
    assert np.all(np.diff(grid) > 0), "grid must be increasing"
    w = np.ones(K)
    S = P * w
    best = fast_f1(y, S.argmax(1), K)
    G, N = len(grid), len(y)
    rows = np.arange(N)
    for _ in range(n_pass):
        improved = False
        for c in range(K):
            So = S.copy()
            So[:, c] = -np.inf
            a = So.argmax(1)
            m = So[rows, a]
            V = P[:, c][:, None] * grid[None, :]                      # identical products to (P * w2)[:, c]
            take = (V > m[:, None]) | ((V == m[:, None]) & (c < a)[:, None])
            flip = G - take.sum(1)                                     # first grid index predicting c (G = never)
            cm0 = np.bincount(y * K + a, minlength=K * K).reshape(K, K)
            f = flip < G
            moved = np.bincount((flip[f] * K + y[f]) * K + a[f], minlength=G * K * K).reshape(G, K, K).cumsum(0)
            for gi in range(G):
                cm = cm0 - moved[gi]
                cm[:, c] += moved[gi].sum(1)
                s = _f1_from_cm(cm)
                if s > best + 1e-9:
                    best, improved = s, True
                    w = w.copy()
                    w[c] = grid[gi]
            S[:, c] = P[:, c] * w[c]
        if not improved:
            break
    return w, best

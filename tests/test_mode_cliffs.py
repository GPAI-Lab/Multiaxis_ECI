"""detect_modes (4_diagnostics/diagnose_chains.py): the logp cliff that separates two basins is read
between a mode's own chains, so chains of another solution sitting in between cannot bridge it."""
from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from multiaxis_eci.scripts import load

dc = load("4_diagnostics/diagnose_chains.py")


def _post(loadings):
    """A posterior whose chain-mean loadings are `loadings` (chain, bench, K), one draw."""
    A = np.asarray(loadings)[:, None]                     # (chain, draw, bench, K)
    return xr.Dataset({"A": (("chain", "draw", "bench", "latent"), A)})


def _solutions(rng, n_bench=30, K=3):
    x = rng.normal(size=(n_bench, K))
    y = rng.normal(size=(n_bench, K))                     # another axis solution

    def near(m):                                          # same solution, sampling noise
        return m + 0.02 * rng.normal(size=m.shape)
    return x, y, near


def test_other_solutions_do_not_bridge_a_cliff():
    x, y, near = _solutions(np.random.default_rng(0))
    # solution x at 0 and -10, solution y at -25 and -40, solution x again at -55: every step
    # of the sorted logps is under BASIN_NATS, so the global basins see one continuum.
    post = _post([near(x), near(x), near(y), near(y), near(x)])
    logp = np.array([0.0, -10.0, -25.0, -40.0, -55.0])
    modes = dc.detect_modes(post, logp)
    assert [m["chains"] for m in modes] == [[0, 1], [2, 3], [4]]


def test_a_ladder_of_one_solution_stays_one_mode():
    x, _, near = _solutions(np.random.default_rng(1))
    post = _post([near(x) for _ in range(5)])
    logp = np.array([0.0, -15.0, -30.0, -45.0, -60.0])   # steps under BASIN_NATS
    assert [m["chains"] for m in dc.detect_modes(post, logp)] == [[0, 1, 2, 3, 4]]


def test_a_gap_within_the_chains_noise_is_not_a_cliff():
    x, _, near = _solutions(np.random.default_rng(3))
    post = _post([near(x), near(x)])
    logp = np.array([0.0, -25.0])                          # over BASIN_NATS
    noisy = dc.detect_modes(post, logp, logp_se=np.array([10.0, 10.0]))   # 3 sd = 42 nats
    assert [m["chains"] for m in noisy] == [[0, 1]]
    precise = dc.detect_modes(post, logp, logp_se=np.array([2.0, 2.0]))   # 3 sd = 8.5 nats
    assert [m["chains"] for m in precise] == [[0], [1]]


def test_without_logp_the_split_is_loadings_only():
    x, y, near = _solutions(np.random.default_rng(2))
    post = _post([near(x), near(y), near(x)])
    assert sorted(m["chains"] for m in dc.detect_modes(post, None)) == [[0, 2], [1]]


def test_axes_are_matched_by_the_best_permutation():
    """Axis 1 of the reference resembles both axes of the other chain; taking its best partner
    first left axis 2 with the wrong one, and the score read as another solution."""
    rng = np.random.default_rng(0)
    a, b, e = rng.normal(size=(3, 400))
    ref = np.column_stack([a + b, b])
    other = np.column_stack([a + 0.8 * b, b + 0.02 * a + 0.02 * e])
    corr = np.abs(np.corrcoef(ref.T, other.T)[:2, 2:])
    best = max(min(corr[0, i], corr[1, 1 - i]) for i in (0, 1))
    assert dc._match_corr(ref, other) == pytest.approx(best)
    swapped = -other[:, ::-1]
    assert dc._match_corr(ref, swapped) == pytest.approx(best)
    assert dc._match_corr(ref[:, ::-1], other) == pytest.approx(best)

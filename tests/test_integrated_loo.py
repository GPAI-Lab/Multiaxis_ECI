"""The integrated predictive of one latent block matches exact integration on a grid."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit, logsumexp
from scipy.stats import norm

from multiaxis_eci.scripts import load

_il = load("4_diagnostics/integrated_loo.py")


@pytest.mark.parametrize("beta", [None, 1.0, 5.0], ids=["linear", "semicomp", "noncomp"])
def test_block_predictive_matches_grid_integration(beta):
    """A 2-D block with six Beta-binomial scores and a Gaussian prior: the Laplace cavity
    predictive of each score is close to the exact leave-one-out integral over the block, on the
    linear link and on the softmin links (Gauss-Newton Laplace, linearized cavity)."""
    f = {"beta": None if beta is None else np.array([beta]), "offset": np.array([[0.1, -0.1]])}
    rng = np.random.default_rng(0)
    J, K = 6, 2
    A = np.abs(rng.normal(1.0, 0.4, size=(J, K)))
    D = rng.normal(0.0, 0.5, size=J)
    off = rng.normal(0.0, 0.1, size=(J, K))
    n_items = np.full(J, 40.0)
    truth = np.array([0.6, -0.3])
    eta_true = _il.eta_jac(f, A[None], (truth + off)[None], D[None])[0][0]
    c = np.full(J, 0.1)
    phi = np.full(J, 30.0)
    mu = c + (1 - c) / (1 + np.exp(-eta_true))
    k = rng.binomial(40, mu).astype(float)
    y = np.clip(k / 40, 0.005, 0.995)
    m0, p0 = np.array([0.2, 0.0]), np.array([1.5, 0.8])
    args = (c, phi, n_items, k, y)

    approx = _il.block_predictive(f, A[None], off[None], D[None], tuple(a[None] for a in args),
                                  m0[None], p0[None], truth[None])[0]

    g = np.linspace(-4, 4, 401)
    X, Y = np.meshgrid(g, g, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], 1)                             # (G, 2)
    log_prior = norm.logpdf(pts, m0, 1 / np.sqrt(p0)).sum(1)
    G = len(pts)
    fg = {"beta": None if beta is None else np.full(G, beta), "offset": np.repeat(f["offset"], G, 0)}
    eta = _il.eta_jac(fg, np.broadcast_to(A, (G, J, K)), pts[:, None, :] + off[None],
                      np.broadcast_to(D, (G, J)))[0]
    ll = _il.obs_loglik(eta, *args)                                       # (G, J)
    tot = log_prior + ll.sum(1)
    exact = np.array([logsumexp(tot) - logsumexp(tot - ll[:, i]) for i in range(J)])
    print(np.abs(approx - exact).max())
    # The softmin links are scored by importance sampling (integrated_loo.IS_DRAWS): Monte Carlo
    # error on one posterior draw, about 0.05 nats at most here.
    np.testing.assert_allclose(approx, exact, atol=0.05 if beta is None else 0.08)


@pytest.mark.parametrize("n_scores", [6, 2], ids=["well-measured", "thin"])
def test_block_predictive_skew_prior_and_ceiling_match_grid(n_scores):
    """The skew-normal block (the K-axis default since 2026-10-20) and a --ceiling-noise ceiling:
    the Laplace cavity predictive, with the skew-normal prior's exact gradient and curvature,
    stays close to the exact leave-one-out integral, on a block pinned by its scores and on a
    thin one whose posterior is mostly its skewed prior."""
    from scipy.stats import skewnorm
    f = {"beta": None, "offset": np.array([[0.0, 0.0]])}
    rng = np.random.default_rng(1)
    J, K = n_scores, 2
    A = np.abs(rng.normal(1.0, 0.4, size=(J, K)))
    D = rng.normal(0.0, 0.5, size=J)
    off = np.zeros((J, K))
    n_items = np.full(J, 40.0)
    truth = np.array([0.5, -0.4])
    c, d, phi = np.full(J, 0.1), np.full(J, 0.9), np.full(J, 30.0)
    eta_true = (A * (truth + off)).sum(1) - D
    k = rng.binomial(40, c + (d - c) / (1 + np.exp(-eta_true))).astype(float)
    y = np.clip(k / 40, 0.005, 0.995)
    alpha = np.array([-6.0, 1.5])
    xi, omega = _il.skew_params(alpha)
    args = (c, phi, n_items, k, y, d)
    approx = _il.block_predictive(f, A[None], off[None], D[None], tuple(a[None] for a in args),
                                  np.zeros((1, K)), np.zeros((1, K)), truth[None],
                                  skew=(xi[None], omega[None], alpha[None]))[0]
    g = np.linspace(-5, 4, 451)
    X, Y = np.meshgrid(g, g, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    log_prior = sum(skewnorm.logpdf(pts[:, i], alpha[i], loc=xi[i], scale=omega[i]) for i in range(K))
    eta = pts @ A.T - D
    ll = _il.obs_loglik(eta, *args)
    tot = log_prior + ll.sum(1)
    exact = np.array([logsumexp(tot) - logsumexp(tot - ll[:, i]) for i in range(J)])
    print(np.abs(approx - exact).max())
    # Scored by importance sampling on the Laplace fit (a pure Laplace cavity missed by up to
    # 0.11 nats here): unbiased to about 0.01 over IS seeds, up to 0.07 on one posterior draw
    # at IS_DRAWS = 1024, the same Monte Carlo error as the softmin links.
    np.testing.assert_allclose(approx, exact, atol=0.08)


def test_trace_lineage_reads_the_frozen_map_and_checks_the_chains(tmp_path):
    """A model rebuilt from a trace reads the lineage map frozen beside it at fit time, and a map
    whose chains are not the trace's raises instead of re-indexing the lineage draws."""
    import json
    from types import SimpleNamespace

    import pandas as pd

    from multiaxis_eci.lineage import FITTED_MAP_NAME, LINEAGE_MAP, trace_lineage_structure
    lm = pd.read_csv(LINEAGE_MAP)
    mlookup = pd.DataFrame({"model": lm["raw_string"].drop_duplicates().tolist()})
    full = trace_lineage_structure(mlookup, tmp_path / "trace_mirt_k4_x.nc")
    post = SimpleNamespace(attrs={"mirt_lineage_chains": json.dumps(list(full.chain_names))})
    assert trace_lineage_structure(mlookup, tmp_path / "trace_mirt_k4_x.nc", post).n_chains == full.n_chains
    # the fit's frozen map lacks one chain: it is read, and the trace's chain list rejects it
    drop = full.chain_names[-1]
    lm[lm["chain"] != drop].to_csv(tmp_path / FITTED_MAP_NAME, index=False)
    assert trace_lineage_structure(mlookup, tmp_path / "trace_mirt_k4_x.nc").n_chains == full.n_chains - 1
    with pytest.raises(ValueError, match="changed after the fit"):
        trace_lineage_structure(mlookup, tmp_path / "trace_mirt_k4_x.nc", post)


@pytest.mark.parametrize("n_scores,child", [(6, False), (2, False), (3, True)],
                         ids=["well-measured", "thin", "founder-with-child"])
def test_block_predictive_general_prior_matches_grid(n_scores, child):
    """The higher-order prior (`--theta-general`): theta = lambda g + sqrt(1 - lambda^2) s, s
    skew-normal, integrated as the block (s, g) seen through theta = M x (integrated_loo
    `_general_blocks`), against the exact integral over theta on a grid, whose prior density is
    the integral over g; with a child's correlated Gaussian step factor for a chain founder."""
    from scipy.stats import multivariate_normal, skewnorm
    f = {"beta": None, "offset": np.array([[0.0, 0.0]])}
    rng = np.random.default_rng(2)
    J, K = n_scores, 2
    A = np.abs(rng.normal(1.0, 0.4, size=(J, K)))
    D = rng.normal(0.0, 0.5, size=J)
    off = rng.normal(0.0, 0.1, size=(J, K))
    n_items = np.full(J, 40.0)
    truth = np.array([0.5, 0.1])
    c, d, phi = np.full(J, 0.1), np.full(J, 0.95), np.full(J, 30.0)
    eta_true = (A * (truth + off)).sum(1) - D
    k = rng.binomial(40, c + (d - c) / (1 + np.exp(-eta_true))).astype(float)
    y = np.clip(k / 40, 0.005, 0.995)
    alpha, lam = np.array([-5.0, 2.0]), np.array([0.7, 0.5])
    xi, omega = _il.skew_params(alpha)
    cc = np.sqrt(1 - lam ** 2)
    M = np.concatenate([np.diag(cc), lam[:, None]], 1)                  # (K, K+1)
    R = np.outer(lam, lam) + np.diag(1 - lam ** 2)
    Q = np.linalg.inv(np.diag([0.6, 0.4]) @ R @ np.diag([0.6, 0.4]))    # a child's step precision
    mu_ch = np.array([0.9, 0.6])
    P0 = (M.T @ Q @ M) if child else np.zeros((K + 1, K + 1))
    h = (M.T @ Q @ mu_ch) if child else np.zeros(K + 1)
    skew_x = (np.r_[xi, 0.0][None], np.r_[omega, 1.0][None], np.r_[alpha, 0.0][None])
    D_eff = D - (A * off).sum(1)
    approx = _il.block_predictive(f, (A @ M)[None], np.zeros((1, J, K + 1)), D_eff[None],
                                  tuple(a[None] for a in (c, phi, n_items, k, y, d)), None,
                                  (P0[None], h[None]), np.r_[truth / cc, 0.0][None],
                                  skew=skew_x, iters=25)[0]
    g = np.linspace(-5, 4, 301)
    X, Y = np.meshgrid(g, g, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    gq, wq = np.polynomial.hermite_e.hermegauss(80)
    lw = np.log(wq / np.sqrt(2 * np.pi))
    dens = sum(skewnorm.logpdf((pts[:, i, None] - lam[i] * gq) / cc[i], alpha[i], loc=xi[i],
                               scale=omega[i]) - np.log(cc[i]) for i in range(K))
    log_prior = logsumexp(dens + lw, axis=1)
    if child:
        log_prior = log_prior + multivariate_normal(mu_ch, np.linalg.inv(Q)).logpdf(pts)
    eta = np.einsum("gjk,jk->gj", pts[:, None, :] + off[None], A) - D
    ll = _il.obs_loglik(eta, c, phi, n_items, k, y, d)
    tot = log_prior + ll.sum(1)
    exact = np.array([logsumexp(tot) - logsumexp(tot - ll[:, i]) for i in range(J)])
    print(np.abs(approx - exact).max())
    np.testing.assert_allclose(approx, exact, atol=0.08)


def _toy_lineage_fit(general: bool, rng, general_sums: bool = False):
    """A K=2 Brownian-lineage MIRT on seven test-takers: chain c0 founder -> n1 -> n2, chain c1
    founder -> n4, and two models outside the chains, every one scored on three benchmarks.
    Returns the PyMC model, the data and the lineage structure."""
    import pandas as pd

    from multiaxis_eci.data import ECIData
    from multiaxis_eci.lineage import LineageStructure
    from multiaxis_eci.models.mirt import build_mirt_model
    n_models, n_bench = 7, 3
    model_idx = np.repeat(np.arange(n_models), n_bench)
    bench_idx = np.tile(np.arange(n_bench), n_models)
    n = len(model_idx)
    data = ECIData(
        scores=rng.uniform(0.1, 0.9, n), zero_score_mask=np.zeros(n, bool), model_idx=model_idx,
        bench_idx=bench_idx,
        mlookup=pd.DataFrame({"model": [f"m{i}" for i in range(n_models)],
                              "model_idx": np.arange(1, n_models + 1)}),
        blookup=pd.DataFrame({"benchmark": [f"b{j}" for j in range(n_bench)],
                              "benchmark_idx": np.arange(1, n_bench + 1)}),
        n_models=n_models, n_benchmarks=n_bench, n_obs=n, zero_diag_threshold=0.01,
        n_obs_per_model=np.full(n_models, n_bench), is_low_obs=np.zeros(n_models, bool),
        excluded_benchmarks=set(), is_human=np.zeros(n_models, bool), bench_category=None,
        is_sota=np.zeros(n_models, bool))
    lin = LineageStructure(
        row_idx=np.arange(5), node_idx=np.arange(5), offset_group=np.arange(5),
        B=np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1]], float),
        C=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [0, 0, 1]], float),
        delta_dt=np.array([0.5, 1.2, 0.8]), delta_chain=np.array([0, 0, 1]),
        founder_date=np.array(["2024-01-01", "2024-06-01"], dtype="datetime64[D]"),
        n_chains=2, n_nodes=5, n_deltas=3, n_groups=5, chain_names=["c0", "c1"])
    model = build_mirt_model(data, 2, lineage=lin, lineage_bm=True, theta_skew=True,
                             theta_general=general, general_sums=general_sums,
                             **({"loading_prior": "bifactor"} if general_sums else {}))
    return model, data, lin


@pytest.mark.parametrize("general, general_sums", [(False, False), (True, False), (False, True)],
                         ids=["skew-normal", "higher-order", "general-sums"])
def test_block_priors_match_the_model(general, general_sums):
    """Each block's conditional prior in `block_priors` is the PyMC model's own: moving a block
    while every other parameter stays put (the release levels of its parent and children
    included) changes the model's prior log-density exactly as the block's Gaussian and
    skew-normal factors say, and changes the abilities of the block's scores only. Under the
    skew-normal block a chain founder has no incoming step (it took a spurious one from the last
    node of the map until 2026-10-26, which this test would have caught). Under --general-sums
    the blocks are moved in their (g, z) coordinates, and the numpy likelihood, read through
    A T, is the model's own."""
    rng = np.random.default_rng(3)
    model, data, lin = _toy_lineage_fit(general, rng, general_sums)
    point = {k: v + rng.normal(0, 0.7, np.shape(v)) for k, v in model.initial_point().items()}
    if "theta_skew_alpha" in point:
        point["theta_skew_alpha"] = np.array([-4.0, 2.5])
    names = ["A", "theta", "D", "phi_b", "theta_skew_alpha", "lin_base", "lin_delta_z",
             "lin_drift", "lin_spread"] + (["theta_general_lambda"] if general else []) \
        + (["theta_dev_sd"] if general_sums else [])
    # the variables as functions of the point (left as random variables they would be drawn)
    evaluate = model.compile_fn(model.replace_rvs_by_values([model[v] for v in names]),
                                inputs=model.value_vars, on_unused_input="ignore")
    logp_all = model.compile_logp()
    logp_obs = model.compile_logp(vars=model.observed_RVs)

    def values(pt):
        return dict(zip(names, evaluate(pt)))

    def prior_logp(pt):
        return float(logp_all(pt) - logp_obs(pt))

    v0 = values(point)
    f = _il.assemble_fit(lambda v: None if v not in v0 else np.asarray(v0[v])[None], 1, data,
                         lin, np.array([], dtype=int), None, None, general=general,
                         general_sums=general_sums)
    np.testing.assert_allclose(_il.conditional_loglik(f).sum(), logp_obs(point), atol=1e-6)
    parent, d_in, children = _il.lineage_graph(lin)
    lam = v0["theta_general_lambda"] if general else np.zeros(2)
    L = np.linalg.cholesky(np.outer(lam, lam) + np.diag(1 - lam ** 2))
    spread = v0["lin_spread"]
    # rows of the exchangeable block: the models outside the chains, then the chain founders
    rest = np.setdiff1d(np.arange(data.n_models), lin.row_idx)

    def raw_step(col, d_psi):
        """the change of lin_delta_z's row col that moves its step by d_psi"""
        return np.linalg.solve(L, d_psi / (spread * np.sqrt(lin.delta_dt[col])))

    blocks = list(_il.block_priors(f))
    assert len(blocks) == lin.n_nodes + rest.size
    # every score sits in exactly one block
    np.testing.assert_array_equal(np.sort(np.concatenate([b["obs"] for b in blocks])),
                                  np.arange(data.n_obs))
    for blk in blocks:
        rows = np.unique(data.model_idx[blk["obs"]])
        u = rng.normal(0, 0.3, blk["x0"].shape[1])
        pt = {k: np.array(v, copy=True) for k, v in point.items()}
        # the model coordinates of the block, and the children's steps that keep them in place
        if blk["M"] is None and rows[0] in lin.row_idx and parent[lin.node_idx[rows[0]]] >= 0:
            n = lin.node_idx[rows[0]]
            d_theta = u
            pt["lin_delta_z"][d_in[n]] += raw_step(d_in[n], u)
        else:
            if rows[0] in lin.row_idx:
                n = lin.node_idx[rows[0]]
                cell = rest.size + int(lin.B[n].argmax())
            else:
                n, cell = None, int(np.flatnonzero(rest == rows[0])[0])
            pt["theta_skew"][cell] += u[:2]
            d_theta = u[:2]
            if general:
                pt["theta_general_g"][cell] += u[2]
                d_theta = blk["M"][0] @ u
        if n is not None:
            for ch in children[n]:
                pt["lin_delta_z"][d_in[ch]] -= raw_step(d_in[ch], d_theta)
        moved = np.flatnonzero(np.abs(values(pt)["theta"] - v0["theta"]).sum(1) > 1e-9)
        np.testing.assert_array_equal(moved, rows)

        P0, h = blk["prior"][0][0], blk["prior"][1][0]

        def factor(x, blk=blk, P0=P0, h=h):
            out = -0.5 * x @ P0 @ x + h @ x
            if blk["skew"] is not None:
                out += _il.skew_terms(x[None], tuple(s[:1] for s in blk["skew"]))[0].sum()
            return out
        x0 = blk["x0"][0] if blk["M"] is None else np.r_[point["theta_skew"][cell],
                                                          point["theta_general_g"][cell]]
        np.testing.assert_allclose(prior_logp(pt) - prior_logp(point),
                                   factor(x0 + u) - factor(x0), atol=1e-8)


def test_psis_elpd_matches_importance_sampling_on_light_tails():
    """Where the importance weights 1/p have light tails, PSIS-LOO is the plain importance
    estimate, -log mean(1/p) per observation, with a small Pareto k (draws along the last axis
    of the log weights arviz expects, observations first)."""
    rng = np.random.default_rng(4)
    ll = np.array([-1.0, -2.5, -0.3]) + rng.normal(0, 0.05, (4000, 3))
    elpd, k = _il.psis_elpd(ll)
    from scipy.special import logsumexp as lse
    np.testing.assert_allclose(elpd, -(lse(-ll, axis=0) - np.log(len(ll))), atol=1e-3)
    assert np.all(k < 0.5)


def test_stuck_chains_are_left_out_of_their_groups():
    """The pinned fit's chain 35 (2026-11-03): every draw divergent, scored nowhere; a mode made
    of it alone is dropped, the others lose it only."""
    il = _il
    div = np.zeros((4, 100), bool)
    div[2] = True                  # stuck
    div[3, :30] = True             # a bad stretch, still a sample
    assert il.stuck_chains(div) == [2]
    assert il.drop_stuck({"A": [0, 2], "N": [2], "B": [1, 3]}, [2]) == {"A": [0], "B": [1, 3]}


@pytest.mark.parametrize("skewed", [False, True], ids=["gaussian", "skew-normal"])
def test_cavity_draws_follow_the_block_without_the_score(skewed):
    """The eta a score is replicated from (`rng` of block_predictive) follows the block's posterior
    WITHOUT that score, by its mean and sd against exact integration on a grid; the posterior with
    the score is far enough for the test to tell them apart. The skew-normal block is resampled
    (exact up to Monte Carlo); the Gaussian one is drawn from its Laplace cavity, whose mean is off
    by 0.09 sd at most on these four sharp scores."""
    tol = 0.06 if skewed else 0.12
    f = {"beta": None, "offset": None}
    S, J = 6000, 4
    A = np.array([1.0, 0.7, 1.3, 0.9])[:, None]
    D = np.array([0.0, 0.4, -0.3, 0.2])
    y = np.array([0.80, 0.45, 0.60, 0.40])
    n_items = np.full(J, 60.0)
    args = (np.zeros(J), np.full(J, 25.0), n_items, y * n_items, y)
    skew = None
    P0, h = np.array([[1.0]]), np.array([0.2])
    if skewed:
        alpha = np.array([3.0])
        skew = (*_il.skew_params(alpha), alpha)
        P0, h = np.array([[0.0]]), np.array([0.0])

    def rep(a):
        return np.repeat(np.asarray(a, dtype=float)[None], S, 0)
    ll, eta = _il.block_predictive(
        f, rep(A), np.zeros((S, J, 1)), rep(D), tuple(rep(a) for a in args), None,
        (rep(P0), rep(h)), np.zeros((S, 1)), rng=np.random.default_rng(1),
        skew=None if skew is None else tuple(rep(s) for s in skew))

    x = np.linspace(-6, 6, 4001)
    lp = -0.5 * P0[0, 0] * x ** 2 + h[0] * x
    if skewed:
        lp = lp + _il.skew_terms(x[:, None], skew)[0][:, 0]
    eta_g = A[:, 0] * x[:, None] - D
    lls = _il.obs_loglik(eta_g, *args)                                    # (G, J)
    for i in range(J):
        def moments(logw, e=eta_g[:, i]):
            w = np.exp(logw - logsumexp(logw))
            m = (w * e).sum()
            return m, np.sqrt((w * (e - m) ** 2).sum())
        m, sd = moments(lp + lls.sum(1) - lls[:, i])
        assert abs(eta[:, i].mean() - m) < tol * sd
        assert abs(eta[:, i].std() - sd) < tol * sd
    m0, _ = moments(lp + lls.sum(1), eta_g[:, 0])
    m1, sd1 = moments(lp + lls.sum(1) - lls[:, 0], eta_g[:, 0])
    assert abs(m0 - m1) > 0.5 * sd1


def test_unlinked_release_nodes_and_no_lineage_give_gaussian_cells():
    """The K=1 fits: without lineage every model is a N(0, 1) cell; with unlinked release nodes
    every node is one, its variants sharing it."""
    model, data, lin = _toy_lineage_fit(False, np.random.default_rng(3), False)
    K, S = 2, 3
    rng = np.random.default_rng(0)
    draws = {"A": rng.random((S, data.n_benchmarks, K)), "D": rng.normal(size=(S, data.n_benchmarks)),
             "theta": rng.normal(size=(S, data.n_models, K)),
             "phi_b": np.full((S, data.n_benchmarks), 30.0),
             "lin_base": rng.normal(size=(S, lin.n_nodes, K))}
    for structure, n_blocks in ((None, data.n_models),
                                (_il.unlinked(lin), lin.n_nodes + data.n_models - len(lin.row_idx))):
        f = _il.assemble_fit(draws.get, S, data, structure, np.array([], dtype=int), None, None)
        blocks = list(_il.block_priors(f))
        assert len(blocks) == n_blocks
        for blk in blocks:
            np.testing.assert_array_equal(blk["prior"][0], np.broadcast_to(np.eye(K), (S, K, K)))
            np.testing.assert_array_equal(blk["prior"][1], 0.0)
        np.testing.assert_array_equal(np.sort(np.concatenate([b["obs"] for b in blocks])),
                                      np.arange(data.n_obs))


# ── the noise shared between the effort variants of a release (effort_noise) ─────────────────────

def _toy_effort_fit(rng, K: int = 2, **kw):
    """Seven test-takers: a release at three effort levels, its successor at two (one of them
    unstated), a release alone in its chain and a model outside the chains, each scored on three
    benchmarks, the second one of 50 items."""
    import pandas as pd

    from multiaxis_eci.data import ECIData
    from multiaxis_eci.lineage import LineageStructure
    from multiaxis_eci.models.mirt import build_mirt_model
    names = ["a_max", "a_low", "a_medium", "b", "b_high", "c_low", "z"]
    n_models, n_bench = len(names), 3
    model_idx, bench_idx = np.repeat(np.arange(n_models), n_bench), np.tile(np.arange(n_bench), n_models)
    n = len(model_idx)
    items = np.where(bench_idx == 1, 50.0, np.nan)
    y = np.clip(0.5 + rng.normal(0, 0.12, n), 0.05, 0.95)
    y = np.where(bench_idx == 1, np.round(y * 50) / 50, y)
    data = ECIData(
        scores=y, zero_score_mask=np.zeros(n, bool), model_idx=model_idx, bench_idx=bench_idx,
        mlookup=pd.DataFrame({"model": names, "model_idx": np.arange(1, n_models + 1)}),
        blookup=pd.DataFrame({"benchmark": [f"b{j}" for j in range(n_bench)],
                              "benchmark_idx": np.arange(1, n_bench + 1)}),
        n_models=n_models, n_benchmarks=n_bench, n_obs=n, zero_diag_threshold=0.01,
        n_obs_per_model=np.full(n_models, n_bench), is_low_obs=np.zeros(n_models, bool),
        excluded_benchmarks=set(), is_human=np.zeros(n_models, bool), bench_category=None,
        is_sota=np.zeros(n_models, bool))
    lin = LineageStructure(
        row_idx=np.arange(6), node_idx=np.array([0, 0, 0, 1, 1, 2]), offset_group=np.arange(6),
        B=np.array([[1, 0], [1, 0], [0, 1]], float), C=np.array([[0], [1], [0]], float),
        delta_dt=np.array([0.7]), delta_chain=np.array([0]),
        founder_date=np.array(["2024-01-01", "2024-06-01"], dtype="datetime64[D]"),
        n_chains=2, n_nodes=3, n_deltas=1, n_groups=6, chain_names=["c0", "c1"])
    model = build_mirt_model(data, K, lineage=lin, lineage_bm=True, theta_skew=True,
                             binomial_n=items, **kw)
    return model, data, lin, items


def _toy_effort_arrays(rng, K: int = 2):
    """(the toy model, a point, the arrays of `assemble_fit` at that point)."""
    model, data, lin, items = _toy_effort_fit(rng, K, effort_noise=True)
    point = {k: v + rng.normal(0, 0.4, np.shape(v)) for k, v in model.initial_point().items()}
    names = ["A", "theta", "D", "phi_b", "theta_skew_alpha", "lin_base", "lin_delta_z", "lin_drift",
             "lin_spread", "lin_offset_z", "lin_offset_sd", "noise_rho", "noise_kappa", "noise_tau"]
    v0 = dict(zip(names, model.compile_fn(
        model.replace_rvs_by_values([model[v] for v in names]), inputs=model.value_vars,
        on_unused_input="ignore")(point)))
    f = _il.assemble_fit(lambda v: None if v not in v0 else np.asarray(v0[v], float)[None], 1, data,
                         lin, np.array([], dtype=int), None, items)
    return model, point, f


def test_effort_chains_order_the_variants_of_a_release():
    """One group per release and benchmark with two scores or more, by effort, the unstated level
    last at its own distance; a lone release and a model outside the chains are in none."""
    from multiaxis_eci.models.mirt import EFFORT_GAP_UNKNOWN, effort_chains, effort_position
    _, data, lin, _ = _toy_effort_fit(np.random.default_rng(0))
    names = data.mlookup["model"].to_numpy()
    chains = effort_chains(data, lin)
    assert len(chains) == 6 and [len(r) for r, _ in chains] == [3, 3, 3, 2, 2, 2]
    for rows, gaps in chains:
        assert len(set(data.bench_idx[rows])) == 1
        who, want = list(names[data.model_idx[rows]]), [0.0, 1.0, 3.0]
        assert who == (["a_low", "a_medium", "a_max"] if len(rows) == 3 else ["b_high", "b"])
        np.testing.assert_allclose(gaps, want if len(rows) == 3 else [0.0, EFFORT_GAP_UNKNOWN])
    assert effort_chains(data, None) == []
    assert [effort_position(m) for m in ("m_none", "m-instant", "m_xhigh", "m_1K", "m_16K")] == [
        -1.0, -1.0, 4.0, 1.0, 3.0]            # no reasoning, one level further than "low" is
    assert np.isnan(effort_position("m")) and np.isnan(effort_position("m_thinking"))


def test_effort_noise_is_a_correlated_noise_of_the_same_size():
    """Where the Beta is close to a normal (small noise, scores far from 0 and 1), the product of
    the filter's densities is the multivariate normal of covariance
    rho^(effort distance) c_i c_j, c^2 = s^2 + kappa (v - s^2) / N, plus each score's own
    (1 - kappa) (v - s^2) / N, and the last score's density in any order is the normal conditional
    on the others. An item score's probability is that of its cell of width 1 / N."""
    from scipy.stats import multivariate_normal
    rho, sigma, gaps = 0.8, 0.006, np.array([0.0, 1.0, 3.0])
    mu = np.array([0.45, 0.50, 0.58])
    pos, v = np.cumsum(gaps), mu * (1 - mu)
    R = _il.group_correlation(np.array([rho]), gaps)
    for kappa, n_items in ((0.0, np.zeros(3)), (0.0, np.array([2000.0, 0.0, 4000.0])),
                           (0.7, np.array([2000.0, 2000.0, 2000.0])), (0.4, np.full(3, 5000.0))):
        iv = np.where(n_items > 0, 1 / np.maximum(n_items, 1), 0.0)
        s2 = 4 * sigma ** 2 * v
        c = np.sqrt(s2 + kappa * iv * (v - s2))
        cov = c[:, None] * c * rho ** np.abs(pos[:, None] - pos) + np.diag((1 - kappa) * iv * (v - s2))
        y = mu + np.array([0.8, 1.1, -0.2]) * np.sqrt(np.diag(cov))
        y = np.where(n_items > 0, np.round(y * n_items) * iv, y)
        cell = np.where(n_items > 0, np.log(np.maximum(iv, 1e-300)), 0.0)
        whole = multivariate_normal(mu, cov).logpdf(y) + cell.sum()
        for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            o = np.array(order)
            obs = tuple(np.asarray(a)[o] for a in (np.zeros(3), n_items, y * n_items, y, y,
                                                   np.zeros(3, bool)))
            lls = [float(np.squeeze(ll)) for ll in _il.noise_filter(
                mu[o][None, None], np.full((1, 3), 4 * sigma ** 2), R[:, o][:, :, o],
                np.array([kappa]), obs)[0]]
            assert abs(sum(lls) - whole) < 0.06
            others = (multivariate_normal(mu[o[:2]], cov[np.ix_(o[:2], o[:2])]).logpdf(y[o[:2]])
                      + cell[o[:2]].sum())
            assert abs(lls[-1] - (whole - others)) < 0.06


def test_effort_noise_probabilities_sum_to_one():
    """The filtered probabilities of a benchmark of N items sum to one over the N + 1 scores, whatever
    the shared part, the order and the distance to 0 and 1. Read at the middle of the cells, as before
    2026-12-29, they summed to anything from 0 to 12 near the bounds."""
    rho, gaps = 0.85, np.array([0.0, 1.0])
    R = _il.group_correlation(np.array([rho]), gaps)

    def total(N, kappa, mu, first, sigma, cells):
        tot = 0.0
        for k in range(N + 1):
            y = np.array([round(first * N), k]) / N
            obs = (np.zeros(2), np.full(2, float(N)), y * N, y, np.clip(y, 0.005, 0.995),
                   np.zeros(2, bool))
            lls = _il.noise_filter(np.full((1, 1, 2), mu), np.full((1, 2), 4 * sigma ** 2), R,
                                   np.array([kappa]), obs, cells=cells)[0]
            tot += np.exp(float(np.squeeze(lls[1])))
        return tot
    for N in (15, 45, 120):
        for kappa in (0.0, 0.7, 0.98):
            for mu in (0.01, 0.04, 0.5, 0.97, 0.99, 0.999):
                for first, sigma in ((0.1, 0.08), (0.75, 0.02), (1.0, 0.02)):
                    tot = total(N, kappa, mu, first, sigma, True)
                    assert abs(tot - 1) < 1e-5, (N, kappa, mu, first, sigma, tot)
    assert abs(total(45, 0.98, 0.99, 1.0, 0.02, False) - 1) > 0.5


def test_beta_cell_probability_is_the_exact_one():
    """`beta_cell_logp` against the regularized incomplete beta function, from a noise far wider to one
    far narrower than a cell, scores between two shares of N included; pytensor and numpy agree, and
    the gradient is finite at a score of 1."""
    import pytensor
    import pytensor.tensor as pt
    from scipy.special import betainc, betaincc

    from multiaxis_eci.models.mirt import NUMPY, beta_cell_logp, cell_shapes, score_cells
    rng, n = np.random.default_rng(3), 6000
    N = rng.choice([10, 45, 300, 1172, 10042], n).astype(float)
    k = np.where(rng.random(n) < 0.5, rng.integers(0, 10 ** 9, n) % (N + 1),
                 np.where(rng.random(n) < 0.5, N - rng.integers(0, 3, n), rng.integers(0, 3, n)))
    y = np.clip((k + np.where(rng.random(n) < 0.2, rng.uniform(-0.5, 0.5, n), 0.0)) / N, 0.0, 1.0)
    scale, prec = 1.0 / (1.0 - rng.uniform(0, 0.99, n)), 10 ** rng.uniform(-1, 5, n)
    mu = np.clip(expit(np.log((y + 0.3 / N) / (1 - y + 0.3 / N)) + rng.normal(0, 0.6, n)), 1e-6, 1 - 1e-6)
    a, b = cell_shapes(mu, prec, scale, N)
    var = mu * (1 - mu) * (1 / (prec + 1) + prec / (prec + 1) / (N * scale))
    np.testing.assert_allclose(a * b / ((a + b) ** 2 * (a + b + 1)), var, rtol=1e-8)
    groups = score_cells(y, N)
    assert len(groups) == 3 and sum(len(r) for r, *_ in groups) == n
    for r, lo, hi in groups:
        got = beta_cell_logp(a[r], b[r], lo, hi, NUMPY)
        up, down = (betainc(a[r], b[r], x) for x in (hi, lo))
        with np.errstate(divide="ignore"):
            want = np.log(np.where(up < 0.5, up - down, betaincc(a[r], b[r], lo) - betaincc(a[r], b[r], hi)))
        ok = want > -25
        assert ok.sum() > 100
        np.testing.assert_allclose(got[ok], want[ok], atol=3e-4)
        A, B = pt.dvector(), pt.dvector()
        out = beta_cell_logp(A, B, lo, hi)
        val, ga, gb = pytensor.function([A, B], [out, *pt.grad(out.sum(), [A, B])])(a[r], b[r])
        np.testing.assert_allclose(val[ok], got[ok], atol=1e-8)
        assert np.isfinite(ga[ok]).all() and np.isfinite(gb[ok]).all()
    # with nothing shared (scale 1) it stands for the Beta-binomial: within 0.01 nats on average
    for N in (15, 45, 300):
        k = np.arange(N + 1.0)
        for mu in (0.01, 0.5, 0.97, 0.999):
            exact = _il.shape_loglik(np.full(N + 1, mu * 19), np.full(N + 1, (1 - mu) * 19), 0.0, float(N), k,
                                     np.full(N + 1, 0.5))
            a, b = (np.full(N + 1, x) for x in cell_shapes(mu, 19.0, 1.0, N))
            got = np.empty(N + 1)
            for r, lo, hi in score_cells(k / N, np.full(N + 1, float(N))):
                got[r] = beta_cell_logp(a[r], b[r], lo, hi, NUMPY)
            assert abs((np.exp(exact) * (exact - got)).sum()) < 0.01


def test_effort_noise_numpy_likelihood_is_the_models():
    """The stored terms, recomputed in numpy, are the model's: the joint log density of a release's
    scores on a benchmark, on the first of them. With no correlation and one noise size the model is
    the one without the option, and a score alone in its group keeps its own term."""
    model, point, f = _toy_effort_arrays(np.random.default_rng(5))
    logp = model.compile_fn(model.logp(vars=[model["obs"]], sum=False)[0], inputs=model.value_vars,
                            on_unused_input="ignore")
    got = logp(point)
    np.testing.assert_allclose(_il.conditional_loglik(f)[0], got, atol=1e-8)
    grouped = np.concatenate([r for r, _ in f["chains"]])
    firsts = np.array([r.min() for r, _ in f["chains"]])
    np.testing.assert_array_equal(got[np.setdiff1d(grouped, firsts)], 0.0)
    given = _il.conditional_loglik(f, given_others=True)[0]
    lone = np.setdiff1d(np.arange(f["data"].n_obs), grouped)
    np.testing.assert_allclose(given[lone], got[lone], atol=1e-8)
    # read at the middle of the cells, the option without correlation is exactly the model without it
    # (over the cells, a Beta stands for the Beta-binomial: test_beta_cell_probability_is_the_exact_one)
    model, *_ = _toy_effort_fit(np.random.default_rng(5), effort_noise=True, noise_cells=False)
    plain, *_ = _toy_effort_fit(np.random.default_rng(5))
    noise = {k: v for k in point for v in ("rho", "kappa", "tau") if f"noise_{v}" in k}
    far = {**point, **{k: np.array(-40.0) for k in noise}}
    assert sorted(noise.values()) == ["kappa", "rho", "tau"]
    assert abs(model.compile_logp(vars=model.observed_RVs)(far)
               - plain.compile_logp(vars=plain.observed_RVs)(
                   {k: v for k, v in point.items() if k not in noise})) < 1e-4


def test_noise_bound_near_the_ceiling_is_the_fits():
    """Expected scores within 0.01 % to 1 % of a bound: the numpy likelihood is the model's under each value
    of noise_min_4v, the two values differ there, and the default is config's."""
    from multiaxis_eci import config
    got = {}
    for bound in (None, config.LEGACY_NOISE_MIN_4V, config.NOISE_MIN_4V, "middle of the cells"):
        kw = ({} if bound is None else {"noise_cells": False} if isinstance(bound, str)
              else {"noise_min_4v": bound})
        rng = np.random.default_rng(5)
        model, data, lin, items = _toy_effort_fit(rng, effort_noise=True, **kw)
        point = {k: v + rng.normal(0, 0.4, np.shape(v)) for k, v in model.initial_point().items()}
        names = ["A", "theta", "D", "phi_b", "theta_skew_alpha", "lin_base", "lin_delta_z", "lin_drift",
                 "lin_spread", "lin_offset_z", "lin_offset_sd", "noise_rho", "noise_kappa", "noise_tau"]
        d_var = next(k for k in point if np.shape(point[k]) == (3,) and k.startswith("D"))
        point[d_var] = np.full(3, point[d_var].min() - 1.5)        # every benchmark near its ceiling
        fn = lambda out: model.compile_fn(out, inputs=model.value_vars, on_unused_input="ignore")(point)  # noqa: B023,E731
        v0 = dict(zip(names, fn(model.replace_rvs_by_values([model[v] for v in names]))))
        f = _il.assemble_fit(lambda v: None if v not in v0 else np.asarray(v0[v], float)[None], 1, data,  # noqa: B023
                             lin, np.array([], dtype=int), None, items, **kw)
        eta, _ = _il.eta_jac(f, f["A"][:, data.bench_idx], f["theta"][:, data.model_idx], f["D"][:, data.bench_idx])
        assert ((expit(-eta) < 0.01) & (expit(-eta) > 1e-4)).any()
        got[bound] = fn(model.logp(vars=[model["obs"]], sum=False)[0])
        np.testing.assert_allclose(_il.conditional_loglik(f)[0], got[bound], atol=1e-7)
    np.testing.assert_array_equal(got[None], got[config.NOISE_MIN_4V])
    assert np.abs(got[None] - got[config.LEGACY_NOISE_MIN_4V]).max() > 1e-3
    assert np.abs(got[None] - got["middle of the cells"]).max() > 1e-3


def test_correlated_block_matches_grid_integration():
    """K=1: a release's level and the own offsets of its two variants (three dimensions), against
    the exact leave-one-out integrals on a grid, and the replicated scores' mean against the
    predictive's."""
    _, _, f = _toy_effort_arrays(np.random.default_rng(11), K=1)
    d = f["data"]
    # a point the scores can come from: noise sd 0.09 at 0.5, difficulties at the abilities
    f["phi"] = np.full_like(f["phi"], 30.0)
    f["D"] = f["A"][:, :, 0] * f["theta"][:, 3:5, 0].mean()
    blk = next(b for b in _il.block_priors(f) if d.model_idx[b["obs"][0]] in (3, 4))
    obs = blk["obs"]
    assert len(obs) == 6 and set(d.model_idx[obs]) == {3, 4}
    X, const, P0, h, x0 = (a[0] for a in _il.with_own_offsets(f, blk))
    # the design reproduces the draw's own eta
    eta0 = _il.eta_jac(f, f["A"][:, d.bench_idx[obs]], f["theta"][:, d.model_idx[obs]],
                       f["D"][:, d.bench_idx[obs]])[0][0]
    np.testing.assert_allclose(X @ x0 + const, eta0, atol=1e-10)
    sd = 1 / np.sqrt(np.maximum(np.diag(P0), 1.0))
    axes = [np.linspace(m - 6 * s, m + 6 * s, 61) for m, s in zip(np.linalg.solve(P0 + 1e-9 * np.eye(3), h), sd)]
    pts = np.stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")], 1)
    lp = -0.5 * np.einsum("gk,kl,gl->g", pts, P0, pts) + pts @ h
    if blk["skew"] is not None:
        lp = lp + _il.skew_terms(pts[:, :1], blk["skew"])[0][:, 0]
    mus = 1 / (1 + np.exp(-(pts @ X.T + const)))[None]                    # c = 0, d = 1
    phi = f["phi"][:, d.bench_idx[obs]]
    where = {int(o): j for j, o in enumerate(obs)}
    parts, last, mean_i = [], np.empty((len(pts), len(obs))), np.empty((len(pts), len(obs)))
    without = np.empty_like(last)
    for rows, gaps in f["chains"]:
        if int(rows[0]) not in where:
            continue
        g, R = np.array([where[int(r)] for r in rows]), _il.group_correlation(f["rho"], gaps)
        # the three noise sizes, summed here by hand
        tau, w = f["tau"][0], np.array([2 / 3, 1 / 6, 1 / 6])
        fac = np.exp(np.array([0.0, -np.sqrt(3), np.sqrt(3)]) * tau - tau ** 2)
        run = [lambda o, x=x: _il.noise_filter(mus[..., g[o]], x ** 2 / (1 + phi[:, g[o]]),  # noqa: B023
                                               R[:, o][:, :, o], f["kappa"], _il._obs_of(f, rows[o]))  # noqa: B023
               for x in fac]
        whole = [np.exp(sum(r(np.arange(len(g)))[0])[0]) for r in run]
        parts.append((g, np.log(w @ np.array(whole))))
        for t, j in enumerate(g):
            o = np.r_[np.delete(np.arange(len(g)), t), t]
            res = [r(o) for r in run]
            pre = np.array([np.exp(sum(r[0][:-1])[0]) for r in res])
            full = np.array([np.exp(sum(r[0])[0]) for r in res])
            without[:, j] = np.log(w @ pre)
            last[:, j] = np.log(w @ full) - without[:, j]
            mean_i[:, j] = (w[:, None] * pre * np.array([r[1][-1][0] for r in res])).sum(0) / (w @ pre)
    tot = lp + sum(v for _, v in parts)
    whole = {int(j): v for g, v in parts for j in g}
    exact, mean = np.empty(len(obs)), np.empty(len(obs))
    for j in range(len(obs)):
        w = tot - whole[j] + without[:, j]
        exact[j] = logsumexp(w + last[:, j]) - logsumexp(w)
        mean[j] = (np.exp(w - logsumexp(w)) * mean_i[:, j]).sum()
    got = _il.correlated_block(f, blk, n_is=20000)[0]
    np.testing.assert_allclose(got, exact, atol=0.03)
    S = 400
    many = {k: np.repeat(v, S, 0) if isinstance(v, np.ndarray) and k in (
        "A", "theta", "D", "phi", "rho", "kappa", "tau", "ceil", "offset_z", "offset_sd") else v for k, v in f.items()}
    many["S"] = S
    rep = {k: v for k, v in blk.items()}
    rep.update({k: None if blk[k] is None else np.repeat(blk[k], S, 0) for k in ("off", "x0", "M")})
    rep["prior"] = tuple(np.repeat(p, S, 0) for p in blk["prior"])
    rep["skew"] = None if blk["skew"] is None else tuple(np.repeat(s, S, 0) for s in blk["skew"])
    _, mu_rep, phi_rep, scale_rep = _il.correlated_block(many, rep, np.random.default_rng(0))
    assert np.abs(mu_rep.mean(0) - mean).max() < 0.02
    # given the others less noise is left than the widest size; an item score counts more items
    # (its noise then holds the part of the question sampling it has in common with them)
    item = f["n_items"][obs] > 0
    assert (phi_rep >= (1 + phi[0]) / fac.max() ** 2 - 1 - 1e-9)[:, ~item].all()
    np.testing.assert_allclose(scale_rep[:, item], 1 / (1 - f["kappa"][0]))
    np.testing.assert_array_equal(scale_rep[:, ~item], 1.0)


def test_integrated_loglik_under_effort_noise_covers_every_score():
    _, _, f = _toy_effort_arrays(np.random.default_rng(7))
    out, done, mu, phi, scale = _il.integrated_loglik(f, np.random.default_rng(0))
    assert done.all() and np.isfinite(out).all()
    assert ((mu > 0) & (mu < 1)).all() and (phi > 0).all() and (scale >= 1).all()
    with pytest.raises(ValueError, match="offsets"):
        _il.integrated_loglik(f, offsets=False)

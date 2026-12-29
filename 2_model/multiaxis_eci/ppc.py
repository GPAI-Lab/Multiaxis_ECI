"""Posterior predictive checks and goodness-of-fit metrics.

The calibration check is the leave-one-out PIT: u_n = P(Y_rep <= y_n) under the predictive of
a fit WITHOUT observation n. Three versions, named by `pit_kind`:
  * `loo-integrated`, the default (user, 2026-12-22): the release's level (or the ability of a
    model outside the chains) is drawn without the score and the rest reweighted
    (`integrated_pit`);
  * `loo-psis`, for the fits it does not cover: every posterior draw reweighted by Pareto-smoothed
    importance sampling on the pointwise log-likelihood. It under-corrects the scores that weigh
    on their model's ability, and reads as more cautious (0.075 against 0.078 on the 2026-12-02
    flagship, 0.083 if calibrated);
  * `in-sample`, for a trace without a log_likelihood group: each score judged by a posterior that
    has seen it, which pulls u toward 0.5 and cannot tell an over-wide predictive from that.
Every observation enters the summaries, those with a Pareto k above config.PIT_PARETO_K_MAX
included and counted (`pit_n_pareto_k_high`): k is high because the score surprises the fit, so
leaving those rows out drops the extreme PITs (2026-12-21).

PIT excludes the boundary-clipped rows on BOTH sides (exact zeros and scores
at/above 1 - ECI_EPS): the model never saw those observed values, and an
exact-1 row would land at PIT = 1 by construction (every Beta draw is < 1).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.stats import kstest

from multiaxis_eci.config import ECI_EPS, PIT_PARETO_K_MAX, PIT_TIE_SEED, PPC_SEED
from multiaxis_eci.data import ECIData


@dataclass
class GoFResults:
    y_rep_flat: np.ndarray     # (n_samples, n_obs) posterior predictive draws
    y_pred_mean: np.ndarray    # (n_obs,) posterior predictive mean per observation
    pit: np.ndarray            # the PIT values the summaries read (every non-boundary row)
    metrics: dict
    pit_all: np.ndarray | None = None    # (n_non_boundary,) every PIT, boundary rows excluded
    pareto_k: np.ndarray | None = None   # (n_non_boundary,) PSIS k per row; None in-sample


def _flatten_over_chains(arr: np.ndarray) -> np.ndarray:
    return arr.reshape(-1, *arr.shape[2:])


def _thin_sel(n_samples: int, max_draws: int):
    """Even subsample index of size max_draws when n_samples exceeds it, else
    None — the (n_samples, n_obs) broadcast is the PPC memory bottleneck."""
    if n_samples > max_draws:
        return np.linspace(0, n_samples - 1, max_draws).astype(int)
    return None


def _pull_flat(post, names: list[str], max_draws: int) -> list[np.ndarray]:
    """Flatten (chain, draw, ...) → (S, ...) for each named posterior variable
    and thin them all with one shared even subsample — the common head of
    every posterior predictive below.

    Cast to float64: traces are float32 since 2026-11-03, and in float32 expit(eta) rounds
    to exactly 1 from eta ~ 17, so a Beta draw gets b = (1 - mu) * phi = 0 and fails.
    """
    arrs = [_flatten_over_chains(post[n].values).astype(np.float64, copy=False) for n in names]
    sel = _thin_sel(arrs[0].shape[0], max_draws)
    if sel is not None:
        arrs = [a[sel] for a in arrs]
    return arrs


def _beta_draw(mu: np.ndarray, phi_flat: np.ndarray, data: ECIData,
               seed: int, n_eff: np.ndarray | None = None,
               binomial_n: np.ndarray | None = None,
               floor_c: np.ndarray | None = None,
               phi_obs: np.ndarray | None = None,
               item_scale: np.ndarray | None = None,
               cells: bool = True) -> np.ndarray:
    """Draw Beta(mu*phi, (1-mu)*phi) per observation — the shared tail of every
    MIRT posterior predictive. mu: (S, n_obs); phi_flat: (S, n_benchmarks).

    n_eff: per-observation effective test length (data.n_eff) for a fit built
    with the known_se noise split. phi+1 is a test length, so the known
    instrument part and the estimated excess add as relative variances:
    1/(1+phi_n) = 1/n_eff + 4*sigma_b^2, and 4*sigma_b^2 == 1/(1+phi_b). A cell
    with n_eff = inf keeps phi_b.

    binomial_n: per-observation item count of a Beta-binomial fit (data.load_binomial_n, NaN =
    Beta): those cells draw k ~ Binomial(N, p) on the Beta draw p and return k / N, the
    likelihood the model scored.

    floor_c: the chance floors of a fit that censors at them (floor_censor): a draw below its
    benchmark's floor is raised to it, as the observed scores were.

    phi_obs: one precision per observation, (S, n_obs), instead of `phi_flat`'s per benchmark.

    item_scale: factor on the item count per observation, (S, n_obs) (models/mirt.effort_filter: a
    score predicted from the release's others on the same questions): k ~ Binomial(N scale, p),
    rounded to the nearest of the N + 1 scores. With `cells` (a fit's noise_cells) p is drawn from the
    Beta of the same mean and variance and rounded, as models/mirt.beta_cell_logp reads the score.
    """
    if phi_obs is None:
        phi_obs = phi_flat[:, data.bench_idx]
    if n_eff is not None:
        phi_obs = 1.0 / (1.0 / np.asarray(n_eff, dtype=np.float64)
                         + 1.0 / (1.0 + phi_obs)) - 1.0
    rng = np.random.default_rng(seed)
    # mu is exactly 1 (or 0) from |eta| ~ 37 even in float64, and human tiers inside a fit reach
    # eta ~ 100 (pinned human-merge fit, 2026-11-05): a Beta needs a, b > 0, and at 1e-15 the draw
    # is 1 (or 0) all the same
    mu = np.clip(mu, 1e-15, 1.0 - 1e-15)
    after = None
    if item_scale is not None and cells:
        from multiaxis_eci.models.mirt import cell_shapes
        n = np.asarray(binomial_n, dtype=np.float64)
        after = (item_scale > 1.0) & np.isfinite(n) & (n > 0)       # the variants after the first
        a, b = cell_shapes(mu, phi_obs, item_scale, np.where(n > 0, n, 1.0))
        phi_obs = np.where(after, a + b, phi_obs)
    y = rng.beta(mu * phi_obs, (1.0 - mu) * phi_obs)
    if binomial_n is not None:
        n = np.asarray(binomial_n, dtype=np.float64)
        on = np.isfinite(n) & (n > 0)
        n_int = np.rint(n[on]).astype(np.int64)
        if item_scale is None:
            y[:, on] = rng.binomial(n_int, y[:, on]) / n_int
        elif cells:
            y[:, on] = np.where(after[:, on], np.rint(y[:, on] * n_int),
                                rng.binomial(n_int, y[:, on])) / n_int
        else:
            m = np.rint(n_int * item_scale[:, on]).astype(np.int64)
            y[:, on] = np.rint(rng.binomial(m, y[:, on]) / m * n_int) / n_int
    if floor_c is not None:
        lo = np.asarray(floor_c, dtype=np.float64)[data.bench_idx]
        if data.raised is not None:        # the raised scores' own value, so that ties are exact
            lo = np.where(data.raised, data.scores, lo)
        y = np.maximum(y, lo)
    return y


def tie_shares(data: ECIData, seed: int = PIT_TIE_SEED) -> np.ndarray | None:
    """(n_obs,) the share of the mass tied with the observed score that its PIT counts, NaN where
    each draw is split at random (one half on average). A score raised to the chance floor is tied
    with everything the model puts at or below it, often a third of the mass: one uniform per
    score spreads its PIT over that mass instead of piling it at the middle. None when no score
    was raised."""
    if data.raised is None or not data.raised.any():
        return None
    u = np.random.default_rng([seed, 1]).uniform(size=data.n_obs)
    return np.where(data.raised, u, np.nan)


def posterior_predictive_mirt(trace, data: ECIData,
                              seed: int = PPC_SEED,
                              max_draws: int = 2000,
                              floor_c: np.ndarray | None = None,
                              n_eff: np.ndarray | None = None,
                              return_mean: bool = False,
                              censor_eps: np.ndarray | None = None,
                              binomial_n: np.ndarray | None = None) -> np.ndarray:
    """MIRT posterior predictive: mu = sigmoid(sum_k A theta - D), draw Beta.

    Posterior predictive for the k-factor compensatory model (models/mirt.py). Thins to `max_draws` posterior samples — the (n_samples,
    n_obs) broadcast is the memory bottleneck — and accumulates eta over the K
    axes to avoid materializing an (n_samples, n_obs, K) array.

    floor_c: per-benchmark chance floor (blookup order). When given, applies the
    same fixed-c 3PL link as the model, mu = c_b + (1 - c_b) * sigmoid(eta), so
    GoF/PIT match a floored fit. Omit for a plain 2PL trace.

    A ceiling_noise trace carries its estimated `ceiling_d` in the posterior
    and is detected automatically; there is no fixed-ceiling argument.

    n_eff: per-observation effective test length (data.n_eff) for a trace fit
    with the known_se noise split — the predictive Beta then uses the same
    per-cell precision the model did, so GoF and PIT score that likelihood.
    Omit for a trace fit without the split.

    return_mean: return the per-observation fitted means mu = E[y|theta] per
    draw (shape S x n_obs) instead of Beta draws — the noise-free fitted values
    the Gelman Bayesian R² needs.

    censor_eps: per-observation censoring bound of a fit built with
    `censor_eps` (data.load_boundary_eps); the predictive draws are clipped to
    [eps, 1 - eps] like the censored observations. Detected from the trace's
    `mirt_censor_bounds` attr when omitted.

    binomial_n: per-observation item count of a Beta-binomial fit (data.load_binomial_n);
    detected from the trace's `mirt_beta_binomial` attr when omitted.

    Under effort_noise each score is replicated from its own total noise, of a size drawn for it
    (models/mirt.NOISE_SIZE_NODES): the replicates of two effort variants are not correlated.

    A trace whose `mirt_floor_censor` attr is on has its draws raised to the chance floors, as
    the observed scores were.
    """
    post = trace.posterior
    if censor_eps is None and json.loads(post.attrs.get("mirt_censor_bounds", "false")):
        from multiaxis_eci.data import load_boundary_eps
        censor_eps = load_boundary_eps(data)
    if binomial_n is None and json.loads(post.attrs.get("mirt_beta_binomial", "false")):
        from multiaxis_eci.data import load_binomial_n
        binomial_n = load_binomial_n(data)
    soft_d = "ceiling_d" in post
    ceil_names = ["ceiling_d"] if soft_d else []
    if "alpha" in post:
        A, tp, alpha, phi, *rest = _pull_flat(
            post, ["A", "theta_pos", "alpha", "phi_b"] + ceil_names, max_draws)
        K = A.shape[-1]

        s = np.zeros_like(A[:, data.bench_idx, 0])
        for k in range(K):
            s += A[:, data.bench_idx, k] * tp[:, data.model_idx, k]
        # loglog link: difficulty lives in A's row scale, so no D subtraction;
        # must match models/mirt.py bit for bit or GoF/PIT score a different
        # likelihood than the fit.
        eta = alpha[:, data.bench_idx] * np.log(s)
    else:
        # theta_pos fit: the likelihood reads softplus(theta), not theta
        # (models/mirt.py). Raw theta stays the reported ability, but scoring the
        # predictive with it would evaluate a different link than the fit.
        from multiaxis_eci.config import NONCOMP_BETA
        from multiaxis_eci.models.mirt import softmin_eta
        th_name = "theta_pos" if "theta_pos" in post else "theta"
        link = post.attrs.get("mirt_link")
        soft = ((["comp_offset"] if link != "semicomp0" else [])
                + (["comp_beta"] if link in ("semicomp", "semicomp0") else [])
                if link in ("semicomp", "noncomp", "semicomp0") else [])
        names = ["A", th_name, "D", "phi_b"] + soft + ceil_names
        A, theta, D, phi, *rest = _pull_flat(post, names, max_draws)
        K = A.shape[-1]

        if soft:
            # Softmin links (models/mirt.py): the model's own formula, on the same draws.
            off = rest.pop(0) if link != "semicomp0" else np.zeros((A.shape[0], K))
            beta = rest.pop(0)[:, None] if link != "noncomp" else NONCOMP_BETA
            eta = softmin_eta(A[:, data.bench_idx], theta[:, data.model_idx] + off[:, None, :],
                              D[:, data.bench_idx], beta)
        else:
            eta = -D[:, data.bench_idx]                              # (S, n_obs)
            for k in range(K):
                eta += A[:, data.bench_idx, k] * theta[:, data.model_idx, k]
    mu = expit(eta)
    if soft_d:
        # ceiling_noise trace: apply the same mu = c + (d - c) * sigmoid link
        # the model used, with the per-draw estimated ceiling d.
        d = rest[0]                                              # (S, B)
        c_obs = np.asarray(floor_c)[data.bench_idx] if floor_c is not None else 0.0
        mu = c_obs + (d[:, data.bench_idx] - c_obs) * mu
    elif floor_c is not None:
        c_obs = np.asarray(floor_c)[data.bench_idx]
        mu = c_obs + (1.0 - c_obs) * mu
    if return_mean:
        return mu
    censored = floor_c is not None and json.loads(post.attrs.get("mirt_floor_censor", "false"))
    phi_obs = None
    if "noise_tau" in post:
        from multiaxis_eci.models.mirt import NOISE_SIZE_NODES, noise_size_factors
        factors = np.stack(noise_size_factors(_pull_flat(post, ["noise_tau"], max_draws)[0]), -1)
        size = np.random.default_rng([seed, 1]).choice(
            len(NOISE_SIZE_NODES), size=mu.shape, p=[w for _, w in NOISE_SIZE_NODES])
        f2 = np.take_along_axis(factors, size, axis=1) ** 2
        phi_obs = np.maximum((1.0 + phi[:, data.bench_idx]) / f2, 1.02) - 1.0
    y = _beta_draw(mu, phi, data, seed, n_eff=n_eff, binomial_n=binomial_n,
                   floor_c=floor_c if censored else None, phi_obs=phi_obs)
    if censor_eps is not None:
        lo = np.asarray(censor_eps, dtype=np.float64)
        y = np.clip(y, lo, 1.0 - lo)
    return y


def posterior_predictive_mirt_nc(trace, data: ECIData,
                                 seed: int = PPC_SEED,
                                 max_draws: int = 2000,
                                 return_mean: bool = False) -> np.ndarray:
    """Non-compensatory MIRT posterior predictive.

    mu = prod_k sigmoid(a_k*theta[m,k] + c[b,k])^Q[b,k], then draw
    Beta(mu*phi, (1-mu)*phi). Mirrors `posterior_predictive_mirt` but with the
    conjunctive PRODUCT link, the per-(bench,axis) easiness intercept `c`
    (there is no single difficulty `D`), and the Q-matrix gate read from
    `constant_data["Q"]`. Reads `A` only if present (free-discrimination fit);
    otherwise the slope is fixed at 1 (restricted MLTM). Accumulates in log
    space and clips mu, exactly as the model does.
    """
    post = trace.posterior
    Q = trace.constant_data["Q"].values             # (B, K), 0/1
    has_A = "A" in post
    names = ["theta", "c", "phi_b"] + (["A"] if has_A else [])
    theta, c, phi, *rest = _pull_flat(post, names, max_draws)
    A = rest[0] if has_A else None
    K = theta.shape[-1]

    Qb = Q[data.bench_idx]                          # (n_obs, K)
    log_mu = np.zeros((theta.shape[0], data.n_obs))
    for k in range(K):
        z = c[:, data.bench_idx, k]                 # (S, n_obs)
        if has_A:
            z = z + A[:, data.bench_idx, k] * theta[:, data.model_idx, k]
        else:
            z = z + theta[:, data.model_idx, k]
        log_sig = -np.logaddexp(0.0, -z)            # log sigmoid(z), stable
        log_mu += Qb[:, k] * log_sig                # gate: unloaded axes drop out
    mu = np.clip(np.exp(log_mu), ECI_EPS, 1.0 - ECI_EPS)
    if return_mean:
        return mu
    return _beta_draw(mu, phi, data, seed)


def posterior_predictive_mirt_sparse(trace, data: ECIData,
                                     seed: int = PPC_SEED,
                                     max_draws: int = 2000,
                                     return_mean: bool = False) -> np.ndarray:
    """Sparse-gate non-compensatory MIRT posterior predictive.

    mu = prod_k sigmoid(theta[m,k] + c[b,k]) ^ g[b,k], then draw
    Beta(mu*phi, (1-mu)*phi). The gate g is read per draw from the posterior and
    the slope is 1. Accumulates in log space and clips mu, as the model does.
    """
    theta, c, g, phi = _pull_flat(trace.posterior,
                                  ["theta", "c", "g", "phi_b"], max_draws)
    K = theta.shape[-1]

    log_mu = np.zeros((theta.shape[0], data.n_obs))
    for k in range(K):
        z = theta[:, data.model_idx, k] + c[:, data.bench_idx, k]  # (S, n_obs)
        log_sig = -np.logaddexp(0.0, -z)                           # log sigmoid(z)
        log_mu += g[:, data.bench_idx, k] * log_sig                # continuous gate
    mu = np.clip(np.exp(log_mu), ECI_EPS, 1.0 - ECI_EPS)
    if return_mean:
        return mu
    return _beta_draw(mu, phi, data, seed)


def posterior_predictive_mirt_interaction(trace, data: ECIData,
                                          seed: int = PPC_SEED,
                                          max_draws: int = 2000,
                                          return_mean: bool = False,
                                          floor_c: np.ndarray | None = None) -> np.ndarray:
    """Semi-compensatory (interaction) MIRT posterior predictive
    (models/mirt_interaction.py).

    eta = sum_k A[b,k] theta[m,k] + sum_{j<k} gamma[b,jk] tp[m,j] tp[m,k] - D[b],
    mu = sigmoid(eta) clipped to [ECI_EPS, 1 - ECI_EPS] — the model clips its
    mean (models/mirt_interaction.py), so the predictive must use the same
    link or GoF/PIT score a different likelihood than the fit. The linear term
    reads raw `theta` and the product reads `tp` = `theta_pos` = softplus(theta),
    matching the two scales the model uses. Draw Beta; gamma is read per draw.
    floor_c: per-benchmark chance floor (blookup order) for a fit built with the
    fixed-c 3PL link — same floor transform before the clip, omit for a plain fit.
    """
    import itertools
    A, theta, tp, D, gamma, phi = _pull_flat(
        trace.posterior, ["A", "theta", "theta_pos", "D", "gamma", "phi_b"], max_draws)
    K = A.shape[-1]
    pairs = list(itertools.combinations(range(K), 2))

    eta = -D[:, data.bench_idx]                                  # (S, n_obs)
    for k in range(K):
        eta += A[:, data.bench_idx, k] * theta[:, data.model_idx, k]
    for p, (j, k) in enumerate(pairs):
        eta += (gamma[:, data.bench_idx, p]
                * tp[:, data.model_idx, j] * tp[:, data.model_idx, k])
    mu = expit(eta)
    if floor_c is not None:
        c_obs = np.asarray(floor_c)[data.bench_idx]
        mu = c_obs + (1.0 - c_obs) * mu
    mu = np.clip(mu, ECI_EPS, 1.0 - ECI_EPS)
    if return_mean:
        return mu
    return _beta_draw(mu, phi, data, seed)


def boundary_mask(data: ECIData) -> np.ndarray:
    """(n_obs,) bool — rows whose observed score was moved by the fit-time
    boundary clip: exact zeros (zero_score_mask) and scores at/above
    1 - ECI_EPS. PIT is degenerate there — for y = 1, P(Y_rep ≤ y) = 1 for
    every Beta draw — so these rows are excluded from PIT and its KS/variance
    summaries (persistence.save_pit uses the same mask to stay row-aligned)."""
    return data.zero_score_mask | (data.scores >= 1.0 - ECI_EPS)


def pointwise_log_lik(trace, max_draws: int = 2000) -> np.ndarray | None:
    """(S, n_obs) pointwise log-likelihood draws, flattened and thinned exactly as the
    posterior predictives above thin the posterior (`_pull_flat` with the same `max_draws`),
    so row s of both is the same draw. None when the trace has no log_likelihood group (a
    posterior-only subset, a fit sampled without it): the PIT is then in-sample. None too under
    effort_noise, whose terms are those of all the scores of a release on a benchmark together:
    reweighting by them does not leave one score out (`integrated_pit` does)."""
    if "log_likelihood" not in trace.groups() or "noise_tau" in trace.posterior:
        return None
    ll = trace.log_likelihood
    if "chain" not in ll.dims or ll.sizes["chain"] != trace.posterior.sizes["chain"] \
            or ll.sizes["draw"] != trace.posterior.sizes["draw"]:
        return None
    names = list(ll.data_vars)
    if len(names) != 1:
        return None
    arr = _flatten_over_chains(ll[names[0]].values)
    sel = _thin_sel(arr.shape[0], max_draws)
    return arr[sel] if sel is not None else arr


def loo_weights(log_lik_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PSIS-LOO importance weights: (S, n) normalised weights per observation, each column
    the draws reweighted toward the posterior without that observation, and (n,) Pareto k
    (above ~0.7 the weights are too heavy-tailed to trust)."""
    import arviz as az  # heavy import, only here
    lw, k = az.psislw(-np.asarray(log_lik_flat, dtype=np.float64).T)
    return np.exp(np.asarray(lw)).T, np.asarray(k)


def pit_values(y_rep_flat: np.ndarray,
                scores: np.ndarray,
                exclude_mask: np.ndarray,
                tie_seed: int = PIT_TIE_SEED,
                log_lik_flat: np.ndarray | None = None,
                ties: np.ndarray | None = None):
    """PIT u_n = P(Y_rep ≤ y_n), skipping the rows in `exclude_mask`
    (the boundary-clipped observations — see `boundary_mask`).

    With `log_lik_flat` (aligned with `y_rep_flat`, see `pointwise_log_lik`) the PIT is
    leave-one-out: each draw weighs by its PSIS-LOO weight for that observation, and the
    return is (pit, pareto_k). Without it, the in-sample PIT (uniform weights) alone.
    `ties`: `tie_shares` of the data."""
    nonzero = ~exclude_mask
    y_rep_u = y_rep_flat[:, nonzero]
    y_obs_u = scores[nonzero][None, :]

    rng = np.random.default_rng(tie_seed)
    tie_break = rng.uniform(size=y_rep_u.shape)
    if ties is not None:
        t = ties[nonzero]
        tie_break = np.where(np.isfinite(t), t, tie_break)
    below = (y_rep_u < y_obs_u) + tie_break * (y_rep_u == y_obs_u)
    if log_lik_flat is None:
        return below.mean(axis=0)
    w, k = loo_weights(np.asarray(log_lik_flat)[:, nonzero])
    return np.clip((w * below).sum(axis=0), 0.0, 1.0), k


def _bayesian_r2(mu_flat: np.ndarray | None, scores: np.ndarray,
                 resid: np.ndarray) -> float:
    """Gelman, Goodrich, Gabry & Vehtari (2019) Bayesian R².

    Per posterior draw s: the variance across observations of the fitted means
    mu_s = E[y | theta_s] over that plus the residual variance
    Var_i(y_i - mu_{s,i}); summarised by the posterior median (the per-draw R²
    is right-skewed). Built on the fitted means, not the noisy predictive draws,
    so it is the fraction of outcome variance the model explains and stays in
    [0, 1]. `mu_flat` is (S, n_obs).

    Falls back to the classical 1 - Var(resid)/Var(y) on the predictive mean
    when per-draw fitted means are not supplied; the two coincide only when
    fitted values and residuals are uncorrelated, which a shrunk posterior fit
    does not guarantee, so the fallback is an approximation.
    """
    if mu_flat is None:
        return float(1.0 - np.var(resid) / np.var(scores))
    var_fit = mu_flat.var(axis=1)
    var_res = (scores[None, :] - mu_flat).var(axis=1)
    return float(np.median(var_fit / (var_fit + var_res)))


def compute_gof(y_rep_flat: np.ndarray, data: ECIData,
                mu_flat: np.ndarray | None = None,
                log_lik_flat: np.ndarray | None = None,
                integrated=None) -> GoFResults:
    """Fit metrics and the calibration PIT. `integrated` (`integrated_pit.for_idata` of the same
    chains) gives the integrated leave-one-out PIT, the one to report. Without it,
    `log_lik_flat` (`pointwise_log_lik` of the same trace, same `max_draws`) gives the PSIS one,
    and without either the PIT is in-sample. Every non-boundary row enters the summaries;
    `pit_n_pareto_k_high` counts those whose Pareto k exceeds config.PIT_PARETO_K_MAX."""
    y_pred_mean = y_rep_flat.mean(axis=0)
    if log_lik_flat is not None and log_lik_flat.shape != y_rep_flat.shape:
        raise ValueError(f"log-likelihood draws {log_lik_flat.shape} do not match the "
                         f"predictive draws {y_rep_flat.shape}: thin both with the same "
                         "max_draws")
    keep = ~boundary_mask(data)
    if integrated is not None:
        w, pareto_k = loo_weights(integrated.log_dens[:, keep])
        pit_all = np.clip((w * integrated.below[:, keep]).sum(axis=0), 0.0, 1.0)
        pit, kind = pit_all, "loo-integrated"
    elif log_lik_flat is None:
        pit_all = pit_values(y_rep_flat, data.scores, boundary_mask(data), ties=tie_shares(data))
        pareto_k = None
        pit, kind = pit_all, "in-sample"
    else:
        pit_all, pareto_k = pit_values(y_rep_flat, data.scores, boundary_mask(data),
                                       log_lik_flat=log_lik_flat, ties=tie_shares(data))
        pit, kind = pit_all, "loo-psis"
    resid = data.scores - y_pred_mean

    # A data set of boundary rows only leaves nothing to summarise.
    ks_stat, ks_p = kstest(pit, "uniform") if pit.size else (float("nan"), float("nan"))

    # Posterior probability that the zero-score rows would be replicated at or
    # below the diagnostic threshold — calibration check for the boundary points.
    if data.zero_score_mask.any():
        zero_below_c = float(
            (y_rep_flat[:, data.zero_score_mask] <= data.zero_diag_threshold).mean()
        )
    else:
        zero_below_c = float("nan")

    metrics = {
        "n_obs":                       int(data.n_obs),
        "n_nonzero_score":             int((~data.zero_score_mask).sum()),
        "n_zero_score":                int(data.zero_score_mask.sum()),
        "n_one_score":                 int((data.scores >= 1.0 - ECI_EPS).sum()),
        "zero_diag_threshold":         float(data.zero_diag_threshold),
        "rmse":                        float(np.sqrt(np.mean(resid ** 2))),
        "mae":                         float(np.mean(np.abs(resid))),
        "bayesian_r2":                 _bayesian_r2(mu_flat, data.scores, resid),
        "ks_stat":                     float(ks_stat),
        "ks_p":                        float(ks_p),
        "pit_mean":                    float(pit.mean()) if pit.size else float("nan"),
        "pit_var":                     float(pit.var()) if pit.size else float("nan"),
        "pit_kind":                    kind,
        "pit_n":                       int(pit.size),
        "pit_n_pareto_k_high":         0 if pareto_k is None
                                       else int((pareto_k > PIT_PARETO_K_MAX).sum()),
        "zero_pred_below_threshold":   zero_below_c,
    }
    if integrated is not None:
        # Human tiers: their ordered prior is not integrated, their weights are plain PSIS.
        metrics["pit_n_not_integrated"] = int((~integrated.integrated[keep]).sum())
    return GoFResults(
        y_rep_flat=y_rep_flat, y_pred_mean=y_pred_mean, pit=pit, metrics=metrics,
        pit_all=pit_all, pareto_k=pareto_k,
    )

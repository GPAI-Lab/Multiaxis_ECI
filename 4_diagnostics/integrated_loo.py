"""Integrated leave-one-out of a K-axis MIRT fit: each score's own latent block integrated out.

PSIS-LOO on the K=4 flagship leaves 14% of the observations with a Pareto k above 0.7. A score
moves the ability of its model a lot when the model has few scores, so the full posterior covers
the leave-one-out posterior poorly in exactly that direction. The remedy the literature gives for
latent-variable models (Vehtari et al. 2016, JMLR; Merkle, Furr & Rabe-Hesketh 2019; the `loo`
documentation for hierarchical models) is to integrate that direction out, and importance-sample
only what is left:

    p(y_i | y_-i) = E_{phi ~ p(phi | y_-i)} p(y_i | y_-i, phi),

with phi every parameter but the score's latent block, so the weights are 1 / p(y_i | y_-i, phi_s)
(Pareto-smoothed), much flatter than 1 / p(y_i | theta_s).

The latent block of a score is
  * for a model of a release chain: its release's level psi (K-vector), which every variant of
    the release shares. Its conditional prior given phi is Gaussian: the Brownian lineage step
    from its parent, N(psi_parent + drift*dt, spread^2*dt), times one such factor per child
    (a founder's own base is one entry of the ZeroSumNormal, taken as N(0, 1));
  * for a model outside the chains: its theta, prior N(0, I) (the ZeroSumNormal entry);
  * human tiers (ordered prior) are not integrated: their scores keep plain PSIS.
Under the skew-normal theta block (the K-axis default since 2026-10-20) the founders' bases and the
models outside the chains have a skew-normal prior per axis, SkewNormal(xi_k, omega_k, alpha_k) at
the draw's alpha, and a founder no incoming step (until 2026-10-26 it took a spurious one, from the
last node of the map: about 2,900 nats on a chain of the 2026-10-19 flagship). Under the
higher-order prior (--theta-general) the steps are correlated across axes and a cell is
lambda g + sqrt(1 - lambda^2) s, integrated as (s, g) (`block_priors`). Under --ceiling-noise the
curve stops at the draw's ceilings, mu = c + (d - c) sigmoid(eta). Under --general-sums every block
is built in (g, z) and the reported ability is its image theta = T x (theta_0 = g, theta_k =
g + sigma_k z_k): the blocks are integrated in x, where their priors are the ones above, and
the scores see them through the loadings A T. Each block's prior is checked
against the PyMC model's own (tests/test_integrated_loo.py).
For each draw, the block's conditional posterior (prior times every score of the block) is
approximated by a Laplace fit; removing score i gives its cavity Gaussian in closed form, and
since score i sees the block only through eta_i = A_i . (psi + offset) - D_i, the predictive
density p(y_i | y_-i, phi_s) is a one-dimensional Gauss-Hermite integral over eta_i. Nothing
is refitted, so every posterior mode of a trace is scored from its own chains. On the softmin
links (models/mirt.softmin_eta, `--link semicomp/noncomp`) eta is not linear in the block, and
each block is integrated by importance sampling on its Laplace fit instead (`softmin_block_is`).

    python 4_diagnostics/integrated_loo.py [--trace TRACE] [--groups A2:2,4,5 A1:0,1 B:7,8,9]

Under effort_noise (the fits' default since 2026-12-23, models/mirt.effort_filter) the variants of a
release share noise on a benchmark, so p(y_i | y_-i, phi) also conditions on the noise their scores
reveal, and each variant's own offset is integrated with its release's level: left at the draw's
value, it would have seen the score it is asked to predict. The noise's size on a benchmark, random
per release (`noise_tau`), is summed over the same three values as in the model. Every block of such
a fit is integrated by importance sampling (`correlated_block`), slower, on `--draws` draws a
chain. A fit without that
noise keeps the offsets at the draw's value unless `--integrate-offsets` asks for the same block,
the like-for-like setting to compare it with a fit that has it.

Every chain is scored alone and a group of chains (a mode, by default those of the modes file)
by the average of its chains: PSIS is optimistic with few draws where k is high, so groups are
compared at equal draws. Output in `diagnostics/` beside the trace:
`integrated_loo_<group>.csv` (elpd_i, the largest Pareto k over its chains, and the conditional
PSIS elpd_i and k) and `integrated_loo.json` (totals, per-chain totals and the Monte Carlo error
they imply, paired differences to the first group on every observation and on those with k < 0.7
in every group). A stuck chain (more than half its draws divergent) is not a posterior sample and
is left out of its group, a group of stuck chains only is left out (`_stuck_chains`): the pinned
fit's chain 35 (2026-11-03, step 5e-4, every draw divergent) sat where the numpy likelihood
overflows.

Checked on the flagship (2026-10-06): the numpy likelihood reproduces the trace's to 1e-9; on 721
real (score, draw) pairs the Laplace-cavity predictive matches a 200,000-sample importance
integral to +0.001 nats on average (90% within 0.03); where conditional PSIS is reliable
(k < 0.5) the two estimates agree, the gap shrinking with the draws (-0.013 nats per score at
400 draws, -0.006 at 1,200).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import expit, gammaln, log_ndtr, logsumexp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "2_model"))

from multiaxis_eci import config  # noqa: E402
from multiaxis_eci.persistence import reproduction_tol  # noqa: E402

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)   # probabilists' Hermite: weight exp(-x^2/2)
LOG_GH_W = np.log(GH_W / np.sqrt(2 * np.pi))
STUCK_DIV_FRAC = 0.5
NOISE_DRAWS = 200         # default draws per chain where the variants' offsets are integrated


# ── likelihood, in numpy, as models/mirt.py writes it ───────────────────────────────────────

def log_cdf_ratio(a, b, n, top):
    """log [P(k <= top) / P(k = top)] of Beta-binomials (1-D arrays), summed down from k = top by
    the ratio of successive probabilities."""
    term = np.ones_like(a)
    total = np.ones_like(a)
    for t_back in range(int(top.max(initial=0))):
        t = top - t_back                                               # from k = t to k = t - 1
        term = np.where(t > 0, term * t * (n - t + b) / ((n - t + 1.0) * (t - 1.0 + a)), 0.0)
        total = total + term
    return np.log(total)


def obs_loglik(eta, c, phi, n_items, k, y, d=1.0, cens=False):
    """log p(y | eta) of the fixed-c 3PL Beta-binomial (n_items > 0) / Beta (n_items == 0)
    likelihood, capped at the ceiling d (1 without --ceiling-noise); every argument broadcasts.
    `cens` True (item rows only): log P(k <= c N), a score raised to its chance floor under
    models/mirt.py's floor_censor."""
    mu = c + (d - c) * expit(eta)
    # 1 - mu written through expit(-eta): 1 - expit(eta) is exactly 0 from eta ~ 37 in float64, and
    # human tiers inside a fit reach eta ~ 100 (pinned human-merge fit, 2026-11-05)
    a, b = mu * phi, ((1.0 - d) + (d - c) * expit(-eta)) * phi
    return shape_loglik(a, b, c, n_items, k, y, cens)


def shape_loglik(a, b, c, n_items, k, y, cens=False):
    """`obs_loglik` from the shapes a = mu phi and b = (1 - mu) phi of the Beta."""
    is_b = n_items > 0
    n = np.where(is_b, n_items, 1.0)
    kk = np.where(is_b, k, 0.5)
    any_cens = np.any(cens)
    if any_cens:
        kk = np.where(cens, np.floor(c * n + 1e-9), kk)
    log_beta_ab = gammaln(a) + gammaln(b) - gammaln(a + b)
    binom = (gammaln(n + 1.0) - gammaln(kk + 1.0) - gammaln(n - kk + 1.0)
             + gammaln(kk + a) + gammaln(n - kk + b) - gammaln(n + a + b) - log_beta_ab)
    beta = (a - 1.0) * np.log(y) + (b - 1.0) * np.log1p(-y) - log_beta_ab
    out = np.where(is_b, binom, beta)
    if any_cens:
        m = np.broadcast_to(cens, out.shape)
        a1, b1, n1, k1 = (np.broadcast_to(x, out.shape)[m] for x in (a, b, n, kk))
        out[m] += log_cdf_ratio(a1, b1, n1, k1)
    return out


def eta_derivatives(eta, args, h: float = 1e-3):
    """First and second derivative of obs_loglik in eta, by central differences."""
    f0, fp, fm = obs_loglik(eta, *args), obs_loglik(eta + h, *args), obs_loglik(eta - h, *args)
    return f0, (fp - fm) / (2 * h), (fp - 2 * f0 + fm) / h ** 2


# ── the skew-normal prior of the exchangeable block ─────────────────────────────────────────

def skew_params(alpha):
    """(xi, omega) of the standardised skew-normal of shape alpha (models/mirt._theta_skew_cells)."""
    delta = alpha / np.sqrt(1 + alpha ** 2)
    omega = 1.0 / np.sqrt(1 - 2 * delta ** 2 / np.pi)
    return -omega * delta * np.sqrt(2 / np.pi), omega


def skew_terms(x, skew):
    """log density (up to its constant in x), gradient and second derivative of the skew-normal
    prior at x, per coordinate: z = (x - xi) / omega, t = alpha z, lambda = phi(t) / Phi(t),
    d/dx = (-z + alpha lambda) / omega, d2/dx2 = (-1 - alpha^2 lambda (t + lambda)) / omega^2."""
    xi, omega, alpha = skew
    z = (x - xi) / omega
    t = alpha * z
    log_cdf = log_ndtr(t)
    lam = np.exp(-0.5 * t ** 2 - 0.5 * np.log(2 * np.pi) - log_cdf)
    return (-0.5 * z ** 2 + log_cdf - np.log(omega),
            (-z + alpha * lam) / omega,
            (-1.0 - alpha ** 2 * lam * (t + lam)) / omega ** 2)


# ── one latent block, every draw at once ─────────────────────────────────────────────────────

def eta_jac(f, A_o, xo, D_o):
    """eta (S, J) of scores whose (offset-included) abilities are xo (S, J, K), and its
    gradient in xo (S, J, K): A_o for the linear link, s * softmax weights for the softmin
    links (models/mirt.softmin_eta, the per-axis offset f["offset"] included)."""
    if f["beta"] is None:
        return np.einsum("sjk,sjk->sj", A_o, xo) - D_o, A_o
    beta = f["beta"][:, None, None] if np.ndim(f["beta"]) else f["beta"]
    z = xo + f["offset"][:, None, :]
    s = A_o.sum(-1)
    lw = np.log(A_o + 1e-12) - np.log(s)[..., None] - beta * z
    lse = logsumexp(lw, axis=-1)
    pi = np.exp(lw - lse[..., None])
    b = beta[..., 0] if np.ndim(beta) else beta
    return -s * lse / b - D_o, s[..., None] * pi


def _gauss_natural(m0, p0, K):
    """The block's Gaussian prior factor as (P0 (S, K, K), h (S, K)), log factor -x'P0x/2 + h'x:
    from a mean and a diagonal precision (S, K), or from p0 = (P0, h) already full, the form the
    higher-order prior gives (`general_blocks`), whose precision can be singular in the block."""
    if isinstance(p0, tuple):
        return p0
    return p0[:, :, None] * np.eye(K), p0 * m0


def block_predictive(f, A_o, off, D_o, args, m0, p0, x0, iters: int = 10, skew=None, rng=None):
    """log p(y_i | y_-i, phi_s) for every score i of one latent block and every draw s.

    A_o (S, J, K) loadings of the block's J scores, off (S, J, K) the per-score offset added to
    the block value (a variant's offset from its release level; 0 outside the chains), D_o (S, J)
    difficulties, args the per-score likelihood inputs broadcast to (S, J), m0 / p0 (S, K) the
    block's Gaussian prior mean and precision (diagonal), x0 (S, K) a starting value (the draw's
    own block value), skew None or (xi, omega, alpha) (S, K) of a skew-normal prior factor on
    top of the Gaussian one (`skew_terms`). p0 may instead be (P0, h), a full precision and its
    natural mean term (`_gauss_natural`; m0 is then unused). Returns (S, J), or with `rng` the pair
    of that and eta_i drawn from the block without score i (S, J), what the LOO-PIT replicates a
    score from (`integrated_draws`). On a softmin link eta is not linear in the block: the
    Laplace fit is Gauss-Newton on its gradient J (`eta_jac`) and serves as the proposal of
    `softmin_block_is`; on the linear link J = A_o and the cavity is exact as before.
    """
    K = x0.shape[1]
    P0, h = _gauss_natural(m0, p0, K)
    eye = np.eye(K)
    x = x0.copy()
    for _ in range(iters):
        eta, J = eta_jac(f, A_o, x[:, None, :] + off, D_o)
        _, d1, d2 = eta_derivatives(eta, args)
        w = np.maximum(-d2, 1e-8)                                 # curvature, kept positive
        grad = np.einsum("sj,sjk->sk", d1, J) + h - np.einsum("skl,sl->sk", P0, x)
        pp = P0
        if skew is not None:
            _, g1, g2 = skew_terms(x, skew)
            grad, pp = grad + g1, P0 + np.maximum(-g2, 1e-8)[:, :, None] * eye
        P = np.einsum("sj,sjk,sjl->skl", w, J, J) + pp
        step = np.clip(np.linalg.solve(P, grad[..., None])[..., 0], -1.0, 1.0)   # damped
        x = x + step
        if np.abs(step).max() < 1e-6:
            break
    eta, J = eta_jac(f, A_o, x[:, None, :] + off, D_o)
    _, d1, d2 = eta_derivatives(eta, args)
    w = np.maximum(-d2, 1e-8)
    pp = P0 if skew is None else P0 + np.maximum(-skew_terms(x, skew)[2], 1e-8)[:, :, None] * eye
    P = np.einsum("sj,sjk,sjl->skl", w, J, J) + pp
    Sigma = np.linalg.inv(P)
    if f["beta"] is not None or skew is not None:
        # a softmin link, or a skew-normal prior: the conditional posterior is skewed, and the
        # Laplace cavity misses the exact integral by up to 0.1 nats a score (tests)
        return softmin_block_is(f, A_o, off, D_o, args, P0, h, x, Sigma, skew=skew, rng=rng)
    v_full = np.einsum("sjk,skl,sjl->sj", J, Sigma, J)            # J_i' Sigma J_i
    # Cavity of score i (Sherman-Morrison): drop its curvature and its pull on the mode.
    v_cav = v_full / (1.0 - w * v_full)
    m_cav = eta - d1 * v_cav
    nodes = m_cav[..., None] + np.sqrt(v_cav)[..., None] * GH_X       # (S, J, Q)
    ll = obs_loglik(nodes, *[a[..., None] for a in args])
    out = logsumexp(ll + LOG_GH_W, axis=-1)
    return out if rng is None else (out, m_cav + np.sqrt(v_cav) * rng.standard_normal(m_cav.shape))


# Importance sampling of a softmin-link block. Against exact grid integration on 2-D blocks
# (tests/test_integrated_loo.py), the largest per-score error on ONE posterior draw is about
# 0.1 nats at 256 draws, 0.05 at 1,024 with the proposal covariance doubled in scale, 0.03 at
# 4,096; averaging over the posterior draws shrinks it further.
IS_DRAWS = 1024       # importance draws per posterior draw and block
IS_INFLATE = 2.0      # proposal scale over the Laplace covariance
IS_CHUNK = 16         # posterior draws per chunk (memory: chunk x IS_DRAWS x J x K)
_IS_Z = np.random.default_rng(20261007).standard_t(5, size=(IS_DRAWS, 8))


def softmin_block_is(f, A_o, off, D_o, args, P0, h, x, Sigma, skew=None, rng=None):
    """The integrated predictive of a softmin-link block by importance sampling: the block's
    conditional posterior is far from Gaussian there (the minimum switches axes away from the
    mode, so a Laplace or cubature cavity misses it by 0.1 to 0.4 nats a score), so the exact
    integral is estimated instead, with a proposal of independent t(5) coordinates on the Laplace fit (covariance
    inflated by IS_INFLATE**2) and every score of the block scored on the same draws:
    log p(y_i | y_-i) = LSE(log w) - LSE(log w - ll_i), w = prior * prod_j p(y_j | x) / q(x).
    The Gaussian prior factor comes in natural form, P0 (S, K, K) and h (S, K). With `rng`, also
    one eta_i per posterior draw and score, resampled with the weights w / p(y_i | x) of the block
    without score i."""
    from multiaxis_eci.models.mirt import softmin_eta
    S, J, K = A_o.shape
    z = _IS_Z[:, :K]
    out, eta_cav = np.empty((S, J)), np.empty((S, J))
    for a in range(0, S, IS_CHUNK):
        sl = slice(a, a + IS_CHUNK)
        L = np.linalg.cholesky(Sigma[sl] * IS_INFLATE ** 2 + 1e-10 * np.eye(K))   # (s, K, K)
        xs = x[sl, None, :] + np.einsum("mk,slk->sml", z, L)                 # (s, M, K)
        # log q: independent t(5) coordinates through L, up to a constant shared by every draw
        logdet = np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1)          # (s,)
        logq = -logdet[:, None] - 3.0 * np.log1p(z ** 2 / 5).sum(-1)[None, :]
        logprior = (-0.5 * np.einsum("smk,skl,sml->sm", xs, P0[sl], xs)
                    + np.einsum("smk,sk->sm", xs, h[sl]))
        if skew is not None:
            logprior = logprior + skew_terms(xs, tuple(s_[sl, None, :] for s_ in skew))[0].sum(-1)
        if f["beta"] is None:                                                 # linear link
            th = xs[:, :, None, :] + off[sl, None]
            eta = np.einsum("smjk,sjk->smj", th, A_o[sl]) - D_o[sl, None, :]
        else:
            beta = f["beta"][sl, None, None]
            th = xs[:, :, None, :] + off[sl, None] + f["offset"][sl, None, None, :]
            eta = softmin_eta(A_o[sl, None], th, D_o[sl, None], beta)        # (s, M, J)
        ll = obs_loglik(eta, *[np.asarray(g)[sl, None] for g in args])
        lw = logprior + ll.sum(-1) - logq                                     # (s, M)
        lc = lw[..., None] - ll                                               # (s, M, J)
        out[sl] = logsumexp(lw, axis=1)[:, None] - logsumexp(lc, axis=1)
        if rng is not None:
            cum = np.exp(lc - lc.max(axis=1, keepdims=True)).cumsum(axis=1)
            pick = (cum < rng.uniform(size=(len(xs), 1, J)) * cum[:, -1:]).sum(axis=1)
            eta_cav[sl] = np.take_along_axis(eta, np.minimum(pick, z.shape[0] - 1)[:, None], 1)[:, 0]
    return out if rng is None else (out, eta_cav)


# ── the noise correlated between effort variants (models/mirt.effort_filter) ─────────────────

NOISE_IS_DRAWS = 512      # importance draws per posterior draw and block
NOISE_IS_CHUNK = 8        # posterior draws per chunk
NOISE_IS_DF = 8.0         # degrees of freedom of the multivariate t proposal


def group_correlation(rho, gaps):
    """(S, k, k): the noise correlations rho^(effort distance) of a group of `effort_chains`."""
    pos = np.cumsum(gaps)
    return rho[:, None, None] ** np.abs(pos[:, None] - pos[None, :])


def cell_loglik(mu, prec, scale, c, n_items, k, y, cens, cells: bool = False):
    """`shape_loglik` of one score of mean mu and precision prec on n_items * scale questions, as the
    probability of its cell of width 1 / n_items: integrated over the cell with `cells`
    (models/mirt.beta_cell_logp), read at its middle without (`scaled_items_logp`)."""
    from multiaxis_eci.models.mirt import NUMPY, beta_cell_logp, cell_shapes, score_cells
    a, b = mu * prec, (1.0 - mu) * prec
    if cens or n_items <= 0:
        return shape_loglik(a, b, c, n_items, k, y, np.asarray(cens))
    if cells:
        (_, lo, hi), = score_cells([k / n_items], [n_items])
        return beta_cell_logp(*cell_shapes(mu, prec, scale, n_items), lo[0], hi[0], NUMPY)
    cell = scale if 0 < k < n_items else 0.5 * scale + 0.5
    return shape_loglik(a, b, c, n_items * scale, k * scale, y) + np.log(cell)


def noise_filter(mus, var4, R, kappa, obs, min_4v=config.NOISE_MIN_4V, cells: bool = True):
    """The filter of models/mirt.effort_filter on one group, its scores taken in the order given:
    each score's log density, expected score, precision and factor on the item count, given the
    ones before it.

    mus (S, M, k) the expected scores without the shared noise, var4 (S, k) = 4 sigma^2 with the
    noise's size in it, R (S, k, k) the noise correlations, kappa (S,) the shared part of the question
    sampling, `obs` the scores' (c, n_items, k, y01, y, cens), each (k,). The whole covariance of
    the group's noises is carried, not the last one's variance only, so any order can be taken:
    with the score to predict last, its density is the one given all others. `min_4v` and `cells`
    (build_mirt_model's noise_cells) are the fit's."""
    c_b, n_items, k_ok, y01, y, cens = obs
    eps, J, kap = 1e-9, mus.shape[-1], np.reshape(kappa, (-1, 1))
    m = np.zeros(mus.shape)
    P = np.broadcast_to(R[:, None], mus.shape + (J,)).copy()

    def common(x, w4, iv):
        """(s^2, v, sd of the noise the variants have in common) at expected score x"""
        v = np.maximum(4.0 * x * (1.0 - x), min_4v) / 4.0
        s2 = w4 * v
        return s2, v, np.sqrt(s2 + kap * iv * np.maximum(v - s2, 0.0))
    lls, means, precs, scales = [], [], [], []
    for t in range(J):
        w4, iv = var4[:, None, t], 1.0 / n_items[t] if n_items[t] > 0 else 0.0
        mu, share = mus[..., t], np.maximum(P[..., t, t], 1e-4)
        if t:
            x = np.clip(mu, eps, 1.0 - eps)
            _, v, sd = common(x, w4, iv)
            shift = np.clip(sd / v * m[..., t], -30.0, 30.0)
            mu = eps + (1.0 - 2.0 * eps) * expit(np.log(x) - np.log1p(-x) + shift)
        s2, v, sd = common(mu, w4, iv)
        own = (1.0 - kap) * iv * np.maximum(v - s2 * share, 0.0)
        var = np.minimum(sd ** 2 * share, v) + own
        noise, scale = s2, np.ones_like(kap)
        if t:
            left = iv if cens[t] else (1.0 - kap) * iv
            noise = np.clip((var - left * v) / (1.0 - left), 1e-7 * v, v)
            scale = scale if cens[t] or iv == 0 else 1.0 / (1.0 - kap)
        prec = np.maximum(s2 / (w4 * noise) if t else 1.0 / w4, 1.02) - 1.0
        lls.append(cell_loglik(mu, prec, scale, c_b[t], n_items[t], k_ok[t], y[t], bool(cens[t]),
                               cells and t > 0))
        means.append(mu)
        precs.append(prec)
        scales.append(scale)
        if t == J - 1:
            break
        sd_mid = common(0.5 * (mu + y01[t]), w4, iv)[2]
        col = P[..., :, t].copy()
        m += (col * (sd / var)[..., None]) * ((y01[t] - mu) * sd / sd_mid)[..., None]
        gain = col * (sd ** 2 / np.maximum(var, sd ** 2 * share))[..., None]
        P -= gain[..., :, None] * col[..., None, :]
    return lls, means, precs, scales


def noise_sizes(f):
    """[(log weight, factor on sigma^2 (S,))] of the sizes the noise of a release on a benchmark can take
    (models/mirt.NOISE_SIZE_NODES)."""
    from multiaxis_eci.models.mirt import NOISE_SIZE_NODES, noise_size_factors
    return [(np.log(w), x ** 2)
            for (_, w), x in zip(NOISE_SIZE_NODES, noise_size_factors(f["tau"]))]


def unit_terms(mus, var4, R, kappa, obs, factors, last=None, min_4v=config.NOISE_MIN_4V,
               cells: bool = True):
    """The scores of one release on one benchmark, summed over the noise's sizes. In the order
    of effort (`last` None): their joint log density. With score `last` taken last: (log density of
    the others, log density of `last` given the others, and per size (..., Q): the log weight of
    the size given the others, the mean, the precision and the item factor of `last`)."""
    J = mus.shape[-1]
    o = np.arange(J) if last is None else np.r_[np.delete(np.arange(J), last), last]
    sub = tuple(np.asarray(a)[o] for a in obs)
    res = [noise_filter(mus[..., o], var4[:, o] * x[:, None], R[:, o][:, :, o], kappa, sub, min_4v, cells)
           for _, x in factors]
    log_w = np.array([w for w, _ in factors])
    whole = np.stack([sum(r[0]) for r in res], -1) + log_w
    if last is None:
        return logsumexp(whole, axis=-1)
    rest = np.stack([sum(r[0][:-1]) + np.zeros(mus.shape[:-1]) for r in res], -1) + log_w
    lr = logsumexp(rest, axis=-1)
    shape = [np.stack([np.broadcast_to(r[i][-1], mus.shape[:-1]) for r in res], -1) for i in (1, 2, 3)]
    return lr, logsumexp(whole, axis=-1) - lr, rest, *shape


def score_units(f, obs):
    """The scores `obs` grouped by release and benchmark: [(positions in `obs` in the order of
    effort, (S, k, k) noise correlations)], a score alone included."""
    where = {int(o): j for j, o in enumerate(obs)}
    units = [(np.array([where[int(r)] for r in rows]), group_correlation(f["rho"], gaps))
             for rows, gaps in f["chains"] if int(rows[0]) in where]
    alone = np.setdiff1d(np.arange(len(obs)), np.concatenate([g for g, _ in units]) if units else [])
    return units + [(np.array([j]), np.ones((f["S"], 1, 1))) for j in alone]


def _obs_of(f, rows):
    """The likelihood inputs of `noise_filter` for some observations."""
    return (f["c"][rows], f["n_items"][rows], f["k"][rows],
            np.clip(f["data"].scores[rows], 0.0, 1.0), f["y"][rows], f["cens"][rows])


def with_own_offsets(f, blk):
    """A block of `block_priors` with the own offset of each of its (release, variant) groups added
    to it: (design (S, J, D), constant (S, J), P0 (S, D, D), h (S, D), start (S, D)), the abilities'
    part first. An offset is Normal(its effort level's mean, sd^2), correlated across the axes as
    the steps are under the higher-order prior; a model outside the chains has none."""
    d, lin, S, K = f["data"], f["lin"], f["S"], f["A"].shape[2]
    obs, off, b = blk["obs"], blk["off"], d.bench_idx[blk["obs"]]
    A_o, const = f["A"][:, b], -f["D"][:, b]
    base = A_o if blk["M"] is None else np.einsum("sjk,skl->sjl", A_o, blk["M"])
    P0, h = blk["prior"]
    row_of = {} if lin is None else dict(zip(np.asarray(lin.row_idx).tolist(), range(len(lin.row_idx))))
    rows = [row_of.get(int(m)) for m in d.model_idx[obs]]
    if f["offset_z"] is None or rows[0] is None:
        return base, const + np.einsum("sjk,sjk->sj", A_o, off), P0, h, blk["x0"]
    group = np.asarray(lin.offset_group)[np.array(rows)]
    groups, B = np.unique(group), base.shape[2]
    D = B + K * len(groups)
    X, P, H, x = np.zeros((S, len(obs), D)), np.zeros((S, D, D)), np.zeros((S, D)), np.zeros((S, D))
    X[:, :, :B], P[:, :B, :B], H[:, :B], x[:, :B] = base, P0, h, blk["x0"]
    for i, g in enumerate(groups):
        w, js = slice(B + K * i, B + K * (i + 1)), np.flatnonzero(group == g)
        X[:, js, w] = A_o[:, js]
        x[:, w] = off[:, js[0]]
        sd = f["offset_sd"][:, g]
        Q = (np.eye(K) if f["R_inv"] is None else f["R_inv"]) / sd[:, None, None] ** 2
        P[:, w, w] = Q
        H[:, w] = np.einsum("skl,sl->sk", Q, off[:, js[0]] - sd[:, None] * f["offset_z"][:, g])
    return X, const, P, H, x


def correlated_block(f, blk, rng=None, n_is: int = NOISE_IS_DRAWS, ess=None):
    """log p(y_i | y_-i, phi_s) of the scores of one block, (S, J), whose noises are correlated
    within the groups of `f["chains"]`, the variants' own offsets integrated with the block
    (`with_own_offsets`). With `rng`, also the expected score, the precision and the factor on the
    item count each score is replicated from, drawn from the block without it.

    Importance sampling, every score on the same draws: the proposal is a multivariate t around a
    Gauss-Newton fit whose working covariance has the groups' correlations; with W the weight of a
    draw without score i (its group's joint density replaced by that of the others),
    log p(y_i | y_-i) = LSE(W + log p(y_i | others, x)) - LSE(W). `ess`: a list to append the mean
    effective sample size of the block's own posterior to."""
    obs, skew = blk["obs"], blk["skew"]
    d, S, J = f["data"], f["S"], len(obs)
    X, const, P0, h, x = with_own_offsets(f, blk)
    x, D, B = x.copy(), X.shape[2], blk["x0"].shape[1]
    b = d.bench_idx[obs]
    phi, ceil = f["phi"][:, b], f["ceil"][:, b]
    c, n_items, k_ok, y01, y, cens = _obs_of(f, obs)
    noisy = f["tau"] is not None                   # else independent noises of one size
    units, factors = (score_units(f, obs), noise_sizes(f)) if noisy else ([], [])
    kappa = f["kappa"] if noisy else np.zeros(S)
    corr = np.broadcast_to(np.eye(J), (S, J, J)).copy()
    for g, R in units:
        corr[np.ix_(range(S), g, g)] = R

    for _ in range(30):                                                   # the Gauss-Newton fit
        p = expit(np.einsum("sjk,sk->sj", X, x) + const)
        mu = np.clip(c + (ceil - c) * p, 1e-6, 1.0 - 1e-6)
        v = mu * (1.0 - mu)
        items = np.where(n_items > 0, v * phi / (1.0 + phi) / np.maximum(n_items, 1.0), 0.0)
        s = np.sqrt(v / (1.0 + phi) + kappa[:, None] * items)
        V = s[:, :, None] * corr * s[:, None, :]
        V[:, range(J), range(J)] += (1.0 - kappa[:, None]) * items
        GX = ((ceil - c) * p * (1.0 - p))[:, :, None] * X
        VG = np.linalg.solve(V, GX)
        grad = np.einsum("sjk,sj->sk", VG, y01 - mu) + h - np.einsum("skl,sl->sk", P0, x)
        P = np.einsum("sjk,sjl->skl", VG, GX) + P0
        if skew is not None:
            _, g1, g2 = skew_terms(x[:, :B], skew)
            grad[:, :B] += g1
            P[:, range(B), range(B)] += np.maximum(-g2, 1e-8)
        step = np.clip(np.linalg.solve(P, grad[..., None])[..., 0], -1.0, 1.0)
        x += step
        if np.abs(step).max() < 1e-4:
            break
    draws = np.random.default_rng([20261223, D])
    z = draws.standard_normal((n_is, D)) / np.sqrt(draws.chisquare(NOISE_IS_DF, (n_is, 1)) / NOISE_IS_DF)
    logq = -0.5 * (NOISE_IS_DF + D) * np.log1p((z ** 2).sum(-1) / NOISE_IS_DF)
    L = np.linalg.cholesky(np.linalg.inv(P) * (1.0 + 1.0 / np.sqrt(D)) ** 2 + 1e-10 * np.eye(D))

    out, *reps = (np.empty((S, J)) for _ in range(4))
    for a in range(0, S, NOISE_IS_CHUNK):
        sl = slice(a, a + NOISE_IS_CHUNK)
        xs = x[sl, None] + np.einsum("mk,slk->sml", z, L[sl])                      # (s, M, D)
        lp = (-0.5 * np.einsum("smk,skl,sml->sm", xs, P0[sl], xs, optimize=True)
              + np.einsum("smk,sk->sm", xs, h[sl]) - logq)
        if skew is not None:
            lp = lp + skew_terms(xs[..., :B], tuple(q[sl, None, :] for q in skew))[0].sum(-1)
        eta = np.einsum("smk,sjk->smj", xs, X[sl]) + const[sl, None]
        mus = c + (ceil[sl, None] - c) * expit(eta)
        if noisy:
            var4, facs = 1.0 / (1.0 + phi[sl]), [(w, q[sl]) for w, q in factors]
            dens, rest, joint = (np.empty(mus.shape) for _ in range(3))
            picks = {}
            tot = lp
            for g, R in units:
                args = (mus[..., g], var4[:, g], R[sl], kappa[sl], _obs_of(f, obs[g]), facs)
                for t, j in enumerate(g):
                    rest[..., j], dens[..., j], *picks[j] = unit_terms(
                        *args, last=t, min_4v=f["min_4v"], cells=f["cells"])
                # the model's order, by effort, is the one that takes the last score last
                whole = rest[..., g[-1]] + dens[..., g[-1]]
                tot = tot + whole
                joint[..., g] = whole[..., None]
        else:
            dens = obs_loglik(eta, c, phi[sl, None], n_items, k_ok, y, ceil[sl, None], cens)
            joint, rest, tot = dens, 0.0, lp + dens.sum(-1)
        W = tot[..., None] - joint + rest                                          # (s, M, J)
        out[sl] = logsumexp(W + dens, axis=1) - logsumexp(W, axis=1)
        if ess is not None:
            w = np.exp(tot - logsumexp(tot, axis=1)[:, None])
            ess.append((1.0 / (w ** 2).sum(1)).mean())
        if rng is None:
            continue
        cum = np.exp(W - W.max(axis=1, keepdims=True)).cumsum(axis=1)
        pick = (cum < rng.uniform(size=(len(xs), 1, J)) * cum[:, -1:]).sum(axis=1)
        pick = np.minimum(pick, n_is - 1)
        r_s = np.arange(len(xs))
        for j in range(J):
            if noisy:                                       # a draw, then a size given the others
                log_q, *shape = (v[r_s, pick[:, j]] for v in picks[j])
                size = (log_q + rng.gumbel(size=log_q.shape)).argmax(-1)
                vals = [v[r_s, size] for v in shape]
            else:
                vals = [mus[r_s, pick[:, j], j], phi[sl, j], 1.0]
            for kept, v in zip(reps, vals):
                kept[sl, j] = v
    return out if rng is None else (out, *reps)


# ── the fit's blocks ────────────────────────────────────────────────────────────────────────

def lineage_graph(lin):
    """Per node: parent node (-1 for a founder), the delta column into it, and its children."""
    n_nodes = lin.n_nodes
    path = [set(np.flatnonzero(lin.C[n])) for n in range(n_nodes)]
    chain = lin.B.argmax(axis=1)
    parent = np.full(n_nodes, -1)
    d_in = np.full(n_nodes, -1)
    for n in range(n_nodes):
        if not path[n]:
            continue
        for q in range(n_nodes):
            if chain[q] == chain[n] and len(path[q]) == len(path[n]) - 1 and path[q] < path[n]:
                parent[n] = q
                d_in[n] = next(iter(path[n] - path[q]))
                break
        if parent[n] < 0:
            raise ValueError(f"node {n}: no parent found in its chain")
    children = [np.flatnonzero(parent == n) for n in range(n_nodes)]
    return parent, d_in, children


def soft_link(spec) -> bool:
    return spec.link in ("semicomp", "noncomp", "semicomp0")


def load_fit(trace_path: Path, chains: list[int], lineage_map: Path | None = None,
             max_draws: int | None = None):
    """The arrays of some chains of a K-axis trace: its `fit_context` and its `fit_arrays`."""
    ctx = fit_context(trace_path, lineage_map)
    with xr.open_dataset(trace_path, group="posterior") as post:
        return fit_arrays(post, chains, ctx, max_draws)


def fit_arrays(post, chains: list[int], ctx: dict, max_draws: int | None = None) -> dict:
    """`assemble_fit` on the posterior draws of `chains`, `max_draws` evenly spaced ones each."""
    from multiaxis_eci.models.mirt import trace_softmin
    p = thin_draws(post.isel(chain=chains), max_draws)
    return assemble_fit(draws_getter(p), p.sizes["chain"] * p.sizes["draw"], soft=trace_softmin(p),
                        **ctx)


def canonical_context(data, floor_c, binomial_n, releases, human_order,
                      floor_censor: bool = False,
                      noise_min_4v: float = config.NOISE_MIN_4V, noise_cells: bool = True) -> dict:
    """The context of a canonical K=1 fit (3_fit/fit.py --preset canonical), whose trace holds no
    spec: `releases` its release nodes (None without them), never linked to one another."""
    from multiaxis_eci.models.mirt import _human_structure
    names = data.mlookup.sort_values("model_idx")["model"].tolist()
    hs = _human_structure(human_order, names)
    return dict(data=data, lin=None if releases is None else unlinked(releases),
                human_rows=np.asarray(hs[0]) if hs is not None else np.array([], dtype=int),
                floor_c=floor_c, binomial_n=binomial_n, floor_censor=floor_censor,
                noise_min_4v=noise_min_4v, noise_cells=noise_cells)


def fit_context(trace_path: Path, lineage_map: Path | None = None) -> dict:
    """The data and structure a K-axis trace was sampled with, the keyword arguments of
    `assemble_fit` that do not depend on the draws. Exits on a fit outside what is integrated."""
    from multiaxis_eci.analysis.fitspec import FitSpec, sampled_human_order
    from multiaxis_eci.lineage import trace_lineage_structure
    from multiaxis_eci.models.mirt import _human_structure

    post_all = xr.open_dataset(trace_path, group="posterior")
    spec = FitSpec.from_trace(az.InferenceData(posterior=post_all), trace_path)
    if spec.time_prior or spec.theta_pos or spec.theta_t \
            or spec.link not in ("linear", "semicomp", "noncomp", "semicomp0") \
            or spec.known_se or spec.censor_bounds or spec.private_bases \
            or (spec.lineage_prior and not spec.lineage_bm):
        # private_bases: the founders' bases are private Normal(0, 1), not the exchangeable
        # block's cells `block_priors` gives them
        raise SystemExit("integrated_loo covers the flagship's specification only")
    if spec.orthogonal:
        # The Potential's gradient on a held-out block is about -r theta, r ~ 1/sqrt(N), and its
        # curvature O(1/N): its effect on each predictive is far below the Monte Carlo error.
        print("  note: --orthogonal fit: the integrated predictive leaves out the orthogonality "
              "Potential (an O(1/N) term per test-taker)", flush=True)
    data, floor_c, _ = spec.load_data(az.InferenceData(posterior=post_all))
    # the map the trace was sampled with (frozen beside it), its chains checked against the trace
    lin = (trace_lineage_structure(data.mlookup, trace_path, post_all, csv_path=lineage_map)
           if spec.lineage_prior else None)          # a fit without chains: every model a cell
    names = data.mlookup.sort_values("model_idx")["model"].tolist()
    hs = _human_structure(sampled_human_order(post_all, spec), names)
    human_rows = np.asarray(hs[0]) if hs is not None else np.array([], dtype=int)
    return dict(data=data, lin=lin, human_rows=human_rows, floor_c=floor_c,
                binomial_n=spec.binomial_n(data), general=spec.theta_general,
                general_sums=spec.general_sums, floor_censor=spec.floor_censor,
                noise_min_4v=spec.noise_min_4v, noise_cells=spec.noise_cells)


def thin_draws(ds, max_draws: int | None):
    """`max_draws` evenly spaced draws of each chain (all of them by default)."""
    n = ds.sizes["draw"]
    if max_draws is None or n <= max_draws:
        return ds
    return ds.isel(draw=np.linspace(0, n - 1, max_draws).astype(int))


def draws_getter(p):
    """`get(name)` -> (S, ...) draws of a posterior variable, None when absent."""
    S = p.sizes["chain"] * p.sizes["draw"]

    def get(v):   # float64: a float32 trace's expit(eta) is exactly 1 from eta ~ 17 (b = 0, NaN)
        return (p[v].values.reshape(S, *p[v].shape[2:]).astype(np.float64, copy=False)
                if v in p else None)
    return get


def unlinked(lin):
    """The lineage structure of a fit with release nodes and no links between them (the canonical
    K=1 fit, models/mirt._release_block): every node is the founder of a chain of its own."""
    import dataclasses
    n = lin.n_nodes
    return dataclasses.replace(lin, B=np.eye(n), C=np.zeros((n, 0)), delta_dt=np.zeros(0),
                               n_chains=n, n_deltas=0)


def assemble_fit(get, S: int, data, lin, human_rows, floor_c, binomial_n, general: bool = False,
                 soft=None, general_sums: bool = False, floor_censor: bool = False,
                 noise_min_4v: float = config.NOISE_MIN_4V, noise_cells: bool = True) -> dict:
    """The arrays the integrated LOO reads, from `get(name)` -> (S, ...) draws of a model
    variable (None when absent): the trace's posterior in `load_fit`, a point of the PyMC model
    in the tests. The release levels psi are rebuilt from the lineage variables as
    models/mirt._lineage_block builds them. Under general_sums `theta` and `A` are returned in
    the blocks' (g, z) coordinates: x = T^-1 theta and A T, so eta = A theta - D is unchanged."""
    A, theta, D, phi = get("A"), get("theta"), get("D"), get("phi_b")
    if general_sums:
        # theta = T x, T = [[1, 0], [1, diag(sigma)]] (models/mirt._assemble_theta)
        if soft is not None:
            raise SystemExit("integrated_loo: --general-sums on a softmin link is not covered")
        K = A.shape[2]
        T = np.zeros((S, K, K))
        T[:, :, 0] = 1.0
        T[:, 1:, 1:] = get("theta_dev_sd")[:, :, None] * np.eye(K - 1)
        A = np.einsum("sbk,skl->sbl", A, T)
        theta = np.einsum("skl,snl->snk", np.linalg.inv(T), theta)
    ceil = get("ceiling_d")
    ceil = np.ones_like(D) if ceil is None else ceil
    skew = None
    if get("theta_skew_alpha") is not None:
        alpha = get("theta_skew_alpha")
        xi, omega = skew_params(alpha)
        skew = (xi, omega, alpha)
    base, z = get("lin_base"), get("lin_delta_z")
    drift, spread = get("lin_drift"), get("lin_spread")
    dt = None if lin is None else lin.delta_dt
    lam = R_inv = None
    if general:
        # Higher-order prior (models/mirt._general_mix): the steps' standard-normal cells are
        # mixed by chol(R), R = lam lam' + diag(1 - lam^2), before the drift and spread apply.
        if soft is not None:
            raise SystemExit("integrated_loo: --theta-general on a softmin link is not covered")
        if skew is None:
            raise SystemExit("integrated_loo: --theta-general is built on the skew-normal block")
        lam = get("theta_general_lambda")
        R = lam[:, :, None] * lam[:, None, :] + (1.0 - lam ** 2)[:, :, None] * np.eye(lam.shape[1])
        z = np.einsum("skl,sdl->sdk", np.linalg.cholesky(R), z)
        R_inv = np.linalg.inv(R)
    psi = None
    if lin is not None:
        psi = np.einsum("nc,sck->snk", lin.B, base)
        if lin.n_deltas:
            delta = (drift[:, None, :] * dt[None, :, None]
                     + spread[:, None, :] * np.sqrt(dt)[None, :, None] * z)
            psi = psi + np.einsum("nd,sdk->snk", lin.C, delta)

    n_items = np.where(np.isfinite(binomial_n) & (binomial_n > 0), binomial_n, 0.0) \
        if binomial_n is not None else np.zeros(data.n_obs)
    k = np.clip(data.scores, 0.0, 1.0) * n_items
    y = np.clip(data.scores, config.CONTINUOUS_EPS, 1.0 - config.CONTINUOUS_EPS)
    c = floor_c[data.bench_idx] if floor_c is not None else np.zeros(data.n_obs)
    # the scores read as "at or below chance" (models/mirt.py, floor_censor)
    cens = (data.raised & (n_items > 0) if floor_censor and data.raised is not None
            else np.zeros(data.n_obs, dtype=bool))
    beta = offset = None
    if soft is not None:
        beta, offset = soft
        # One beta per draw either way: "noncomp" fixes it (config.NONCOMP_BETA), so it is
        # broadcast to the draws rather than kept a scalar the per-draw slicing cannot index.
        beta = np.asarray(beta).reshape(S) if np.ndim(beta) else np.full(S, float(beta))
        offset = offset.reshape(S, -1)
    # The noise shared between effort variants, and the variants' own offsets it is integrated with
    tau, rho, kappa = get("noise_tau"), get("noise_rho"), get("noise_kappa")
    chains = []
    if tau is not None:
        from multiaxis_eci.models.mirt import effort_chains
        if soft is not None:
            raise SystemExit("integrated_loo: effort_noise on a softmin link is not covered")
        chains = effort_chains(data, lin)
        kappa = np.zeros(S) if kappa is None else kappa
    elif rho is not None:
        raise SystemExit("integrated_loo: a trial fit with noise_rho and no noise_tau (before the "
                         "noise adopted on 2026-12-23) is not covered")
    off_z, off_sd = get("lin_offset_z"), None
    if off_z is not None:
        if general:
            off_z = np.einsum("skl,sgl->sgk", np.linalg.cholesky(R), off_z)
        off_sd = np.repeat(get("lin_offset_sd")[:, None], off_z.shape[1], 1)
        if get("lin_offset_none_sd") is not None:
            off_sd = np.where(np.asarray(lin.offset_none), get("lin_offset_none_sd")[:, None], off_sd)
    return dict(rho=rho, kappa=kappa, tau=tau, min_4v=noise_min_4v, cells=noise_cells, chains=chains,
                offset_z=off_z, offset_sd=off_sd,
                data=data, lin=lin, human_rows=human_rows, A=A, theta=theta, D=D, phi=phi,
                beta=beta, offset=offset, ceil=ceil, skew=skew, lam=lam, R_inv=R_inv,
                psi=psi, drift=drift, spread=spread, n_items=n_items, k=k, y=y, c=c,
                cens=cens, S=S)


def conditional_loglik(f, given_others: bool = False) -> np.ndarray:
    """log p(y_n | theta_s), (S, n_obs), recomputed in numpy from the posterior: what the fit
    stores. Under effort_noise that is the joint log density of a release's scores on a benchmark, on
    the first of them; with `given_others`, each score's own given the release's other scores there,
    the term PSIS-LOO needs."""
    d = f["data"]
    phi, ceil = f["phi"][:, d.bench_idx], f["ceil"][:, d.bench_idx]
    eta, _ = eta_jac(f, f["A"][:, d.bench_idx], f["theta"][:, d.model_idx], f["D"][:, d.bench_idx])
    if f["tau"] is None:
        return obs_loglik(eta, f["c"], phi, f["n_items"], f["k"], f["y"], ceil, f["cens"])
    out, factors = np.zeros(eta.shape), noise_sizes(f)
    mu = f["c"] + (ceil - f["c"]) * expit(eta)
    for g, R in score_units(f, np.arange(d.n_obs)):
        args = (mu[:, None, g], 1.0 / (1.0 + phi[:, g]), R, f["kappa"], _obs_of(f, g), factors)
        if given_others:
            for t, j in enumerate(g):
                out[:, j] = unit_terms(*args, last=t, min_4v=f["min_4v"], cells=f["cells"])[1][:, 0]
        else:
            out[:, g.min()] = unit_terms(*args, min_4v=f["min_4v"], cells=f["cells"])[:, 0]
    return out


def block_priors(f):
    """Every latent block the integrated LOO integrates out, with its conditional prior given phi:
    one dict per block with `obs` (the block's scores), `x0` (S, K') a start (the draw's value),
    `off` (S, J, K) the per-score offset added to the abilities, `prior` = (P0, h) the Gaussian
    factor in natural form (S, K', K') and (S, K'), `skew` None or the (xi, omega, alpha) (S, K')
    of a skew-normal factor per coordinate, `M` None (the block is the abilities, K' = K) or
    (S, K, K') with abilities M x (the higher-order prior's (s, g), K' = K + 1), and `iters` the
    Newton budget. tests/test_integrated_loo.py checks each prior against the PyMC model's own.

    A release level psi_n: its parent's level plus a Brownian step N(drift dt, spread^2 dt), and
    one such factor per child; under the higher-order prior the step's cells are mixed by
    chol(R), R = lambda lambda' + diag(1 - lambda^2), so a step factor has the full precision
    D^-1 R^-1 D^-1, D = diag(spread sqrt(dt)). A chain founder has no incoming step: its own base
    is the exchangeable block's cell, N(0, 1) (the ZeroSumNormal entry) under the Gaussian
    block, the skew-normal cell under the skew-normal one. A model outside the chains: that cell
    alone. Under the higher-order prior a cell is lambda g + c s, c = sqrt(1 - lambda^2), g ~ N(0, 1)
    and s skew-normal; its prior has no closed form in theta, so the block integrated is
    x = (s, g), whose prior is exact (g as a skew-normal of shape 0), seen through theta = M x,
    M = [diag(c) | lambda], a founder's children factors pulled back by M. Human tiers are not
    integrated."""
    d, lin, S = f["data"], f["lin"], f["S"]
    K = f["A"].shape[2]
    n_nodes = 0 if lin is None else lin.n_nodes
    if n_nodes:
        parent, d_in, children = lineage_graph(lin)
    lam, skew = f["lam"], f["skew"]
    eye = np.eye(K)
    if lam is not None:
        c = np.sqrt(1.0 - lam ** 2)
        M = np.concatenate([c[:, :, None] * eye, lam[:, :, None]], axis=2)
        xi, omega, alpha = skew
        cell_skew = (np.concatenate([xi, np.zeros((S, 1))], 1),
                     np.concatenate([omega, np.ones((S, 1))], 1),
                     np.concatenate([alpha, np.zeros((S, 1))], 1))

        def cell_start(theta_value):
            """(s, g) with g = 0 giving theta_value"""
            return np.concatenate([theta_value / c, np.zeros((S, 1))], 1)

        def step_precision(col):
            sd = f["spread"] * np.sqrt(lin.delta_dt[col])
            return f["R_inv"] / (sd[:, :, None] * sd[:, None, :])
    else:
        def step_precision(col):
            return eye / (f["spread"] ** 2 * lin.delta_dt[col])[:, :, None]

    def cell_block(obs, theta_value, off, P0, h):
        """the exchangeable cell (a founder's base, a model outside the chains), with the
        Gaussian factor (P0, h) of a founder's children in theta"""
        if lam is not None:
            return dict(obs=obs, x0=cell_start(theta_value), off=off, skew=cell_skew, M=M,
                        prior=(np.einsum("skl,skm,smn->sln", M, P0, M),
                               np.einsum("skl,sk->sl", M, h)), iters=25)
        if skew is None:                                              # the ZeroSumNormal entry
            P0, h = P0 + eye, h
        return dict(obs=obs, x0=theta_value, off=off, skew=skew, M=None, prior=(P0, h),
                    iters=10)

    rows_of_node = [lin.row_idx[lin.node_idx == n] for n in range(n_nodes)]
    for n in range(n_nodes):
        obs = np.flatnonzero(np.isin(d.model_idx, rows_of_node[n]))
        if obs.size == 0:
            continue
        P0, h = np.zeros((S, K, K)), np.zeros((S, K))
        steps = [(parent[n], d_in[n], +1)] if parent[n] >= 0 else []
        steps += [(ch, d_in[ch], -1) for ch in children[n]]
        for other, col, sign in steps:
            # the parent's step into n (sign +1), or n's step into a child (sign -1)
            Q = step_precision(col)
            mean = f["psi"][:, other] + sign * f["drift"] * lin.delta_dt[col]
            P0 = P0 + Q
            h = h + np.einsum("skl,sl->sk", Q, mean)
        off = f["theta"][:, d.model_idx[obs]] - f["psi"][:, n][:, None, :]
        if parent[n] >= 0:
            yield dict(obs=obs, x0=f["psi"][:, n], off=off, skew=None, M=None, prior=(P0, h),
                       iters=10)
        else:
            yield cell_block(obs, f["psi"][:, n], off, P0, h)

    claimed = np.concatenate([f["human_rows"], np.empty(0, int) if lin is None else lin.row_idx])
    for m in np.setdiff1d(np.arange(d.n_models), claimed):
        obs = np.flatnonzero(d.model_idx == m)
        if obs.size == 0:
            continue
        yield cell_block(obs, f["theta"][:, m], np.zeros((S, obs.size, K)),
                         np.zeros((S, K, K)), np.zeros((S, K)))


def integrated_loglik(f, rng=None, offsets: bool | None = None):
    """log p(y_n | y_-n, phi_s), (S, n_obs), and a mask of the observations it integrates
    (False: human tiers, left at the conditional log-likelihood). Each block of `block_priors`
    is integrated by `block_predictive`; where the block is x with abilities M x, its scores see
    it through the loadings A M, the offsets moved into the difficulty (exact on the linear link).
    `offsets`: integrate each variant's own offset with its release's level (`correlated_block`),
    the default under effort_noise, which that block is the only one to cover.
    With `rng`, three more arrays: the expected score, the precision and the factor on the item
    count to replicate each score from, of its block without that score (the posterior draw's own
    where it is not integrated)."""
    d, S = f["data"], f["S"]
    noisy = f["tau"] is not None
    offsets = noisy if offsets is None else offsets
    if noisy and not offsets:
        raise ValueError("effort_noise is integrated with the variants' offsets")
    out = conditional_loglik(f, given_others=True)
    ceil_o = f["ceil"][:, d.bench_idx]
    if rng is not None:
        eta = eta_jac(f, f["A"][:, d.bench_idx], f["theta"][:, d.model_idx], f["D"][:, d.bench_idx])[0]
        mu_out = f["c"] + (ceil_o - f["c"]) * expit(eta)
        phi_out, scale_out = f["phi"][:, d.bench_idx].copy(), np.ones(mu_out.shape)
    done = np.zeros(d.n_obs, dtype=bool)
    in_chains = np.zeros(d.n_models, dtype=bool)
    if f["lin"] is not None:
        in_chains[np.asarray(f["lin"].row_idx)] = True
    for blk in block_priors(f):
        obs, off = blk["obs"], blk["off"]
        b = d.bench_idx[obs]
        if noisy or (offsets and in_chains[d.model_idx[obs[0]]]):
            with np.errstate(all="ignore"):
                res = correlated_block(f, blk, rng)
            res, *rep = res if rng is not None else (res,)
            bad = ~np.isfinite(res)
            for new, kept in zip(rep, (mu_out, phi_out, scale_out) if rng is not None else ()):
                kept[:, obs] = np.where(bad, kept[:, obs], new)
            f["n_fallback"] = f.get("n_fallback", 0) + int(bad.sum())
            out[:, obs] = np.where(bad, out[:, obs], res)
            done[obs] = True
            continue
        args = (f["c"][obs][None, :], f["phi"][:, b], f["n_items"][obs][None, :],
                f["k"][obs][None, :], f["y"][obs][None, :], f["ceil"][:, b],
                f["cens"][obs][None, :])
        args = tuple(np.broadcast_to(a, (S, len(obs))) for a in args)
        A_o, D_o = f["A"][:, b], f["D"][:, b]
        if blk["M"] is not None:
            D_o = D_o - np.einsum("sjk,sjk->sj", A_o, off)
            A_o = np.einsum("sjk,skl->sjl", A_o, blk["M"])
            off = np.zeros(A_o.shape)
        with np.errstate(all="ignore"):
            res = block_predictive(f, A_o, off, D_o, args, None, blk["prior"], blk["x0"],
                                   skew=blk["skew"], iters=blk["iters"], rng=rng)
        eta_cav = None
        if rng is not None:
            res, eta_cav = res
        bad = ~np.isfinite(res)
        if eta_cav is not None:
            bad |= ~np.isfinite(eta_cav)
            mu_cav = f["c"][obs] + (ceil_o[:, obs] - f["c"][obs]) * expit(eta_cav)
            mu_out[:, obs] = np.where(bad, mu_out[:, obs], mu_cav)
        # A rare draw whose Newton fit runs off (extreme eta) keeps its conditional value.
        res[bad] = out[:, obs][bad]
        f["n_fallback"] = f.get("n_fallback", 0) + int(bad.sum())
        out[:, obs] = res
        done[obs] = True
    return (out, done) if rng is None else (out, done, mu_out, phi_out, scale_out)


def psis_elpd(loglik: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PSIS-LOO elpd_i and Pareto k from (S, n) log densities used as 1/p weights."""
    lw, k = az.psislw(-loglik.T)
    return logsumexp(lw + loglik.T, axis=1), k


def score_chain(trace_path: Path, chain: int, lineage_map: Path | None = None,
                draws: int | None = None, offsets: bool | None = None) -> dict:
    """Integrated and conditional PSIS-LOO of one chain (pointwise elpd and k), on `draws` evenly
    spaced draws (all of them by default; `NOISE_DRAWS` where the variants' offsets are integrated)."""
    if draws is None:
        with xr.open_dataset(trace_path, group="posterior") as post:
            draws = NOISE_DRAWS if offsets or "noise_tau" in post else None
    f = load_fit(trace_path, [chain], lineage_map, draws)
    cond = conditional_loglik(f)
    with xr.open_dataset(trace_path, group="log_likelihood") as stored:
        ref = thin_draws(stored[["obs"]].isel(chain=[chain]), draws)["obs"].load()
    gap = float(np.abs(cond - ref.values.reshape(f["S"], -1)).max())
    if not gap <= reproduction_tol(ref.dtype):   # a NaN gap fails too
        raise SystemExit(f"chain {chain}: the numpy likelihood does not reproduce the fit ({gap})")
    integ, done = integrated_loglik(f, offsets=offsets)
    e_int, k_int = psis_elpd(integ)
    e_cond, k_cond = psis_elpd(conditional_loglik(f, given_others=True) if f["tau"] is not None else cond)
    return dict(data=f["data"], S=f["S"], e_int=e_int, k_int=k_int, e_cond=e_cond, k_cond=k_cond,
                done=done, fallback=int(f.get("n_fallback", 0)))


def stuck_chains(diverging) -> list[int]:
    """Chains with more than STUCK_DIV_FRAC of their draws divergent, from a (chain, draw)
    array: a sampler stuck at one point, not a posterior sample."""
    frac = np.asarray(diverging, dtype=float).mean(axis=1)
    return [int(c) for c in np.where(frac > STUCK_DIV_FRAC)[0]]


def drop_stuck(groups: dict, stuck: list[int]) -> dict:
    """The groups without their stuck chains; a group left empty is dropped."""
    out = {name: [c for c in chains if c not in stuck] for name, chains in groups.items()}
    return {name: chains for name, chains in out.items() if chains}


def _flagship_trace() -> Path:
    from multiaxis_eci.analysis.fitspec import FLAGSHIP_TRACE
    return FLAGSHIP_TRACE


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trace", type=Path, default=_flagship_trace())
    ap.add_argument("--groups", nargs="+", default=None, metavar="NAME:C1,C2",
                    help="chain groups to compare (default: the modes of the modes file); "
                         "the first is the reference")
    ap.add_argument("--lineage-map", type=Path, default=None,
                    help="the lineage map the trace was fitted with, when 1_curated/lineage_map.csv "
                         "has changed since (default: the current one)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="where the tables go (default: diagnostics/ beside the trace)")
    ap.add_argument("--draws", type=int, default=None,
                    help=f"posterior draws per chain (default: all, or {NOISE_DRAWS} where the "
                         "variants' offsets are integrated). Compare groups at equal draws only")
    ap.add_argument("--workers", type=int, default=5, help="chains scored at the same time")
    ap.add_argument("--integrate-offsets", action="store_true",
                    help="on a fit without the correlated effort noise, integrate each variant's own "
                         "offset too, as on a fit with it: the setting to compare the two")
    args = ap.parse_args()
    if args.groups:
        groups = {g.split(":")[0]: [int(c) for c in g.split(":")[1].split(",")]
                  for g in args.groups}
    else:
        modes_file = args.trace.parent / f"mirt_modes_{args.trace.stem}.json"
        groups = {m["label"]: m["chains"] for m in json.loads(modes_file.read_text())["modes"]}
    out_dir = args.out_dir or args.trace.parent / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = xr.open_dataset(args.trace, group="sample_stats")
    stuck = stuck_chains(stats["diverging"].values) if "diverging" in stats else []
    if stuck:
        dropped = [n for n, ch in groups.items() if set(ch) <= set(stuck)]
        print(f"stuck chains left out (> {STUCK_DIV_FRAC:.0%} of draws divergent): {stuck}"
              + (f"; groups dropped: {dropped}" if dropped else ""), flush=True)
        groups = drop_stuck(groups, stuck)

    # One chain at a time: PSIS is optimistic with few draws where k is high, so groups of
    # different sizes are compared on the AVERAGE of their chains' estimates, at equal draws
    # (on the flagship, pooling mode A's five chains moved its total by -65, almost all from
    # the observations still above k = 0.5).
    per_chain = {}
    todo = sorted({c for ch in groups.values() for c in ch})
    os.environ.update(dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                     "VECLIB_MAXIMUM_THREADS"), "1"))   # inherited by the workers
    with ProcessPoolExecutor(min(args.workers, len(todo)), mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(score_chain, args.trace, c, args.lineage_map, args.draws,
                            args.integrate_offsets or None): c for c in todo}
        for job in as_completed(jobs):
            c = jobs[job]
            per_chain[c] = job.result()
            print(f"chain {c}: elpd_int {per_chain[c]['e_int'].sum():.1f}", flush=True)
    first = next(iter(per_chain.values()))
    d = first["data"]
    names = d.mlookup.sort_values("model_idx")["model"].to_numpy()
    bench = d.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
    results, pointwise = {}, {}
    for name, chains in groups.items():
        r = [per_chain[c] for c in chains]
        e_int = np.mean([x["e_int"] for x in r], axis=0)
        k_int = np.max([x["k_int"] for x in r], axis=0)
        e_cond = np.mean([x["e_cond"] for x in r], axis=0)
        k_cond = np.max([x["k_cond"] for x in r], axis=0)
        pd.DataFrame({"model": names[d.model_idx], "benchmark": bench[d.bench_idx],
                      "integrated": r[0]["done"], "elpd_int": e_int, "k_int_max": k_int,
                      "elpd_psis": e_cond, "k_psis_max": k_cond}
                     ).to_csv(out_dir / f"integrated_loo_{name}.csv", index=False)
        pointwise[name] = (e_int, k_int)
        totals = [float(x["e_int"].sum()) for x in r]
        n = len(e_int)
        results[name] = {
            "chains": chains, "draws_per_chain": first["S"],
            "elpd_int": float(e_int.sum()), "se_int": float(np.sqrt(n) * e_int.std()),
            "elpd_int_per_chain": [round(t, 1) for t in totals],
            "mc_se": float(np.std(totals, ddof=1) / np.sqrt(len(totals))) if len(r) > 1 else None,
            "n_k_int_gt_0.7": int((k_int > 0.7).sum()), "n_k_int_gt_1": int((k_int > 1).sum()),
            "elpd_psis": float(e_cond.sum()), "n_k_psis_gt_0.7": int((k_cond > 0.7).sum()),
            "n_not_integrated": int((~r[0]["done"]).sum()),
            "n_draw_obs_fallback": int(sum(x["fallback"] for x in r)),
        }
    names_g = list(groups)
    ref = names_g[0]
    reliable = np.all([pointwise[g][1] < 0.7 for g in names_g], axis=0)
    for g in names_g[1:]:
        diff = pointwise[g][0] - pointwise[ref][0]
        results[g][f"diff_to_{ref}"] = float(diff.sum())
        results[g][f"se_diff_to_{ref}"] = float(np.sqrt(len(diff)) * diff.std())
        dr = diff[reliable]
        results[g][f"diff_to_{ref}_k_lt_0.7"] = float(dr.sum())
        results[g][f"se_diff_to_{ref}_k_lt_0.7"] = float(np.sqrt(len(dr)) * dr.std())
    results["_n_reliable_everywhere"] = int(reliable.sum())
    results["_stuck_chains"] = stuck
    (out_dir / "integrated_loo.json").write_text(json.dumps(results, indent=2))
    print(pd.DataFrame({k: v for k, v in results.items() if not k.startswith("_")}).T
          .drop(columns=["chains", "elpd_int_per_chain"]).round(1).to_string())
    print(f"observations with k < 0.7 in every group: {reliable.sum()}")


if __name__ == "__main__":
    main()

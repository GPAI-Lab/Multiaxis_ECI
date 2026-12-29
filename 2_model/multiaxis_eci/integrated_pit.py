"""The integrated leave-one-out PIT, the calibration check of every MIRT fit it covers.

u_n = P(Y_rep <= y_n) under the predictive without score n. Reweighting the full posterior by
PSIS (`ppc.pit_values`) corrects too little where one score weighs on its model's ability: the
draws the leave-one-out posterior needs are not there. Here the score's own latent block (its
release's level, or the ability of a model outside the chains) is drawn from the block's
conditional posterior without the score, and only the rest of the parameters is reweighted, with
the weights 1 / p(y_n | y_-n, phi_s) of `4_diagnostics/integrated_loo.py`, which does the
integration. Under effort_noise the score is also predicted from the noise the release's other
effort variants reveal, and each variant's own offset is integrated with the level. On the K=4 flagship of 2026-12-02 the PIT variance is 0.078 against 0.075 under PSIS
(1/12 = 0.083 if calibrated): PSIS made the model look more cautious than it is. Human tiers are
not integrated (their prior is ordered) and keep plain PSIS weights; they are counted.

The draws are computed once per trace, chain by chain in parallel, and kept in
`diagnostics/integrated_pit_<trace>.npz` beside it (git-ignored), so a figure of one posterior
mode reads the chains of that mode. `for_idata` is what the callers of `ppc.compute_gof` use; it
returns None for a fit the integration does not cover, whose PIT then falls back to PSIS and says
so (`pit_kind`).
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import xarray as xr

from multiaxis_eci.config import PIT_TIE_SEED

TOTAL_DRAWS = 4000     # posterior draws kept over all the chains of a trace
NOISE_TOTAL_DRAWS = 2000   # the same under effort_noise, whose blocks take longer to integrate
MAX_WORKERS = 5


@dataclass
class IntegratedPit:
    """Draws of some chains: log p(y_n | y_-n, phi_s) and whether the replicated score falls
    below the observed one, both (S, n_obs); `integrated` (n_obs,) False where plain PSIS stays."""
    log_dens: np.ndarray
    below: np.ndarray
    integrated: np.ndarray


def sidecar(trace_path) -> Path:
    p = Path(trace_path)
    return p.parent / "diagnostics" / f"integrated_pit_{p.stem}.npz"


def _il():
    from multiaxis_eci.scripts import load
    return load("4_diagnostics/integrated_loo.py")


def _signature(trace_path) -> str:
    """What identifies the sampling run a sidecar was computed from."""
    with xr.open_dataset(trace_path, group="posterior") as post:
        return "|".join([str(post.attrs.get("created_at")), str(post.attrs.get("sampling_time")),
                         str(post.sizes["chain"]), str(post.sizes["draw"])])


def _one_chain(trace_path, ctx, chain: int, draws: int):
    """(log_dens, below, integrated) of one chain; checks that the numpy likelihood is the fit's."""
    from multiaxis_eci.persistence import reproduction_tol
    from multiaxis_eci.ppc import _beta_draw, tie_shares
    il = _il()
    with xr.open_dataset(trace_path, group="posterior") as post:
        f = il.fit_arrays(post, [chain], ctx, draws)
    d = f["data"]
    with xr.open_dataset(trace_path, group="log_likelihood") as ll:
        stored = il.thin_draws(ll["obs"].isel(chain=[chain]).to_dataset(name="obs"), draws)["obs"]
        gap = float(np.abs(il.conditional_loglik(f) - stored.values.reshape(f["S"], -1)).max())
        if not gap <= reproduction_tol(stored.dtype):        # a NaN gap fails too
            raise ValueError(f"chain {chain}: the numpy likelihood misses the fit's by {gap}")
    rng = np.random.default_rng([PIT_TIE_SEED, chain])
    log_dens, done, mu, phi, scale = il.integrated_loglik(f, rng)
    y = _beta_draw(mu, None, d, int(rng.integers(2 ** 31)), phi_obs=phi,
                   item_scale=scale if f["tau"] is not None else None, cells=f["cells"],
                   binomial_n=np.where(f["n_items"] > 0, f["n_items"], np.nan),
                   floor_c=ctx["floor_c"] if ctx.get("floor_censor") else None)
    ties = tie_shares(d)
    split = 0.5 if ties is None else np.where(np.isfinite(ties), ties, 0.5)
    below = (y < d.scores) | ((y == d.scores) & (rng.uniform(size=y.shape) < split))
    return log_dens.astype(np.float32), below, done


def _stamp_arviz_notice():
    """Import arviz once, alone, before the workers do it together.

    The first `import arviz` of the day writes a dated file, through one temporary name shared by
    all processes. A fit that ended after midnight had its workers do it at the same moment: one
    crashed, and the run with it (2026-12-25, ten chains lost)."""
    subprocess.run([sys.executable, "-W", "ignore", "-c", "import arviz"], check=False,
                   stderr=subprocess.DEVNULL)


def _gather(jobs) -> list:
    """Each chain's draws, None for a chain whose likelihood is not reproduced. Such a chain is
    frozen in an extreme state (chain 24 of the 20261215 flagship: 1,650 nats below the others,
    0.3 % of its steps accepted); it must not cost the others their PIT. An error in every chain
    is the code's, and is raised."""
    res, error = [], None
    for job in jobs:
        try:
            res.append(job.result())
        except ValueError as e:
            print(f"  integrated LOO-PIT: chain left out ({e})", flush=True)
            res.append(None)
            error = e
    if error is not None and all(r is None for r in res):
        raise error
    return res


def compute(trace_path, ctx=None, workers: int | None = None) -> Path:
    """Compute and save the sidecar of a trace. `ctx` is the fit's data and structure
    (`integrated_loo.fit_context`, read off the trace by default; the canonical K=1 fit passes
    its own, `integrated_loo.canonical_context`)."""
    il = _il()
    ctx = ctx if ctx is not None else il.fit_context(Path(trace_path))
    with xr.open_dataset(trace_path, group="posterior") as post:
        n_chains, n_draws = post.sizes["chain"], post.sizes["draw"]
        total = NOISE_TOTAL_DRAWS if "noise_tau" in post else TOTAL_DRAWS
    draws = min(n_draws, max(1, total // n_chains))
    workers = min(workers or MAX_WORKERS, n_chains)
    print(f"  integrated LOO-PIT: {n_chains} chains x {draws} draws on {workers} processes",
          flush=True)
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    before = {k: os.environ.get(k) for k in keys}
    os.environ.update(dict.fromkeys(keys, "1"))              # inherited by the spawned workers
    _stamp_arviz_notice()
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(_one_chain, str(trace_path), ctx, c, draws)
                    for c in range(n_chains)]
            res = _gather(jobs)
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    out = sidecar(trace_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    good = next(r for r in res if r is not None)
    np.savez_compressed(out, log_dens=np.stack([(r or good)[0] for r in res]),
                        below=np.packbits(np.stack([(r or good)[1] for r in res]), axis=-1),
                        left_out=np.array([c for c, r in enumerate(res) if r is None], dtype=int),
                        integrated=good[2], scores=ctx["data"].scores,
                        signature=_signature(trace_path))
    return out


def load(trace_path, data, chains=None) -> IntegratedPit | None:
    """The saved draws of `chains` (all by default), None without a sidecar of this very trace
    and data. Raises ValueError when `chains` holds one the sidecar left out."""
    path = sidecar(trace_path)
    if not path.exists():
        return None
    with np.load(path) as z:
        if str(z["signature"]) != _signature(trace_path) or z["scores"].shape != data.scores.shape \
                or not np.allclose(z["scores"], data.scores):
            return None
        sel = np.arange(len(z["log_dens"])) if chains is None else np.asarray(chains, dtype=int)
        bad = np.intersect1d(sel, z["left_out"]) if "left_out" in z else []
        if len(bad):
            raise ValueError(f"chains {[int(c) for c in bad]} left out: likelihood not reproduced")
        ld = z["log_dens"][sel]
        below = np.unpackbits(z["below"][sel], axis=-1, count=ld.shape[-1]).astype(bool)
        return IntegratedPit(ld.reshape(-1, ld.shape[-1]).astype(np.float64),
                             below.reshape(-1, ld.shape[-1]), z["integrated"])


def for_idata(trace_path, idata, data, ctx=None) -> IntegratedPit | None:
    """The integrated draws of the chains `idata` holds, computed on the first call for this
    trace. None, with the reason printed, for a fit the integration does not cover."""
    if trace_path is None or not Path(trace_path).exists():
        return None
    chains = [int(c) for c in idata.posterior.chain.values]
    try:
        got = load(trace_path, data, chains)
        if got is None:
            with contextlib.redirect_stdout(io.StringIO()):
                ctx = ctx if ctx is not None else _il().fit_context(Path(trace_path))
            compute(trace_path, ctx)
            got = load(trace_path, data, chains)
    except (SystemExit, ValueError, KeyError, OSError, BrokenExecutor) as e:
        print(f"  integrated LOO-PIT not available ({e}); see pit_kind for the PIT that "
              "takes its place", flush=True)
        return None
    return got

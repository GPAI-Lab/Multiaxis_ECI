"""The ceiling-gap prior against benchmark-forecasting's latest main fit.

`config.PRIOR_CEILING_GAP` is benchmark-forecasting's posterior population of 1 - L: the
posterior medians of `L_raw_mu` and `L_raw_sigma` in its main fit, turned into the Beta of the
gap. That fit moves with every refresh of benchmark-forecasting, so each fit of this model
compares the prior it is about to use with the latest one (user, 2026-12-18: never launch a fit
on a stale prior without being told) and prints a warning when they differ. The check never
stops a fit: it only warns.

`python -m multiaxis_eci.mbf_prior` prints the latest values, ready to paste into config.py.

benchmark-forecasting is read where it sits (`config.MBF_DIR`, or `MBF_ROOT` in the
environment): its own interpreter names its main fit (`MAIN_MODEL`'s slug, `DATA_CUTOFF`,
`L_min`), so a renamed model or a new cutoff is followed without a change here, and the fit file
is read with xarray, two scalars, without loading the trace.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from multiaxis_eci import config

# What benchmark-forecasting's own interpreter prints: its main fit's slug, the cutoff's tag and
# folder, and the lower bound of L its main model uses.
_PROBE = """
import json, sys
sys.path.insert(0, "1_model")
from benchmark_forecasting import config as c
cfg = c.ALL_MODEL_CONFIGS[c.MAIN_MODEL]
tag = c.cutoff_tag(c.DATA_CUTOFF)
print(json.dumps(dict(slug=cfg.slug, tag=tag, fits=str(c.cutoff_dir(tag) / "fits"),
                      L_min=float(cfg.L_min), main=c.MAIN_MODEL)))
"""

# Relative difference in alpha or beta above which the prior counts as changed.
REL_TOL = 0.01


def mbf_dir() -> Path:
    return Path(os.environ.get("MBF_ROOT", config.MBF_DIR))


def gap_beta(L_raw_mu: float, L_raw_sigma: float) -> tuple[float, float]:
    """The Beta(alpha, beta) of 1 - L_raw, L_raw ~ Beta with mean `L_raw_mu` and sd
    `L_raw_sigma`."""
    kappa = L_raw_mu * (1.0 - L_raw_mu) / L_raw_sigma**2 - 1.0
    return (1.0 - L_raw_mu) * kappa, L_raw_mu * kappa


def latest_mbf_prior(root: Path | None = None) -> dict:
    """benchmark-forecasting's latest main fit and the gap prior it gives: fit (file name),
    path, main (model name), L_min, L_raw_mu, L_raw_sigma (posterior medians), alpha, beta,
    scale (1 - L_min: the gap is scale * Beta(alpha, beta)). Raises RuntimeError with the
    reason when the repository, its interpreter or the fit cannot be read."""
    import xarray as xr

    root = Path(root or mbf_dir())
    python = root / ".venv" / "bin" / "python"
    if not python.exists():
        raise RuntimeError(f"no benchmark-forecasting interpreter at {python}")
    run = subprocess.run([str(python), "-c", _PROBE], cwd=root, capture_output=True,
                         text=True, timeout=120)
    if run.returncode != 0:
        tail = (run.stderr.strip().splitlines() or ["?"])[-1]
        raise RuntimeError(f"benchmark-forecasting's config did not load: {tail}")
    info = json.loads(run.stdout.strip().splitlines()[-1])
    fits = sorted(Path(info["fits"]).glob(f"{info['slug']}_{info['tag']}_*.nc"),
                  key=lambda p: p.stat().st_mtime)
    if not fits:
        raise RuntimeError(f"benchmark-forecasting's main fit ({info['slug']}, {info['tag']}) "
                           f"is not in {info['fits']}: run it there first")
    path = fits[-1]
    with xr.open_dataset(path, group="posterior") as post:
        mu = float(post["L_raw_mu"].median())
        sigma = float(post["L_raw_sigma"].median())
    alpha, beta = gap_beta(mu, sigma)
    return dict(fit=path.name, path=str(path), main=info["main"], L_min=info["L_min"],
                L_raw_mu=mu, L_raw_sigma=sigma, alpha=alpha, beta=beta,
                scale=1.0 - info["L_min"])


def differences(latest: dict, prior: dict | None = None,
                source: dict | None = None) -> list[str]:
    """What separates the prior in config from the one `latest` gives (empty: up to date)."""
    prior = config.PRIOR_CEILING_GAP if prior is None else prior
    source = config.PRIOR_CEILING_GAP_SOURCE if source is None else source
    out = []
    if latest["fit"] != source.get("fit"):
        out.append(f"benchmark-forecasting's main fit is now {latest['fit']} "
                   f"(the prior was read from {source.get('fit')})")
    if abs(latest["scale"] - prior.get("scale", 1.0)) > 1e-9:
        out.append(f"benchmark-forecasting's L_min is {latest['L_min']:g}: the gap is "
                   f"{latest['scale']:g} * Beta, config has scale {prior.get('scale', 1.0):g}")
    for k in ("alpha", "beta"):
        if abs(latest[k] - prior[k]) > REL_TOL * abs(prior[k]):
            out.append(f"{k} {latest[k]:.3f} in the latest fit, {prior[k]:.3f} in config")
    return out


def _paste(latest: dict) -> str:
    scale = "" if abs(latest["scale"] - 1.0) < 1e-9 else f", scale={latest['scale']:g}"
    return (f"PRIOR_CEILING_GAP = dict(alpha={latest['alpha']:.3f}, beta={latest['beta']:.2f}"
            f"{scale})\n"
            f"PRIOR_CEILING_GAP_SOURCE = dict(\n    fit=\"{latest['fit']}\",\n"
            f"    L_min={latest['L_min']:g}, L_raw_mu={latest['L_raw_mu']:.4f}, "
            f"L_raw_sigma={latest['L_raw_sigma']:.4f})")


def check_ceiling_gap_prior(ceiling: bool = True, out=print) -> bool:
    """Warn when config.PRIOR_CEILING_GAP is not the prior benchmark-forecasting's latest main
    fit gives, or when that fit cannot be read. True when up to date. Never raises."""
    if not ceiling:
        return True
    rule = "=" * 88
    try:
        latest = latest_mbf_prior()
    except Exception as err:   # noqa: BLE001 - a warning, never a stop
        out(f"{rule}\nCEILING PRIOR NOT CHECKED: {err}\n"
            f"Check by hand that config.PRIOR_CEILING_GAP is benchmark-forecasting's latest "
            f"main fit ({mbf_dir()}).\n{rule}")
        return False
    diff = differences(latest)
    if not diff:
        out(f"  ceiling prior: Beta({config.PRIOR_CEILING_GAP['alpha']:g}, "
            f"{config.PRIOR_CEILING_GAP['beta']:g}), benchmark-forecasting's latest main fit "
            f"({latest['fit']})")
        return True
    out(f"{rule}\nCEILING PRIOR OUT OF DATE with benchmark-forecasting's latest main fit:\n"
        + "\n".join(f"  - {d}" for d in diff)
        + "\nPaste into 2_model/multiaxis_eci/config.py (python -m multiaxis_eci.mbf_prior):\n"
        + _paste(latest) + f"\nThis fit runs on the prior in config.\n{rule}")
    return False


def main() -> None:
    latest = latest_mbf_prior()
    from scipy import stats
    d = stats.beta(latest["alpha"], latest["beta"])
    print(f"benchmark-forecasting main fit: {latest['path']}")
    print(f"  {latest['main']}, L_min {latest['L_min']:g}; posterior medians "
          f"L_raw_mu {latest['L_raw_mu']:.4f}, L_raw_sigma {latest['L_raw_sigma']:.4f}")
    print(f"  gap = {latest['scale']:g} * Beta({latest['alpha']:.3f}, {latest['beta']:.2f}): "
          f"mean {latest['scale'] * d.mean():.3f}, median {latest['scale'] * d.median():.3f}, "
          f"P(e > 0.10) = {d.sf(0.10 / latest['scale']):.3f}, "
          f"P(e > 0.25) = {d.sf(0.25 / latest['scale']):.4f}")
    diff = differences(latest)
    print("config: up to date" if not diff else
          "config differs:\n" + "\n".join(f"  - {x}" for x in diff))
    print(_paste(latest))


if __name__ == "__main__":
    main()

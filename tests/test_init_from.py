"""--init-from (3_fit/fit.py): the chains start at one saved draw of one chain of a trace, with
no jitter, through nutpie's compile step (PyMC does not pass initvals to nutpie)."""
import importlib.util
import sys
from pathlib import Path

import arviz as az
import numpy as np
import pymc as pm
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "2_model"))
_spec = importlib.util.spec_from_file_location("fit_cli", ROOT / "3_fit" / "fit.py")
fit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fit)


def _trace(tmp_path):
    rng = np.random.default_rng(0)
    post = {"mu": rng.normal(size=(3, 4)), "sigma": np.abs(rng.normal(size=(3, 4))) + 0.1,
            "theta": rng.normal(size=(3, 4, 2))}
    path = tmp_path / "trace.nc"
    az.from_dict(posterior=post).to_netcdf(path)
    return path, post


def _model():
    with pm.Model() as m:
        mu = pm.Normal("mu")
        sigma = pm.HalfNormal("sigma")
        pm.Normal("theta", mu, sigma, shape=2)
    return m


def test_the_start_is_the_named_draw_of_the_named_chain(tmp_path):
    path, post = _trace(tmp_path)
    point = fit.start_point_from_trace(path, chain=1, draw=2)
    assert point["mu"] == pytest.approx(post["mu"][1, 2])
    assert point["theta"] == pytest.approx(post["theta"][1, 2])
    last = fit.start_point_from_trace(path, chain=2)
    assert last["sigma"] == pytest.approx(post["sigma"][2, -1])
    with pytest.raises(SystemExit):
        fit.start_point_from_trace(path, chain=3)


def test_nutpie_compiles_at_the_point_without_jitter_then_is_put_back(tmp_path, monkeypatch):
    import nutpie
    path, post = _trace(tmp_path)
    monkeypatch.setattr(nutpie, "compile_pymc_model", lambda model, **kw: kw)
    point = fit.start_point_from_trace(path, chain=0, draw=1)
    with fit.nutpie_starts_at(point):
        kw = nutpie.compile_pymc_model(_model(), backend="numba")
    assert kw["jitter_rvs"] == set() and kw["backend"] == "numba"
    assert set(kw["initial_points"]) == {"mu", "sigma", "theta"}
    assert kw["initial_points"]["sigma"] == pytest.approx(post["sigma"][0, 1])
    assert nutpie.compile_pymc_model(_model()) == {}          # the original is back


def test_a_free_variable_missing_from_the_trace_stops_the_run(tmp_path, monkeypatch):
    import nutpie
    path, _ = _trace(tmp_path)
    monkeypatch.setattr(nutpie, "compile_pymc_model", lambda model, **kw: kw)
    point = fit.start_point_from_trace(path, chain=0)
    del point["theta"]
    with fit.nutpie_starts_at(point), pytest.raises(SystemExit, match="theta"):
        nutpie.compile_pymc_model(_model())


def test_a_real_nutpie_chain_starts_at_the_point():
    # The first warm-up draw is one transition from the start; the support-point start
    # (mu = 0, sigma = 1, theta = 0) would put it near 0. No coordinate of the start may have a
    # zero gradient (theta = mu exactly): nutpie refuses such a start as "bad initial gradient",
    # which a saved posterior draw never hits.
    point = {"mu": np.float64(8.0), "sigma": np.float64(0.5), "theta": np.array([8.3, 7.9])}
    with fit.nutpie_starts_at(point), _model():
        idata = pm.sample(draws=5, tune=20, chains=1, nuts_sampler="nutpie", progressbar=False,
                          random_seed=1)
    assert abs(float(idata.warmup_posterior["mu"].values[0, 0]) - 8.0) < 2.0

"""Checks that stop a reader from pairing a trace with something it was not fitted with: data whose
names moved, an all-benchmarks reference sampled with other bounds. And the SOTA list's day rule."""
from __future__ import annotations

from types import SimpleNamespace

import arviz as az
import numpy as np
import pandas as pd
import pytest

from multiaxis_eci.analysis.fitspec import _check_dims
from multiaxis_eci.scripts import load


def _data(models, benchmarks):
    return SimpleNamespace(
        mlookup=pd.DataFrame({"model": models, "model_idx": range(1, len(models) + 1)}),
        blookup=pd.DataFrame({"benchmark": benchmarks,
                              "benchmark_idx": range(1, len(benchmarks) + 1)}))


def _trace(models=None):
    dims = {"theta": ["model", "latent"], "D": ["bench"]}
    coords = {"model": models, "bench": ["b0", "b1"]} if models else None
    return az.from_dict(posterior={"theta": np.zeros((1, 2, 3, 1)), "D": np.zeros((1, 2, 2))},
                        dims=dims, coords=coords)


def test_a_trace_is_refused_on_moved_names_as_on_other_sizes():
    data = _data(["m0", "m1", "m2"], ["b0", "b1"])
    _check_dims(_trace(["m0", "m1", "m2"]), data)
    with pytest.raises(RuntimeError, match="2 positions differ .*'m2' in the trace, 'm1'"):
        _check_dims(_trace(["m0", "m2", "m1"]), data)
    with pytest.raises(RuntimeError, match="has 3 models but this scope has 2: "):
        _check_dims(_trace(["m0", "m1", "m2"]), _data(["m0", "m1"], ["b0", "b1"]))
    _check_dims(_trace(), data)          # a trace without names: sizes only


def _fit(folder, floors, ceilings, tables=True):
    folder.mkdir()
    post = {"theta": np.zeros((1, 2, 3))} | ({"ceiling_d": np.ones((1, 2, 2))} if ceilings else {})
    idata = az.from_dict(posterior=post)
    if floors:
        idata.posterior.attrs["mirt_floor_c"] = "[0.0, 0.25]"
    idata.to_netcdf(folder / "trace.nc")
    if tables:
        (folder / "all_models_eci.csv").write_text("name,mean\n")
    return folder


def test_a_class_is_linked_only_onto_a_fit_with_its_bounds(tmp_path):
    gap = load("4_diagnostics/1_frontier_gap.py")
    plain = _fit(tmp_path / "canonical_private", False, False) / "trace.nc"
    gap.check_reference(plain, _fit(tmp_path / "canonical_nofloors_noceiling", False, False))
    for name, bounds in (("canonical", (True, True)), ("canonical_noceiling", (True, False)),
                         ("canonical_nofloors", (False, True))):
        with pytest.raises(SystemExit, match="do not compare"):
            gap.check_reference(plain, _fit(tmp_path / name, *bounds))
    with pytest.raises(SystemExit, match="no all_models_eci.csv"):
        gap.check_reference(plain, _fit(tmp_path / "bare", False, False, tables=False))


def test_only_the_best_release_of_a_day_sets_a_record():
    sota = load("1_curated/1_compute_sota.py")
    d = pd.DataFrame({"name": ["old", "weaker", "stronger", "later"],
                      "mean": [140.0, 145.0, 150.0, 148.0],
                      "release_date": pd.to_datetime(["2026-01-01", "2026-02-05", "2026-02-05",
                                                      "2026-03-01"])})
    assert sota.frontier_records(d, pd.Timestamp("2026-01-01")) == ["old", "stronger"]


def _run_fit(tmp_path, monkeypatch, sample, *argv):
    """3_fit/fit.py's K=4 run on the current data, its folder in tmp_path and `sample` in place
    of the sampler."""
    from multiaxis_eci.analysis.fitspec import FitSpec
    from multiaxis_eci.scripts import load
    fit = load("3_fit/fit.py")
    monkeypatch.setattr(FitSpec, "results_dir", property(lambda self: tmp_path))
    monkeypatch.setattr(fit, "sample_mirt", sample)
    monkeypatch.setattr("sys.argv", ["fit.py", "--K", "4", "--lineage-prior", "--lineage-bm",
                                     *argv])
    fit.main()


def test_a_refused_merge_leaves_the_frozen_tables_of_the_old_trace(tmp_path, monkeypatch):
    """The tables frozen beside a trace are replaced once the run is accepted, not before: a
    refused --merge-chains used to leave the old trace beside the new tables."""
    import arviz as az

    from multiaxis_eci.data import FITTED_N_ITEMS_NAME
    from multiaxis_eci.lineage import FITTED_MAP_NAME
    names = (FITTED_N_ITEMS_NAME, FITTED_MAP_NAME)
    for name in names:
        (tmp_path / name).write_text("the old trace's table")
    earlier = az.from_dict(posterior={"theta": np.zeros((2, 10, 3))})
    earlier.posterior.attrs["mirt_data_fingerprint"] = "other data"
    earlier.to_netcdf(str(tmp_path / "earlier.nc"))

    def never(*args, **kwargs):
        raise AssertionError("the run was not refused")

    with pytest.raises(SystemExit):
        _run_fit(tmp_path, monkeypatch, never, "--seed", "43", "--merge-chains",
                 str(tmp_path / "earlier.nc"))
    assert [(tmp_path / name).read_text() for name in names] == ["the old trace's table"] * 2


def test_an_accepted_run_freezes_its_tables_and_names_its_ceiling_prior(tmp_path, monkeypatch):
    import json

    from multiaxis_eci import config
    from multiaxis_eci.data import FITTED_N_ITEMS_NAME, N_ITEMS_FILE, load_binomial_n
    from multiaxis_eci.lineage import FITTED_MAP_NAME, LINEAGE_MAP
    # The copy of an earlier fit, on other item counts: not what this run is sampled with.
    stale = N_ITEMS_FILE.read_text().splitlines()
    (tmp_path / FITTED_N_ITEMS_NAME).write_text("\n".join(stale[:3]) + "\n")

    class Sampled(Exception):
        pass

    def sample(data, K, sample_kw, **kw):
        np.testing.assert_array_equal(kw["binomial_n"], load_binomial_n(data))
        assert json.loads(kw["spec_attrs"]["mirt_ceiling_prior"]) == config.PRIOR_CEILING_GAP
        raise Sampled

    with pytest.raises(Sampled):
        _run_fit(tmp_path, monkeypatch, sample)
    assert (tmp_path / FITTED_N_ITEMS_NAME).read_bytes() == N_ITEMS_FILE.read_bytes()
    assert (tmp_path / FITTED_MAP_NAME).read_bytes() == LINEAGE_MAP.read_bytes()

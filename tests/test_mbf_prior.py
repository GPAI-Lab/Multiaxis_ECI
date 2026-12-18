"""The ceiling-gap prior against benchmark-forecasting's latest main fit (mbf_prior)."""
import numpy as np
from scipy import stats

from multiaxis_eci import config, mbf_prior


def test_gap_beta_matches_the_moments_of_one_minus_L_raw():
    mu, sigma = 0.765, 0.159
    a, b = mbf_prior.gap_beta(mu, sigma)
    np.testing.assert_allclose((a, b), (1.436, 4.675), atol=2e-3)   # the 2026-10-15 prior
    d = stats.beta(a, b)
    np.testing.assert_allclose((d.mean(), d.std()), (1 - mu, sigma), rtol=1e-9)


def test_config_prior_is_its_source_fit():
    src = config.PRIOR_CEILING_GAP_SOURCE
    a, b = mbf_prior.gap_beta(src["L_raw_mu"], src["L_raw_sigma"])
    assert src["L_min"] == 0.0 and "scale" not in config.PRIOR_CEILING_GAP
    np.testing.assert_allclose((config.PRIOR_CEILING_GAP["alpha"],
                                config.PRIOR_CEILING_GAP["beta"]), (a, b), rtol=5e-3)


def test_differences_name_what_changed():
    same = dict(fit=config.PRIOR_CEILING_GAP_SOURCE["fit"], L_min=0.0, scale=1.0,
                **config.PRIOR_CEILING_GAP)
    assert mbf_prior.differences(same) == []
    moved = dict(same, fit="newer.nc", alpha=same["alpha"] * 1.1)
    diff = mbf_prior.differences(moved)
    assert len(diff) == 2 and "newer.nc" in diff[0] and diff[1].startswith("alpha")
    bounded = dict(same, L_min=0.75, scale=0.25)
    assert any("L_min is 0.75" in d for d in mbf_prior.differences(bounded))


def test_check_warns_and_never_raises(monkeypatch, tmp_path):
    lines = []
    monkeypatch.setenv("MBF_ROOT", str(tmp_path))
    assert mbf_prior.check_ceiling_gap_prior(out=lines.append) is False
    assert "CEILING PRIOR NOT CHECKED" in lines[0]
    lines.clear()
    assert mbf_prior.check_ceiling_gap_prior(ceiling=False, out=lines.append) is True
    assert lines == []
    stale = dict(fit="newer.nc", path="x", main="m", L_min=0.0, L_raw_mu=0.9, L_raw_sigma=0.05,
                 alpha=2.0, beta=20.0, scale=1.0)
    monkeypatch.setattr(mbf_prior, "latest_mbf_prior", lambda: stale)
    assert mbf_prior.check_ceiling_gap_prior(out=lines.append) is False
    assert "OUT OF DATE" in lines[0] and "alpha=2.000, beta=20.00" in lines[0]

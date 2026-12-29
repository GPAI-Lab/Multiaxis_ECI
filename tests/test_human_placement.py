"""The pure pieces of the human placement on a fit without humans (analysis.human_placement)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from multiaxis_eci.analysis import human_placement as hp
from multiaxis_eci.config import HUMAN_ORDER_MERGED


def test_dominant_axis_is_the_largest_variance_share():
    A = np.array([[1.0, 0.9, 0.0], [0.1, 0.0, 0.2], [0.5, 0.5, 0.6]])
    assert hp.dominant_axis(A).tolist() == [0, 2, 2]


def test_secondary_axes_count_only_when_judged_yes_or_forced():
    """A benchmark counts for its dominant axis (unjudged kept), for another axis carrying at
    least SECONDARY_SHARE_MIN of its loading variance only when judged yes there, and for a
    forced axis whatever its share (2026-11-06)."""
    bench = ["dom", "sec_yes", "sec_unjudged", "sec_no", "low_forced", "low"]
    A = np.array([[0.1, 1.0],     # dominant on axis 1
                  [0.6, 0.8],     # share 0.36 on axis 0, judged yes
                  [0.6, 0.8],     # same share, not judged: listed, left out
                  [0.6, 0.8],     # same share, judged no
                  [0.2, 1.0],     # share 0.04 on axis 0, forced
                  [0.2, 1.0]])    # share 0.04, judged yes but under the threshold
    judged = {"sec_yes": True, "sec_no": False, "low": True}
    scored = set(bench)
    sel = hp.axis_benchmarks(0, A, bench, judged, {"low_forced"}, scored)
    assert sel["used"] == ["low_forced", "sec_yes"]
    assert sel["secondary"] == ["low_forced", "sec_yes"]
    assert sel["unjudged_secondary"] == ["sec_unjudged"]
    sel1 = hp.axis_benchmarks(1, A, bench, {}, set(), scored)
    assert sel1["used"] == sorted(bench) == sel1["unjudged"]   # all dominant on axis 1


def test_content_file_parses_and_names_known_axes():
    rules = hp.content_rules()
    assert rules["Cyber Capabilities"]["Furniture Assembly"] is False
    assert rules["Cyber Capabilities"]["Cybench"] is True
    assert rules["Scientific Knowledge & Reasoning"]["InterCode-CTF"] is True
    # the flagships of 2026-10-19, without and with ceilings: each one's modes A and B
    flagship = {"Fluid Intelligence & Formal Sciences", "Scientific Knowledge & Reasoning",
                "Agentic & Cyber Capabilities", "Visual & Commonsense",
                "Agentic Capabilities & Programming", "Cyber Capabilities",
                "Commonsense & Factual Knowledge",
                # the flagship of the 2026-12-15 data (user, 2026-12-27)
                "Fluid Intelligence & Scientific Reasoning",
                "Visual Tasks & Advanced Cyber Capabilities"}
    # an exploration fit's own titles (semicomp0 mode A, 2026-10-08) borrow the flagship's
    # judgments through 5_place_humans.RULE_TITLES
    exploration = {"Cyber Capabilities & Reasoning", "Fluid Intelligence & Mathematics",
                   "Scientific Knowledge",
                   # the geomin-rotated / pinned frame (2026-10-27) and the K=4 bifactor (10-28)
                   "Cyber & Expert-Level Tasks",
                   "Mixed (Visual, Trivia, Cyber)", "Reasoning & Programming",
                   # the K=4 bifactor fits renamed from collinearity (2026-10-29), g kept as General
                   # Capabilities with its notable parts
                   "Desk Research, Trivia & Commonsense",
                   # ... renamed 2026-11-06 (user) to cover its secondary benchmarks
                   "Desk Research, Agentic Work & Commonsense",
                   "General Capabilities (Agentic, Cyber & SWE)",
                   "General Capabilities (Math, Science & Cyber)",
                   # gsum mode A on the 2026-11-18 data (2026-12-02): its specifics' own titles
                   "Chemistry & Biology Knowledge", "Visual Tasks & Grade-School Science",
                   # ... and its g, judged on its own title for the Average Human's MMLU row
                   "General Capabilities (Agentic, Programming & Cyber)",
                   # ... and its commonsense axis, VPCT on its own title (2026-12-07)
                   "General Capabilities + Commonsense & Factual Knowledge"}
    assert flagship <= set(rules) <= flagship | exploration


def test_a_borrowed_force_stops_where_the_axis_judges_the_pair_itself():
    """VPCT was forced on the flagship's commonsense axis from 2026-12-07 to 2026-12-27 (user); the
    gsum axis that borrows that title judges VPCT itself, so a force there does not reach it."""
    rules, forced = hp.content_rules(), hp.forced_pairs()
    own = "Commonsense & Factual Knowledge"
    gsum = "General Capabilities + Commonsense & Factual Knowledge"
    assert rules[own]["VPCT"] is True and "VPCT" not in forced.get(own, set())
    forced = {**forced, own: {"VPCT"}}
    assert "VPCT" in hp.axis_forced(own, own, rules, forced)
    assert "VPCT" not in hp.axis_forced(gsum, own, rules, forced)
    # a borrowed force with no row of the borrower's own still carries (2026-11-06)
    assert {"Cybench", "The Agent Company"} <= hp.axis_forced(
        "General Capabilities + Agentic & Cyber Capabilities", "Agentic & Cyber Capabilities",
        rules, forced)


def test_a_tier_row_takes_one_tier_off_and_leaves_the_pair_judged():
    rules, off = hp.content_rules(), hp.tier_exclusions()
    assert rules["General Capabilities (Math, Science & Cyber)"]["MMLU"] is True
    assert ("MMLU", "Average Human") in off["General Capabilities (Math, Science & Cyber)"]
    assert "General Capabilities (Agentic, Cyber & SWE)" not in off


def test_drawn_tiers_own_score_or_sandwich():
    tiers = list(HUMAN_ORDER_MERGED)
    sc = pd.DataFrame({"tier": ["Skilled Generalist", "Committee of Domain Experts"],
                       "benchmark": ["b1", "b2"], "score": [0.7, 0.75]})
    drawn = hp.drawn_tiers(sc, tiers)
    # own scores, and the tiers between them in the order (an ancestor and a descendant scored)
    assert {"Skilled Generalist", "Committee of Domain Experts", "Domain Expert",
            "Committee of Skilled Generalists"} == set(drawn)
    assert "Average Human" not in drawn and "Top Performer" not in drawn


def test_a_ceiling_score_places_nothing_alone():
    tiers = list(HUMAN_ORDER_MERGED)
    sc = pd.DataFrame({"tier": ["Average Human", "Top Performer"], "benchmark": ["b", "b"],
                       "score": [0.53, 1.0]})
    drawn = hp.drawn_tiers(sc, tiers)
    assert drawn == ["Average Human"]


def test_flagship_is_fitted_without_humans_and_says_so_only_when_they_are_in():
    """Models only is the untagged default since 2026-10-21; humans in emit `_humans`, an order
    token implies them, and the legacy `_nohumans` still parses."""
    from multiaxis_eci.analysis import FLAGSHIP
    from multiaxis_eci.analysis.fitspec import FitSpec, _parse_tag
    assert FLAGSHIP.no_humans and "humans" not in FLAGSHIP.tag
    assert FitSpec(K=4, lineage_prior=True, no_humans=False).tag == "_lineageprior_humans"
    merged = FitSpec(K=4, human_merge=True, lineage_prior=True)
    assert merged.no_humans is False and merged.tag == "_lineageprior_humanmerge"
    assert _parse_tag("_humanmerge_lineageprior_lineagebm")["human_merge"] is True       # legacy
    assert _parse_tag("_lineageprior_lineagebm_nohumans")["no_humans"] is True
    assert _parse_tag("_lineageprior_humans")["no_humans"] is False


def test_placed_tiers_are_drawn_at_their_median_with_a_central_interval():
    """Like every other row of the figures; no score count is known, so the legend gives none."""
    from multiaxis_eci.viz.core import capability_timeline_fig
    draws = np.random.default_rng(0).lognormal(0.0, 1.0, (4000, 1))      # skewed: mean 1.65
    view = SimpleNamespace(human_placement={
        "axes": [{"draws": draws, "drawn": ["Average Human"], "order": ["Average Human"]}]})
    frame = hp.placement_frame(view, 0, hdi_prob=0.5)
    np.testing.assert_allclose(frame.loc[0, ["mean", "hdi_low", "hdi_high"]].astype(float),
                               np.quantile(draws, [0.5, 0.25, 0.75]))
    tl = pd.DataFrame({"name": ["a", "b"], "kind": "model", "mean": [0.0, 1.0],
                       "release_date": ["2024-01-01", "2025-01-01"], "hdi_low": [-1.0, 0.0],
                       "hdi_high": [1.0, 2.0], "n_obs": [3, 3]})
    names = [t.name for t in capability_timeline_fig(tl, human_stats=frame).data if t.name]
    assert any("Average Human" in n for n in names) and not any("n=" in n for n in names)
    names = [t.name for t in capability_timeline_fig(
        tl, human_stats=frame.assign(n_obs=4)).data if t.name]
    assert any("Average Human (n=4)" in n for n in names)

"""One benchmark per version for the benchmarks of config.SPLIT_BY_VERSION (ProofBench, user
2026-12-22; MMLU and its HELM Lite subset, user 2026-12-27): every table that knows the benchmark by the pipeline's name serves both versions, and
data synced before the pipeline gave versions loads as it did. The versions are written over a copy
of the synced view, so the tests hold before and after the sync that brings the real column."""
import warnings

import numpy as np
import pandas as pd
import pytest

from multiaxis_eci import data as mdata
from multiaxis_eci.analysis import human_placement
from multiaxis_eci.analysis.stats import _release_dates
from multiaxis_eci.config import ESTIMATED_CEILING_VERSIONS
from multiaxis_eci.scripts import load as load_script

SPLIT = ["ProofBench v1.0", "ProofBench v1.1"]
METR = "METR Time Horizons"


@pytest.fixture
def write_view(tmp_path, monkeypatch):
    """Point the loader at a copy of the synced view, after `edit` was applied to it."""
    whole = pd.read_csv(mdata.PROCESSED_FILE, dtype={"benchmark_version": str}).drop(
        columns="benchmark_version", errors="ignore")

    def write(edit=lambda view: view):
        path = tmp_path / "view.csv"
        edit(whole.copy()).to_csv(path, index=False)
        monkeypatch.setattr(mdata, "PROCESSED_FILE", path)
        return whole
    return write


def versioned(view):
    """Versions on ProofBench and METR Time Horizons, one score in three on 1.0."""
    mixed = view["benchmark"].isin(["ProofBench", METR])
    rank = view[mixed].groupby("benchmark").cumcount()
    view["benchmark_version"] = pd.Series(np.where(rank % 3 == 0, "1.0", "1.1"), index=rank.index)
    return view


def test_a_view_without_versions_keeps_one_benchmark(write_view):
    """The synced data of before the column, and the tables looked up beside it, are untouched."""
    whole = write_view()
    pd.testing.assert_frame_equal(mdata.read_view(), whole)
    table = pd.read_csv(mdata.BENCHMARKS_FILE)
    assert mdata.by_version(table, "name") is table
    assert set(SPLIT).isdisjoint(mdata.load_eci_data().blookup["benchmark"])


def test_a_benchmark_no_longer_versioned_is_whole(write_view):
    write_view(lambda v: versioned(v).assign(
        benchmark_version=lambda d: d["benchmark_version"].where(d["benchmark"] == METR)))
    assert "ProofBench" in set(mdata.read_view()["benchmark"])
    assert mdata._names_by_version({"ProofBench"}) == {"ProofBench"}


def test_the_view_is_split_on_the_named_benchmarks_only(write_view):
    whole = write_view(versioned)
    view = mdata.read_view()
    n = view["benchmark"].value_counts()
    was = whole["benchmark"].value_counts()
    assert "ProofBench" not in n and n[SPLIT[0]] + n[SPLIT[1]] == was["ProofBench"]
    assert n[SPLIT[0]] == -(-was["ProofBench"] // 3)
    assert n[METR] == was[METR], "METR Time Horizons mixes two versions and stays one series"
    rest = ~whole["benchmark"].eq("ProofBench")
    pd.testing.assert_frame_equal(view.loc[rest, whole.columns], whole[rest])


def test_a_version_is_read_as_text(write_view):
    write_view(lambda v: versioned(v).replace({"benchmark_version": {"1.1": "1.10"}}))
    assert "ProofBench v1.10" in set(mdata.read_view()["benchmark"])


def test_a_score_without_a_version_stops_the_load(write_view):
    def edit(view):
        view = versioned(view)
        view.loc[view.index[view["benchmark"] == "ProofBench"][0], "benchmark_version"] = None
        return view
    write_view(edit)
    with pytest.raises(ValueError, match=r"ProofBench: 1 score\(s\) without a benchmark_version"):
        mdata.read_scores()


def test_by_version_repeats_the_rows_of_the_whole_benchmark(write_view):
    write_view(versioned)
    table = pd.DataFrame({"benchmark": ["A", "ProofBench", METR, "ProofBench"], "x": [1, 2, 3, 4]})
    out = mdata.by_version(table)
    assert list(zip(out["benchmark"], out["x"])) == [
        ("A", 1), (SPLIT[0], 2), (SPLIT[1], 2), (METR, 3), (SPLIT[0], 4), (SPLIT[1], 4)]
    assert out.index.tolist() == [0, 1, 1, 2, 3, 3]
    # A version with rows of its own keeps them: a clip or a count reviewed for 1.1 alone.
    out = mdata.by_version(pd.DataFrame({"benchmark": ["ProofBench", SPLIT[1]], "x": [2, 5]}))
    assert list(zip(out["benchmark"], out["x"])) == [(SPLIT[0], 2), (SPLIT[1], 5)]


def test_every_lookup_finds_both_versions(write_view):
    """Floor, ceiling (1.1 only), item count, rounding bound, access class and release date."""
    write_view(versioned)
    table = pd.read_csv(mdata.BENCHMARKS_FILE).set_index("name").loc["ProofBench"]
    n_items = pd.read_csv(mdata.N_ITEMS_FILE).set_index("benchmark").loc["ProofBench", "n_items"]
    data = mdata.load_eci_data()
    names = data.blookup.sort_values("benchmark_idx")["benchmark"].tolist()
    at = [names.index(b) for b in SPLIT]
    with warnings.catch_warnings():
        warnings.simplefilter("error")     # a missed lookup only warns
        floors, ceilings = mdata.load_benchmark_floors(data), mdata.load_benchmark_ceilings(data)
        n = mdata.load_binomial_n(data)
        eps = mdata.load_boundary_eps(data)
    assert floors[at].tolist() == [table["floor"]] * 2
    # 1.0 was not fully solvable as published: its ceiling is estimated, 1.1 keeps the recorded one.
    np.testing.assert_array_equal(ceilings[at], [np.nan, table["ceiling"]])
    assert np.isfinite(table["ceiling"]) and ESTIMATED_CEILING_VERSIONS == (SPLIT[0],)
    for b in at:
        assert set(n[data.bench_idx == b]) == {float(n_items)}
        assert set(eps[data.bench_idx == b]) == {1 / (2 * float(n_items))}
    assert set(mdata.read_view().query("benchmark in @SPLIT")["category"]) == {table["category"]}
    for access in ("public", "semi_private", "private"):
        dropped = mdata.access_scope_drop_list(False, access)
        assert set(SPLIT).isdisjoint(dropped) == (access == table["access"])
    _, released = _release_dates(mdata.read_view())
    assert released[SPLIT].tolist() == [table["release_date"]] * 2
    classes = load_script("4_diagnostics/2_plot_frontier_gap.py").benchmarks_by_class()
    assert set(SPLIT) <= set(classes[table["access"]]) and set(SPLIT) <= set(classes["all"])


def test_dropping_or_excluding_the_benchmark_drops_both(write_view, tmp_path, monkeypatch):
    write_view(versioned)
    kept = set(mdata.load_eci_data(drop_benchmarks=["ProofBench"]).blookup["benchmark"])
    assert not {b for b in kept if b.startswith("ProofBench")}
    kept = set(mdata.load_eci_data(drop_benchmarks=[SPLIT[0]]).blookup["benchmark"])
    assert SPLIT[1] in kept and SPLIT[0] not in kept
    monkeypatch.setattr(mdata, "CURATED_DIR", tmp_path)
    (tmp_path / "excluded_benchmarks.txt").write_text("ProofBench\nPIQA\n")
    assert mdata.load_excluded_benchmarks() == {*SPLIT, "PIQA"}


def test_human_baselines_and_content_judgements_reach_both(write_view, tmp_path, monkeypatch):
    write_view(versioned)
    humans = tmp_path / "human_baselines.csv"
    humans.write_text("benchmark,group,score,note,source\nProofBench ,Domain Expert,0.4,,\n")
    monkeypatch.setattr(mdata, "HUMAN_FILE", humans)
    rows = mdata._load_human_baselines_as_models()
    assert rows["benchmark"].tolist() == SPLIT and rows["score"].tolist() == [0.4, 0.4]
    content = tmp_path / "human_axis_content.csv"
    content.write_text("axis_title,benchmark,keep,decided,reason,tier\nMaths,ProofBench,force,,,\n")
    assert human_placement.forced_pairs(content) == {"Maths": set(SPLIT)}


def test_a_clip_of_the_whole_benchmark_finds_its_score(write_view, tmp_path, monkeypatch):
    """The reviewed row names ProofBench; the score sits on one version, and the other version's
    copy of the row is not a stale clip."""
    write_view(versioned)
    data = mdata.load_eci_data()
    names = data.blookup.sort_values("benchmark_idx")["benchmark"].tolist()
    row = int(np.flatnonzero(data.bench_idx == names.index(SPLIT[1]))[0])
    model = data.mlookup.sort_values("model_idx")["model"].tolist()[data.model_idx[row]]
    score = float(data.scores[row])
    clips = pd.read_csv(mdata.BENCHMARK_CLIPS_FILE)
    clips = pd.concat([clips, pd.DataFrame([{"benchmark": "ProofBench", "model_version": model,
                                             "original_score": score, "clipped_score": 0.9}])])
    path = tmp_path / "clips.csv"
    clips.to_csv(path, index=False)
    monkeypatch.setattr(mdata, "BENCHMARK_CLIPS_FILE", path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = mdata.clip_scores_to_floors(data, mdata.load_benchmark_floors(data))
    assert out.scores[row] == 0.9


LITE = "MMLU (HELM Lite)"


def mmlu_versioned(view):
    """HELM Lite on one MMLU score in four, the full test on the others."""
    rows = view.index[view["benchmark"] == "MMLU"]
    view["benchmark_version"] = pd.Series(
        np.where(np.arange(len(rows)) % 4 == 0, "HELM Lite", "full"), index=rows)
    return view


def test_helm_lite_leaves_mmlu_which_keeps_its_name(write_view):
    """The subset gets a name, a floor, an access class and an item count of its own; MMLU keeps
    its rows in every table."""
    whole = write_view(mmlu_versioned)
    n, was = mdata.read_view()["benchmark"].value_counts(), (whole["benchmark"] == "MMLU").sum()
    assert n[LITE] == -(-was // 4) and n["MMLU"] + n[LITE] == was
    counts = mdata.by_version(pd.read_csv(mdata.N_ITEMS_FILE)).set_index("benchmark")["n_items"]
    assert int(counts["MMLU"]) == 14042 and int(counts[LITE]) == 514
    data = mdata.load_eci_data()
    names = data.blookup.sort_values("benchmark_idx")["benchmark"].tolist()
    at = [names.index(b) for b in ("MMLU", LITE)]
    assert mdata.load_benchmark_floors(data)[at].tolist() == [0.25, 0.25]
    assert {"MMLU", LITE} <= set(mdata.by_version(pd.read_csv(mdata.BENCHMARKS_FILE), "name")["name"])


def test_the_human_baselines_of_mmlu_are_not_helm_lites(write_view):
    """89.8% is measured on the 57 subjects, not on HELM Lite's five."""
    write_view(mmlu_versioned)
    benchmarks = mdata._load_human_baselines_as_models()["benchmark"]
    assert "MMLU" in set(benchmarks) and LITE not in set(benchmarks)
    table = pd.DataFrame({"benchmark": ["MMLU"]})
    assert mdata.by_version(table)["benchmark"].tolist() == ["MMLU", LITE]
    assert mdata.by_version(table, subsets=False)["benchmark"].tolist() == ["MMLU"]

"""Locks on the 5_outputs/<data generation>/ layout and the figure file names.

Written for the 2026-09 restructure: the former results and plots folders merged into one tree
whose first level is the data generation, figures beside their tables with
the interactive twins under html/, and explicit file names instead of the
`_C` / `_D` / `_1` shorthands.
"""
from __future__ import annotations

import plotly.graph_objects as go

from multiaxis_eci import analysis, config
from multiaxis_eci.viz import figure_filename, save_fig


def test_output_tree_is_dated_first():
    assert config.RESULTS_DIR.parent == config.OUTPUTS_DIR
    assert config.OUTPUTS_DIR.name == "5_outputs"
    assert config.RESULTS_DIR.name == f"data{config.DATA_TAG}"
    assert config.COMPARISONS_DIR == config.RESULTS_DIR / "comparisons"
    assert config.DIAGNOSTICS_DIR == config.RESULTS_DIR / "diagnostics"
    assert config.LEGACY_RESULTS_DIR == config.OUTPUTS_DIR / "pre_pipeline"


def test_fitspec_folders_sit_under_the_data_generation():
    spec = analysis.FitSpec(K=4, human_merge=True, lineage_prior=True, lineage_bm=True)
    assert spec.results_dir == config.RESULTS_DIR / "mirt_lineageprior_lineagebm_humanmerge"
    assert spec.figures_dir == spec.results_dir / "figures" / "k4"
    # Another K of the same flags gets its own folder, so its tables never land on K=4's,
    # and the folder still parses back to the same flag set.
    k3 = analysis.FitSpec(K=3, human_merge=True, lineage_prior=True, lineage_bm=True)
    assert k3.results_dir == config.RESULTS_DIR / "mirt_lineageprior_lineagebm_humanmerge_k3"
    assert analysis.fitspec._folder_tag(k3.trace_path) == "_lineageprior_lineagebm_humanmerge"
    assert analysis.fitspec._folder_tag(config.RESULTS_DIR / "mirt_k2" / "t.nc") == ""
    assert spec.trace_path.parent == spec.results_dir
    # A legacy folder name with the data suffix still parses back to the same spec.
    tag = analysis.fitspec._folder_tag(
        config.OUTPUTS_DIR / "old" / "mirt_humanmerge_lineageprior_lineagebm_data20260908" / "t.nc")
    assert tag == "_humanmerge_lineageprior_lineagebm"
    # the human order led the tag until 2026-10-21; it ends it now, and both positions parse
    assert analysis.fitspec._parse_tag(tag) == analysis.fitspec._parse_tag(spec.tag)


def test_figure_filenames_are_explicit():
    assert figure_filename("timeline_2_reasoning") == "timeline_axis2_reasoning"
    assert figure_filename("timeline_1_math_all") == "timeline_axis1_math_all"
    assert figure_filename("loadings_3_agentic") == "loadings_axis3_agentic"
    assert figure_filename("forecast_1_math_when") == "forecast_axis1_math_crossover_dates"
    # Unnamed axes: the slug repeats the axis and is dropped rather than doubled.
    assert figure_filename("timeline_1_axis1") == "timeline_axis1"
    assert figure_filename("timeline_1_axis1_all") == "timeline_axis1_all"
    assert figure_filename("forecast_3_axis3_when") == "forecast_axis3_crossover_dates"
    for unchanged in ("gof_pit", "timeline_difficulty", "loadings_heatmap", "hyperparameters"):
        assert figure_filename(unchanged) == unchanged


def test_save_fig_writes_png_beside_html_subfolder(tmp_path, monkeypatch):
    # Keep the test offline: kaleido is not needed to check the layout.
    monkeypatch.setattr(go.Figure, "write_image", lambda self, path, **kw: open(path, "wb").close())
    save_fig(go.Figure(), "benchmark_difficulty", tmp_path / "figures")
    assert (tmp_path / "figures" / "benchmark_difficulty.png").exists()
    assert (tmp_path / "figures" / "html" / "benchmark_difficulty.html").exists()


def test_long_titles_and_captions_wrap_to_fit_the_figure():
    """A title or y caption wider than its room wraps (user, 2026-12-07: the gsum's axis names
    ran off the trend figures): the title at its ' · ' note first, the figure growing by the
    added line; a short text, or one with markup, is left alone."""
    from multiaxis_eci.viz.core import fit_text
    long = ("g+specific2: General Capabilities + Visual Tasks & Grade-School Science"
            " · primary mode, 4 of 50 chains")
    cap = "Predicted score: General Capabilities + Visual Tasks & Grade-School Science (model standard deviations)"
    fig = go.Figure(layout=dict(width=1200, height=640, margin=dict(l=85, t=92, b=68),
                                title=dict(text=long, x=0, xref="paper", xanchor="left",
                                           y=0.975, yanchor="top", font=dict(size=24, weight=600)),
                                yaxis=dict(title=dict(text=cap, font=dict(size=19)))))
    out = fit_text(fig)
    assert out.layout.title.text.split("<br>") == [long.split(" · ")[0], long.split(" · ")[1]]
    assert out.layout.height > 640 and out.layout.margin.t > 92
    # The anchor moves down by half a line only (plotly raises a wrapped title by that much),
    # so the title's top and its subtitle's distance to the plot stay as they were.
    top = (1 - out.layout.title.y) * out.layout.height
    assert abs(top - ((1 - 0.975) * 640 + 1.3 * 24 / 2)) < 1
    assert all(len(line) <= 55 for line in out.layout.yaxis.title.text.split("<br>"))
    assert fig.layout.title.text == long                       # a copy: the original is kept
    short = go.Figure(layout=dict(width=1200, title_text="Axis 2: Agentic", yaxis_title_text="x"))
    assert fit_text(short).layout.title.text == "Axis 2: Agentic"
    marked = go.Figure(layout=dict(width=300, title_text="a<br>" + long))
    assert fit_text(marked).layout.title.text == "a<br>" + long


def test_timeline_starts_with_the_first_model():
    """Benchmarks dated before the first model (TriviaQA, 2017) are left off the timeline unless
    asked for, so they do not stretch the axis years left of the models."""
    import pandas as pd

    from multiaxis_eci.viz.core import capability_timeline_fig
    tl = pd.DataFrame({
        "name": ["TriviaQA", "MMLU", "gpt2-xl", "gpt-4"], "kind": ["benchmark", "benchmark", "model", "model"],
        "release_date": ["2017-05-09", "2020-09-07", "2019-11-05", "2023-03-14"],
        "mean": [80.0, 110.0, 76.0, 120.0], "hdi_low": [70.0, 100.0, 70.0, 115.0],
        "hdi_high": [90.0, 120.0, 82.0, 125.0]})
    def bench_names(fig):
        return [n for t in fig.data if t.legendgroup == "benchmarks" for n in t.text]
    assert bench_names(capability_timeline_fig(tl)) == ["MMLU"]
    assert bench_names(capability_timeline_fig(tl, benchmarks_before_models=True)) == ["TriviaQA", "MMLU"]

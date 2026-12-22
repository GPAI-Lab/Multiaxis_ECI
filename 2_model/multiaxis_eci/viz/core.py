"""Core figures: save_fig, trace/posterior grids, forests, the
capability/difficulty timeline."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from multiaxis_eci.viz.style import DASHBOARD, FigureStyle, apply_fonts

CHAIN_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

# Shared palette: AI models, human tiers, display anchors, and the
# passed/future split on forecast crossover markers. The single source every
# figure script reads, so no caller carries its own hex.
AI_COLOR = "#4c78a8"
HUMAN_COLOR = "#e8890c"
ANCHOR_COLOR = "#888888"
PASSED_COLOR = "#2ca02c"
FUTURE_COLOR = "#d62728"


_AXIS_KEY = re.compile(r"^(timeline|loadings|forecast)_(\d+)_(.+)$")
_KEY_SUFFIXES = {"_when": "_crossover_dates"}


def figure_filename(key: str) -> str:
    """The on-disk name of a figure key.

    Figure keys stay short because the dashboard and the blog post address panels
    by them; files get the explicit form: `timeline_2_reasoning` ->
    `timeline_axis2_reasoning`, `forecast_1_math_when` ->
    `forecast_axis1_math_crossover_dates`. A slug that merely repeats the axis
    (`forecast_1_axis1_when`, the unnamed-axis case) is dropped rather than
    doubled: `forecast_axis1_crossover_dates`. Other keys are unchanged.
    """
    m = _AXIS_KEY.match(key)
    if m is None:
        return key
    kind, k, rest = m.groups()
    for short, long in _KEY_SUFFIXES.items():
        if rest.endswith(short):
            rest = rest[: -len(short)] + long
            break
    if rest == f"axis{k}":
        return f"{kind}_axis{k}"
    if rest.startswith(f"axis{k}_"):
        rest = rest[len(f"axis{k}_"):]
    return f"{kind}_axis{k}_{rest}"


# Vendor tokens whose casing a naive .title() would mangle.
_CASE = {"gpt": "GPT", "glm": "GLM", "o1": "o1", "o3": "o3", "o4": "o4",
         "ai": "AI", "xhigh": "xhigh", "xh": "xhigh", "sol": "Sol",
         "minimax": "MiniMax", "deepseek": "DeepSeek", "terra": "Terra"}


def pretty_model_name(raw: str) -> str:
    """Readable label for a raw model id: effort suffix in parentheses, trailing release date
    dropped, vendor casing fixed ("gpt-5.6-sol_max" -> "GPT 5.6 Sol (max)")."""
    name, *effort = raw.split("_", 1)
    name = re.sub(r"-\d{4}-\d{2}(-\d{2})?$", "", name)
    toks = [_CASE.get(t, t.capitalize() if t.isalpha() else t) for t in name.split("-")]
    label = " ".join(toks)
    if effort:
        e = effort[0].replace("_", " ")
        label += f" ({_CASE.get(e, e)})"
    return label


def two_column_layout(fig: go.Figure, col_domains, panel_titles, n_panels: int = 4) -> None:
    """Set a two-column grid's x domains directly and recentre each panel title.

    At print scale the right column's y tick labels live in the inter-column gutter and need
    more room than `make_subplots`' fractional spacing gives. `panel_titles` are the texts that
    identify a panel-title annotation among the figure's other annotations.
    """
    axes = ["xaxis"] + [f"xaxis{n}" for n in range(2, n_panels + 1)]
    for i, ax in enumerate(axes):
        fig.layout[ax].domain = col_domains[i % 2]
    titles = set(panel_titles)
    panels = [a for a in fig.layout.annotations if a.text in titles]
    for i, ann in enumerate(panels):
        ann.x = sum(col_domains[i % 2]) / 2


def _untitled(fig: go.Figure) -> go.Figure:
    """A COPY of `fig` without its title and subtitle, the top margin shrunk by the room they
    took (about 1.6 line heights each), so the plot moves up instead of leaving a blank band."""
    out = go.Figure(fig)
    title = out.layout.title
    if not title.text:
        return out
    block = 1.6 * (title.font.size or 17)
    if title.subtitle.text:
        block += 1.6 * (title.subtitle.font.size or 12)
    top = out.layout.margin.t if out.layout.margin.t is not None else 100
    out.update_layout(title=dict(text=None, subtitle=dict(text=None)),
                      margin_t=max(30, int(top - block)))
    return out


# Average glyph width of the figures' sans type, in ems, measured on the trend figures of
# 2026-12-07 (bold title 0.48, regular captions 0.43 to 0.45) and rounded up, so that a text
# which only nearly fits is wrapped rather than run off the figure.
_EM_REGULAR, _EM_BOLD = 0.47, 0.51
_LINE = 1.3                                   # line height, in ems


def _wrap(text: str, max_chars: int) -> list[str]:
    """`text` in lines of at most `max_chars` characters (a single word longer than that stays
    whole): first at its ' · ' separators (the chain-group note a title carries), then between
    words, in lines of even length rather than one full line and a short one."""
    lines: list[str] = []
    for chunk in text.split(" · "):
        if lines and len(lines[-1]) + 3 + len(chunk) <= max_chars:
            lines[-1] += " · " + chunk
            continue
        words = chunk.split(" ")
        n = -(-len(chunk) // max(1, max_chars))                  # lines this chunk needs
        target = min(max_chars, -(-len(chunk) // n) + 4)
        cur = ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > target:
                lines.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}" if cur else w
        lines.append(cur)
    return lines


def fit_text(fig: go.Figure) -> go.Figure:
    """A COPY of `fig` whose title and y-axis captions fit the figure (user, 2026-12-07: a long
    axis name ran off the trend figures). A title wider than the room it has, the figure's width
    less the left margin when it is set over the plot's left edge, wraps, and the figure grows
    by the lines it adds, so the plot keeps its size; a y caption longer than its panel's height
    wraps, the left margin making room (automargin). Widths are estimated from the type size;
    a text holding markup (`<br>`, `<b>`) is left as its author wrote it. Applied at saving, so
    the French twins, translated before, are fitted on their own words."""
    out = go.Figure(fig)
    lay = out.layout
    width, height = lay.width or 700, lay.height or 450
    m = lay.margin
    mt = m.t if m.t is not None else 100
    mb = m.b if m.b is not None else 80
    ml = m.l if m.l is not None else 80
    title = lay.title
    if title.text and "<" not in title.text:
        size = title.font.size or (lay.font.size or 12) * 17 / 12
        em = _EM_BOLD if (title.font.weight or 0) >= 600 else _EM_REGULAR
        left = ml if (title.xref == "paper" and title.xanchor == "left") else 0
        room = width - left - 20
        max_chars = int(room / (em * size))
        lines = _wrap(title.text, max_chars) if max_chars >= 12 else [title.text]
        if len(lines) > 1:
            extra = (len(lines) - 1) * _LINE * size
            # A title of two lines or more anchored by its top rises by half a line, whatever
            # the number of lines (measured on kaleido renders, 2026-12-07: 18, 24 and 42 px
            # titles, 2 to 4 lines); the anchor moves down by as much, so the first line stays
            # where the single line was and the subtitle under it keeps its distance to the
            # plot, which the margin grows by the added lines. (Moving it by the added lines
            # pushed the subtitle onto the plot.)
            y = title.y if isinstance(title.y, (int, float)) and title.yanchor == "top" else None
            update = dict(title_text="<br>".join(lines), margin_t=int(mt + extra))
            if lay.height:
                update["height"] = int(height + extra)
            if y is not None:
                update["title_y"] = 1 - ((1 - y) * height + _LINE * size / 2) / (height + extra)
            out.update_layout(**update)
            height, mt = height + extra, mt + extra
    plot_h = height - mt - mb
    for ax in out.select_yaxes():
        cap = ax.title.text
        if not cap or "<" in cap:
            continue
        size = ax.title.font.size or 14
        d0, d1 = ax.domain if ax.domain else (0, 1)
        max_chars = int(plot_h * (d1 - d0) / (_EM_REGULAR * size))
        lines = _wrap(cap, max_chars) if max_chars >= 12 else [cap]
        if len(lines) > 1:
            ax.title.text = "<br>".join(lines)
            ax.automargin = True
    return out


def save_fig(fig: go.Figure, name: str, figures_dir: Path, *, scale: int = 2,
             svg: bool = False, svg_fig: go.Figure | None = None) -> None:
    """One PNG in `figures_dir`, its interactive twin in `figures_dir/html/` and, with `svg`,
    its vector twin in `figures_dir/svg/`, without the title and subtitle: the SVG goes into a
    document that sets its own caption. `svg_fig` is the figure to write there when the
    document's version differs from the PNG's. Each is written with its title and captions
    fitted to it (`fit_text`).

    `scale` is the pixel multiplier: 2 for a figure laid out at the DASHBOARD scale, which is
    read on screen and zoomed into; 1 for one already laid out at the POST scale, whose type is
    sized for a flat share at about 2,000 pixels and would only double into a huge file.
    """
    html_dir = figures_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)
    shown = fit_text(fig)
    shown.write_html(html_dir / f"{name}.html")
    try:
        shown.write_image(figures_dir / f"{name}.png", scale=scale)
        if svg:
            (figures_dir / "svg").mkdir(exist_ok=True)
            fit_text(_untitled(svg_fig or fig)).write_image(figures_dir / "svg" / f"{name}.svg")
    except Exception as e:
        print(f"  image export skipped for {name} ({type(e).__name__}: {e})")


# Print defaults, applied per property only where the figure left it unset, so a
# figure that carries its own type sizes or background keeps them. Dotted paths
# are resolved on the layout; `None` there means "the figure never set it".
# Deliberately just the two backgrounds: a printed figure must not inherit a
# dark or transparent canvas. No `font.family` here — the template's font is a
# visual choice, and forcing Arial re-renders every glyph of the committed LW
# exports (measured: 2.7% of pixels differ, dimensions unchanged).
_PRINT_LAYOUT = {"paper_bgcolor": "white",
                 "plot_bgcolor": "white"}


def _print_copy(fig: go.Figure, width: int | None = None,
                height: int | None = None) -> go.Figure:
    """A COPY of `fig` with the print defaults filled in (never the caller's
    figure, so the same figure can also go to HTML unchanged)."""
    out = go.Figure(fig)
    for dotted, value in _PRINT_LAYOUT.items():
        obj = out.layout
        for part in dotted.split(".")[:-1]:
            obj = obj[part]
        if obj[dotted.split(".")[-1]] is None:
            obj[dotted.split(".")[-1]] = value
    if width:
        out.layout.width = width
    if height:
        out.layout.height = height
    return out


def save_print(fig: go.Figure, path, *, width: int | None = None,
               height: int | None = None, scale: int = 2,
               pdf: bool = True) -> Path:
    """Write `fig` as a print-quality PNG (and PDF) at `path` (suffix ignored).

    The layout patch lands on a COPY: the caller's figure is never mutated, so
    the same figure can also go to HTML unchanged. `scale=2` is the pixel
    dimension every committed LW export was made at; changing it changes them.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = _print_copy(fig, width, height)

    png = path.with_suffix(".png")
    out.write_image(png, scale=scale)
    if pdf:
        # Vector: `scale` is a raster notion and does not apply.
        out.write_image(path.with_suffix(".pdf"))
    return png


def save_html(fig: go.Figure, path) -> Path:
    """Write the interactive HTML twin of a `save_print` export.

    It lands in an `html/` folder BESIDE `path`, not next to the PNG/PDF: the
    figure directory stays a flat list of the print files the post embeds.
    """
    path = Path(path)
    out = path.parent / "html" / f"{path.stem}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out)
    return out


def save_svg(fig: go.Figure, path, *, width: int | None = None,
             height: int | None = None) -> Path:
    """Write the vector SVG twin of a `save_print` export.

    Same print layout as the PNG/PDF (same copy-and-patch, same width/height),
    and like `save_html` it lands in a sibling folder, `svg/` beside `path`, so
    the figure directory stays the flat list of files the post embeds. Vector:
    `save_print`'s `scale` is a raster notion and does not apply.
    """
    path = Path(path)
    out = path.parent / "svg" / f"{path.stem}.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    _print_copy(fig, width, height).write_image(out)
    return out


def subplot_grid(figs, titles=None, ncols: int = 2, vertical_spacing: float = 0.09,
                 horizontal_spacing: float = 0.09, **layout) -> go.Figure:
    """Lay finished figures out as the panels of one grid.

    What carries over per panel: the traces, the horizontal reference lines
    (`add_hline` shapes) and the two axis titles. What does not: per-figure
    width/height/title, since the grid sets its own. A legend name is shown on
    its FIRST panel only, so N panels of the same series read as one legend
    entry — which assumes a name means the same thing in every panel.

    Traces are copied, so the source figures stay usable (e.g. for HTML).
    """
    figs = list(figs)
    nrows = -(-len(figs) // ncols)
    grid = make_subplots(rows=nrows, cols=ncols, vertical_spacing=vertical_spacing,
                         horizontal_spacing=horizontal_spacing,
                         subplot_titles=list(titles) if titles else None)
    seen: set[str] = set()
    for i, f in enumerate(figs):
        row, col = i // ncols + 1, i % ncols + 1
        for tr in f.data:
            if getattr(tr, "x", None) is not None and len(tr.x) == 0:
                continue                # an empty panel trace is legend noise
            tr = tr.__class__(tr)
            if tr.name:
                tr.showlegend = tr.name not in seen
                seen.add(tr.name)
            grid.add_trace(tr, row=row, col=col)
        for sh in f.layout.shapes:
            if sh.type == "line" and sh.y0 == sh.y1:
                grid.add_hline(y=sh.y0, line=sh.line, layer=sh.layer, row=row, col=col)
        grid.update_xaxes(title_text=f.layout.xaxis.title.text, row=row, col=col)
        grid.update_yaxes(title_text=f.layout.yaxis.title.text, row=row, col=col)
    grid.update_layout(template="plotly_white", **layout)
    return grid


# ── Trace + posterior pair ────────────────────────────────────────────────
def trace_posterior_grid(items: list[tuple[str, np.ndarray]],
                          title: str,
                          row_height: int = 170,
                          width: int = 1000) -> go.Figure:
    n = len(items)
    fig = make_subplots(
        rows=n, cols=2, column_widths=[0.62, 0.38],
        horizontal_spacing=0.09, vertical_spacing=0.18,
        subplot_titles=[s for t, _ in items
                        for s in (f"{t}: trace", f"{t}: posterior")],
    )
    for r, (_name, samples) in enumerate(items, start=1):
        for ch in range(samples.shape[0]):
            fig.add_trace(go.Scatter(
                y=samples[ch], mode="lines",
                line=dict(width=0.7, color=CHAIN_COLORS[ch % 4]),
                opacity=0.65, name=f"chain {ch}",
                showlegend=(r == 1), legendgroup=f"chain{ch}",
            ), row=r, col=1)
        flat = samples.flatten()
        fig.add_trace(go.Histogram(
            x=flat, nbinsx=60, marker_color="#4682B4",
            opacity=0.75, showlegend=False, histnorm="probability density",
        ), row=r, col=2)
        fig.add_vline(x=float(flat.mean()), line_dash="dash",
                      line_color="crimson", row=r, col=2)
    fig.update_layout(
        height=row_height * n, width=width,
        title=dict(text=title, x=0.5, font=dict(size=13)),
        margin=dict(l=55, r=20, t=60, b=35),
        template="plotly_white",
    )
    return fig


def raw_scores_by_date_fig(raw: pd.DataFrame, initial: int = 3) -> go.Figure:
    """Observed scores vs the taker's release date, one legend entry per
    benchmark. All but the `initial` best-covered benchmarks start hidden
    (`legendonly`): click legend entries to overlay any set of benchmarks in
    the same axes. Raw data, no model — undated takers (humans included) are
    absent, since they have no x.

    A row's own `release_date` is often blank (the SEAL / RAND feeds carry
    none), so each taker's date is filled from its earliest dated row — the same
    fill the era filters use."""
    df = raw.dropna(subset=["score"]).copy()
    d = pd.to_datetime(df["release_date"], errors="coerce")
    d = d.fillna(df["model_version"].map(d.groupby(df["model_version"]).min()))
    df["release_date"] = d.dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["release_date"])
    fig = go.Figure()
    for i, b in enumerate(df["benchmark"].value_counts().index):
        d = df[df["benchmark"] == b]
        fig.add_trace(go.Scatter(
            x=d["release_date"], y=d["score"], mode="markers", name=b,
            text=d["model_version"], legendgroup=b,
            marker=dict(size=6, opacity=0.75),
            hovertemplate="%{text}<br>%{x} · %{y:.3f}<extra>" + b + "</extra>",
            visible=True if i < initial else "legendonly"))
    fig.update_layout(
        title=dict(text="Observed scores by release date", x=0.5,
                   font=dict(size=13)),
        xaxis=dict(title="release date"),
        yaxis=dict(title="score", range=[-0.02, 1.02]),
        height=560, margin=dict(l=55, r=20, t=60, b=45),
        legend=dict(font=dict(size=9), itemsizing="constant"),
        template="plotly_white", hovermode="closest",
    )
    return fig


def hyperparams_fig(trace) -> go.Figure:
    """Trace + posterior for the global scale hyperparameters.

    The discrimination/loading scale is `tau_alpha` on a 1D trace and
    `tau_A_normal` / `tau_A_signed` on a MIRT trace,
    depending on the loading prior.
    """
    post = trace.posterior
    items = [("tau_CD", post["tau_CD"].values)]
    for name in ("tau_alpha", "tau_A_normal", "tau_A_signed"):
        if name in post:
            items.append((name, post[name].values))
            break
    return trace_posterior_grid(items, title="Hyperparameter traces")


# ── Forest plot of a per-benchmark variable ───────────────────────────────
def forest_fig(stats_df: pd.DataFrame,
                var_name: str,
                title: str,
                color: str = "steelblue",
                reference: float | None = None,
                ref_label: str | None = None,
                row_px: int = 16) -> go.Figure:
    names = stats_df["name"].tolist()
    means = stats_df["mean"].values
    err_pos = stats_df["hdi_high"].values - means
    err_neg = means - stats_df["hdi_low"].values

    fig = go.Figure(go.Scatter(
        x=means, y=names, mode="markers",
        marker=dict(color="crimson", size=7, symbol="diamond"),
        error_x=dict(type="data", symmetric=False,
                     array=err_pos, arrayminus=err_neg,
                     color=color, thickness=1.8, width=4),
        hovertemplate=f"<b>%{{y}}</b><br>{var_name} = %{{x:.3f}}<extra></extra>",
    ))
    if reference is not None:
        fig.add_vline(x=reference, line_dash="dot", line_color="gray",
                      annotation_text=ref_label or "",
                      annotation_position="top")
    fig.update_layout(
        title=title, xaxis_title=var_name,
        # Force EVERY row label to render (Plotly auto-skips ticks on long lists,
        # which dropped ~half the benchmark names) and grow the height with the
        # row count so labels never crowd; small forests keep a sensible floor.
        yaxis=dict(categoryorder="array", categoryarray=names,
                   tickmode="array", tickvals=names, ticktext=names,
                   tickfont=dict(size=9), automargin=True,
                   showgrid=True, gridcolor="rgba(0,0,0,0.04)", zeroline=False),
        template="plotly_white",
        height=max(400, row_px * len(names)), width=950,
        margin=dict(l=260, r=40, t=55, b=45),
    )
    return fig


# ── All-models forest (very tall — one row per model) ────────────────────
def all_models_forest_fig(stats_df: pd.DataFrame,
                           highlight: set[str] | None = None,
                           row_px: int = 18,
                           anchors: list[tuple[float, str]] | None = None,
                           metric: str = "ECI") -> go.Figure:
    """One marker + HDI bar per model. Sorted ascending by mean.

    `highlight` — names rendered in red (e.g. SOTA / anchor models).
    `metric`    — axis/title label, "ECI" or "C".
    `anchors`   — (value, label) pairs displayed in the title (NOT as vlines —
                  in-plot anchor lines crowded the row labels).

    Two traces (non-highlighted blue, highlighted red diamonds) so the error bar
    colors can differ. Both traces share an explicit y-axis category order
    locked to `stats_df["name"]`, otherwise Plotly stacks the second trace's
    categories above the first's and breaks the ascending sort.
    """
    highlight = highlight or set()
    names   = stats_df["name"].tolist()
    means   = stats_df["mean"].values
    err_pos = stats_df["hdi_high"].values - means
    err_neg = means - stats_df["hdi_low"].values
    is_hl   = stats_df["name"].isin(highlight).values
    hover   = f"<b>%{{y}}</b><br>{metric} = %{{x:.2f}}<extra></extra>"

    fig = go.Figure()
    if (~is_hl).any():
        fig.add_trace(go.Scatter(
            x=means[~is_hl], y=stats_df["name"].values[~is_hl], mode="markers",
            marker=dict(color="#1f77b4", size=4),
            error_x=dict(type="data", symmetric=False,
                         array=err_pos[~is_hl], arrayminus=err_neg[~is_hl],
                         color="rgba(70,130,180,0.45)", thickness=1.0, width=0),
            hovertemplate=hover,
            showlegend=False,
        ))
    if is_hl.any():
        fig.add_trace(go.Scatter(
            x=means[is_hl], y=stats_df["name"].values[is_hl], mode="markers",
            marker=dict(color="crimson", size=8, symbol="diamond"),
            error_x=dict(type="data", symmetric=False,
                         array=err_pos[is_hl], arrayminus=err_neg[is_hl],
                         color="crimson", thickness=1.8, width=4),
            hovertemplate=hover,
            showlegend=False,
        ))

    n = len(stats_df)
    title = f"All {n} models: posterior median {metric} with 95% interval"
    if anchors:
        anchor_str = ", ".join(label for _, label in anchors)
        title = f"{title}<br><sub>anchored: {anchor_str}</sub>"

    fig.update_layout(
        title=title,
        xaxis=dict(
            title=metric, showgrid=True, gridcolor="rgba(0,0,0,0.06)", zeroline=False,
        ),
        # Force every model name to render (default auto-skipping was dropping
        # ~half the labels, breaking label↔dot association). Smaller font + faint
        # horizontal gridlines per row make each lane visually unambiguous.
        yaxis=dict(
            categoryorder="array", categoryarray=names,
            tickmode="array", tickvals=names, ticktext=names,
            tickfont=dict(size=9),
            showgrid=True, gridcolor="rgba(0,0,0,0.04)", zeroline=False,
        ),
        template="plotly_white",
        height=max(600, row_px * n),
        width=1100,
        margin=dict(l=320, r=40, t=70, b=45),
    )
    return fig


# ── SOTA forest ───────────────────────────────────────────────────────────
def sota_forest_fig(sota_df: pd.DataFrame,
                     x_col: str,
                     title: str,
                     xaxis_title: str,
                     bar_color: str = "steelblue",
                     anchors: list[tuple[float, str]] | None = None,
                     reference: float | None = None,
                     ref_label: str | None = None,
                     row_px: int = 24) -> go.Figure:
    labels = [f"{m} ({d})" for m, d in zip(sota_df["model"], sota_df["release_date"])]
    means = sota_df[f"{x_col}_mean"].values
    los   = sota_df[f"{x_col}_hdi_low"].values
    his   = sota_df[f"{x_col}_hdi_high"].values

    fig = go.Figure(go.Scatter(
        x=means, y=labels, mode="markers",
        marker=dict(color="crimson", size=10, symbol="diamond"),
        error_x=dict(type="data", symmetric=False,
                     array=his - means, arrayminus=means - los,
                     color=bar_color, thickness=2.4, width=5),
        hovertemplate=f"<b>%{{y}}</b><br>{x_col} = %{{x:.3f}}<extra></extra>",
    ))
    if reference is not None:
        fig.add_vline(x=reference, line_dash="dot", line_color="gray",
                      annotation_text=ref_label or "", annotation_position="top")
    if anchors:
        # The lowest anchor's label goes left of its line and the others right of theirs: with
        # both on the left, the two labels (130 and 150, 20 points apart) ran into each other.
        lowest = min(val for val, _ in anchors)
        for val, label in anchors:
            fig.add_vline(x=val, line_dash="dot", line_color="#666", annotation_text=label,
                          annotation_position="top left" if val == lowest else "top right")
    fig.update_layout(
        title=title, xaxis_title=xaxis_title,
        # Every model name is drawn (Plotly skips ticks on a long list: at 31 rows in 520 px
        # it showed one name in two) and the height grows with the row count.
        yaxis=dict(autorange="reversed", tickmode="array", tickvals=labels, ticktext=labels,
                   automargin=True),
        template="plotly_white",
        height=max(520, row_px * len(labels) + 100), width=950,
        margin=dict(l=240, r=40, t=55, b=45),
    )
    return fig


# ── Capability / difficulty timeline ──────────────────────────────────────────
HUMAN_LEVEL_LABELS_FR = {
    "Committee of Average Humans":  "Comité d'humains médians",
    "Average Human":                "Humain médian",
    "Committee of Skilled Generalists": "Comité de généralistes qualifiés",
    "Skilled Generalist":           "Généraliste qualifié",
    "Domain Expert":                "Expert du domaine",
    "Committee of Domain Experts":  "Comité d'experts du domaine",
    "Best Performer":               "Meilleur performeur",
    "Top Performer":                "Meilleur performeur",
    "High School Qualifier":        "Lycéen qualifié",
    "High School Top Performer":    "Lycéen, meilleur performeur",
}
# Tier display names per language; English keeps the raw tier names.
HUMAN_LEVEL_LABELS = {"en": {}, "fr": HUMAN_LEVEL_LABELS_FR}

# Every string the timeline draws, per language. English is the default of every
# figure; the French render goes to a `fr/` folder beside it (3_fit/fit.py writes both).
TIMELINE_TEXT = {
    "en": {"title": "AI capability, human baselines and benchmark difficulty",
           "xaxis": "Release date", "yaxis": "Estimated capability / difficulty",
           "humans": "Human tiers", "bench": "Benchmark difficulty", "models": "AI models",
           "interval": lambda p: f"{p:.0%} interval",
           "band": lambda p: f"Human tier, {p:.0%} interval"},
    "fr": {"title": "Capacités des IA, références humaines et difficulté des benchmarks",
           "xaxis": "Date de sortie", "yaxis": "Capacité / difficulté estimée",
           "humans": "Niveaux humains", "bench": "Difficulté des benchmarks",
           "models": "Modèles d'IA",
           "interval": lambda p: f"intervalle à {p * 100:.0f} %",
           "band": lambda p: f"Niveau humain, intervalle à {p * 100:.0f} %"},
}
# The two tiers whose interval the 1D ECI-H figures draw as a band by default:
# the bottom and the top of the human ladder, so the reader gets its bounds.
DEFAULT_HUMAN_BANDS = ("Average Human", "Top Performer")
BENCH_COLOR = "#d63384"
MODEL_COLOR = "#20a39e"


def _rgba(color: str, alpha: float) -> str:
    """'rgb(R,G,B)', '#rrggbb' or '#rgb' → 'rgba(R,G,B,alpha)'. Plotly's sample_colorscale
    returns rgb()-form strings, the palette constants are hex; add_hrect and error bars need
    rgba() to honor alpha."""
    if color.startswith("#"):
        h = color.lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        inner = ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))
    else:
        inner = color[color.index("(") + 1 : color.index(")")]
    return f"rgba({inner},{alpha})"


def human_tier_palette(n: int) -> list[str]:
    """Sequential Blues, strongest tier darkest; both ends avoided (too light is
    invisible on white, too dark too bold under translucent band overlap)."""
    import plotly.colors as pc
    fractions = np.linspace(0.92, 0.35, n) if n > 1 else [0.7]
    return [pc.sample_colorscale("Blues", float(f))[0] for f in fractions]


def _spread_labels(levels: np.ndarray, gap: float, lo: float, hi: float) -> np.ndarray:
    """Label positions for `levels` (sorted descending): each label stays on its line unless two
    would overlap, in which case only the crowded ones move, symmetrically, until every pair is
    `gap` apart; the stack is then kept inside [lo, hi]."""
    y = levels.astype(float).copy()
    for _ in range(200):
        moved = False
        for a in range(len(y) - 1):
            short = gap - (y[a] - y[a + 1])
            if short > 1e-9:
                y[a] += short / 2
                y[a + 1] -= short / 2
                moved = True
        if not moved:
            break
    if len(y):
        y += max(0.0, lo - y[-1]) - max(0.0, y[0] - hi)
    return y


def _tier_names_in_margin(fig: go.Figure, names: list[str], levels: np.ndarray,
                          colors: list[str], gap: float, lo: float, hi: float, *,
                          font_size: int, yref: str = "y", font_colors: list[str] | None = None,
                          leader_width: float = 1.0) -> None:
    """Human tier names in the right margin, `levels` sorted descending. A name sits level with
    its line whenever the neighbours leave room; where tiers crowd, the crowded names spread just
    enough to stay `gap` apart (`_spread_labels`) and a thin leader joins each displaced name to
    its line. The one rule of the K-axis panels (`viz.forecast._tier_labels`) and the ECI-H
    timeline (`capability_timeline_fig`)."""
    levels = np.asarray(levels, dtype=float)
    ys = _spread_labels(levels, gap, lo, hi)
    for name, level, y, col, ink in zip(names, levels, ys, colors, font_colors or colors):
        fig.add_annotation(x=1.008, y=y, xref="paper", yref=yref, text=name, showarrow=False,
                           xanchor="left", font=dict(size=font_size, color=ink))
        if abs(y - level) > 0.25 * gap:
            # A thin leader from the line's end to the displaced name, drawn in the margin.
            fig.add_shape(type="line", xref="paper", yref=yref, x0=1.0, y0=level, x1=1.007,
                          y1=y, line=dict(color=col, width=leader_width), opacity=0.8)


def capability_timeline_fig(timeline_df: pd.DataFrame,
                             human_stats: pd.DataFrame | None = None,
                             annotate_benchmarks: list[str] | None = None,
                             annotate_models: list[str] | None = None,
                             human_labels: dict | None = None,
                             *,
                             lang: str = "en",
                             hdi_prob: float | None = None,
                             y_label: str | None = None,
                             human_bands: bool | tuple[str, ...] | None = None,
                             human_band_alpha: float = 0.06,
                             tier_names_at_right: bool = False,
                             style: FigureStyle = DASHBOARD,
                             x_min: str | None = None,
                             y_range: tuple[float, float] | None = None,
                             benchmarks_before_models: bool = False,
                             label_positions: dict[str, tuple] | None = None) -> go.Figure:
    """Capability (models) + difficulty (benchmarks) vs release date.

    The one builder behind the canonical ECI-H figure, the blog post's figure 1
    and the dashboard's per-axis timelines. Latent scale on Y, release date on X.
    Models in teal, benchmarks in pink, both with interval bars at the width the
    caller's stats frame carries; pass `hdi_prob` to name that width in the legend
    (the dashboard titles its 50% timelines itself and leaves it unset).

    Human tiers are dashed horizontal median lines, strongest darkest. `human_bands`
    adds the tier's interval as a faint band under every point: True for every
    tier (the post), a tuple of tier names for a subset (`DEFAULT_HUMAN_BANDS`, the
    canonical ECI-H figure), None for lines only.

    `lang` picks the labels ("en" default, "fr"); `human_labels` overrides the
    tier display names. `tier_names_at_right` writes each tier's name in the right
    margin instead of the legend, by the K-axis panels' rule (`_tier_names_in_margin`:
    level with its line unless tiers crowd, then spread just enough, with a leader);
    the legend then moves into the plot's top left corner and names the bands once.
    `x_min` drops models and benchmarks released before that date. Benchmarks released before the
    first model shown are dropped too unless `benchmarks_before_models` (since benchmarks are dated
    by their own release, TriviaQA's 2017 stretched the axis two years left of GPT-2).
    `label_positions` places an annotated name at (date, y) in an empty part of the plot, joined to
    its point by a thin leader line, with an optional third element as the text written (else the
    benchmark's name or `pretty_model_name`); names it does not list sit just under their point.
    `y_label`
    overrides the y-axis title (e.g. "ECI-H" when the frame is on that scale);
    `y_range` pins the y-axis (the post uses 30 to 220 on ECI-H, so one benchmark
    with a very uncertain difficulty does not squash the cloud)."""
    text = TIMELINE_TEXT[lang]
    labels = HUMAN_LEVEL_LABELS[lang] if human_labels is None else human_labels
    annotate_benchmarks = set(annotate_benchmarks or [])
    annotate_models = set(annotate_models or [])
    interval = f" ({text['interval'](hdi_prob)})" if hdi_prob else ""

    # Cast to date strings — plotly auto-detects as time-axis, kaleido can JSON-serialize.
    # (Timestamps break kaleido PNG export; .dt.to_pydatetime() trips a benches-only NaN
    # bug in the trace builder. Strings sidestep both.)
    tl = timeline_df.copy()
    tl["release_date"] = pd.to_datetime(tl["release_date"])
    if x_min is not None:
        tl = tl[tl["release_date"] >= pd.Timestamp(x_min)]
    tl["release_date"] = tl["release_date"].dt.strftime("%Y-%m-%d")

    models = tl[tl["kind"] == "model"]
    benches = tl[tl["kind"] == "benchmark"]
    if not benchmarks_before_models and len(models):
        benches = benches[benches["release_date"] >= models["release_date"].min()]

    fig = go.Figure()
    # Outer size and margins, here because the tier names' spacing reads the plot's height.
    height = int(style.height_per_row * 1.35)
    margin_t, margin_b = int(style.font_title * 4.5), int(style.font_tick * 4.5)
    margin_r = int(style.font_legend * 24)

    # Human posterior reference levels (drawn first so AI/benchmark points sit
    # on top): a dashed median line per tier, the interval band for the tiers
    # `human_bands` names. Tier names live in the legend on the right, or in the
    # right margin level with their lines with `tier_names_at_right`.
    if human_stats is not None and len(human_stats):
        rows = human_stats.sort_values("mean", ascending=False).reset_index(drop=True)
        palette = human_tier_palette(len(rows))
        if human_bands is True:
            banded = set(rows["name"])
        else:
            banded = set(human_bands or ())
        for i, (_, r) in enumerate(rows.iterrows()):
            if r["name"] in banded:
                fig.add_hrect(y0=float(r["hdi_low"]), y1=float(r["hdi_high"]),
                              fillcolor=_rgba(palette[i], human_band_alpha),
                              line_width=0, layer="below")
        for i, (_, r) in enumerate(rows.iterrows()):
            label_name = labels.get(r["name"], r["name"])
            line_color = _rgba(palette[i], 0.85)
            fig.add_hline(y=r["mean"],
                          line=dict(color=line_color, dash="dash", width=1.3),
                          layer="below")
            if tier_names_at_right:
                continue
            legend_label = label_name
            if pd.notna(r["n_obs"]):       # a placed tier has no count (placement_frame)
                legend_label += f" (n={int(r['n_obs'])})"
            if r["name"] in banded and hdi_prob:
                legend_label += f", {text['interval'](hdi_prob)}"
            # Invisible Scatter trace solely to surface this group in the
            # Plotly legend (add_hrect/add_hline don't produce legend entries).
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="lines",
                line=dict(color=line_color, dash="dash", width=1.8),
                name=legend_label,
                legendgroup="humans",
                legendgrouptitle_text=text["humans"] if i == 0 else None,
                hoverinfo="skip",
            ))
        if tier_names_at_right:
            if y_range:
                lo, hi = (float(v) for v in y_range)
            else:
                lo = min(tl["hdi_low"].min(), rows["hdi_low"].min())
                hi = max(tl["hdi_high"].max(), rows["hdi_high"].max())
            span = hi - lo
            # The type height plus a little air, in axis units (the K-axis panels' spacing).
            gap = 1.3 * style.font_tier / (height - margin_t - margin_b) * span
            names = [labels.get(n, n) for n in rows["name"]]
            _tier_names_in_margin(fig, names, rows["mean"].to_numpy(dtype=float), palette, gap,
                                  lo + 0.02 * span, hi - 0.02 * span, font_size=style.font_tier,
                                  leader_width=max(1, style.refline / 2))
            margin_r = int(style.font_tier * (0.55 * max(len(n) for n in names) + 1.5))
            if banded and hdi_prob:
                # One legend entry for the shaded bands, which the names no longer carry.
                fig.add_trace(go.Scatter(
                    x=[None], y=[None], mode="markers", name=text["band"](hdi_prob),
                    marker=dict(symbol="square", size=style.marker + 5,
                                color=_rgba(palette[len(rows) // 2], 0.3)),
                    legendgroup="human_bands", hoverinfo="skip"))

    # Benchmarks (difficulty)
    fig.add_trace(go.Scatter(
        x=benches["release_date"], y=benches["mean"], mode="markers",
        marker=dict(color=BENCH_COLOR, size=style.marker + 1, line=dict(width=0)),
        error_y=dict(type="data", symmetric=False,
                     array=(benches["hdi_high"] - benches["mean"]).values,
                     arrayminus=(benches["mean"] - benches["hdi_low"]).values,
                     color=BENCH_COLOR, thickness=style.errbar, width=style.errbar * 1.5),
        name=text["bench"] + interval, legendgroup="benchmarks",
        text=benches["name"],
        hovertemplate="<b>%{text}</b><br>D = %{y:.2f}<br>%{x|%Y-%m-%d}<extra></extra>",
    ))

    # Models (capability)
    fig.add_trace(go.Scatter(
        x=models["release_date"], y=models["mean"], mode="markers",
        marker=dict(color=MODEL_COLOR, size=style.marker, opacity=0.85, line=dict(width=0)),
        error_y=dict(type="data", symmetric=False,
                     array=(models["hdi_high"] - models["mean"]).values,
                     arrayminus=(models["mean"] - models["hdi_low"]).values,
                     color="rgba(32,163,158,0.35)", thickness=style.errbar * 0.75, width=0),
        name=text["models"] + interval, legendgroup="models",
        text=models["name"],
        hovertemplate="<b>%{text}</b><br>C = %{y:.2f}<br>%{x|%Y-%m-%d}<extra></extra>",
    ))

    # Inline name labels for selected points: at their `label_positions` place with a leader line,
    # else just under the point.
    label_positions = label_positions or {}
    def _label(r, text, color):
        if r["name"] in label_positions:
            lx, ly, *own = label_positions[r["name"]]
            text = own[0] if own else text
            fig.add_annotation(x=r["release_date"], y=r["mean"], ax=lx, ay=ly,
                               axref="x", ayref="y", text=text, showarrow=True, arrowhead=0,
                               arrowwidth=0.9, arrowcolor="rgba(70,70,70,0.75)", standoff=3,
                               bgcolor="rgba(255,255,255,0.85)", borderpad=2,
                               font=dict(size=style.font_note - 1, color=color))
        else:
            fig.add_annotation(x=r["release_date"], y=r["mean"],
                               text=text, showarrow=False, yshift=-12,
                               font=dict(size=style.font_note - 2, color=color))
    for _, r in benches.iterrows():
        if r["name"] in annotate_benchmarks:
            _label(r, r["name"], "#a3195b" if r["name"] in label_positions else "#888")
    for _, r in models.iterrows():
        if r["name"] in annotate_models:
            _label(r, pretty_model_name(r["name"]),
                   "#15706c" if r["name"] in label_positions else "#666")

    fig.update_layout(
        title=dict(text=text["title"], x=0.5),
        # type="date" is explicit because we add legend-only dummy traces
        # (x=[None]) before the real data traces; without it Plotly defaults
        # to numeric and silently drops the date-string scatters.
        xaxis=dict(type="date", title=text["xaxis"],
                   showgrid=True, gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(title=y_label or text["yaxis"],
                   showgrid=True, gridcolor="rgba(0,0,0,0.06)",
                   **({"range": list(y_range)} if y_range else {})),
        template="plotly_white",
        height=height, width=int(style.width * 1.25),
        # Right margin holds the legend (human groups + the two data series): the group
        # title + 7 entries need ~290px at dashboard scale before clipping. With the tier
        # names there instead, it is sized to the longest name and the legend moves inside.
        margin=dict(l=int(style.font_tick * 6), r=margin_r, t=margin_t, b=margin_b),
        legend=dict(
            orientation="v",
            yanchor="top",   y=0.99,
            xanchor="left",  x=0.01 if tier_names_at_right else 1.01,
            bgcolor="rgba(255,255,255,0.92)" if tier_names_at_right else "rgba(255,255,255,0.85)",
            bordercolor="rgba(0,0,0,0.1)",
            borderwidth=1,
        ),
    )
    return apply_fonts(fig, style)

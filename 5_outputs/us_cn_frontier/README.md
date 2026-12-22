# How far behind the US frontier are Chinese models? ECI-H by benchmark access

How many months the frontier of Chinese models trails the frontier of US models on our ECI-H scale, and whether the answer changes with the access class of the benchmarks. This complements the open-weights vs closed cut of [`../open_closed_frontier/`](../open_closed_frontier/) with the country cut, on the same fits and the same method.

Data generation 2026-12-02 (pipeline commit `f9db37f`: the feeds refreshed on 2026-12-02), today pinned at 2026-12-07, ECI-H on Epoch's anchors (since 2026-11-19, a scale about a fifth tighter than the one of the earlier versions of this note). Figures and tables are copies of `5_outputs/data20261202/comparisons/frontier_gap_country_*`; French versions in `fr/`. The months-behind figure, English and French, is drawn in the lab's print style with two curves only, public and private benchmarks (`viz.frontier_gap_print`, vector twins in `svg/` and `fr/svg/`; the `.html` twin is the interactive one): from 2024, axis cut at 20 months (a few intervals run off the top), overlapping record dots drawn as one disc split by colour.

Revised 2026-12-22: the two per-draw frontiers the lags are read off now count one effort per release and one release per organization and day, as the frontier points already did. Before, several efforts of the best US release could fill both places of the second-best, which dated the crossings too early. On all benchmarks the lag at the Chinese frontier points goes from 5.5 to 4.8 months; the frontier points and the trend lines do not change. The same day, the two thresholds set before the scale tightened were brought to it: a Chinese record of a class within 4 ECI-H of the Chinese record on all benchmarks (5 before), US candidates with a posterior SD of at most 4.8 (6 before). Three Chinese records leave (one each on all, public and semi-private benchmarks), and no lag in the table below moves by more than 0.02 month.

![Months behind](frontier_gap_country_lag.png)

## Results

Months behind the US frontier over the last twelve months, median [80% interval]:

| | All (89) | Public (60) | Semi-private (10) | Private (16) |
|---|---|---|---|---|
| At the Chinese frontier points (records and runners-up) | 4.8 [4.2, 5.6] | 4.9 [4.1, 5.6] | 5.0 [4.2, 5.8] | 5.8 [5.0, 6.6] |
| On an average day (second-best to second-best) | 5.4 [4.7, 6.1] | 5.4 [4.6, 6.3] | 6.3 [5.6, 7.1] | 8.1 [7.4, 8.8] |

- **About five months.** On all benchmarks the Chinese frontier points of the last year (the records and their runners-up, read against the US second-best) sit where the US frontier stood 4.8 months earlier, and 5.4 on an average day of the year (second row); the trend lines through those points give a longer lag (8.4 [7.5, 9.3] months today, gap over the US slope). The US frontier gains 19.6 ECI-H a year against 14.7 for Chinese models: the gap in points is widening.
- **Private benchmarks: probably a longer lag.** 1.0 [−0.2, 2.1] months more than public benchmarks at the frontier points (two fits on disjoint benchmarks), an 80% interval that includes zero, and 2.6 [1.6, 3.7] on an average day. The second reading is larger because the private scope has few Chinese points (11), months apart: the point lags are the minima of the sawtooth the lag draws between them, and the time average counts the months in between. The private reading stays thin (26 Chinese candidates).
- **Semi-private is level with public** at the frontier points (5.0 months, against 4.9 on public and 5.8 on private), and between the two on an average day (6.3, against 5.4 and 8.1).
- **The same answer as the open-weights cut.** Most Chinese frontier points are open-weights models (Kimi, GLM, DeepSeek, Qwen's and Xiaomi's open series), with a few API-only models among them (4 of the 18 points of the last year: Seed 1.8, Doubao Seed 2.0 Pro, Qwen3.6-Max preview, Qwen3.7-Max); on the same data the open-weights lag is 5.3 months on all benchmarks.

The three lags per scope: [`frontier_gap_country_table.md`](frontier_gap_country_table.md); every quantity (slopes, gaps in ECI-H) and the differences between scopes in [`frontier_gap_country_table.csv`](frontier_gap_country_table.csv).

![Frontier panels](frontier_gap_country_panels.png)

## Method

- **Fits.** The canonical K=1 ECI-H fit on its 89 benchmarks (`--human-merge`, 8 x 2,500 draws) and three quick fits (4 x 2,000) on one access class each, the same fits as the open/closed note. The numbers of this note come from fits without chance floors or estimated ceilings, the canonical form until 2026-12-15: the all-benchmarks one is now kept as `canonical_nofloors_noceiling_humanmerge/`, `canonical_humanmerge/` being its refit with both. The class fits have not been refitted with them, and `1_frontier_gap.py` refuses to link a class onto a fit with other bounds. The index leaves out the benchmarks built to be easy for humans and the six mainly visual ones (VISTA, GeoBench, BlueprintBench 2, VisualToolBench, EnigmaEval, Furniture Assembly); SpireClimb, played through screenshots, stays in like OSWorld (user, 2026-10-20). Access classes come from the pipeline; list: [`frontier_gap_country_benchmark_classes.md`](frontier_gap_country_benchmark_classes.md).
- **Groups.** A model's country is the pipeline's `country` column (its developer's); models of other countries are left out.
- **One scale.** Each class fit is linked onto the all-benchmarks fit through the US models of OpenAI, Anthropic and Google with at least four scores in the class (mean-sigma, per draw).
- **Records, months behind, trend lines.** As in the open/closed note: running top-2 of posterior-median ECI-H per group (the records and their runners-up); per draw, the months between a Chinese frontier point and the first date the US second-best stood at or above it (the dot is the posterior mean of that lag, its bar the 50% interval; US candidates with a posterior SD above 4.8 ECI-H date no crossing, and both frontiers count one effort per release and one release per organization and day); the curve is a 6-month Gaussian kernel through the per-draw record lags; the same lag month by month from the two per-draw frontiers, averaged over the trailing twelve months, is the table's second row; one straight line per group through its records since 2024-10-01, the lag today being the gap over the US slope. The investigation behind the curve and the dots (2026-10-20): [`investigation_2026-10-20/`](investigation_2026-10-20/).

## Caveats

- Class fits are quick fits (max r̂ ≤ 1.019, at most 5 divergences out of 8,000, on semi-private).
- Chinese coverage is thin outside public benchmarks: 26 Chinese candidates on private benchmarks against 119 US ones, 11 frontier points.
- The uncertainty of a record's lag is mostly the US side's: which US model first beat it, and when. On the 2026-10-01 data, half of the crossing draws of the 2026 records named GPT-5 Pro or GPT-5.2 Pro efforts scored on two or three benchmarks (investigation of 2026-10-20); the Pro line has since left the views (parallel compute, 2026-11-17).
- Gaps in ECI-H points depend on the linking; lags in months do not.
- The frontier accelerates over 2024-2026, so a straight line through the records is a summary, not a model; the record lags are the headline.

## Reproduce

```bash
TODAY=2026-12-07 5_outputs/us_cn_frontier/make_plots.sh
```

It runs the open/closed script with `GROUP=country` (`4_diagnostics/1_frontier_gap.py --group country` on the four scopes, then `2_plot_frontier_gap.py --group country --print-scopes public,private`) and copies the deliverables here.

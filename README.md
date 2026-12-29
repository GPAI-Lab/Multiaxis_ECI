# Multi-Axis ECI

A multi-axis, Bayesian version of the **Epoch Capabilities Index** ([ECI](https://epoch.ai/eci)) with human baselines placed on its axes, and the frontier forecasts it supports.

The method was published in [*Multi-Axis Bayesian Epoch Capabilities Index with Human Baselines*](https://gpaipolicylab.org/blog-5) (GPAI Policy Lab, 2026-09-07). That post's code, data and results are frozen on the branch [`blogpost-frozen`](https://github.com/GPAI-Lab/Multiaxis_ECI/tree/blogpost-frozen), its tables on `main` under `5_outputs/pre_pipeline/`. This README describes `main`, fitted on the data of [`benchmark-data-pipeline`](https://github.com/GPAI-Lab/benchmark-data-pipeline) (run of 2026-12-02); where a number comes from the post, it says so.

## The idea

The ECI compresses many benchmark scores into one number per model, following the [Rosetta Stone paper](https://arxiv.org/abs/2512.00193). The previous post, [Mapping AI capabilities to human expertise on the Rosetta Stone scale](https://www.lesswrong.com/posts/cfbdyJGbHkY8rPesE/mapping-ai-capabilities-to-human-expertise-on-the-rosetta-1) (code: [`rosetta-human-baselines`](https://github.com/GPAI-Lab/rosetta-human-baselines)), put human baseline tiers on that scale, which exposed a problem. Humans score near-perfectly on abstract-reasoning benchmarks like ARC-AGI or VPCT and near chance on GPQA-type benchmarks, while many models show the opposite pattern. No single ordering produces both.

This repository rebuilds the index in PyMC as a **K-axis compensatory Beta-MIRT**, an item-response model with a Beta likelihood. Every ability comes with its uncertainty. The K=4 flagship is fitted on the models alone, and the human tiers (nine: six individual tiers from the Average Human to the Top Performer, and three committees) are placed on each of its axes afterwards (see [Method](#method)). The K=1 anchored index, which we call **ECI-H** (ECI with Human baselines) to keep it distinct from Epoch's published ECI, fits them inside.

## Current results: the K=4 flagship

The flagship lives in `5_outputs/data20261215/mirt_lineageprior_lineagebm/` (fitted 2026-12-23 to 28 on the data of 2026-12-15, with the noise model adopted since 2026-12-22; the flagships of earlier data stay in their own folders, `5_outputs/data20261202/`, `5_outputs/data20261118/` and `5_outputs/data20261019/`). Its axes are named by hand after the benchmarks most collinear with them (the largest share of their loading variance), in the fit folder's `axis_names.json`; a refit keeps a name only while its signature benchmarks still define the axis (see [docs/plots.md](docs/plots.md)):

1. **Fluid Intelligence & Scientific Reasoning** (OTIS Mock AIME, ARC-AGI, MATH Level 5, AudioMultiChallenge, ARC-AGI-2, with GPQA Diamond Chemistry, DeepSWE, Chess Puzzles, LAB-Bench SeqQA)
2. **Agentic Capabilities & Programming** (GBAEval, GDPval, FrontierSWE v2, Remote Labor Index, PostTrainBench, with ProofBench, CL-bench, Furniture Assembly, SWE Atlas)
3. **Visual Tasks & Advanced Cyber Capabilities** (GeoBench, SpireClimb, VPCT, FrontierMath Erdos, CAISI CTF-Archive-Diamond, with TriviaQA, VisualToolBench, CyberGym)
4. **Commonsense & Factual Knowledge** (OpenBookQA, ARC AI2, MMLU, SimpleBench, GSM8K, with LAB-Bench Protocol, MCP Atlas, MMLU Biology, SimpleQA Verified)

Mathematics and abstract reasoning share an axis with scientific questions, and the commonsense and factual benchmarks form the fourth axis, as on the 2026-12-02 flagship. The two middle axes are cut differently: its agentic and cyber axes have given way to an agentic and programming axis and to one that joins visual tasks and the hardest cyber benchmarks (over the 100 common benchmarks, the loading columns correlate with those of the same-numbered axes at 0.89, 0.57, 0.72 and 0.89). **Axis 3 is not the models' cyber level.** Of the 16 cyber benchmarks, 8 lean most on axis 2 and 4 on axis 3; axis 3's share grows with difficulty (AISI CTF suites: 0.07 at the Apprentice level, 0.35 at the Expert level; CAISI CTF-Archive: 0.13, and 0.63 for its Diamond subset). It is also the least clear-cut axis: past its first five benchmarks, 50 to 92% of the chains place a benchmark on it. The names were given on 2026-12-27 (user). The largest correlation between the axes' abilities is 0.67 (axes 1 and 2).

The figures, the dashboard and the forecasts read all 50 chains, one of them sampled again after it had frozen (see [Limitations](#limitations)).

Per axis, the frontier releases of reasoning models (red) and of the others (purple) each get their own fitted line; the reasoning models' line is projected to 2030 (orange, 80% band) against the human tiers (horizontal lines) placed on that axis. The vertical scale is each test-taker's predicted score on the benchmarks the axis dominates, on the logit scale and in standard deviations of the models (mean 0), rather than its fitted ability on the axis alone (see [Method](#method)). A tier is drawn only where its own scores place it, on benchmarks that measure the axis, and few human baselines exist on axes 2 and 3 (6 and 7 scores). On axis 1 the tiers rest on science and mathematics alone: ARC-AGI, ARC-AGI-2 and VISTA are left out of the placement (user, 2026-12-27), because the human tiers do far better on ARC than their GPQA scores allow and keeping both merges every tier from the Average Human to the Domain Expert. On axis 3 they rest on visual tasks, and on Cybench for the Committee of Domain Experts.

<img src="docs/figures/forecast_axis1.png" width="760" alt="Axis 1, Fluid Intelligence and Scientific Reasoning: frontier forecast against the human tiers placed on it, one line for reasoning models and one for the others">

<img src="docs/figures/forecast_axis2.png" width="760" alt="Axis 2, Agentic Capabilities and Programming: frontier forecast against the human tiers placed on it">

<img src="docs/figures/forecast_axis3.png" width="760" alt="Axis 3, Visual Tasks and Advanced Cyber Capabilities: frontier forecast against the human tiers placed on it">

<img src="docs/figures/forecast_axis4.png" width="760" alt="Axis 4, Commonsense and Factual Knowledge: frontier forecast against the human tiers placed on it">

The 20 benchmarks with the largest share of each axis, their loadings (median and 95% interval) and that share:

<img src="docs/figures/loadings_per_axis.png" width="760" alt="The 20 benchmarks that best define each axis of the flagship (loadings, median and 95% interval, coloured by axis share)">

`python docs/make_readme_figures.py` redraws these five figures from the flagship trace, with the builders of the per-fit folders.

The K=4 fit sees 6,197 observations, 951 models and 102 benchmarks; 48 human scores (counted once per axis) fall on benchmarks that measure an axis and place the tiers. The canonical K=1 index also applies the curated exclusions and fits the tiers inside: it sees 4,832 observations, 866 models and 88 benchmarks. It was refitted on 2026-12-29, on the same day of data (2026-12-15) after the score audit, and with today's defaults. The flagship was fitted before the audit, so the two do not rest on quite the same scores, and `0_input/` holds the corrected ones: the code refuses to read the flagship trace against them until K=4 is refitted.

## Setup

Python 3.11 or later, with the pinned scientific stack (`pyproject.toml`):

```bash
uv venv --python 3.11 .venv && uv pip install -e . --group dev   # or: pip install -e .
plotly_get_chrome -y                                             # once per env; figure export needs it
python -m multiaxis_eci sync                                     # 0_input/ from ../benchmark-data-pipeline
python -m pytest -m "not slow"                                   # under a minute
ruff check .
```

On macOS with the Command Line Tools for Xcode 27 or later, PyTensor's C compiles fail on the `-ld64` flag it adds for the classic linker; importing `multiaxis_eci` installs a shim that strips the flag once the linker is seen to refuse it (`multiaxis_eci/pytensor_compat.py`).

The pins are load-bearing: arviz >= 1.0 replaces `InferenceData` with xarray's `DataTree`, and nutpie >= 0.16.8 hands a `DataTree` back from a zarr store, either of which breaks this code and the golden logp tests. `nutpie` (Rust NUTS) is the default sampler, 2-3x faster than PyMC NUTS on CPU.

## Data

The scores, release dates, organizations, countries, categories, chance floors, known ceilings, access classes and human baselines all come from [`benchmark-data-pipeline`](https://github.com/GPAI-Lab/benchmark-data-pipeline). `python -m multiaxis_eci sync` copies the consumer views and tables of its latest run (`3_views/<YYYYMMDD>/`, `2_database/<YYYYMMDD>/`) from a checkout (the sibling directory by default, `--pipeline PATH` otherwise) into `0_input/`, and writes `provenance.json` with the pipeline commit and the run's date. The copies are tracked, so a fit is reproducible without the pipeline. Anything wrong in the data (a date, an alias, a floor, a benchmark's inclusion) is fixed in the pipeline, then synced here.

ProofBench mixes two versions in the pipeline's series. Here each is a benchmark of its own, `ProofBench v1.0` and `ProofBench v1.1`, with its own difficulty (`config.SPLIT_BY_VERSION`), and the ceiling of v1.0 is estimated.

**After every sync, run `python 1_curated/0_audit_sync.py`**: it lists, for each new model, benchmark and human baseline, the curated tables still to complete, the decisions to take (a benchmark entering the index, a new lineage, a human baseline) and what looks unexpected (frontier jumps, revised scores, effort inversions), in `5_outputs/<data generation>/sync_audit.md`. The full procedure across both repositories is in [`.claude/skills/data-refresh/SKILL.md`](.claude/skills/data-refresh/SKILL.md).

Two modeling-stage filters apply at load time: the curated exclusion list of the canonical index, and the drop of isolated families, every release (base model plus snapshot, all reasoning efforts and run variants together) whose observations sit on a single benchmark in the fit's scope. Such a family carries no cross-benchmark information; `--keep-isolated-families` restores them.

What belongs to the model stays in `1_curated/`: the "easy for humans" exclusion list of the canonical index, the reviewed lineage map and its overrides, the data-driven SOTA list, the reviewed clips of below-floor scores, the models' openness labels, the content judgments of the human placement and Epoch's reference ECI table. See [`1_curated/README.md`](1_curated/README.md).

Every output goes under `5_outputs/<data generation>/`, named after the day of the pipeline run it was fitted on (`config.DATA_TAG`): the flagship is `5_outputs/data20261215/mirt_lineageprior_lineagebm/`, the canonical K=1 index `5_outputs/data20261215/canonical_humanmerge/`. A fit on a newer day of data never overwrites an older one; a day rebuilt in place does, as for the canonical index of 2026-12-29, which took the place of the one of 2026-12-27. `5_outputs/pre_pipeline/` holds the post's fits as they were published.

## Traces

The posterior traces (`*.nc`, ArviZ netCDF) are too large for git and are not in a clone: each fit folder holds its tables, axis names, modes file and human placement, but not its trace. The traces of the main fits are attached to a [GitHub release](https://github.com/GPAI-Lab/Multiaxis_ECI/releases), one per data generation, tagged at the commit they go with. Release [`traces-data20261202`](https://github.com/GPAI-Lab/Multiaxis_ECI/releases/tag/traces-data20261202) holds the 2026-12-02 flagship and its K=1 baseline; the trace (3.0 GB) is above GitHub's 2 GB limit per file, so it comes in two parts to put back together. Release [`traces-gsum-data20261202`](https://github.com/GPAI-Lab/Multiaxis_ECI/releases/tag/traces-gsum-data20261202) holds the g + deviations bifactor (gsum) of the same data. Release [`traces-data20261019`](https://github.com/GPAI-Lab/Multiaxis_ECI/releases/tag/traces-data20261019) holds the flagship and the gsum of the 2026-10-19 data. Each release's notes list its files, the folder each goes in and their checksums. The current flagship's trace (2026-12-15 data) is not on a release yet; it regenerates with the commands of [Run](#run). To fetch the 2026-12-02 flagship's:

```bash
cd 5_outputs/data20261202/mirt_lineageprior_lineagebm/
gh release download traces-data20261202 -p 'trace_mirt_k4_lineageprior_lineagebm.nc.part-*' -p 'trace_mirt_k1.nc' -p SHA256SUMS
cat trace_mirt_k4_lineageprior_lineagebm.nc.part-* > trace_mirt_k4_lineageprior_lineagebm.nc
shasum -a 256 -c SHA256SUMS --ignore-missing
```

Every script that reads a fit takes the trace's path (`--trace`), and the figures, diagnostics, residuals and factor scores regenerate from it. A trace not in a release is regenerated with the commands of [Run](#run).

## Run

The K=4 flagship (models only, skew-normal abilities and estimated ceilings are the defaults; `--humans`, `--normal-theta` and `--no-ceiling` turn them off and say so in the folder name): 2,000 draws after 2,000 tuning steps on 10 chains per run, five runs with their own seeds (44 to 48) merged into 50 chains, so that many starting points explore the modes (copy the trace out of the fit folder before each added run, as it writes over it):

```bash
python 3_fit/fit.py --K 4 --lineage-prior --lineage-bm --chains 10 --seed 44
python 3_fit/fit.py --K 4 --lineage-prior --lineage-bm --chains 10 --seed 45 \
    --merge-chains <copy of the trace so far>     # then seeds 46, 47, 48 the same way
```

The flagship predates three defaults of today's code: 4,000 tuning steps instead of 2,000 (`--tune`), the noise bound at 4e-2 instead of 4e-4 (`config.NOISE_MIN_4V`; its chain 24 alone was sampled with it), and the reading of a release's variants after the first as the probability of the score's cell (2026-12-29, `docs/model_math.md` §2.4). Each trace records what it was sampled with and is read that way.

Traces on disk keep every second draw (`--save-thin`, `config.SAVE_THIN` = 2), with the posterior and the pointwise log-likelihoods in float32 and without nutpie's per-parameter sample stats (`persistence.save_trace`, whatever wrote the trace): one in five lost up to 60 % of a loading's effective sample size, float32 moves no quantile by more than 1e-5 of its Monte Carlo error (2026-11-03). Convergence is checked on the full run. While a nutpie fit runs, its draws stream to a zarr store beside the trace instead of accumulating in RAM (`--stream-draws`, on by default), so the machine stays usable during a ten-hour fit.

Then find the posterior modes, write the axis tables on the chains the deliverables read, place the human tiers, render the fit's figures (French versions under `fr/`) and rebuild the dashboard. The deliverables read the best mode by log-density, or the `selected_chains` of the modes file; a refit sets the old modes file aside, so a selection never outlives its chains:

```bash
python 4_diagnostics/diagnose_chains.py --trace <trace> --write-modes
python 4_diagnostics/diagnose_chains.py --trace <trace> --write-tables   # once selected_chains is final
python 4_diagnostics/5_place_humans.py --trace <trace>
python 4_diagnostics/3_plot_mirt.py --forecast --trace <trace>
python 4_diagnostics/4_build_dashboard.py --force-all
```

The canonical K=1 index, 2,500 draws x 8 chains, writing the full ECI-H deliverables to `5_outputs/<data generation>/canonical_humanmerge/`:

```bash
python 3_fit/fit.py --preset canonical --human-merge
```

`--human-merge` is the human tier order every analysis uses: the canonical index fits it, and the flagship's placement of the tiers imposes the same order. It is deliberately not a default, so no fit imposes an order on the human tiers without saying so in its folder name.

The canonical index bounds every benchmark between its chance floor and an estimated ceiling, as the K-axis fits do (since 2026-12-15). Epoch's ECI bounds them too, but by normalising the scores between a fixed random baseline and a fixed ceiling before the fit (its `benchmark_metadata.csv`: GPQA Diamond 0.25 to 0.97, for instance); here the floor sits in the link and the ceiling is estimated, pinned only where the pipeline records one. ECI-H numbers published before that date come from an index without bounds.

ECI-H is the per-draw affine transform of ability pinned at Claude 3.5 Sonnet (2024-06-20) = 130 and GPT-5 (2025-08-07, high) = 150, Epoch's own anchors (`config.ANCHOR_LOW`, `ANCHOR_HIGH`, since 2026-11-19). ECI-H numbers published before that date sit on the previous anchors (the October 2024 Sonnet, GPT-5 medium): on the 2026-11-18 canonical, new ≈ 130 + 0.805 × (old − 126.9). Every other flag, the sensitivity fits (a joint K=4 fit with the tiers inside, `--human-merge`; a fit without ceilings) and where a fit's output lands: [docs/cli.md](docs/cli.md).

## Layout

```
.
├── 0_input/             # step 0: the pipeline's views and tables, synced (all_scores_flat, human_baselines, models, benchmarks, manifest, provenance)
├── 1_curated/           # step 1: inputs specific to this model, and its builder scripts (SOTA list, lineage map, model openness, ...)
├── 2_model/multiaxis_eci/  # step 2: the library: config, data loading, models, analysis, figures, sync
├── 3_fit/fit.py         # step 3: the fit CLI (canonical preset + exploration)
├── 4_diagnostics/       # step 4: post-fit tools, the numbered four in reproduction order
├── 5_outputs/           # step 5: everything a fit writes, one folder per data generation (data<YYYYMMDD>/), then per fit: tables, trace (not tracked: see Traces), figures/; pre_pipeline/ holds the post's fits, open_closed_frontier/ and us_cn_frontier/ the open-weights vs closed and US vs Chinese frontier notes
├── 6_writeups/          # step 6: the post's figure scripts (6_writeups/blogpost/), the dashboard's card registry
├── archive/             # kept for the record, not maintained: notebooks (one-off investigations), results_old (superseded fits)
├── docs/                # model math, CLI reference, figure catalogue, the README's figures (figures/, make_readme_figures.py)
├── tests/               # fast unit tests + golden logp locks
└── index.html           # the dashboard of the current fits (tracked, served as is)
```

Numbered entries are the reproduction path, in order: inputs, curation, model, fit, diagnostics, outputs, write-ups. Everything else is a reference.

Full model math, priors and identification: [docs/model_math.md](docs/model_math.md). Figures and how to read them: [docs/plots.md](docs/plots.md). What each post-fit script does: [4_diagnostics/README.md](4_diagnostics/README.md).

## Method

Each test-taker *m* has K abilities θ forming a skill profile, the way a student can be strong in algebra and weak in essay writing. Each benchmark weighs those skills through K non-negative loadings *A*, which also set how sharply it separates test-takers, what psychometrics calls discrimination. Difficulty *D* is the bar the weighted skills must clear. A chance floor *c*, fixed per benchmark, starts the curve where guessing does, and a ceiling *d* ends it where a perfect model would still lose points to wrong answer keys and ambiguous items:

<p align="center"><em>µ = c<sub>b</sub> + (d<sub>b</sub> − c<sub>b</sub>) σ( Σ<sub>k</sub> A<sub>b,k</sub> θ<sub>m,k</sub> − D<sub>b</sub> )</em>,  &nbsp; <em>p ~ Beta(µφ<sub>b</sub>, (1−µ)φ<sub>b</sub>)</em>,  &nbsp; observed <em>y N<sub>b</sub> ~ Binomial(N<sub>b</sub>, p)</em></p>

Most scores are a share of a benchmark's N<sub>b</sub> items, so they enter as y N<sub>b</sub> successes of a Beta-binomial: item sampling sets a noise floor no benchmark can fall below, and a score of 0 or 1 is an ordinary outcome. A score below its benchmark's chance floor is raised to it and, in fits run since 2026-12-22, read as "at or below chance" rather than exactly chance. The published 2026-12-02 fits predate this; in a K=1 test it left the abilities unchanged (correlation 0.9999) and moved the noise of the few benchmarks with many such scores. The 23 benchmarks whose score is not a share of items (correlations, areas, rubric fractions, dependent steps of one scenario) keep the Beta density y ~ Beta(µφ<sub>b</sub>, (1−µ)φ<sub>b</sub>). N<sub>b</sub> and that split are in `1_curated/benchmark_n_items.csv`.

**Noise shared between effort variants.** In fits run since 2026-12-23, the noises of two effort variants of a release on a benchmark have correlation ρ<sup>distance</sup>, the distance between their effort levels (low to medium is 1) and a single estimated ρ: a release that beats its expected score at one level likely beats it at the next, which is not new evidence on its abilities. No order is imposed on the scores. The variants answer the same questions, so a share κ of the question sampling follows the release too. And some releases are noisier than others on a benchmark: σ<sub>b</sub> is multiplied by a random factor per release and benchmark, of spread τ, summed out. ρ, κ and τ are the only parameters added. In a K=1 test κ and τ gained 137 ± 33 in leave-one-out over ρ alone and brought the 50% predictive interval from 54.7% to 51.9% coverage, abilities unchanged (correlation 0.9996). The published 2026-12-02 fits predate all this ([docs/model_math.md](docs/model_math.md) §2.4; `--no-effort-noise` turns it off).

This is the *compensatory* family: a strong skill can make up for a weak one inside the sum. A soft-minimum link nests it (`--link semicomp`, a learned sharpness β; β → 0 gives back the sum); on the models it predicts held-out scores no better, and a hard minimum (`noncomp`) predicts them worse. The derivations and the tests are in [docs/model_math.md](docs/model_math.md).

**The data is sparse.** The test-taker by benchmark matrix is filled at about 6%, and the average test-taker has six scores. Many arrangements of abilities and loadings explain those scores equally well, so unconstrained runs land on different solutions. Ordering priors identify the fit:

- `--lineage-prior --lineage-bm` add a **soft** prior along each vendor's release chain. A release is nudged above its predecessor, more over a longer gap, but can regress if the data says so. Thinking-effort variants attach to their base release and are not ordered among themselves. Without it, chains land on separate solutions hundreds of nats apart.
- `--human-merge` sets a **hard** partial order on the human tiers (the canonical index, and the placement below). A Domain Expert is at least as good as a Skilled Generalist, a committee at least as good as its members, on every axis. It says nothing about the size of the gaps, and leaves genuinely incomparable tiers unordered.

**Estimated ceilings.** Each benchmark's ceiling is d<sub>b</sub> = 1 − e<sub>b</sub>, the gap e<sub>b</sub> drawn from benchmark-forecasting's population of gaps, Beta(1.155, 22.07) (mean 0.05; read from its main fit without a lower bound on L since 2026-12-18; capped at 0.25 until 2026-12-15, a cap that bit only two benchmarks; every fit warns when benchmark-forecasting's latest main fit gives another prior), and never below the best score observed on the benchmark, by a model or a human baseline; a ceiling the pipeline records is kept fixed. Without ceilings, the flattening of top scores has to be explained by abilities and slopes, and an axis partly stands in for the missing plateaus. At equal axis structure the ceilings predict held-out scores better (robust mixture leave-one-out, +56 ± 12 nats on the 4,967 reliable scores), and the estimated ceilings agree with benchmark-forecasting's (median gap 0.054 against 0.055). A ceiling trades off against its benchmark's slope and leaves the prior only where many top scores press on it ([docs/model_math.md](docs/model_math.md) §4.4; the comparison with the fit without ceilings, `mirt_lineageprior_lineagebm_noceiling/`, is in the flagship's `investigation/README.md`).

**Skew-normal abilities.** The abilities of the models outside the release chains, and of each chain's founder, are independent skew-normal per axis, standardised, with a shape learned per axis. A Gaussian block can be rotated without changing the prior or the likelihood, so chains settled in different orientations; skewed columns fix them, and match the abilities' shape, a left tail of old and weak models below the frontier. It reaches the best region from more starting points, with a better leave-one-out (`5_outputs/sampler_study/GEOMETRY_REPORT.md`). The canonical K=1 index keeps the Gaussian prior.

On by default with no flag over them: non-negative loadings, the Beta-binomial likelihood and the effort means (a release's effort levels as one learned direction); the fixed-c chance floors (the pipeline's `lower_bound`) and the estimated ceilings, in the K-axis fits and, since 2026-12-15, in the canonical index; the K-axis fits also apply hierarchical benchmark noise. In the canonical K=1 index, a release's effort variants share one level, so a variant scored on one benchmark only sits near its release. Each has an opt-out documented in [docs/cli.md](docs/cli.md).

**Placing the human tiers** (`4_diagnostics/5_place_humans.py`, `analysis.human_placement`). Fitted with the models, the human scores are too few to pin the tiers on four axes, and the compensatory sum let them sit about 5 sd below every model on one axis and 8 above on another. So the flagship leaves them out and places them afterwards, one axis at a time, with the benchmark side frozen at the selected chains' medians:

- a benchmark measures the axis it is most collinear with (the largest share of its loading variance), and its human scores count there only if its content fits the axis's name, judged by hand pair by pair (`1_curated/human_axis_content.csv`; a plausible link is enough to keep one);
- on those benchmarks a tier's score follows the fit's own likelihood, ceilings included, its other axes set to those of a typical model at the same ability (a linear regression over the models), and the tiers keep the ordered prior above (`config.HUMAN_ORDER_MERGED`);
- a tier is drawn where it has a score of its own below the ceiling, or sits between two tiers that do; each placement is checked against the scores it rests on and the first model that reached each score (`human_placement.json`).

**Reading an axis** (`analysis.reading`, `config.AXIS_READING`). A fitted ability on one axis is one term of the sum above, and the data pin the sum far better than its terms: abilities can move between axes while every predicted score stays put, and a model then leads an axis without leading on any of its benchmarks. The figures therefore show, for each test-taker and axis, its predicted score on the benchmarks the axis dominates: the mean, weighted by axis share, of their predictors, each standardised over the models. On the commonsense axis of the 2026-10-19 flagship, 12 of the 20 best models by ability are beyond rank 100 on predicted scores, and the frontier's slope doubles (0.38 to 0.76 standard deviations a year); the other three axes barely move. A placed human tier is read as the typical model at its ability on the axis, which is what its placement assumed. The readings of the four axes are closer to one another than their abilities (correlations 0.92 to 0.97). The same figures on the fitted abilities are written under `theta/` in the fit's figure folder; loadings and tables keep the abilities ([docs/model_math.md](docs/model_math.md) §9).

**The forecast** starts from the models evaluated on an axis, keeps one effort per family (the best) and one release per organization and day, and splits them into reasoning models and the others. Each regime's frontier (the running top two by release date) gets one straight line, fitted on the posterior medians and weighted by their posterior SD; the reasoning line is projected from the first reasoning release to 2030, and crossing dates read the piecewise frontier against each human tier. The full rule: [docs/plots.md](docs/plots.md).

## Reading the results

**Axes have no fixed names, so they are labelled after sampling.** Swapping two axes leaves every prediction unchanged, because the swap moves the loadings `A` and the abilities `theta` together and only their product reaches the likelihood. Each draw picks its own labels, and they are fixed afterwards by collinearity: every draw's axes are permuted so that their loading columns line up with a common reference (an axis is recognised by which benchmarks load on it), and the axes are then numbered from the strongest.

Whether the chains agree on those axes is a different question, with its own number. Each chain's mean loading columns are matched to the pooled mean over every permutation and sign (all 24 of them at K=4), and the median correlation is reported per axis. Convergence is judged on identified quantities only (`eta`, `D`, `sigma_b`), because raw per-axis r-hat on `A` and `theta` is permutation-inflated.

**An ability is trustworthy only where it was measured.** A test-taker's ability on an axis rests on benchmarks that load on that axis. Models from 2021-2023 took only easy benchmarks, so their hard-axis ability is extrapolated, and can land high with a wide interval. Figures and forecasts use a model on an axis only where its own scores cover that axis (`candidate_mask`: the axis shares of the benchmarks it was run on sum to at least 1); the fit and the diagnostics keep every row.

## Limitations

- **The K=4 posterior is multimodal and mixes slowly.** Its 50 chains (five runs of 10, seeds 44 to 48) hold three separate states, which differ by the second axis on which old common-sense and knowledge benchmarks lean (GSM8K, OpenBookQA and ARC AI2, TriviaQA). They take about 61, 18 and 20% of the time. Moving between them takes 3,500 to 5,300 steps, against 2,000 kept, so a chain often stays in one state, and the weights are poorly known. That of the third is inherited from the starting points: 15 chains start there, 7 end there and none enters it. r-hat reaches 1.26 on the predictors `eta`, and 1.51 on some abilities read axis by axis (above 1.1 for 23, 34, 33 and 1% of them on axes 1 to 4), so an ability on axes 1 to 3 is an average over these states. The published readings depend little on it: two halves of the chains give the same leading model on each axis and crossing dates within 1.1 months (4.4 on axis 4), and leaving the third state out moves those dates by 0.3 months in the median, 2.9 at most. Eight chains started in the 2026-12-02 flagship's solutions D (the published one) and A left them, with the same calibration and leave-one-out score as the others. The new noise model and the new data changed together, and which of the two removed those solutions is not known. Two chains explored other solutions, whose weight is unknown: chain 31 spent most of its draws in another region, which predicts slightly worse, and chain 24 stayed in a solution the others hardly visit, which predicts as well as theirs. New fits tune for 4,000 steps, to lose more of the starting points.
- **One chain was sampled again.** Chain 24 (seed 46) had frozen, 0.3% of its steps accepted: near a benchmark's ceiling the variance of the noise shared between effort variants was held too close to zero (`config.NOISE_MIN_4V`, 4e-4). With the bound at 4e-2, the default since 2026-12-28, it samples as well as the others from the same start (seed 64). It took its place by a rule fixed before its result, whatever solution it landed on, with its log-likelihood stored at the bound of the other 49. It moves no ability by more than 0.03 posterior standard deviation (`5_outputs/calibration_study/scripts/replace_chain.py`).
- **Choosing the chains.** The deliverables read every sound chain, not one mode: the modes file's `selected_chains` (user, 2026-12-27), all 50 since chain 24 was sampled again. Up to the 2026-12-02 data the modes were separate, and the comparison by integrated leave-one-out (`4_diagnostics/integrated_loo.py`, after Vehtari et al. 2016) chose among them, each time the solution with the named axes (on the 2026-12-02 data D, ahead of B by 30.2 ± 13.3 nats and of A by 32.2 ± 8.5 on the scores it estimates reliably, a lead that came in part from its 29 chains: 17 ± 15 and 23 ± 11 with as many chains on both sides). The family read now is another solution, so abilities on axes 2 and 3 do not compare with the earlier flagships' axis by axis.
- **Few human scores per axis.** The tiers rest on the scores of the benchmarks that measure each axis: 26 on axis 1, 6 on axis 2 (The Agent Company, METR Time Horizons, Cybench, EBR-bench, FrontierMath Erdos), 7 on axis 3 (GeoBench, SpireClimb, VPCT, BlueprintBench 2, Furniture Assembly, Cybench) and 9 on axis 4. Where a tier has several scores they can disagree beyond what any one ability explains (the Skilled Generalist at 0.40 on MATH Level 5 but 0.97 on GSM8K; the Domain Expert above every model on LAB-Bench LitQA2 and below most on WMDP; the Committee of Domain Experts at 0.75 on Cybench, which its place on axis 3 predicts near 1), and a crossing date read on the trend can differ from the date the frontier first reached a score on the benchmark itself.
- **The unordered canonical index splits.** Without the human tier order (a sensitivity fit), some chains settle in a second mode where MMLU, ARC (AI2) and GSM8K go flat and the Average Human rises above most tiers. The ordered index every analysis reads converges.
- **Data.** We need more of it and of better quality, especially for the human baselines. The 6% fill rate is what forced the extra assumptions above.
- **Benchmark-level scores.** We fit those rather than item-level answers, so the MIRT assumptions are not fully respected. The Rosetta Stone paper and the ECI have the same problem.
- **Calibration.** On every score, the predictive intervals come out slightly wider than the data requires (leave-one-out PIT variance 0.080 at K=4 against 0.083 for a calibrated model, 0.078 for the 2026-12-02 flagship; 50% intervals cover 52.7% of the scores, 90% intervals 90.1%). The canonical K=1 index is close to calibrated (0.082; 50.8% and 89.5%), but for a slight excess of scores far below what is expected (5.8% of them in the lowest 5%). Each score is judged without it: its release's level is redrawn without that score and the other parameters are reweighted (`2_model/multiaxis_eci/integrated_pit.py`, since 2026-12-22). Reweighting the full posterior by PSIS alone, as before, corrects too little for the scores that weigh on their model's ability and read 0.075. Every score enters, the 1% whose Pareto k still exceeds 0.7 included, but for the exact 0s and 1s (91 at K=4, 69 at K=1), whose rank is not defined.

## Resources

- Epoch Capabilities Index: <https://epoch.ai/eci>
- Rosetta Stone paper: <https://arxiv.org/abs/2512.00193>
- Alexander Barry's Bayesian ECI, which this rebuild follows: [Kicking the tires of the Epoch Capabilities Index](https://abstatisticalconsulting.substack.com/p/kicking-the-tires-of-the-epoch-capabilities-741)
- Epoch on benchmark scores carrying more than one dimension: [Benchmark Scores = General Capability + Claudiness](https://epoch.ai/gradient-updates/benchmark-scores-general-capability-claudiness)
- Epoch on the jump that came with reasoning models: [Have AI Capabilities Accelerated?](https://epoch.ai/publications/have-ai-capabilities-accelerated) (Denain and Barry, 2026)

## Authors

This project is co-authored by:

- [Yassine Essifi](https://github.com/linkofrivia), former Research Resident, GPAI Lab
- [Jérémy Andréoletti](https://github.com/Jeremy-Andreoletti), Head of Research, GPAI Lab

## License

CC-BY-4.0 ([LICENSE](LICENSE)) over the code, the analysis layer, `1_curated/` and `5_outputs/`.

The upstream benchmark scores carry their own terms. Epoch AI is CC-BY and requires attribution, RAND is cited under RR-A3797-1, and Scale SEAL has no open license. What to credit when republishing: [NOTICE.md](NOTICE.md).

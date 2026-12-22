# Sync audit, data generation 20261215

Reference: 0_input/ at `ea4188e`. Produced by `1_curated/0_audit_sync.py`; the procedure is `.claude/skills/data-refresh/SKILL.md`.

| level | findings |
|---|---|
| BLOCK | 0 |
| DECIDE | 2 |
| CHECK | 21 |
| INFO | 5 |

## DECIDE

**new benchmark**
- `ProofBench v1.0`: enters the canonical index (not in excluded_benchmarks.txt): confirm it is neither built to be easy for humans nor mainly visual (the 2026-09-29 rule)
- `ProofBench v1.1`: enters the canonical index (not in excluded_benchmarks.txt): confirm it is neither built to be easy for humans nor mainly visual (the 2026-09-29 rule)


## CHECK

**provenance**
- `012a6d5ce`: the synced pipeline commit is on no remote branch: merge and push the pipeline branch before the refit reaches main, or 0_input names a commit nobody else can check out

**benchmark removed**
- `CL-bench`: in the previous generation, not in this one: a retirement or a rename upstream? (a rename needs every curated table renamed too)
- `ProofBench`: in the previous generation, not in this one: a retirement or a rename upstream? (a rename needs every curated table renamed too)

**new benchmark**
- `ProofBench v1.0`: close to existing ['ProofBench']: a duplicate series, a split or a new version of one of them? (pooling, versions and retirements are decisions)
- `ProofBench v1.1`: floor 0 but the weakest tenth scores above 0.15: is there a chance level (multiple choice)?
- `ProofBench v1.1`: close to existing ['ProofBench']: a duplicate series, a split or a new version of one of them? (pooling, versions and retirements are decisions)

**score revised**
- `METR Time Horizons / gpt-4-turbo-2024-04-09`: 0.367 -> 0.272: an upstream revision (source page, METR/AISI update) or an identity change?
- `METR Time Horizons / gpt-4-0314`: 0.361 -> 0.293: an upstream revision (source page, METR/AISI update) or an identity change?
- `METR Time Horizons / gpt-4o-2024-05-13`: 0.408 -> 0.338: an upstream revision (source page, METR/AISI update) or an identity change?
- `SimpleQA Verified / Qwen3-235B-A22B-Thinking-2507`: 0.537 -> 0.404: an upstream revision (source page, METR/AISI update) or an identity change?
- `WMDP Chemistry / claude-haiku-5-5_none`: 0.630 -> 0.700: an upstream revision (source page, METR/AISI update) or an identity change?
- `GPQA Diamond / grok-3`: 0.676 -> 0.758: an upstream revision (source page, METR/AISI update) or an identity change?

**scores dropped**
- `179`: scores of models still present are gone: ProofBench (85), SimpleQA Verified (53), CL-bench (21), METR Time Horizons (9), FrontierCode (8), CL-bench Life (1), Remote Labor Index (1), The Agent Company (1)

**openness to re-check**
- `mistral-large-4-0`: API public preview on 2026-10-06; the weights (mistralai/Mistral-Large-4-1T-A52B, private on 2026-10-20) are public on Hugging Face on 2026-11-18 and Epoch dates the open release 2026-10-29, inside the 30-day window that closed on 2026-11-05. Re-checked 2026-11-18: open
- `muse-ember-1.0`: Meta AI, released 2026-11-09; Epoch: API access, no weights announced on 2026-11-18; 30-day window closed 2026-12-09. Re-checked 2026-12-17: proprietary, API only (VentureBeat on Muse Ember 1.1, 2026-12-09: no downloadable weights or open license for the Ember line; Meta's open Muse models are Glimmer 30B and Spark Open), closed
- `muse-ember-1.0_max`: same release as muse-ember-1.0: re-checked 2026-12-17, closed
- `doubao-seed-evolving_high`: ByteDance, released 2026-11-02; Epoch: API access, no weights announced on 2026-11-18; 30-day window closed 2026-12-02. Re-checked 2026-12-03: no ByteDance weights of that name on Hugging Face, closed
- `glm-5.4_max`: Zhipu (Z.ai), released 2026-11-23, API first; Epoch: API access. Zhipu plans to open the weights after safety hardening, no date; none on Z.ai's Hugging Face organization on 2026-12-02 (GLM-5.3's came 14 days after its API). Inside its 30-day window (closes 2026-12-23): re-check
- `glm-5.4_high`: same release as glm-5.4_max: re-check after 2026-12-23
- `glm-5.4_low`: same release as glm-5.4_max: re-check after 2026-12-23
- `muse-ember-1.1_max`: Meta AI, released 2026-12-08; Epoch: API access; VentureBeat (2026-12-09) calls it a proprietary model with no downloadable weights, as Ember 1.0. Inside its 30-day window (closes 2027-01-07): re-check


## INFO

**provenance**
- `20261215`: pipeline commit 012a6d5ce, run 20261215

**new benchmark**
- `ProofBench v1.0`: 35 test-takers, category Mathematics, floor 0.0, ceiling 1.0, access semi_private, scores 0.000-0.690
- `ProofBench v1.1`: 50 test-takers, category Mathematics, floor 0.0, ceiling 1.0, access semi_private, scores 0.000-1.000

**new models**
- `2`: gemini-3.1-flash-live-preview_minimal, gemini-3.1-flash-live-preview_thinking

**scores**
- `6212`: -82 (model, benchmark) cells; 6110 carried over, 6 revised by more than 0.05

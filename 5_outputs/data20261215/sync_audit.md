# Sync audit, data generation 20261215

Reference: 0_input/ at `HEAD`. Produced by `1_curated/0_audit_sync.py`; the procedure is `.claude/skills/data-refresh/SKILL.md`.

| level | findings |
|---|---|
| BLOCK | 0 |
| DECIDE | 2 |
| CHECK | 13 |
| INFO | 2 |

## DECIDE

**human baseline**
- `Chess Puzzles / Domain Expert`: new baseline 0.6666666666666666 on an existing benchmark: accept? (comparable conditions, not 1.0 by construction)

**human placement**
- `1 benchmarks`: human scores not yet judged against the axis they measure (mirt_lineageprior_lineagebm), kept until judged: Chess Puzzles (Fluid Intelligence & Scientific Reasoning)


## CHECK

**score revised**
- `HellaSwag / gpt2-xl`: 0.400 -> 0.514: an upstream revision (source page, METR/AISI update) or an identity change?
- `HellaSwag / opt-1.3b`: 0.415 -> 0.545: an upstream revision (source page, METR/AISI update) or an identity change?
- `HellaSwag / gpt-neo-2.7B`: 0.427 -> 0.562: an upstream revision (source page, METR/AISI update) or an identity change?
- `GSM8K / text-davinci-003`: 0.782 -> 0.571: an upstream revision (source page, METR/AISI update) or an identity change?
- `HellaSwag / phi-1_5`: 0.476 -> 0.638: an upstream revision (source page, METR/AISI update) or an identity change?
- `GSM8K / gpt-3.5-turbo-0613`: 0.578 -> 0.782: an upstream revision (source page, METR/AISI update) or an identity change?
- `HellaSwag / vicuna-13b-v1.1`: 0.578 -> 0.801: an upstream revision (source page, METR/AISI update) or an identity change?

**scores dropped**
- `16`: scores of models still present are gone: OpenBookQA (14), CritPt v2 (1), MMLU (1)

**openness to re-check**
- `mistral-large-4-0`: API public preview on 2026-10-06; the weights (mistralai/Mistral-Large-4-1T-A52B, private on 2026-10-20) are public on Hugging Face on 2026-11-18 and Epoch dates the open release 2026-10-29, inside the 30-day window that closed on 2026-11-05. Re-checked 2026-11-18: open
- `muse-ember-1.0`: Meta AI, released 2026-11-09; Epoch: API access, no weights announced on 2026-11-18; 30-day window closed 2026-12-09. Re-checked 2026-12-17: proprietary, API only (VentureBeat on Muse Ember 1.1, 2026-12-09: no downloadable weights or open license for the Ember line; Meta's open Muse models are Glimmer 30B and Spark Open), closed
- `muse-ember-1.0_max`: same release as muse-ember-1.0: re-checked 2026-12-17, closed
- `doubao-seed-evolving_high`: ByteDance, released 2026-11-02; Epoch: API access, no weights announced on 2026-11-18; 30-day window closed 2026-12-02. Re-checked 2026-12-03: no ByteDance weights of that name on Hugging Face, closed
- `muse-ember-1.1_max`: Meta AI, released 2026-12-08; Epoch: API access; VentureBeat (2026-12-09) calls it a proprietary model with no downloadable weights, as Ember 1.0. Inside its 30-day window (closes 2027-01-07): re-check


## INFO

**provenance**
- `20261215`: pipeline commit 1d0e5fa5c, run 20261215

**scores**
- `6187`: -14 (model, benchmark) cells; 6184 carried over, 7 revised by more than 0.05

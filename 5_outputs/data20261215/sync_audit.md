# Sync audit, data generation 20261215

Reference: 0_input/ at `HEAD`. Produced by `1_curated/0_audit_sync.py`; the procedure is `.claude/skills/data-refresh/SKILL.md`.

| level | findings |
|---|---|
| BLOCK | 0 |
| DECIDE | 2 |
| CHECK | 23 |
| INFO | 5 |

## DECIDE

**new benchmark**
- `Chess Puzzles`: enters the canonical index (not in excluded_benchmarks.txt): confirm it is neither built to be easy for humans nor mainly visual (the 2026-09-29 rule)
- `CritPt v2`: enters the canonical index (not in excluded_benchmarks.txt): confirm it is neither built to be easy for humans nor mainly visual (the 2026-09-29 rule)


## CHECK

**provenance**
- `c01893537`: the synced pipeline commit is on no remote branch: merge and push the pipeline branch before the refit reaches main, or 0_input names a commit nobody else can check out

**benchmark removed**
- `CritPt`: in the previous generation, not in this one: a retirement or a rename upstream? (a rename needs every curated table renamed too)
- `OSWorld`: in the previous generation, not in this one: a retirement or a rename upstream? (a rename needs every curated table renamed too)
- `OSWorld 2.0`: in the previous generation, not in this one: a retirement or a rename upstream? (a rename needs every curated table renamed too)

**new benchmark**
- `CritPt v2`: floor 0 but the weakest tenth scores above 0.17: is there a chance level (multiple choice)?
- `CritPt v2`: close to existing ['CritPt']: a duplicate series, a split or a new version of one of them? (pooling, versions and retirements are decisions)

**frontier jump**
- `FrontierMath Erdos`: best score 0.103 -> 0.309 (gpt-6.3-astra_max 0.309, gpt-6.2-sol_max 0.118, gpt-6.2-astra_max 0.103): same metric and harness as before? genuine new frontier models?

**lineage**
- `Ergo`: left out of every chain (9 scores): right?
- `flint`: left out of every chain (4 scores): right?
- `flint-int4-gguf`: left out of every chain (4 scores): right?
- `hy4-fp8-modal_high`: left out of every chain (8 scores): right?
- `muse-ember-1.1_max`: left out of every chain (7 scores): right?

**alias**
- `claude-opus-4-5@2025-11-01`: same name as existing ['claude-opus-4-5-20251101'] up to case and punctuation: one release under two spellings? (an alias in the pipeline)

**scores dropped**
- `271`: scores of models still present are gone: CritPt (241), OSWorld 2.0 (14), OSWorld (12), EBR-bench (2), SimpleQA Verified (1), Furniture Assembly (1)

**human baseline**
- `OSWorld / Skilled Generalist`: baseline 0.724 removed upstream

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
- `20261215`: pipeline commit c01893537, run 20261215

**new benchmark**
- `Chess Puzzles`: 175 test-takers, category General Reasoning, floor 0.0496, ceiling nan, access private, scores 0.000-0.850
- `CritPt v2`: 144 test-takers, category Domain Specific Questions, floor 0.0, ceiling nan, access semi_private, scores 0.026-0.863

**new models**
- `23`: Ergo, Qwen4-35B-A3B_high, Qwen4-35B-A3B_low, Qwen4-35B-A3B_none, Qwen4-35B-A3B_xhigh, claude-haiku-4-5-20251001_59K, claude-opus-4-5-20251101_59K, claude-opus-4-5-20251101_60K, flint, flint-int4-gguf, glm-5.4_high, glm-5.4_low, glm-5.4_max, gpt-6.3-astra, gpt-6.3-astra_high, gpt-6.3-astra_low, gpt-6.3-astra_max, gpt-6.3-astra_medium, gpt-6.3-astra_xhigh, hy4-fp8-modal_high, muse-ember-1.0_xhigh, muse-ember-1.1_max, muse-wonder-1.0_high

**scores**
- `6294`: +91 (model, benchmark) cells; 5906 carried over, 0 revised by more than 0.05

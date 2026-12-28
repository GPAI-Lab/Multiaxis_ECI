# Sync audit, data generation 20261215

Reference: 0_input/ at `HEAD`. Produced by `1_curated/0_audit_sync.py`; the procedure is `.claude/skills/data-refresh/SKILL.md`.

| level | findings |
|---|---|
| BLOCK | 0 |
| DECIDE | 0 |
| CHECK | 10 |
| INFO | 2 |

## CHECK

**provenance**
- `b93d12572`: the synced pipeline commit is on no remote branch: merge and push the pipeline branch before the refit reaches main, or 0_input names a commit nobody else can check out

**scores dropped**
- `3`: scores of models still present are gone: GPQA Diamond Chemistry (1), GPQA Main Chemistry (1), MMLU Pro Chemistry (1)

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
- `20261215`: pipeline commit b93d12572, run 20261215

**scores**
- `6201`: -3 (model, benchmark) cells; 6201 carried over, 0 revised by more than 0.05

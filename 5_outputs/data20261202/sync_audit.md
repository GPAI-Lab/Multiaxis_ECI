# Sync audit, data generation 20261202

Reference: 0_input/ at `HEAD`. Produced by `1_curated/0_audit_sync.py`; the procedure is `.claude/skills/data-refresh/SKILL.md`.

| level | findings |
|---|---|
| BLOCK | 0 |
| DECIDE | 7 |
| CHECK | 8 |
| INFO | 3 |

## DECIDE

**lineage**
- `gemini-4-neon`: founds a new chain `gemini-neon` (node neon 4): a new line, or a node of an existing one?
- `gemini-4-neon_high`: founds a new chain `gemini-neon` (node neon 4): a new line, or a node of an existing one?
- `gemini-4-neon_low`: founds a new chain `gemini-neon` (node neon 4): a new line, or a node of an existing one?
- `gemini-4-neon_medium`: founds a new chain `gemini-neon` (node neon 4): a new line, or a node of an existing one?
- `gemini-4-neon_xhigh`: founds a new chain `gemini-neon` (node neon 4): a new line, or a node of an existing one?
- `inkling-2-mini`: founds a new chain `inkling-mini` (node Inkling 2 Mini): a new line, or a node of an existing one?
- `inkling-2-mini_xhigh`: founds a new chain `inkling-mini` (node Inkling 2 Mini): a new line, or a node of an existing one?


## CHECK

**provenance**
- `f9db37fd0`: the synced pipeline commit is on no remote branch: merge and push the pipeline branch before the refit reaches main, or 0_input names a commit nobody else can check out

**frontier jump**
- `LAB-Bench Cloning`: best score 0.682 -> 0.879 (claude-sonnet-5-5_high 0.879, claude-opus-4-8_none 0.682, claude-sonnet-4-6_none 0.636): same metric and harness as before? genuine new frontier models?

**lineage**
- `seed-1.8_high`: left out of every chain (3 scores): right?

**scores dropped**
- `32`: scores of models still present are gone: HLE Diamond (18), MultiChallenge (7), EnigmaEval (1), MultiNRC (1), TutorBench (1), Visual Task Assessment (VISTA) (1), MCP Atlas (1), SWE-Bench Pro V2 (1), MirrorCode (1)

**openness to re-check**
- `mistral-large-4-0`: API public preview on 2026-10-06; the weights (mistralai/Mistral-Large-4-1T-A52B, private on 2026-10-20) are public on Hugging Face on 2026-11-18 and Epoch dates the open release 2026-10-29, inside the 30-day window that closed on 2026-11-05. Re-checked 2026-11-18: open
- `muse-ember-1.0`: Meta AI, released 2026-11-09; Epoch: API access, no weights announced on 2026-11-18. Inside its 30-day window (closes 2026-12-09): re-check
- `muse-ember-1.0_max`: same release as muse-ember-1.0: re-check after 2026-12-09
- `doubao-seed-evolving_high`: ByteDance, released 2026-11-02; Epoch: API access, no weights announced on 2026-11-18; 30-day window closed 2026-12-02. Re-checked 2026-12-03: no ByteDance weights of that name on Hugging Face, closed


## INFO

**provenance**
- `20261202`: pipeline commit f9db37fd0, run 20261202

**new models**
- `29`: MiniMax-M3.1-Flash, gemini-4-hydrogen_low, gemini-4-hydrogen_medium, gemini-4-hydrogen_xhigh, gemini-4-neon, gemini-4-neon_high, gemini-4-neon_low, gemini-4-neon_medium, gemini-4-neon_xhigh, glm-5.3-flash, gpt-5.1-instant, gpt-6.2-astra, gpt-6.2-astra_high, gpt-6.2-astra_low, gpt-6.2-astra_medium, gpt-6.2-astra_xhigh, gpt-6.2-sol, gpt-6.2-sol_high, gpt-6.2-sol_low, gpt-6.2-sol_max, gpt-6.2-sol_medium, gpt-6.2-sol_xhigh, inkling-2-mini, inkling-2-mini_xhigh, nemotron-3.5-super-vl, qwen3.8-2.4t-a95b, qwen4-max, qwen4-max_xhigh, seed-1.8_high

**scores**
- `6203`: +228 (model, benchmark) cells; 5942 carried over, 0 revised by more than 0.05

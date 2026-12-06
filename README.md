# Layer 2 (whole-batch paired test) + Layer 3 (bisection)

Layer 1 removes duplicates. Layer 2 then decides whether a whole batch can go into the library:

1. Run the agent with the current library **L** on the 48 valid_seen tasks (cached).
2. Run the agent with **L + batch** on the same 48 tasks (same game files, temperature 0).
3. Pair the results per task:
   - **fixed**: the task fails with L and succeeds with L + batch.
   - **broken**: the task succeeds with L and fails with L + batch.
4. **Admit the batch** if `fixed >= broken` and `broken <= noise`.

`noise` comes from an A/A test. The starting library is run twice and we count how many tasks flip in one direction (the larger of the two directions, with a minimum of 1). DeepSeek V3.2 can still give different answers at temperature 0, so a batch that breaks no more tasks than a plain rerun is treated as harmless.

If a batch is rejected, Layer 3 (bisection) calls the same `gate.test(library, half)`. The baseline is cached, so testing each half costs only 48 episodes.

## Files

| file | what it does |
|---|---|
| `layer3/bisection.py` | Layer 3: splits a rejected batch in half again and again until it finds the harmful skills |
| `layer2/paired_test.py` | Core code: `PairedEvaluator` (runs and caches a library), `compare` (fixed/broken, bootstrap CI, McNemar p, per-type breakdown), `calibrate_noise`, `admission_rule`, `AdmissionGate` |
| `layer2/agent.py` | ReAct agent on ALFWorld with DeepSeek V3.2. Skills go in the system prompt; thinking is off, temperature 0, and the step budget is 30. Every prompt and response is logged |
| `layer2/tasks.py` | Picks the 48 valid_seen tasks (8 per type, fixed seed) |
| `layer2/cache.py` | Append-only episode cache (`episodes.jsonl`), so a crash or rerun costs nothing extra |
| `layer2/simulate.py` | Fake agent for testing the pipeline with no API cost |
| `layer2/run_layer2.py` | Command-line entry point |
| `examples/candidates_example.jsonl` | 20 example skills in 4 batches, including 6 harmful variants |

## Run

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python alfworld openai numpy pytest pyyaml
.venv/bin/alfworld-download                  # sets up ~/.cache/alfworld (2.2 GB; or set $ALFWORLD_DATA)
# API key: put it in .env (gitignored), e.g.  OPENROUTER_API_KEY=sk-or-...  or  DEEPSEEK_API_KEY=sk-...
# run_layer2 loads .env automatically. Presets (layer2/agent.py, see NOTES.md):
#   --provider openrouter [--pin-provider baidu/fp8]   deepseek/deepseek-v3.2, reasoning off (default)
#   --provider deepseek                                 DeepSeek's own API: deepseek-flash (V4.1), thinking off

# 1) pick the admission tasks once and commit this file so the whole team uses the same 48
python -m layer2.tasks --split valid_seen --per-type 8 --seed 0 --out splits/valid_seen_48.json

# 2) check the whole pipeline with the fake agent (free)
python -m layer2.run_layer2 --simulate --candidates examples/candidates_example.jsonl --out results/sim

# 3) pilot: a few real episodes first (as the milestone says), e.g. --noise-threshold 1 to skip A/A
# 4) real run on the Layer 1 output, with Layer 3 turned on
python -m layer2.run_layer2 --tasks splits/valid_seen_48.json \
    --candidates <layer1_output>.jsonl --out results/layer2 --aa-repeats 3 --workers 8 --bisect
```

Candidate skills (spec §5) are built from the no-skill train run:

```bash
python -m layer2.run_library --tasks splits/train_120.json --out results/E0_train --cache results/episodes.jsonl \
    --provider openrouter --pin-provider baidu/fp8 --workers 12
python -m skillgen.build generate --train-run results/E0_train --out data --provider openrouter --pin-provider baidu/fp8
# fill data/annotations/paraphrase_check.csv and harmful_check.csv (yes/no), then
python -m skillgen.build apply-checks --out data     # writes data/skills/stageC_candidates.jsonl
```

Input format (one JSON object per line; `batch` is required):
`{"id": "heat_01", "text": "When: ... Steps: 1. ...", "batch": 0, "kind": "natural|paraphrase|harmful", "task_type": "heat"}`.
The gate never reads `kind` or `task_type`. They are only used in the summary to check whether the 6 controlled harmful variants were caught.

Outputs in `--out`:
- `summary.md`: one row per batch (success rates, Δ with 95% paired-bootstrap CI, fixed, broken, McNemar p, decision), harmful variants caught, and per-type fixed/broken counts.
- `decisions.jsonl`: full detail per batch, including the IDs of the fixed and broken tasks.
- `noise.json`: A/A calibration results.
- `final_library.jsonl`: the library after all batches.
- `rejected_for_layer3.jsonl` (without `--bisect`) or `rejected.jsonl` (with `--bisect`): the rejected skills.
- `layer3_trace.jsonl` (with `--bisect`): every Layer 3 sub-test.
- `episodes.jsonl` and `transcripts/`: every episode, with prompts and responses.

## Cost

Episodes = 48 × (A/A repeats + number of batches + Layer 3 tests). When a batch is admitted, its L + batch run becomes the next baseline, so nothing is run twice. With 4 batches and 2 A/A runs, Layer 2 alone is **288 episodes**. Each Layer 3 test adds 48. One harmful skill in a batch of 6 takes about 4–6 tests. In the simulated example, where 3 of the 4 batches contain harmful skills, the total was 1104 episodes, about $15 at the milestone's per-episode token estimate. With real data, run the pilot first and check how many batches get rejected. At the milestone's estimate of about 60k input and 2k output tokens per episode, 288 episodes is about 17M input tokens, or roughly $4–5 on OpenRouter.

## Layer 3: bisection (`--bisect`)

It runs only when Layer 2 rejects a whole batch. The default (`--bisect-mode spec`, `layer3/screen.py`) follows the implementation spec §7.3 (`screen_batch`):

1. **Every** sub-test is a paired test against the same reference library `L_ref` (the library before this round), with the same rule as Layer 2.
2. A rejected subset is split at `mid = len // 2` (9 skills → 4 + 5). An accepted subset is kept whole. A single skill that is rejected is a culprit.
3. **Combined check:** the union of the accepted pieces is tested once more against `L_ref`. If it fails, an *interaction* event is logged and the accepted pieces are merged greedily (largest first, then higher net, then batch position); a piece is added only if the merged set still passes.
4. The new library is `L_ref + admitted` (batch order). That run is already cached, so it is next round's baseline for free.

Subsets are identified by their skill ids, so nothing is tested twice. On the spec's oracle (§7.3 table) this reproduces all four rows; for a batch of 8 with 3 harmful skills it tests 10–14 subsets (mean 12.9), for 9 with 3 harmful 10–16 (mean 13.9), including the Layer 2 root test.

Outputs: `layer3_trace.jsonl` has one line per sub-test (phase `bisect` / `combined` / `merge`, depth, path, repaired/regressed, new episodes). `layer3_batches.jsonl` has one line per rejected batch (subsets tested, max depth, culprits, interaction event, episodes). `summary.md` gets both tables. `rejected.jsonl` lists the skills that were finally rejected.

`--bisect-mode sequential` runs the earlier `Bisector` (`layer3/bisection.py`): the right half is tested on top of the admitted left half, `mid = ceil(len / 2)`, no combined check. `--max-bisect-tests N` applies to this mode only.

A different Layer 3 can be plugged in with `--on-reject module:function`. The function receives `(gate, library, batch, decision)` and returns the skills to admit.

## Noise threshold, shared cache, budget

- `--noise-rule spec` (default): `k = max(1, ceil(f / 2))`, where `f` is the number of tasks whose outcome differs between A/A runs 0 and 1 (spec §7.2). `--noise-rule one-direction` keeps the earlier rule (largest one-direction flip count). `noise.json` records both.
- `--cache PATH` lets several strategies share one episode cache, e.g. S2 (no `--bisect`) and S3 (`--bisect`) reuse the A/A runs and every common paired test.
- `--budget-usd X` stops before any library run that could push the cumulative cost (everything in the cache file, from token usage × `--price-in/--price-out` per Mtok) over X; `--max-episodes N` caps new episodes in one invocation. When a cap is hit the run exits with code 2 and writes no partial results; rerunning the same command resumes from the cache.

## Things to know

- **Blind spot of the rule.** A harmful skill that breaks only `noise` tasks can pass if another skill in the same batch fixes the same number. The simulation showed this happening. `--per-type-max-broken 1` adds a guard: since a wrong-step variant usually breaks one task type, the batch is also rejected if any single type has more than one broken task. It is off by default so the rule matches the method figure. Running both versions could be an ablation.
- **Power.** With 48 tasks, the McNemar p-value is rarely below 0.05. That is why the decision uses fixed/broken counts and does not use a significance test. The p-value and CI are reported for the write-up only.
- **Crashed episodes** (API errors) are retried twice. After that the task is dropped from that comparison and listed in `dropped`.
- If your teammates already have an agent harness, wrap it in a class with `executor = "process"` and `run(task, skills, repeat) -> EpisodeResult`, and pass it to `PairedEvaluator`. Nothing else needs to change. The ALFWorld env code in `agent.py` follows `alfworld`'s own `AlfredTWEnv` setup, but I couldn't install ALFWorld here, so run the pilot before the full run.

Tests: `python -m pytest -q` (46 tests: the fake agent, the paired logic, cache reuse, both bisection modes, the spec's unit tests 4 and 5 for Layer 3, the shared cache, the budget guard, and the ReAct loop against a mocked env and LLM).

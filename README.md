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
pip install alfworld[full] openai numpy      # alfworld also installs textworld
alfworld-download                            # sets up ~/.cache/alfworld (or set $ALFWORLD_DATA)
export OPENROUTER_API_KEY=...                # or DEEPSEEK_API_KEY + --base-url https://api.deepseek.com --model deepseek-chat

# 1) pick the admission tasks once and commit this file so the whole team uses the same 48
python -m layer2.tasks --split valid_seen --per-type 8 --seed 0 --out splits/valid_seen_48.json

# 2) check the whole pipeline with the fake agent (free)
python -m layer2.run_layer2 --simulate --candidates examples/candidates_example.jsonl --out results/sim

# 3) pilot: a few real episodes first (as the milestone says), e.g. --noise-threshold 1 to skip A/A
# 4) real run on the Layer 1 output, with Layer 3 turned on
python -m layer2.run_layer2 --tasks splits/valid_seen_48.json \
    --candidates <layer1_output>.jsonl --out results/layer2 --aa-repeats 3 --workers 8 --bisect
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

It runs only when Layer 2 rejects a whole batch:

1. Split the batch into a left half and a right half.
2. Test the left half against the current library, using the same paired test and rule as Layer 2. If it passes, it goes into the library.
3. Test the right half against the library as it is now, which includes the left half if that was admitted.
4. A half that fails is split again. A single skill that fails is rejected.

So only the harmful skills are rejected, and the good skills in the same batch are kept.

Outputs: `layer3_trace.jsonl` has one line per sub-test. `summary.md` gets a Layer 3 table, where the path `LR` means "the right half of the left half". `rejected.jsonl` lists the skills that were finally rejected.

`--max-bisect-tests N` limits the tests per rejected batch. When the limit is hit, any group not yet resolved is rejected as a whole.

A different Layer 3 can be plugged in with `--on-reject module:function`. The function receives `(gate, library, batch, decision)` and returns the skills to admit.

## Things to know

- **Blind spot of the rule.** A harmful skill that breaks only `noise` tasks can pass if another skill in the same batch fixes the same number. The simulation showed this happening. `--per-type-max-broken 1` adds a guard: since a wrong-step variant usually breaks one task type, the batch is also rejected if any single type has more than one broken task. It is off by default so the rule matches the method figure. Running both versions could be an ablation.
- **Power.** With 48 tasks, the McNemar p-value is rarely below 0.05. That is why the decision uses fixed/broken counts and does not use a significance test. The p-value and CI are reported for the write-up only.
- **Crashed episodes** (API errors) are retried twice. After that the task is dropped from that comparison and listed in `dropped`.
- If your teammates already have an agent harness, wrap it in a class with `executor = "process"` and `run(task, skills, repeat) -> EpisodeResult`, and pass it to `PairedEvaluator`. Nothing else needs to change. The ALFWorld env code in `agent.py` follows `alfworld`'s own `AlfredTWEnv` setup, but I couldn't install ALFWorld here, so run the pilot before the full run.

Tests: `python -m pytest -q` (17 tests: the fake agent, the paired logic, cache reuse, bisection, the Layer 3 hook, and the ReAct loop against a mocked env and LLM).

# Skill-Gate: Curating Skills for LLM Agents

CSE 592 course project (University of Michigan, Fall 2026): Chengxuan Chen, Jiahui Dang, Yiming Luo.

LLM agents reuse natural-language skills (`When: <condition> Steps: 1. … 2. …`) placed in their system prompt. A new skill can repeat existing advice, contain a wrong step, or apply too broadly, and the same instruction can help some tasks while breaking others. **Skill-Gate** tests skills *before* they enter the library. The agent stays frozen.

- **Batch test.** Run the agent with library `L` and with `L + B` (B is a batch of candidate skills) on the same 48 validation tasks. Count **repaired** tasks `F` (fail → success) and **regressed** tasks `R` (success → fail). Admit the whole batch iff **`F ≥ R` and `R ≤ k`**, where `k` comes from an A/A noise test.
- **Bisection.** If the batch test rejects a batch, split it recursively, test every piece against the same reference library, keep the pieces that pass, and check the kept pieces together before admitting them.

We evaluate on ALFWorld with a DeepSeek V3.2 ReAct agent. **Skill deduplication** (sentence-embedding matching, the focus of the milestone report) **is not part of this study**. It is not in this repository and was not applied in these runs, as pre-registered in [`configs/preregistration.yaml`](configs/preregistration.yaml).

## Results

Each final library was run once on the 134 unseen test tasks (`valid_unseen`). Δ is measured against no skills, with a 95% paired-bootstrap CI over tasks. Source: [`results/stageD/report.md`](results/stageD/report.md) (also [`report.csv`](results/stageD/report.csv)).

| method | skills | harmful variants kept | test SR | Δ vs no skills [95% CI] | repaired / regressed | val paired tests |
|---|---|---|---|---|---|---|
| vanilla: no skills | 0 | 0/6 | 79.9% | — | — | 0 |
| S0: admit all | 34 | 6/6 | 82.8% | +3.0 [−3.0, +9.0] | 11 / 7 | 0 |
| S2: batch test only | 16 | 3/6 | 85.1% | +5.2 [−0.7, +11.9] | 13 / 6 | 4 |
| **S3: Skill-Gate (batch test + bisection)** | 18 | 3/6 | **86.6%** | **+6.7 [+0.7, +13.4]** | 14 / 5 | 36 |
| R0: random pruning to 18 (seed 0) | 18 | 2/6 | 85.8% | +6.0 [+0.0, +11.9] | 13 / 5 | 0 |
| R1: random pruning to 18 (seed 1) | 18 | 3/6 | 83.6% | +3.7 [−2.2, +10.4] | 12 / 7 | 0 |

What the numbers say. Details are in [`NOTES.md`](NOTES.md) and [`results/stageC_report.md`](results/stageC_report.md).

- Only S3's CI excludes 0. The differences between methods are 1–5 tasks, and every head-to-head CI includes 0. S3 vs R0 is +0.7 [−3.0, +4.5], so **an advantage over size-matched random pruning is not established**. The poster's "random pruning" bar is R1.
- Both gates kept the same 3 of the 6 harmful variants. All three are in batch B2, which passed with +4 / −0; 3 of those 4 repaired tasks were `pick_two` tasks, the type behind all 4 A/A flips.
- Bisection recovered 2 skills from rejected batches. That cost 36 validation paired tests, against 4 for the batch test alone and 34 for testing each skill on its own.
- Even at temperature 0, two runs of the same empty library flip 4 of 48 validation tasks (`f = 4`, so `k = 2`).
- Total spend: $7.83 on OpenRouter for 2,803 episodes, with 0 infrastructure failures.

## Where the key parts are implemented

**About the folder names.** The code folders are named `layer2/` (batch test) and `layer3/` (bisection) after an earlier three-stage design whose first stage, deduplication, was dropped. The same numbering appears in module paths (`python -m layer2.run_layer2`), output files (`layer3_trace.jsonl`), and the poster.

The links point to line numbers in the current commit. Function names are also given, so you can still grep for them if lines move. `§` references in code comments point to the team's internal implementation spec, which is not in this repository.

### Main method (Skill-Gate)

| Component | Code |
|---|---|
| Run one library on the fixed validation tasks (cached, parallel, crashed episodes retried) | [`PairedEvaluator`](layer2/paired_test.py#L56) |
| Pair the two runs per task: repaired `F`, regressed `R`, per-type counts | [`compare`](layer2/paired_test.py#L155) |
| **Admission rule** `F ≥ R and R ≤ k` (plus an optional per-type guard, off by default) | [`admission_rule`](layer2/paired_test.py#L255) |
| **Batch test**: test one batch; process the batch stream and call the bisection hook on rejected batches | [`AdmissionGate.test`](layer2/paired_test.py#L286), [`AdmissionGate.run_stream`](layer2/paired_test.py#L297) |
| A/A noise calibration and tolerance `k = max(1, ⌈f/2⌉)` | [`calibrate_noise`](layer2/paired_test.py#L201), [`spec_k`](layer2/paired_test.py#L222), [`flip_noise_f`](layer2/paired_test.py#L228) |
| **Bisection**: fixed reference `L_ref`, split at `len // 2`, keep accepted subsets; a rejected single skill is a culprit | [`screen_batch`](layer3/screen.py#L47) (recursion at [L95](layer3/screen.py#L95)) |
| Combined check of the kept pieces, with a greedy merge if they interact | [`layer3/screen.py` L108–L125](layer3/screen.py#L108-L125) |
| Bisection hook and per-batch diagnostics | [`SpecBisector`](layer3/screen.py#L132) |
| Earlier sequential variant (`--bisect-mode sequential`, not used for results) | [`Bisector`](layer3/bisection.py#L27) |
| CLI that connects noise calibration → batch test → bisection → output files | [`_run`](layer2/run_layer2.py#L287) in `layer2/run_layer2.py` |
| Frozen experiment settings (`f`, `k`, rule, agent config, val split hash) | [`configs/preregistration.yaml`](configs/preregistration.yaml) |

### Agent and environment

| Component | Code |
|---|---|
| ReAct agent on ALFWorld: a fresh env per episode, 30-turn budget, every prompt and response logged | [`AlfworldReactRunner.run`](layer2/agent.py#L237) |
| System prompt = instructions + skill library + 2 ReAct few-shot examples for the task type | [`system_prompt`](layer2/agent.py#L178), [`INSTRUCTIONS`](layer2/agent.py#L48) |
| How skills appear to the agent (numbered; no ids or kind labels) | [`format_library`](layer2/skills.py#L96) |
| Translate `put X in/on Y` → `move X to Y` (required by ALFWorld 0.4.x) | [`to_env_command`](layer2/agent.py#L43) |
| Model presets: OpenRouter `deepseek/deepseek-v3.2`, reasoning off, optional provider pin | [`PROVIDERS`](layer2/agent.py#L78), [`build_runner`](layer2/run_layer2.py#L44) |
| Few-shot examples (copied unchanged from ReAct, MIT) | [`prompts/alfworld_3prompts.json`](prompts/alfworld_3prompts.json) |
| ALFWorld task discovery and stratified splits | [`discover`](layer2/tasks.py#L44), [`stratified_sample`](layer2/tasks.py#L62) |

### Candidate skills (the controlled testbed)

34 candidates: 24 natural skills, 4 paraphrases, 3 wrong-step variants, and 3 over-general variants. The gate and the agent never see these labels.

| Component | Code |
|---|---|
| Pick up to 4 successful train trajectories per task type | [`select_trajectories`](skillgen/build.py#L40) |
| Natural-skill extraction prompt: the spec prompt plus one sentence. The verbatim spec prompt is kept at [L19](skillgen/generate.py#L19) | [`EXTRACT_PROMPT`](skillgen/generate.py#L37) |
| Paraphrases (LLM rewrite, checked by code) | [`make_paraphrase`](skillgen/generate.py#L196), [`check_paraphrase`](skillgen/generate.py#L147) |
| Wrong-step variants (one key action swapped, e.g. heat → cool) | [`make_wrong_step`](skillgen/generate.py#L209), [`WRONG_STEP_EDITS`](skillgen/generate.py#L80), [`check_wrong_step`](skillgen/generate.py#L158) |
| Over-general variants (condition replaced by "you need to handle any object in a task"; deterministic) | [`make_over_general`](skillgen/generate.py#L225), [`check_over_general`](skillgen/generate.py#L184) |
| Assign the 34 candidates to batches B1–B4 (3 harmful in B2, 3 in B4) | [`assign_batches`](skillgen/batches.py#L42) |
| Review gate: writes `stageC_candidates.jsonl` only when every check is "yes" | [`apply_checks`](skillgen/build.py#L248) |
| Parse `When:` / `Steps:` | [`parse_skill`](skillgen/parse.py#L50) |

### Baselines

| Baseline | How it is produced |
|---|---|
| **vanilla** (no skills) | `layer2.run_library` with no `--library` → [`results/stageD/vanilla/`](results/stageD/vanilla) |
| **S0** admit all | All 34 candidates in batch order: [`data/skills/stageC_candidates.jsonl`](data/skills/stageC_candidates.jsonl), the same file as [`results/stageD/libraries/S0.jsonl`](results/stageD/libraries/S0.jsonl) |
| **S2** batch test only (ablation of bisection) | `layer2.run_layer2` without `--bisect` → [`results/stageC_S2/`](results/stageC_S2) |
| **R0 / R1** random pruning to \|S3\| = 18 | No script in the repo: shuffle S0 with `random.Random(seed)`, take the first 18, keep S0 order. The [snippet below](#4-stage-d-final-libraries-on-test_134) reproduces both files byte for byte |
| External reference | GraSP's no-skill ReAct with DeepSeek V3.2 (66.4 on valid_seen). Compared in [`NOTES.md`](NOTES.md) (Stage B); not a like-for-like comparison |
| Planned but not run | S1 (deduplication before the batch test), S4/E4 (each skill tested alone against the empty library) |

### Metrics

| Metric | Code |
|---|---|
| Success rate. **Primary metric: test SR of the final library** | [`run_library.py` L54](layer2/run_library.py#L54), [`final_report.py` L87](layer3/final_report.py#L87) |
| Repaired / regressed tasks (`F` / `R`) | [`paired_test.py` L160–L161](layer2/paired_test.py#L160-L161) |
| Δ success rate with a 95% paired-bootstrap CI (B = 10,000, seed 0) | [`paired_bootstrap_ci`](layer2/paired_test.py#L144) |
| Exact McNemar p. Reported only; decisions use the counts | [`mcnemar_exact`](layer2/paired_test.py#L134) |
| Per-task-type breakdown | [`compare`](layer2/paired_test.py#L163) |
| Harmful variants kept in each library | [`final_report.py` L84](layer3/final_report.py#L84), [`layer3/report.py`](layer3/report.py) |
| Validation cost: paired tests and val episodes per strategy | [`val_cost`](layer3/final_report.py#L37) |
| Prompt tokens per call; USD cost | [`final_report.py` L82–L83](layer3/final_report.py#L82-L83), [`episode_cost`](layer2/budget.py#L27) |
| Bisection diagnostics: subsets tested, depth, culprits, interactions | [`ScreenResult`](layer3/screen.py#L31), [`SpecBisector`](layer3/screen.py#L154) |
| Head-to-head comparisons between methods | [`final_report.py` L109–L114](layer3/final_report.py#L109-L114) |

### Infrastructure

| Component | Code |
|---|---|
| Append-only episode cache keyed by (library, task, repeat): a baseline is never run twice | [`EpisodeCache`](layer2/cache.py#L29) |
| Library identity: an order-sensitive hash, salted with every agent setting | [`library_key`](layer2/skills.py#L42), [`signature`](layer2/agent.py#L159) |
| Budget and episode caps (exit code 2; rerun resumes from the cache) | [`BudgetedEvaluator`](layer2/budget.py#L41) |
| Fake agent for free end-to-end tests | [`SimulatedRunner`](layer2/simulate.py#L24) |
| Report generators | [`layer3/report.py`](layer3/report.py) (Stage C), [`layer3/final_report.py`](layer3/final_report.py) (Stage D) |

## Repository layout

```
layer2/            batch test, the agent harness, and shared infrastructure
  paired_test.py     ★ paired evaluation, metrics, noise calibration, admission rule, gate
  agent.py           ReAct agent on ALFWorld (DeepSeek V3.2 via OpenRouter)
  run_layer2.py      CLI: A/A calibration and S2/S3 admission runs
  run_library.py     CLI: run one library on one split (E0 train run, Stage D test runs)
  skills.py          Skill type, prompt rendering, cache key
  tasks.py           task discovery and split files
  cache.py, budget.py, simulate.py
layer3/            bisection and the report generators
  screen.py          ★ bisection (screen_batch; the default)
  bisection.py       earlier sequential bisector
  report.py          Stage C report (val_48)
  final_report.py    Stage D scoreboard (test_134)
skillgen/          candidate generation (natural, paraphrase, wrong_step, over_general) and batching
configs/           preregistration.yaml (frozen before Stage C)
splits/            valid_seen_48, train_120, test_134 task lists (paths relative to $ALFWORLD_DATA)
data/skills/       34 candidates, batches, generation report and LLM call logs
data/annotations/  review checklists for paraphrases, harmful variants, natural skills
prompts/           ReAct few-shot examples
examples/          small hand-written candidate file for the simulator
results/           every run (see below); results/episodes.jsonl holds all 2,803 episodes
tests/             pytest suite
NOTES.md           lab notebook: environment checks, deviations, decisions, per-stage results
```

## Experiments and where their outputs are

| Stage | What was run | Outputs |
|---|---|---|
| A. Pilot | Smoke test (4 episodes; budget cap and resume) and dry run (5 tasks, before/after the `put → move` fix) | [`results/smoke/`](results/smoke), [`results/dryrun/`](results/dryrun), `results/*.log` |
| B. A/A noise | Empty library run twice on val_48 → `f = 4`, `k = 2` | [`results/stageB_aa/aa_summary.md`](results/stageB_aa/aa_summary.md), `noise.json` |
| E0. Train run | Empty library on train_120; the source trajectories for skill extraction | [`results/E0_train/`](results/E0_train) (transcripts included) |
| Skill generation | 34 candidates in 4 batches, plus review checklists | [`data/skills/generation_report.md`](data/skills/generation_report.md), [`batches.json`](data/skills/batches.json), [`data/annotations/`](data/annotations) |
| C. Admission (val_48) | S2 (batch test only) and S3 (batch test + bisection) on the same candidate stream, with a shared cache | [`results/stageC_S2/`](results/stageC_S2), [`results/stageC_S3/`](results/stageC_S3), [`results/stageC_report.md`](results/stageC_report.md) |
| D. Test (test_134) | vanilla, S0, S2, S3, R0, R1, each run once | [`results/stageD/`](results/stageD), [`report.md`](results/stageD/report.md), [`report.csv`](results/stageD/report.csv) |
| Summary | All stages in one table (Chinese) | [`results/SUMMARY_zh.md`](results/SUMMARY_zh.md) |

Stage C and Stage D transcripts are compressed in each run's `transcripts.tar.gz`.

## Reproduce

Splits: **val_48** = valid_seen, 8 per type (seed 0), used for calibration and admission. **train_120** = train, 20 per type (seed 0), used for skill extraction. **test_134** = all of valid_unseen, used for final evaluation only. The three sets are disjoint. Test outcomes drove no decision.

### 0. Rebuild the reported tables from the committed cache (no API key, no ALFWorld)

Every episode is in `results/episodes.jsonl`, so the decisions and reports can be recomputed without calling the model. `--max-episodes 0` makes any cache miss stop the run instead of calling the API, and the cache file is left unchanged.

```bash
pip install numpy openai pyyaml pytest      # ALFWorld is not needed for this
AGENT=(--provider openrouter --pin-provider baidu/fp8 --cache results/episodes.jsonl --max-episodes 0)
python -m layer2.run_layer2 --tasks splits/valid_seen_48.json --candidates data/skills/stageC_candidates.jsonl \
    --out /tmp/replay/S2 "${AGENT[@]}"
python -m layer2.run_layer2 --tasks splits/valid_seen_48.json --candidates data/skills/stageC_candidates.jsonl \
    --out /tmp/replay/S3 --bisect "${AGENT[@]}"
python -m layer3.report --candidates data/skills/candidates.jsonl \
    --run S2=/tmp/replay/S2 --run S3=/tmp/replay/S3 --out /tmp/replay/stageC_report.md
python -m layer3.final_report --out /tmp/replay/stageD_report.md
```

Checked on 2026-12-11: the replayed `decisions.jsonl` and final libraries, `stageC_report.md`, and the Stage D `report.md`/`report.csv` are identical to the committed files. Each `summary.md` differs only in its "episodes run this invocation" count. The snippets work in bash and zsh.

### 1. Setup for live runs

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python alfworld openai numpy pytest pyyaml
.venv/bin/alfworld-download          # ~/.cache/alfworld, 2.2 GB (or set $ALFWORLD_DATA)
echo 'OPENROUTER_API_KEY=sk-or-...' > .env   # gitignored; loaded automatically
python -m layer2.run_layer2 --simulate --candidates examples/candidates_example.jsonl --out results/sim --bisect   # free pipeline check
```

Versions used: Python 3.11, alfworld 0.4.2, textworld 1.8.0. Model: OpenRouter `deepseek/deepseek-v3.2` (snapshot 20251201), pinned to `baidu/fp8`, reasoning off, temperature 0. DeepSeek's own API no longer serves V3.2; see [`NOTES.md`](NOTES.md).

Every live command below uses the same agent flags. Anything already in the cache is not run again.

### 2. Splits, A/A noise, train run

```bash
AGENT=(--cache results/episodes.jsonl --provider openrouter --pin-provider baidu/fp8 --workers 16)

python -m layer2.tasks --split valid_seen --per-type 8  --seed 0 --out splits/valid_seen_48.json
python -m layer2.tasks --split train      --per-type 20 --seed 0 --out splits/train_120.json
python -c "from layer2.tasks import discover, save_tasks; save_tasks(discover('valid_unseen'), 'splits/test_134.json')"

python -m layer2.run_layer2 --tasks splits/valid_seen_48.json --aa-only --aa-repeats 2 --out results/stageB_aa "${AGENT[@]}"
python -m layer2.run_library --tasks splits/train_120.json --out results/E0_train "${AGENT[@]}"
```

### 3. Candidate skills and Stage C

```bash
python -m skillgen.build generate --train-run results/E0_train --out data --provider openrouter --pin-provider baidu/fp8
# fill in data/annotations/paraphrase_check.csv and harmful_check.csv (yes/no), then:
python -m skillgen.build apply-checks --out data        # writes data/skills/stageC_candidates.jsonl
# (python -m skillgen.build regenerate --ids <id> ... regenerates a single variant that failed review)

python -m layer2.run_layer2 --tasks splits/valid_seen_48.json --candidates data/skills/stageC_candidates.jsonl \
    --out results/stageC_S2 "${AGENT[@]}"
python -m layer2.run_layer2 --tasks splits/valid_seen_48.json --candidates data/skills/stageC_candidates.jsonl \
    --out results/stageC_S3 --bisect "${AGENT[@]}"
python -m layer3.report --candidates data/skills/candidates.jsonl \
    --run S2=results/stageC_S2 --run S3=results/stageC_S3 --out results/stageC_report.md
```

### 4. Stage D: final libraries on test_134

```bash
mkdir -p results/stageD/libraries
cp data/skills/stageC_candidates.jsonl    results/stageD/libraries/S0.jsonl
cp results/stageC_S2/final_library.jsonl  results/stageD/libraries/S2.jsonl
cp results/stageC_S3/final_library.jsonl  results/stageD/libraries/S3.jsonl
python - <<'EOF'   # R0/R1: S0 randomly pruned to |S3| = 18
import json, random
s0 = [json.loads(l) for l in open("results/stageD/libraries/S0.jsonl")]
for seed in (0, 1):
    order = s0[:]; random.Random(seed).shuffle(order)
    keep = {s["id"] for s in order[:18]}
    with open(f"results/stageD/libraries/R{seed}.jsonl", "w") as f:
        f.writelines(json.dumps(s) + "\n" for s in s0 if s["id"] in keep)
EOF

python -m layer2.run_library --tasks splits/test_134.json --out results/stageD/vanilla "${AGENT[@]}"
for m in S0 S2 S3 R0 R1; do
  python -m layer2.run_library --tasks splits/test_134.json --library results/stageD/libraries/$m.jsonl \
      --out results/stageD/$m "${AGENT[@]}"
done
python -m layer3.final_report          # writes results/stageD/report.md and report.csv
```

## `run_layer2` reference

**Input.** A JSONL file with one skill per line. `id`, `text` and `batch` are required:
`{"id": "nat_heat_01", "text": "When: ... Steps: 1. ...", "batch": 0, "kind": "natural", "task_type": "heat"}`.
`kind` and `task_type` are used only in the summaries (to see whether the harmful variants were caught); the gate never reads them. `data/skills/candidates.jsonl` is the richer generator output (keyed by `skill_id`, with parent and source-task fields); `stageC_candidates.jsonl` is the gate's input.

**Main options.**
- `--aa-repeats N` (default 2). `--noise-rule spec` (default) sets `k = max(1, ⌈f/2⌉)`, where `f` is the number of tasks that differ between A/A runs 0 and 1. `one-direction` keeps the earlier rule (the larger one-direction flip count). `--noise-threshold K` skips calibration and uses K.
- `--bisect` turns on bisection. `--bisect-mode spec` (default) runs `screen_batch`. `sequential` runs the earlier `Bisector`, which tests the right half on top of the admitted left half and uses `--max-bisect-tests`. `--on-reject module:function` plugs in a different bisection step: it gets `(gate, library, batch, decision)` and returns the skills to admit.
- `--per-type-max-broken N`: an optional guard that also rejects a batch if any single task type has more than N regressions. It was off in every reported run.
- `--cache PATH`: share one episode cache across strategies. S2 and S3 share the A/A runs and every paired test they have in common.
- `--budget-usd X` / `--max-episodes N`: stop before a library run that could exceed the cap (exit code 2, no partial results). Rerunning the same command resumes from the cache.
- `--simulate`: use the fake agent instead of ALFWorld and the API.

**Outputs in `--out`.** `summary.md` (per-batch table, harmful variants caught, per-type counts, bisection tables), `decisions.jsonl` (full batch-test detail per batch, including the ids of repaired and regressed tasks), `noise.json`, `final_library.jsonl`, `rejected.jsonl` (with `--bisect`) or `rejected_for_layer3.jsonl` (without), `layer3_trace.jsonl` (one line per bisection sub-test), `layer3_batches.jsonl` (one line per rejected batch), and `transcripts/` (every prompt and response).

## Caveats

These are recorded in more detail in [`NOTES.md`](NOTES.md) (sections "Deviations from the spec" and per-stage notes).

- **Single runs and noise.** Each library is evaluated once, and run-to-run noise (4/48 val flips) is the same order as the differences between methods. Within one round, every bisection sub-test reuses one run of `L_ref`. That run is the one that got B2 admitted, so its success rate is biased upward ("winner's curse"), and almost every subset shows a net loss against it.
- **Blind spot of the rule.** A harmful skill whose regressions are offset by gains from other skills in the same batch can pass. That is how B2's 3 harmful variants got in. `--per-type-max-broken` is one possible guard; it was not used.
- **Low power.** With 48 tasks, McNemar p is rarely below 0.05. That is why decisions use the counts `F` and `R`, and p-values and CIs are reported only.
- **Extraction prompt deviation.** The verbatim spec prompt produced generic skills (19/24 lacked their key action), so one sentence was added. Both prompts are in `skillgen/generate.py`.
- **Review by an AI assistant.** The paraphrase and harmful-variant checklists in `data/annotations/` were filled in by Claude on a team member's behalf, not by a team member. The `checker` column records this.
- **Environment quirks.** ALFWorld 0.4.x renamed `put` to `move` (handled by the harness). Some goals can be satisfied early because of nested receptacles. This is identical across conditions.

## Tests

```bash
python -m pytest -q      # 84 tests, about 3 s, no ALFWorld or API needed
```

The suite covers the paired logic and statistics, cache reuse, crash retries, both bisection modes (including the spec's unit tests for bisection), the shared cache, the budget guard, skill generation and its checks, and the ReAct loop against a mocked environment and LLM.

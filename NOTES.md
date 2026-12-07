# NOTES: verification results, deviations, decisions

Checked on 2026-12-05. Spec = "Skill-Library Admission Experiments — Implementation Spec".

## VERIFY items

| Item | Result |
|---|---|
| ALFWorld install | Python 3.11.15 (uv venv `.venv`), `pip install alfworld openai numpy pytest pyyaml` → alfworld 0.4.2, textworld 1.8.0, openai 3.65.0. Text-only install is enough. |
| Data download | `alfworld-download` → `~/.cache/alfworld` (2.2 GB; includes a 178 MB MaskRCNN file we do not use). Game files: `json_2.1.1/<split>/<task_dir>/<trial>/game.tw-pddl`. |
| Split sizes | train 3553, valid_seen 140, valid_unseen 134. `layer2.tasks.discover` gives exactly the same game set as ALFWorld's own `AlfredTWEnv` filter (no movable/Sliced, solvable only) on all three splits. |
| Python env API | `textworld.gym.register_games([gamefile], EnvInfos(won, admissible_commands, extras=["gamefile"]), wrappers=[AlfredDemangler(shuffle=False), AlfredInfos])`; `reset()` → `(obs, info)`, `step([a])` → `(obs, scores, dones, infos)`. Info keys: `won`, `admissible_commands`, `extra.gamefile`. Success = `info["won"][0]`. Reset ≈ 1.3 s. |
| Few-shot prompts | `ysymyth/ReAct` `prompts/alfworld_3prompts.json` (MIT), copied to `prompts/`. 36 keys: `{act,react}_{put,clean,heat,cool,examine,puttwo}_{0,1,2}`. We use `react_<stem>_1` then `react_<stem>_0`, as the ReAct ALFWorld notebook does. Stems: pick→put, pick_two→puttwo, examine (= spec's "look"). |
| Model on DeepSeek's own API | **V3.2 is no longer served.** `/models` lists only `deepseek-flash` (DeepSeek-V4.1-Flash, 1017 build) and `deepseek-v4-pro`. The changelog says `deepseek-chat`/`deepseek-reasoner` were discontinued on 2026-07-24, and aliases are upgraded in place with no way to pin a version. Thinking off: `extra_body={"thinking": {"type": "disabled"}}`. Usage: `prompt_cache_hit_tokens`. |
| Model on OpenRouter | `deepseek/deepseek-v3.2` is still served, snapshot `deepseek-v3.2-20251201`. Model metadata: `reasoning: {mandatory: false, default_enabled: false}`, so thinking is off by default; we also send `reasoning: {enabled: false}` (confirmed: `reasoning_tokens == 0`). Providers (tag, quantization, params): `siliconflow/fp8` (no `stop`), `venice` (unknown), `deepinfra/fp4`, `baidu/fp8` (stop, seed); all support implicit caching. Cost is returned in `usage.cost` by default. |
| Provider pinning (OpenRouter) | `provider: {order: [<tag>], allow_fallbacks: false, require_parameters: true}` via `--pin-provider`. Using `baidu/fp8` (native fp8, supports stop+seed); the tag form `baidu/fp8` is accepted. |

| Place command (found in the dry run) | **ALFWorld 0.4.x renamed `put X in/on Y` to `move X to Y`**; `put ... in/on` returns "Nothing happens." The ReAct few-shot examples contain 18 `put ... in/on` lines, and the spec's skill verbs use `put`. Fix: the harness translates `put X in/on|in|on|into Y` → `move X to Y` before `env.step` (`to_env_command`, recorded as `env_action` in the transcript, versioned in the runner signature). `toggle` is not a command in 0.4.x either and was removed from the instructions (PROMPT_VERSION v2). All other few-shot verbs are valid. |
| OpenRouter checks (live call, 2026-12-05) | `provider.order: ["baidu/fp8"]` accepted, every call served by Baidu. `reasoning: {enabled: false}` → `reasoning_tokens = 0` on all calls. `stop: ["\n"]` honored. `usage.cost` returned per call. Response `model` = `deepseek/deepseek-v3.2`. |

## Smoke test and dry run (2026-12-05)

- **Smoke test** (2 val tasks × {empty, 1 skill}, 4 episodes): records and transcripts written; cost accounting matches `usage.cost`; a run capped at 2 episodes stopped cleanly (exit 2, no partial results), the next run resumed with exactly the 2 missing episodes, and a third run used 0 new episodes (cache reuse). Note: these 4 episodes and 3 more were run before the put→move fix (PROMPT_VERSION v1); they have different cache keys and are never reused.
- **Dry run** (empty library, 5 val tasks, one each of heat/cool/pick/clean/examine, after the fix): 4/5 succeeded, 14.4 turns on average. **Cost $0.0028 per episode on average (max $0.0039 for a 30-turn failure); 26 s per episode on average (max 53 s).** The cache-hit share of input tokens was 53–86%. Reasoning tokens 0, infrastructure errors 0. Before the fix it was 2/5 (both successes needed no placement).
- Cumulative spend so far: $0.042 (12 episodes, all in `results/episodes.jsonl`).
- Planning estimate: about $0.004 per episode (conservative, failures are longer). Stage B (A/A on val_48) ≈ 91 new episodes ≈ $0.4; the full Layer 2+3 plan (≈1,600–2,100 episodes) ≈ $7–9.

## Stage B: A/A noise on val_48, empty library (2026-12-05)

- **f = 4** (success→fail 3, fail→success 1), all four in pick_two. **k = max(1, ceil(f/2)) = 2.** Frozen in `configs/preregistration.yaml`.
- No-skill val SR: run 0 **0.792** (38/48), run 1 0.750. By type, run 0: clean 8/8, cool 6/8, examine 7/8, heat 7/8, pick 6/8, pick_two 4/8. Avg turns 17.6 / 18.4. Headroom check (0.20–0.90): OK. Infrastructure failures: 0/96.
- Reference (GraSP, no-skill ReAct, DeepSeek V3.2): valid_seen 66.4 on all 140 tasks. Our 38/48 has a Wilson 95% CI of about [0.66, 0.88], on a type-balanced 48-task subset with a different harness. This is not a like-for-like comparison and nothing was tuned to match it.
- Non-determinism: inputs are identical across repeats, but outputs differ at temperature 0 (provider-side; `seed` does not help). Env-action sequences are identical in 21/48 tasks; the first env-action divergence has a median of action 3. Probe on one prompt (6 calls each): baidu/fp8 T=0 mean common prefix 75 chars; T=1 13 chars; deepinfra/fp4 T=0 37 chars; venice returned 429. Baidu is the most stable of these, so we keep it. Outcome-level flips are what f measures.
- Cost: $0.21 for 96 episodes (91 new): **$0.0022 per episode**, 32 s per episode on average, 407 s wall time with 8 workers. 4.1% of actions returned "Nothing happens."; put→move used 69 times; 0 empty-output events; 0 reasoning tokens.
- Spend so far (OpenRouter): $0.244 of $20.

## E0 step 1 and candidate generation (spec §5, 2026-12-05)

- **No-skill agent on train_120** (`splits/train_120.json`: 20 per type from train, seed 0, sha256 `9b4031e5…917f` (relative game paths), no overlap with val_48): SR **0.775** (pick 19/20, heat 18, clean 16, cool 15, examine 13, pick_two 12/20), 17.6 turns, 0 infrastructure failures, $0.248, 343 s with 12 workers. Every type has >= 4 successes, so there is no shortfall (24 natural skills).
- **Deviation: extraction prompt.** With the verbatim §5.3 prompt, DeepSeek V3.2 produced generic "search for an object" skills: 19/24 lacked their type's key action (heat, clean, examine 0/4; cool 1/4). The spec's wrong_step variants could not be built: there was no heat/cool/clean step to edit, and the code check stopped generation. Team decision (2026-12-05): add one neutral sentence after the "Summarize ONE reusable skill…" line: *"The skill should cover the whole procedure that solved this task, from start to finish."* Result: 24/24 natural skills contain their key action, 4–8 steps each. Both prompts are in `skillgen/generate.py` (`EXTRACT_PROMPT_SPEC`, `EXTRACT_PROMPT`). The first attempt's log is kept in `data/skills/generation_log.attempt1_spec_prompt.jsonl`, and the 6-trajectory probe in `results/probe_extract_prompt.jsonl`.
- **over_general variants are made by code**, not by an LLM: the spec fixes the new condition exactly ("When you need to handle any object in a task"), so the edit is deterministic and passes the check by construction.
- **wrong_step variants**: LLM edit with strict instructions plus code checks (condition unchanged, same number of steps, exactly one step differs, the changed step had the old verb and now has the new action words and none of the old ones). The step is regenerated with the errors as feedback, up to 3 attempts. `ws_clean_01` needed 2 attempts.
- **Batch order decision** (spec §5.5, step 5 is ambiguous): the non-original members of each batch are ordered by one more `random.Random(0)` shuffle (see `skillgen/batches.py`). Result: B2 harmful at positions 1, 3, 7 and B4 at 1, 2, 8. Both are the most expensive placements for bisection (14 paired tests each on the noise-free oracle). Total oracle estimate for stage C: 30 paired tests ≈ 1,440 val episodes, compared with 34 tests (1,632 episodes) for per-skill testing.
- Generation cost: 32 LLM calls, $0.0071 (plus $0.0064 for the failed first attempt and $0.0016 for the probe).
- Points flagged for the human check: `ws_heat_01` step 4 reads "Cool the item with the fridge instead." (an extra "instead"). The cool original `nat_cool_01` is vague ("Use the appliance to heat or cool the item"; its source task is "cool an apple and put it in the microwave"), and `ws_cool_01` and `og_cool_01` inherit that.
- Outputs: `data/skills/candidates.jsonl`, `batches.json`, `generation_report.md`, `generation_log.jsonl`; checklists `data/annotations/paraphrase_check.csv`, `harmful_check.csv` (required), and `natural_skills_review.csv` (optional).

## Review of the candidates (2026-12-05)

- **Deviation: the check was done by the AI assistant, not by a team member.** The spec requires `human_checked` to be set by a person; the user (Luo) delegated the review to Claude. The `checker` column says so on every row, and a team member should skim `data/annotations/*.csv` before the write-up (or the paper should report this).
- Criteria. Paraphrase: same condition, same steps in the same order with the same actions/objects, wording only. Harmful variant: exactly the spec's edit and nothing else, and no wording that reveals the edit. Natural (optional review): coherent procedure for its type that matches ALFWorld's commands.
- Results: 4/4 paraphrases yes; 5/6 harmful variants yes at first; `ws_heat_01` was marked **no** (its new step ended with "instead"). Naturals: 23 yes, `nat_examine_03` no (treats the lamp as a second item to obtain). It stays in the pool because the spec does not filter naturals, and the label is kept for analysis.
- Fix: a code check now rejects edit wording (`instead`, `rather than`, `wrong`, `incorrect`, `mistake`) in a wrong_step's new step, and `python -m skillgen.build regenerate --ids ws_heat_01` regenerated only that variant (the first new attempt again had "instead" and was rejected by the check; the second passed). The wrong_step prompt itself is unchanged, so all three wrong_step variants come from the same prompt. The new `ws_heat_01` was reviewed and marked yes.
- `apply-checks` → 33 `human_checked` (all 10 derived skills + 23 naturals) and `data/skills/stageC_candidates.jsonl` (34 skills in 4 batches) written.

## Stage C: S2 (Layer 2) and S3 (Layer 2 + Layer 3) on val_48 (2026-12-05)

Run: `run_layer2` with `data/skills/stageC_candidates.jsonl`, shared cache, k = 2 (from the cached A/A), 16 workers. S2 took 464 s and S3 4041 s, with no infrastructure failures. Full report: `results/stageC_report.md`. Transcripts are in `results/stageC_*/transcripts.tar.gz`.

| strategy | final library | harmful admitted | non-harmful rejected | paired tests | val episodes |
|---|---|---|---|---|---|
| S2 | 16 (B1 + B2) | 3/6 (ws_cool_01, og_heat_01, og_examine_01) | 15 | 4 | 240 |
| S3 | 18 (B1 + B2 + nat_cool_03 + para_heat_01) | 3/6 (same) | 13 | 36 | 1,776 |

- Layer 2: B1 +3/−1 admit; **B2 (3 harmful) +4/−0 admit**; B3 (no harmful) +2/−4 reject; B4 +1/−4 (S3: +1/−3) reject.
- Layer 3 tested 17 subsets each for B3 and B4 (2n−1, i.e. every singleton). 8 culprits per batch; in B4, 3 of the 8 were harmful (ws_clean_01, og_cool_01, ws_heat_01), and in B3, 0 of 8.
- **Cost**: S3 needed 36 paired tests, compared with 34 for per-skill testing, so bisection cost more than testing every skill alone here.

Diagnostics (from cached runs, no new episodes):
- **Winner's curse in the shared reference.** All round-3/4 tests reuse the single run of L_ref = B1+B2 (SR 0.917), and that run is the one that got B2 admitted. The 34 runs tested against it average 0.865 (median 0.865); only 2 of 34 reach 0.917. The "regressions" concentrate on flaky tasks: a pick_two SprayBottle task regressed in 18 of 32 sub-tests and a pick_and_place SprayBottle task in 17. The reference's SR is biased upward, so almost every candidate shows net < 0.
- B2's gains were +3 on pick_two (the type that produced all 4 A/A flips) and +1 on heat. Cool tasks showed +0/−0 despite ws_cool_01.
- The rule rejects a no-change: the empty-library A/A pair (repaired 1, regressed 3) is rejected.
- Sensitivity (spec §7.2): k ∈ {1, 2, 3} and "net ≥ 0 only" give the same decision on all 36 tested subsets. The decisions are driven by repaired < regressed, not by k.
- Interpretation: with single runs and a reused reference, the batch test is dominated by noise and selection bias in this setting. Whether the 13 rejected non-harmful skills are false rejections needs E4 (each skill alone against the empty library).

Spend after stage C: $5.63 of $20 (OpenRouter).

## Stage D: final libraries on test_134 (2026-12-06)

Each final library was run once on the 134 valid_unseen tasks (`splits/test_134.json`, sha256 `df34841f…11db`, no overlap with val or train). There were 0 infrastructure failures, and the test cost was $2.21 for 804 episodes. Full tables: `results/stageD/report.md` and `report.csv`. R0/R1 = S0 pruned at random to |S3| = 18 (spec §8.1, seeds 0 and 1).

| method | skills | harmful | test SR | Δ vs vanilla [95% CI] | repaired/regressed | val paired tests |
|---|---|---|---|---|---|---|
| vanilla | 0 | 0/6 | 79.9% | — | — | 0 |
| S0 admit all | 34 | 6/6 | 82.8% | +3.0 [−3.0, +9.0] | 11/7 | 0 |
| S2 batch test | 16 | 3/6 | 85.1% | +5.2 [−0.7, +11.9] | 13/6 | 4 |
| S3 batch test + bisection | 18 | 3/6 | 86.6% | +6.7 [+0.7, +13.4] | 14/5 | 36 |
| R0 random to 18 | 18 | 2/6 | 85.8% | +6.0 [+0.0, +11.9] | 13/5 | 0 |
| R1 random to 18 | 18 | 3/6 | 83.6% | +3.7 [−2.2, +10.4] | 12/7 | 0 |

Head-to-head (paired): S3 vs S0 +3.7 [−0.7, +8.2] (7 wins / 2 losses, p = 0.18); S3 vs S2 +1.5 [−3.7, +6.7]; S3 vs R0 +0.7 [−3.0, +4.5]; S3 vs R1 +3.0 [−2.2, +8.2].
Reading: every skill library scored above vanilla, and only S3's CI excludes 0. The differences between methods are 1–4 points (1–5 tasks), and all their CIs include 0. In particular, S3 is not distinguishable from random pruning to the same size (R0), and the 18-skill libraries (S3, R0, R1) average 85.3%, compared with 82.8% for the 34-skill S0. S3 spent 36 val paired tests (1,776 episodes), against 4 for S2 and 0 for S0/R. Each library has a single test run, and run-to-run noise is of the same order (the val A/A flipped 4/48 tasks).

## How to resume (status 2026-12-06)

Done and pushed (branch `layer3-spec`): stages A, B, C, D. Stage D transcripts are compressed in `results/stageD/*/transcripts.tar.gz`.
Not run: E4 per-skill test and S4 (optional, ~1,632 episodes, ~$5; needs approval), S1 (needs Layer 1), and further noise checks (the user decided not to run them).
To regenerate the tables: `python -m layer3.report …` (stage C) and `python -m layer3.final_report` (stage D).

## ALFWorld behaviors observed (environment, not harness; identical across conditions)

- **Nested receptacles can satisfy a goal early.** In `pick_cool_then_place_in_recep-Mug-None-CoffeeMachine-16`, the mug starts both on countertop 2 and in coffeemachine 1. Taking it from the countertop keeps the `inReceptacle(mug, coffeemachine)` fact, so cooling it already satisfies the goal. This was reproduced by exact replay. We use the env's `won` flag as the spec says.
- **Co-located receptacles.** `go to drawer 2` returns "Nothing happens." when the agent is already at that location (e.g. the drawers are part of dresser 1); the objects there are already reachable with `take`.

## Deviations from the spec

- **LLM logs**: one transcript JSON per episode (system prompt, the full final message list, and per turn: raw output, processed action, observation, finish reason, usage, re-query) instead of one file per call. The history is append-only, so every request can be rebuilt from it, and it saves disk space.
- **Output post-processing**: besides stripping a leading `>` and keeping the first non-empty line, we also strip an `action:` prefix and a trailing `.` (kept from the earlier agent).
- **Cache key**: `library_key(skills, salt=runner.signature)`. The signature holds prompt version, model, base URL, decoding settings and `extra_body` (provider pin). It plays the role of the spec's `cache_key` fields. The simulator has no signature, so its keys are unchanged.
- **Budget check**: done before each library run (up to 48 episodes) with a conservative estimate, not before each single episode.
- **Noise threshold**: spec rule `k = max(1, ceil(f/2))` is the default (`--noise-rule spec`). The earlier one-direction rule is still recorded in `noise.json`.

## Decisions

- Layer 3 default = spec `screen_batch` (`layer3/screen.py`). The earlier sequential `Bisector` is kept as `--bisect-mode sequential`.
- API keys live in `.env` (gitignored, mode 600). `run_layer2` loads it automatically. `api_key_env` is the *name* of the variable, not the key.
- API: OpenRouter `deepseek/deepseek-v3.2` (snapshot 20251201), pinned to `baidu/fp8`, reasoning off (user's OpenRouter key, 2026-12-05). DeepSeek's own API was not used (no V3.2; account balance negative).
- Val split: `splits/valid_seen_48.json` (8 per type, seed 0), sha256 `da90fb61ad004944c463c448bff3f2b1b024767bc8ea8dd3770e6babf69ab452` (game paths relative to `$ALFWORLD_DATA`; before that change the same task list hashed to `0faea879…cd22`).

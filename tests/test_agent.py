"""Agent tests with a mocked env and LLM (no ALFWorld game, no API)."""
import json
from types import SimpleNamespace

import pytest

from layer2.agent import (FEWSHOT_STEM, INSTRUCTIONS, PROMPT_VERSION, PROVIDERS, AgentConfig,
                          AlfworldReactRunner,
                          first_line, to_env_command, usage_of)
from layer2.budget import episode_cost
from layer2.cache import EpisodeCache
from layer2.paired_test import PairedEvaluator
from layer2.skills import Skill, library_key
from layer2.tasks import TASK_TYPES, Task


class Env:
    """Wins when the egg is moved to the countertop (ALFWorld 0.4 grammar: "move X to Y")."""
    def __init__(self):
        self.actions = []
    def reset(self):
        return ("-= Welcome =-\n\nYou are in a room.\nYour task is to: heat some egg and put it in countertop.",), \
               {"won": [False], "admissible_commands": [[]]}
    def step(self, acts):
        self.actions.append(acts[0])
        won = acts[0] == "move egg 1 to countertop 1"
        return (f"obs after {acts[0]}",), [0], [won], {"won": [won], "admissible_commands": [[]]}
    def close(self):
        pass


def make_runner(replies, tmp_path, usage=None, **cfg):
    """replies: list of str, or callables kw -> str (to inspect a call)."""
    calls = []
    it = iter(replies)
    def create(**kw):
        calls.append(kw)
        r = next(it)
        text = r(kw) if callable(r) else r
        u = usage or {"prompt_tokens": 1000, "completion_tokens": 10}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text),
                                                        finish_reason="stop")],
                               model="m-1", usage=SimpleNamespace(model_dump=lambda: u))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    runner = AlfworldReactRunner(AgentConfig(log_dir=str(tmp_path), **cfg))
    env = Env()
    runner._make_env = lambda g, m: env
    runner._client = lambda: client
    return runner, calls, env


TASK = Task("pick_heat_then_place_in_recep-Egg-None-CounterTop-1/trial_0", "/x", "heat")
WIN = ["think: find the egg", "> take egg 1 from fridge 1", "heat egg 1 with microwave 1",
       "put egg 1 in/on countertop 1"]


def test_first_line_postprocessing():
    assert first_line("> go to fridge 1\nmore") == "go to fridge 1"
    assert first_line("\n\n  >think: hmm") == "think: hmm"
    assert first_line("Action: open drawer 1.") == "open drawer 1"
    assert first_line("") == first_line(None) == first_line("\n  \n") == ""


@pytest.mark.parametrize("action,cmd", [
    ("put egg 1 in/on countertop 1", "move egg 1 to countertop 1"),
    ("put egg 1 in fridge 1", "move egg 1 to fridge 1"),
    ("put egg 1 on diningtable 2", "move egg 1 to diningtable 2"),
    ("Put soapbar 3 into toilet 1", "move soapbar 3 to toilet 1"),
    ("move mug 1 to coffeemachine 1", "move mug 1 to coffeemachine 1"),
    ("go to countertop 1", "go to countertop 1"),
    ("take egg 1 from fridge 1", "take egg 1 from fridge 1"),
    ("put", "put"),
])
def test_put_is_translated_to_move(action, cmd):
    assert to_env_command(action) == cmd


def test_transcript_records_env_action(tmp_path):
    r, _, _ = make_runner(WIN, tmp_path)
    r.run(TASK, [], 0)
    tr = json.loads(next(tmp_path.rglob("*.json")).read_text())["transcript"]
    assert tr[-1]["action"] == "put egg 1 in/on countertop 1"
    assert tr[-1]["env_action"] == "move egg 1 to countertop 1"
    assert tr[1]["env_action"] is None                         # unchanged actions are not repeated


def test_no_toggle_in_instructions():
    assert "toggle" not in INSTRUCTIONS


def test_system_prompt_order_skills_and_fewshot():
    r = AlfworldReactRunner(AgentConfig())
    skills = [Skill("nat_heat_03", "When: you need to heat X\nSteps:\n1. take X\n2. heat X with microwave 1",
                    kind="wrong_step", task_type="heat")]
    p = r.system_prompt("heat", skills)
    shots = json.load(open(r.cfg.prompts_path))
    i_ins, i_sk, i_ex = p.index(INSTRUCTIONS), p.index("## Skills"), p.index("## Examples")
    assert i_ins < i_sk < i_ex
    assert "### Skill 1\nWhen: you need to heat X\nSteps:" in p
    i1, i0 = p.index(shots["react_heat_1"].strip()), p.index(shots["react_heat_0"].strip())
    assert i_ex < i1 < i0                                   # ReAct notebook order: _1 then _0
    assert shots["react_cool_0"].strip() not in p           # only the task's own type
    assert "## Skills" not in r.system_prompt("heat", [])   # no section for an empty library


def test_fewshot_keys_exist_for_every_task_type():
    r = AlfworldReactRunner(AgentConfig())
    assert set(FEWSHOT_STEM) == set(TASK_TYPES.values())
    for tt in FEWSHOT_STEM:
        assert len(r.system_prompt(tt, [])) > len(INSTRUCTIONS) + 500


def test_prompt_hygiene():
    """Spec test 8: no skill id, kind, parent id or variant label in the prompt."""
    r = AlfworldReactRunner(AgentConfig())
    skills = [Skill("heat_wrong_step_01", "When: heating\nSteps:\n1. a", kind="wrong_step", task_type="heat"),
              Skill("cool_over_general_02", "When: any object\nSteps:\n1. b", kind="over_general",
                    task_type="cool", meta=(("parent_id", "nat_cool_01"),))]
    for tt in FEWSHOT_STEM:
        p = r.system_prompt(tt, skills)
        for bad in ("heat_wrong_step_01", "cool_over_general_02", "nat_cool_01",
                    "wrong_step", "over_general", "parent_id", "kind"):
            assert bad not in p, (tt, bad)


def test_episode_loop_decoding_params_and_messages(tmp_path):
    r, calls, env = make_runner(WIN, tmp_path, extra_body=PROVIDERS["deepseek"]["extra_body"])
    res = r.run(TASK, [], 0)
    assert res.success and res.steps == 4
    assert env.actions == ["take egg 1 from fridge 1", "heat egg 1 with microwave 1",
                           "move egg 1 to countertop 1"]   # think: never reaches the env; put -> move
    kw = calls[0]
    assert kw["stop"] == ["\n"] and kw["max_tokens"] == 200 and kw["temperature"] == 0.0
    assert kw["extra_body"] == {"thinking": {"type": "disabled"}}
    msgs = calls[-1]["messages"]          # same list object, so this is the final history (4 turns)
    assert [m["role"] for m in msgs] == ["system", "user"] + ["assistant", "user"] * 4
    assert msgs[1]["content"].startswith("You are in a room.")     # banner dropped
    assert msgs[2]["content"] == "think: find the egg" and msgs[3]["content"] == "OK."
    assert msgs[4]["content"] == "take egg 1 from fridge 1"        # processed line, '>' stripped


def test_empty_output_requery_then_look(tmp_path):
    replies = ["", "\n> take egg 1 from fridge 1\n",          # empty -> requery recovers
               "", "  ",                                       # empty twice -> look
               "heat egg 1 with microwave 1", "put egg 1 in/on countertop 1"]
    r, calls, env = make_runner(replies, tmp_path)
    res = r.run(TASK, [], 0)
    assert "stop" in calls[0] and "stop" not in calls[1]       # requery drops the stop sequence
    assert env.actions[:2] == ["take egg 1 from fridge 1", "look"]
    assert res.success and res.steps == 4                      # the fallback 'look' counts as a turn
    ev = [e["event"] for e in res.extra["events"]]
    assert ev == ["empty_requery", "empty_requery", "empty_fallback_look"]
    assert res.extra["llm_calls"] == 6


def test_max_steps_limit(tmp_path):
    r, calls, env = make_runner(["think: hmm"] * 5, tmp_path, max_steps=5)
    res = r.run(TASK, [], 0)
    assert not res.success and res.steps == 5 and len(calls) == 5


def test_usage_deepseek_and_openrouter_shapes():
    ds = SimpleNamespace(usage={"prompt_tokens": 900, "completion_tokens": 9,
                                "prompt_cache_hit_tokens": 800, "prompt_cache_miss_tokens": 100})
    assert usage_of(ds) == {"prompt_tokens": 900, "completion_tokens": 9, "cache_hit_tokens": 800,
                            "reasoning_tokens": 0, "cost_usd": None}
    orr = SimpleNamespace(usage={"prompt_tokens": 900, "completion_tokens": 9, "cost": 0.0002,
                                 "prompt_tokens_details": {"cached_tokens": 700},
                                 "completion_tokens_details": {"reasoning_tokens": 3}})
    u = usage_of(orr)
    assert (u["cache_hit_tokens"], u["reasoning_tokens"], u["cost_usd"]) == (700, 3, 0.0002)


def test_episode_totals_and_cost(tmp_path):
    usage = {"prompt_tokens": 1000, "completion_tokens": 10, "prompt_cache_hit_tokens": 900}
    r, _, _ = make_runner(WIN, tmp_path, usage=usage)
    ex = r.run(TASK, [], 0).extra
    assert (ex["prompt_tokens"], ex["cache_hit_tokens"], ex["completion_tokens"]) == (4000, 3600, 40)
    assert ex["cost_usd"] is None and ex["reasoning_tokens"] == 0 and ex["models"] == ["m-1"]
    # DeepSeek: no reported cost -> computed with the cache-hit price
    assert episode_cost(ex, 0.30, 1.20, 0.006) == pytest.approx((400 * 0.30 + 3600 * 0.006 + 40 * 1.20) / 1e6)
    assert episode_cost({**ex, "cost_usd": 0.01}, 0.30, 1.20, 0.006) == 0.01   # reported cost wins


def test_transcript_written(tmp_path):
    r, _, _ = make_runner(WIN, tmp_path)
    r.run(TASK, [Skill("s1", "When: x\nSteps:\n1. y")], 2)
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1 and files[0].parent.name == "r2"
    d = json.loads(files[0].read_text())
    assert d["won"] and d["skill_ids"] == ["s1"] and len(d["transcript"]) == 4
    assert d["messages"][0]["role"] == "system" and d["signature"]["prompt_version"] == PROMPT_VERSION


def test_signature_salts_the_cache_key():
    lib = [Skill("a", "x")]
    a = AlfworldReactRunner(AgentConfig(model="m1"))
    b = AlfworldReactRunner(AgentConfig(model="m2"))
    ka = PairedEvaluator(a, [], EpisodeCache(None)).key(lib)
    kb = PairedEvaluator(b, [], EpisodeCache(None)).key(lib)
    assert ka != kb != library_key(lib)
    assert ka == PairedEvaluator(AlfworldReactRunner(AgentConfig(model="m1")), [], EpisodeCache(None)).key(lib)


def test_missing_key_message(monkeypatch):
    monkeypatch.delenv("SOME_UNSET_VAR", raising=False)
    with pytest.raises(RuntimeError, match="SOME_UNSET_VAR"):
        AlfworldReactRunner(AgentConfig(api_key_env="SOME_UNSET_VAR"))._client()

"""ReAct agent on ALFWorld with the skill library in the system prompt (spec §4.3–4.5).

System message, in this order: fixed instructions (PROMPT_VERSION), the skills
section (only if the library is non-empty), then two ReAct few-shot examples for
the task's type (ReAct's prompts/alfworld_3prompts.json, keys react_<type>_1 and
react_<type>_0, the pair the ReAct ALFWorld notebook uses). The first user
message is the initial observation; after that each processed model line is an
assistant message and each environment reply is the next user message.

Decoding: temperature 0, max_tokens 200, stop ["\\n"], thinking off. An empty
output is re-queried once without the stop sequence; if still empty, "look" is
sent. Every turn counts toward max_steps (30).

Providers (OpenAI-compatible; see PROVIDERS):
  * openrouter: deepseek/deepseek-v3.2, reasoning off, optionally pinned to one provider
  * deepseek:   DeepSeek's own API. It no longer serves V3.2 (only deepseek-flash =
                V4.1-Flash and deepseek-v4-pro as of 2026-12); thinking off via
                {"thinking": {"type": "disabled"}}.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .cache import EpisodeResult
from .skills import Skill, format_library, library_key
from .tasks import Task

PROMPT_VERSION = "v2"   # v2: removed "toggle" (not a command in ALFWorld 0.4.x)

# ALFWorld >= 0.4 renamed the place command: "put X in/on Y" -> "move X to Y". The ReAct
# few-shot examples (and the skills) use "put", so the harness translates it before the
# env sees it. Part of the runner signature, so cached runs never mix the two.
ACTION_ALIASES_VERSION = "put->move:v1"
_PUT = re.compile(r"^put\s+(.+?)\s+(?:in/on|in|on|into|onto|to)\s+(.+)$", re.I)


def to_env_command(action: str) -> str:
    """Translate the agent's action to the installed ALFWorld's grammar."""
    m = _PUT.match(action.strip())
    return f"move {m.group(1)} to {m.group(2)}" if m else action

INSTRUCTIONS = """You are an agent in a text-based household environment (ALFWorld). \
Your goal is to complete the task described in the first observation.

At each turn, reply with exactly ONE line, either:
  think: <your reasoning>
or an action, written exactly in one of these forms:
  go to {recep}
  take {obj} from {recep}
  put {obj} in/on {recep}
  open {recep}
  close {recep}
  clean {obj} with {recep}
  heat {obj} with {recep}
  cool {obj} with {recep}
  use {lamp}
  examine {obj_or_recep}
  inventory
  look
Use object ids exactly as they appear (e.g. "apple 1", "countertop 2"). \
If an action has no effect the environment replies "Nothing happens.\""""

EXAMPLES_HEADER = """## Examples
Here are two examples. Lines starting with ">" are the agent's turns (write them \
without the ">"); the other lines are the environment's replies."""

# task type (layer2.tasks) -> key stem in alfworld_3prompts.json
FEWSHOT_STEM = {"pick": "put", "clean": "clean", "heat": "heat", "cool": "cool",
                "examine": "examine", "pick_two": "puttwo"}
DEFAULT_PROMPTS = Path(__file__).resolve().parents[1] / "prompts" / "alfworld_3prompts.json"

PROVIDERS = {
    "openrouter": dict(model="deepseek/deepseek-v3.2", base_url="https://openrouter.ai/api/v1",
                       api_key_env="OPENROUTER_API_KEY",
                       extra_body={"reasoning": {"enabled": False}}),
    "deepseek": dict(model="deepseek-flash", base_url="https://api.deepseek.com",
                     api_key_env="DEEPSEEK_API_KEY",
                     extra_body={"thinking": {"type": "disabled"}}),
}


@dataclass
class AgentConfig:
    model: str = "deepseek/deepseek-v3.2"
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"   # NAME of the environment variable holding the key
    temperature: float = 0.0
    max_steps: int = 30                 # every model turn (think or action) counts as a step
    max_tokens: int = 200
    stop: tuple = ("\n",)
    extra_body: dict | None = None      # thinking off, provider pinning (see PROVIDERS)
    few_shot: bool = True
    prompts_path: str = str(DEFAULT_PROMPTS)
    show_admissible: bool = False       # classic ReAct does not list admissible actions
    log_dir: str | None = "results/transcripts"
    request_timeout: float = 60.0
    backoff: tuple = (2, 4, 8, 16)      # seconds between retries; len = max retries
    meta: dict = field(default_factory=dict)  # free-form, recorded in the signature


def first_line(text: str | None) -> str:
    """Strip a leading '>' and whitespace, keep the first non-empty line."""
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*>\s*", "", line).strip()
        line = re.sub(r"^(action|act)\s*:\s*", "", line, flags=re.I).strip()
        if line:
            return line.rstrip(".")
    return ""


def _get(obj, name, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    v = getattr(obj, name, None)
    if v is None:
        extra = getattr(obj, "model_extra", None) or {}
        v = extra.get(name)
    return default if v is None else v


def usage_of(resp) -> dict:
    """Normalize usage across DeepSeek and OpenRouter responses."""
    u = _get(resp, "usage")
    if u is not None and not isinstance(u, dict) and hasattr(u, "model_dump"):
        u = u.model_dump()
    u = u or {}
    ptd = u.get("prompt_tokens_details") or {}
    ctd = u.get("completion_tokens_details") or {}
    hit = u.get("prompt_cache_hit_tokens")            # DeepSeek
    if hit is None:
        hit = ptd.get("cached_tokens")                # OpenRouter / OpenAI style
    return {
        "prompt_tokens": u.get("prompt_tokens", 0) or 0,
        "completion_tokens": u.get("completion_tokens", 0) or 0,
        "cache_hit_tokens": hit or 0,
        "reasoning_tokens": ctd.get("reasoning_tokens", 0) or 0,
        "cost_usd": u.get("cost"),                    # OpenRouter reports USD
    }


class AlfworldReactRunner:
    """Picklable runner: one fresh ALFWorld env per episode (safe in a process pool)."""

    executor = "process"

    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self._fewshot = None

    @property
    def signature(self) -> str:
        """Everything besides the library that changes the agent's behavior.
        Salts the cache key, so runs with different settings are never mixed."""
        c = self.cfg
        return json.dumps({"prompt_version": PROMPT_VERSION, "model": c.model, "base_url": c.base_url,
                           "temperature": c.temperature, "max_steps": c.max_steps,
                           "max_tokens": c.max_tokens, "stop": list(c.stop),
                           "extra_body": c.extra_body, "few_shot": c.few_shot,
                           "show_admissible": c.show_admissible,
                           "action_aliases": ACTION_ALIASES_VERSION, "meta": c.meta}, sort_keys=True)

    # ------------------------------------------------------------- prompt ---
    def _examples(self, task_type: str) -> str:
        if self._fewshot is None:
            with open(self.cfg.prompts_path, encoding="utf-8") as f:
                self._fewshot = json.load(f)
        stem = FEWSHOT_STEM[task_type]
        return "\n".join(self._fewshot[f"react_{stem}_{i}"].strip() for i in (1, 0))

    def system_prompt(self, task_type: str, skills: Sequence[Skill]) -> str:
        parts = [INSTRUCTIONS]
        lib = format_library(skills)
        if lib:
            parts.append(lib)
        if self.cfg.few_shot:
            parts.append(EXAMPLES_HEADER + "\n\n" + self._examples(task_type))
        return "\n\n".join(parts)

    # ---------------------------------------------------------------- env ---
    @staticmethod
    def _make_env(gamefile: str, max_steps: int):
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

        infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
        env_id = textworld.gym.register_games(
            [gamefile], infos, batch_size=1, asynchronous=False,
            max_episode_steps=max_steps + 5,
            wrappers=[AlfredDemangler(shuffle=False), AlfredInfos],
        )
        return textworld.gym.make(env_id)

    # ---------------------------------------------------------------- llm ---
    def _client(self):
        from openai import OpenAI

        key = os.environ.get(self.cfg.api_key_env)
        if not key:
            raise RuntimeError(f"environment variable {self.cfg.api_key_env} is not set")
        return OpenAI(api_key=key, base_url=self.cfg.base_url, timeout=self.cfg.request_timeout,
                      max_retries=0)

    def _chat(self, client, messages, use_stop: bool = True) -> tuple[str, dict]:
        cfg, last = self.cfg, None
        kw = dict(model=cfg.model, messages=messages, temperature=cfg.temperature,
                  max_tokens=cfg.max_tokens)
        if use_stop and cfg.stop:
            kw["stop"] = list(cfg.stop)
        if cfg.extra_body:
            kw["extra_body"] = cfg.extra_body
        for i in range(len(cfg.backoff) + 1):
            try:
                resp = client.chat.completions.create(**kw)
                choice = resp.choices[0]
                msg = choice.message
                meta = {"finish_reason": _get(choice, "finish_reason"),
                        "model": _get(resp, "model"), "provider": _get(resp, "provider"),
                        "reasoning_chars": len(_get(msg, "reasoning_content") or _get(msg, "reasoning") or ""),
                        **usage_of(resp)}
                return (msg.content or ""), meta
            except Exception as e:  # rate limits / transient errors
                last = e
                if i < len(cfg.backoff):
                    time.sleep(cfg.backoff[i])
        raise RuntimeError(f"API failed after {len(cfg.backoff) + 1} tries: {last}")

    # ---------------------------------------------------------------- run ---
    def run(self, task: Task, skills: Sequence[Skill], repeat: int) -> EpisodeResult:
        cfg = self.cfg
        system = self.system_prompt(task.task_type, skills)
        env = self._make_env(task.gamefile, cfg.max_steps)
        client = self._client()
        t0 = time.time()
        totals = {"prompt_tokens": 0, "completion_tokens": 0, "cache_hit_tokens": 0,
                  "reasoning_tokens": 0, "reasoning_chars": 0, "cost_usd": 0.0, "llm_calls": 0}
        cost_reported = True
        models, providers, events = set(), set(), []
        try:
            obs, info = env.reset()
            ob = "\n".join(obs[0].split("\n\n")[1:])  # drop the TextWorld banner
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": self._user_msg(ob, info)}]
            transcript, won, steps = [], False, 0

            def call(use_stop):
                nonlocal cost_reported
                text, meta = self._chat(client, messages, use_stop)
                for k in ("prompt_tokens", "completion_tokens", "cache_hit_tokens",
                          "reasoning_tokens", "reasoning_chars"):
                    totals[k] += meta[k]
                totals["llm_calls"] += 1
                if meta["cost_usd"] is None:
                    cost_reported = False
                else:
                    totals["cost_usd"] += meta["cost_usd"]
                models.add(meta["model"])
                providers.add(meta["provider"])
                return text, meta

            while steps < cfg.max_steps and not won:
                raw, meta = call(True)
                line, requery = first_line(raw), None
                if not line:  # e.g. the output started with the stop sequence
                    raw2, meta2 = call(False)
                    line = first_line(raw2)
                    requery = {"raw": raw2, "finish_reason": meta2["finish_reason"]}
                    events.append({"turn": steps + 1, "event": "empty_requery", "recovered": bool(line)})
                    if not line:
                        line = "look"
                        events.append({"turn": steps + 1, "event": "empty_fallback_look"})
                steps += 1
                if line.lower().startswith("think:"):
                    ob, done = "OK.", False
                    env_cmd = None
                else:
                    env_cmd = to_env_command(line)
                    obs, _, dones, info = env.step([env_cmd])
                    ob, done = obs[0], dones[0]
                    won = bool(info["won"][0])
                transcript.append({"turn": steps, "model_output": raw, "action": line,
                                   "env_action": env_cmd if env_cmd != line else None, "observation": ob,
                                   "finish_reason": meta["finish_reason"], "requery": requery,
                                   "usage": {k: meta[k] for k in ("prompt_tokens", "completion_tokens",
                                                                  "cache_hit_tokens", "reasoning_tokens")}})
                messages.append({"role": "assistant", "content": line})
                messages.append({"role": "user", "content": self._user_msg(ob, info)})
                if done and not won:
                    break
        finally:
            env.close()

        extra = {**totals, "cost_usd": totals["cost_usd"] if cost_reported else None,
                 "models": sorted(m for m in models if m), "providers": sorted(p for p in providers if p),
                 "events": events, "seconds": round(time.time() - t0, 1),
                 "prompt_version": PROMPT_VERSION}
        if cfg.log_dir:
            p = (Path(cfg.log_dir) / library_key(skills, self.signature) / f"r{repeat}"
                 / (task.task_id.replace("/", "__") + ".json"))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"task": task.task_id, "task_type": task.task_type, "won": won,
                                     "steps": steps, "signature": json.loads(self.signature),
                                     "skill_ids": [s.id for s in skills], "messages": messages,
                                     "transcript": transcript, **extra}, indent=1))
        return EpisodeResult(task.task_id, won, steps, extra=extra)

    def _user_msg(self, ob: str, info) -> str:
        if self.cfg.show_admissible and info is not None:
            cmds = [c for c in info["admissible_commands"][0] if c not in ("look", "inventory")]
            return f"{ob}\nAdmissible actions: {', '.join(cmds)}"
        return ob

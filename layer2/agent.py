"""ReAct agent on ALFWorld with DeepSeek V3.2 and the skill library in the system prompt.

Settings follow the milestone: thinking off, temperature 0, 30-step budget.
If the team harness already has its own agent, wrap it in a class with
`executor` and `run(task, skills, repeat) -> EpisodeResult` and pass that to
the gate instead; nothing in Layer 2 depends on this file.

Two API options (both OpenAI-compatible):
  * OpenRouter: base_url=https://openrouter.ai/api/v1, model=deepseek/deepseek-v3.2,
                key in OPENROUTER_API_KEY
  * DeepSeek:   base_url=https://api.deepseek.com,      model=deepseek-chat
                (non-thinking mode of V3.2), key in DEEPSEEK_API_KEY
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .cache import EpisodeResult
from .skills import Skill, format_library, library_key
from .tasks import Task

SYSTEM_PROMPT = """You are an agent in a text-based household environment (ALFWorld). \
Your goal is to complete the task described in the first observation.

At each turn, reply with exactly ONE line, either:
  think: <your reasoning>
or an action, written exactly in one of these forms:
  go to {recep}
  take {obj} from {recep}
  put {obj} in/on {recep}
  open {recep}
  close {recep}
  toggle {obj_or_recep}
  clean {obj} with {recep}
  heat {obj} with {recep}
  cool {obj} with {recep}
  use {lamp}
  examine {obj_or_recep}
  inventory
  look
Use object ids exactly as they appear (e.g. "apple 1", "countertop 2"). \
If an action has no effect the environment replies "Nothing happens."
"""


@dataclass
class AgentConfig:
    model: str = "deepseek/deepseek-v3.2"
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    temperature: float = 0.0
    max_steps: int = 30                 # every model turn (think or action) counts as a step
    max_tokens: int = 256
    show_admissible: bool = False       # classic ReAct does not list admissible actions
    log_dir: str | None = "results/transcripts"
    request_timeout: float = 60.0
    api_retries: int = 5
    extra_body: dict | None = None      # e.g. {"provider": {"order": ["DeepSeek"]}} on OpenRouter


class AlfworldReactRunner:
    """Picklable runner: one fresh ALFWorld env per episode (safe in a process pool)."""

    executor = "process"

    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg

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
            raise RuntimeError(f"set {self.cfg.api_key_env}")
        return OpenAI(api_key=key, base_url=self.cfg.base_url, timeout=self.cfg.request_timeout)

    def _chat(self, client, messages) -> tuple[str, dict]:
        last = None
        for i in range(self.cfg.api_retries):
            try:
                kw = dict(model=self.cfg.model, messages=messages,
                          temperature=self.cfg.temperature, max_tokens=self.cfg.max_tokens)
                if self.cfg.extra_body:
                    kw["extra_body"] = self.cfg.extra_body
                resp = client.chat.completions.create(**kw)
                usage = resp.usage.model_dump() if resp.usage else {}
                return (resp.choices[0].message.content or "").strip(), usage
            except Exception as e:  # rate limits / transient errors
                last = e
                time.sleep(min(60, 2 ** i))
        raise RuntimeError(f"API failed after {self.cfg.api_retries} tries: {last}")

    @staticmethod
    def _parse(reply: str) -> str:
        line = next((l for l in reply.splitlines() if l.strip()), "").strip()
        line = re.sub(r"^(>\s*|action\s*:\s*|act\s*:\s*)", "", line, flags=re.I).strip()
        return line.rstrip(".")

    # ---------------------------------------------------------------- run ---
    def run(self, task: Task, skills: Sequence[Skill], repeat: int) -> EpisodeResult:
        cfg = self.cfg
        system = SYSTEM_PROMPT
        lib = format_library(skills)
        if lib:
            system += "\n" + lib
        env = self._make_env(task.gamefile, cfg.max_steps)
        client = self._client()
        try:
            obs, info = env.reset()
            ob = "\n".join(obs[0].split("\n\n")[1:])  # drop the TextWorld banner
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": self._user_msg(ob, info)}]
            transcript, won, steps = [], False, 0
            tok_in = tok_out = 0
            while steps < cfg.max_steps and not won:
                reply, usage = self._chat(client, messages)
                tok_in += usage.get("prompt_tokens", 0) or 0
                tok_out += usage.get("completion_tokens", 0) or 0
                action = self._parse(reply)
                steps += 1
                if action.lower().startswith("think:"):
                    ob, done = "OK.", False
                else:
                    obs, _, dones, info = env.step([action])
                    ob, done = obs[0], dones[0]
                    won = bool(info["won"][0])
                transcript.append({"model": reply, "action": action, "obs": ob})
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": self._user_msg(ob, info)})
                if done and not won:
                    break
        finally:
            env.close()

        if cfg.log_dir:
            p = Path(cfg.log_dir) / library_key(skills) / f"r{repeat}" / (task.task_id.replace("/", "__") + ".json")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"task": task.task_id, "won": won, "steps": steps,
                                     "system": system, "transcript": transcript}, indent=1))
        return EpisodeResult(task.task_id, won, steps,
                             extra={"prompt_tokens": tok_in, "completion_tokens": tok_out})

    def _user_msg(self, ob: str, info) -> str:
        if self.cfg.show_admissible and info is not None:
            cmds = [c for c in info["admissible_commands"][0] if c not in ("look", "inventory")]
            return f"{ob}\nAdmissible actions: {', '.join(cmds)}"
        return ob

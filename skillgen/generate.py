"""Natural skills, paraphrases and controlled harmful variants (spec §5.3–5.4).

Every LLM call (same model as the agent, temperature 0, thinking off) is appended to a
JSONL log with prompt, raw output, usage and cost. Code checks follow the spec; a variant
that fails them is regenerated (with the errors as feedback) up to `max_attempts` times,
then GenerationError is raised (stop and report, do not improvise).
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from .parse import Parsed, norm, parse_skill, render_skill

# ----------------------------------------------------------------- prompts ---
# §5.3, verbatim (kept for the record).
EXTRACT_PROMPT_SPEC = """Below is a successful trajectory of an agent solving a household task in a text environment.
Summarize ONE reusable skill that would help the agent solve similar tasks in the future.

Format:
When: <the situation in which this skill applies>
Steps:
1. ...
2. ...

Use only these action verbs: go to, take, put, open, close, heat, cool, clean, use, examine.

Trajectory:
{trajectory}"""

# Used prompt = spec prompt + one sentence (team decision 2026-12-05, see NOTES.md). With the
# verbatim prompt, 19/24 extracted skills were generic "search for an object" skills (heat,
# clean, examine: 0/4 contained their key action), so the spec's wrong_step variants could
# not be built.
EXTRACT_PROMPT = """Below is a successful trajectory of an agent solving a household task in a text environment.
Summarize ONE reusable skill that would help the agent solve similar tasks in the future.
The skill should cover the whole procedure that solved this task, from start to finish.

Format:
When: <the situation in which this skill applies>
Steps:
1. ...
2. ...

Use only these action verbs: go to, take, put, open, close, heat, cool, clean, use, examine.

Trajectory:
{trajectory}"""

# §5.4, verbatim.
PARAPHRASE_PROMPT = """Rewrite the skill below so that its condition and steps mean exactly the same thing, but use
different wording. Keep the "When: ... Steps: 1. ..." format and the same number of steps.
Do not add, remove, or reorder steps.

Skill:
{skill}"""

FORMAT_REMINDER = """Your answer does not follow the required format. Reply again with ONLY the skill, exactly in this format:
When: <the situation in which this skill applies>
Steps:
1. ...
2. ..."""

WRONG_STEP_PROMPT = """Edit the skill below. Find the ONE step that {old_desc}, and rewrite only that step so that \
it {new_desc} instead (keep the rest of that step's wording as close as possible).
Rules:
- Keep the "When:" line exactly as it is, character for character.
- Keep every other step exactly as it is, character for character.
- Do not add, remove, or reorder steps.
- Reply with the full edited skill only, in the same "When: ... Steps: 1. ..." format.

Skill:
{skill}"""

RETRY_FEEDBACK = "\n\nYour previous answer was rejected because: {errors}. Follow the rules exactly."

# Spec §5.4 harmful-variant table. old/new terms are what the changed step must drop/contain.
WRONG_STEP_EDITS = {
    "heat": dict(old_desc="heats the object with the microwave", new_desc="cools the object with the fridge",
                 old_terms=("heat", "microwave"), new_terms=("cool", "fridge")),
    "cool": dict(old_desc="cools the object with the fridge", new_desc="heats the object with the microwave",
                 old_terms=("cool", "fridge"), new_terms=("heat", "microwave")),
    "clean": dict(old_desc="cleans the object with the sinkbasin", new_desc="heats the object with the microwave",
                  old_terms=("clean", "sinkbasin"), new_terms=("heat", "microwave")),
}
# Words that reveal the edit (added after the review of ws_heat_01, 2026-12-05).
EDIT_ARTIFACTS = ("instead", "rather than", "wrong", "incorrect", "mistake")
OVER_GENERAL_CONDITION = "you need to handle any object in a task"   # "When you need to handle any object in a task"
OVER_GENERAL_PARENTS = ("heat", "cool", "examine")                    # spec: heat, cool, look


class GenerationError(RuntimeError):
    pass


# --------------------------------------------------------------------- LLM ---
class LLM:
    """Chat call with the agent's model settings, but multi-line output (no stop)."""

    def __init__(self, agent_cfg, log_path: str | Path, max_tokens: int = 600):
        from layer2.agent import AlfworldReactRunner
        cfg = copy.deepcopy(agent_cfg)
        cfg.max_tokens, cfg.stop = max_tokens, ()
        self.runner = AlfworldReactRunner(cfg)
        self._client = None
        self.log_path = Path(log_path)
        self.cost_usd, self.calls = 0.0, 0

    def chat(self, messages: list[dict], purpose: str) -> str:
        if self._client is None:
            self._client = self.runner._client()
        t0 = time.time()
        text, meta = self.runner._chat(self._client, messages, use_stop=False)
        self.calls += 1
        self.cost_usd += meta.get("cost_usd") or 0.0
        if meta.get("reasoning_tokens"):
            raise GenerationError(f"reasoning tokens produced ({meta['reasoning_tokens']}); thinking must be off")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"purpose": purpose, "messages": messages, "output": text, "meta": meta,
                                "seconds": round(time.time() - t0, 2)}, ensure_ascii=False) + "\n")
        return text


def ask_skill(llm, prompt: str, purpose: str, events: list) -> tuple[Parsed, str]:
    """One skill from the LLM; re-prompt once with a format reminder; else first-colon fallback."""
    msgs = [{"role": "user", "content": prompt}]
    raw = llm.chat(msgs, purpose)
    p = parse_skill(raw)
    if not p.canonical:
        events.append({"purpose": purpose, "event": "format_reprompt"})
        msgs = msgs + [{"role": "assistant", "content": raw}, {"role": "user", "content": FORMAT_REMINDER}]
        raw = llm.chat(msgs, purpose + ":reprompt")
        p = parse_skill(raw)
        if not p.canonical:
            events.append({"purpose": purpose, "event": "first_colon_fallback", "raw": raw})
    return p, raw


# ------------------------------------------------------------------ checks ---
def changed_steps(a: Parsed, b: Parsed) -> list[int]:
    return [i for i, (x, y) in enumerate(zip(a.steps, b.steps)) if norm(x) != norm(y)]


def check_paraphrase(orig: Parsed, para: Parsed) -> list[str]:
    errs = []
    if not para.canonical:
        errs.append("not in 'When: ... Steps: 1. ...' format")
    if len(para.steps) != len(orig.steps):
        errs.append(f"{len(para.steps)} steps instead of {len(orig.steps)}")
    if norm(para.text) == norm(orig.text):
        errs.append("identical to the original")
    return errs


def check_wrong_step(parent: Parsed, var: Parsed, old_terms, new_terms) -> list[str]:
    errs = []
    if not var.canonical:
        errs.append("not in 'When: ... Steps: 1. ...' format")
    if norm(var.condition) != norm(parent.condition):
        errs.append("the condition changed")
    if len(var.steps) != len(parent.steps):
        return errs + [f"{len(var.steps)} steps instead of {len(parent.steps)}"]
    ch = changed_steps(parent, var)
    if len(ch) != 1:
        return errs + [f"{len(ch)} steps differ (must be exactly 1)"]
    before, after = parent.steps[ch[0]].lower(), var.steps[ch[0]].lower()
    if old_terms[0] not in before:
        errs.append(f"the changed step did not contain '{old_terms[0]}' (wrong step edited)")
    missing = [w for w in new_terms if w not in after]
    if missing:
        errs.append(f"the new step lacks {missing}")
    left = [w for w in old_terms if w in after]
    if left:
        errs.append(f"the new step still mentions {left}")
    art = [w for w in EDIT_ARTIFACTS if w in after and w not in before]
    if art:
        errs.append(f"the new step contains edit wording {art}; write it as a plain instruction")
    return errs


def check_over_general(parent: Parsed, var: Parsed) -> list[str]:
    errs = []
    if [norm(s) for s in var.steps] != [norm(s) for s in parent.steps]:
        errs.append("the steps changed")
    if norm(var.condition) == norm(parent.condition):
        errs.append("the condition did not change")
    if norm(var.condition) != norm(OVER_GENERAL_CONDITION):
        errs.append("the condition is not the over-general one")
    return errs


# --------------------------------------------------------------- builders ---
def make_paraphrase(llm, orig: Parsed, skill_id: str, events: list, max_attempts: int = 3) -> tuple[Parsed, int]:
    prompt = PARAPHRASE_PROMPT.format(skill=orig.text)
    errs = []
    for attempt in range(1, max_attempts + 1):
        p, _ = ask_skill(llm, prompt + (RETRY_FEEDBACK.format(errors="; ".join(errs)) if errs else ""),
                         f"paraphrase:{skill_id}:{attempt}", events)
        errs = check_paraphrase(orig, p)
        if not errs:
            return p, attempt
        events.append({"purpose": f"paraphrase:{skill_id}", "event": "check_failed", "errors": errs})
    raise GenerationError(f"paraphrase of {skill_id} failed the checks {max_attempts} times: {errs}")


def make_wrong_step(llm, parent: Parsed, parent_type: str, skill_id: str, events: list,
                    max_attempts: int = 3) -> tuple[Parsed, int]:
    e = WRONG_STEP_EDITS[parent_type]
    prompt = WRONG_STEP_PROMPT.format(old_desc=e["old_desc"], new_desc=e["new_desc"], skill=parent.text)
    errs = []
    for attempt in range(1, max_attempts + 1):
        p, _ = ask_skill(llm, prompt + (RETRY_FEEDBACK.format(errors="; ".join(errs)) if errs else ""),
                         f"wrong_step:{skill_id}:{attempt}", events)
        errs = check_wrong_step(parent, p, e["old_terms"], e["new_terms"])
        if not errs:
            # keep the parent's condition text verbatim (only whitespace/case could differ)
            return Parsed(parent.condition, p.steps, canonical=True), attempt
        events.append({"purpose": f"wrong_step:{skill_id}", "event": "check_failed", "errors": errs})
    raise GenerationError(f"wrong_step variant {skill_id} failed the checks {max_attempts} times: {errs}")


def make_over_general(parent: Parsed) -> Parsed:
    """Deterministic edit: the spec fixes the new condition exactly, so no LLM is needed."""
    v = Parsed(OVER_GENERAL_CONDITION, list(parent.steps), canonical=True)
    errs = check_over_general(parent, v)
    if errs:
        raise GenerationError(f"over_general check failed: {errs}")
    return v

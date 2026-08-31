# src/memory/step_memory_reward_utils.py
"""
Utilities for scoring step-wise memories with an LLM judge.

Context:
- Step-wise memory entries are SAR-like tuples saved by StepWiseMemorySystem, e.g.:
    {
        "trigger_state_raw": "STATE_SIG: INIT:[...] Q:[...] PREV_ACT:[...] PREV_OBS:[...]",
        "trigger_embedding": [...],
        "action_skeleton": "TOOL:EXECUTE SQL:[...]",
        "action_result_raw": "short observation text...",
        "outcome_type": "POSITIVE" | "NEGATIVE",
        "note": "Auto-saved step memory."
    }

Goal:
- Given a CURRENT agent state (at some step) and ONE candidate step memory entry,
  ask an LLM: "How useful is this memory to surface *right now* as guidance or
  warning for what to do next?"

- For each rubric principle, the LLM must provide:
  - a score in [0, 5], and
  - a one-sentence explanation (reason).

This module does NOT call Azure/OpenAI directly. It only builds prompts and
parses responses so you can plug it into your existing clients.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple


# Types (loose to avoid circular imports)
StepStateLike = Dict[str, Any]         # e.g. {"initial_query": ..., "current_query_context": ..., "prev_action": ..., "prev_obs": ...}
StepMemoryEntryLike = Dict[str, Any]   # a JSONL row from StepWiseMemorySystem


# ──────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT
# ──────────────────────────────────────────────────────────────────────────────

STEP_MEMORY_RUBRIC_SYSTEM_PROMPT = """
You are an expert coach for a Text-to-SQL agent.

In each evaluation, you see:

1) A CURRENT agent state (called CURRENT_STATE), with fields like:
   - initial_query: the original user question.
   - current_query_context: the query plus any clarifications so far.
   - prev_action: the last tool the agent used.
   - prev_observation: the last observation from the environment or user.

2) ONE step-wise memory from a past episode (called CANDIDATE_MEMORY_STEP), with:
   - trigger_state_raw: a compact signature of the state in which that past step occurred.
   - action_skeleton: a normalized description of the tool call taken in that step
     (e.g., "TOOL:EXECUTE SQL:[...]", "TOOL:ASK [CLARIFICATION]", "TOOL:GET_SCHEMA").
   - action_result_raw: a short snippet of what happened after that action
     (e.g., success, SQL error, clarified user answer, etc.).
   - outcome_type: a coarse label "POSITIVE" or "NEGATIVE" for that past step.
   - note: optional comments.

Your job:
- Judge how useful this step-wise memory would be if retrieved *now* in the CURRENT_STATE
  as a small hint for the agent.
- This hint can be:
  - Positive guidance: "This kind of action worked well before in a similar state."
  - Negative warning: "Avoid this kind of action; it produced a failure before."

IMPORTANT:
- You are NOT ranking among multiple memories here. You only see ONE candidate and judge it in isolation.
- Both POSITIVE and NEGATIVE past steps can be valuable:
  - A POSITIVE step is good as a pattern to imitate.
  - A NEGATIVE step is good as a warning to avoid repeating the mistake.
- For EACH rubric principle, you MUST:
  - provide a numerical score between 0 and 5 (inclusive),
  - AND a one-sentence explanation (reason) for that score.

SCORING SCALE (for all rubric scores):

- 0 = not applicable / useless / completely wrong
- 1 = very weak
- 2 = weak to moderate
- 3 = moderate / acceptable
- 4 = strong
- 5 = extremely strong / ideal

RUBRIC PRINCIPLES (each must have { "score": 0-5, "reason": "..." }):

1) state_match
   - How similar is the CURRENT_STATE to the trigger_state_raw of this memory?
   - Consider query intent, ambiguity, and the previous action/observation.
   - 0 = completely different situation; the memory comes from an unrelated context.
   - 5 = almost the same state; the memory was recorded in a very similar situation.

2) actionability_value
   - If we SHOW this memory to the agent, how strongly does it provide useful behavioral guidance
     (either as something to imitate, or as something to avoid)?
   - High when the memory clearly suggests a good next action OR a clear mistake to avoid
     in states like the CURRENT_STATE.
   - 0 = the memory provides essentially no actionable guidance here.
   - 5 = extremely strong, concrete guidance for what to do or not do next.

3) pattern_generalizability
   - How general is the pattern implied by this memory (either positive or negative)?
   - 0 = extremely specific to a single query/dataset/id; unlikely to transfer.
   - 5 = broadly applicable pattern for many similar Text-to-SQL situations.

4) outcome_reliability
   - How reliable is this memory as evidence for what to do or avoid?
   - Consider:
     - Does action_result_raw clearly support the outcome (positive or negative)?
     - Does outcome_type match what actually happened?
   - 0 = noisy, ambiguous, or unreliable.
   - 5 = clear and trustworthy signal.

5) clarity_for_agent
   - If we compress this step into 1–3 lines of "tip text" for the agent, how easy
     is it for the agent to understand what behavior is being recommended or avoided?
   - 0 = very hard to explain; cryptic or confusing.
   - 5 = crystal clear guidance or warning.

6) confidence_in_assessment
   - How confident are you in your own judgments for this memory, especially for
     state_match, actionability_value, and overall_utility, given the available information?
   - Consider ambiguity or missing information in CURRENT_STATE and CANDIDATE_MEMORY_STEP.
   - 0 = extremely uncertain; the scores above are mostly guesses.
   - 5 = very confident; the situation and memory are clear and well supported.

7) overall_utility
   - Your overall judgment (0–5) of how valuable it is to retrieve THIS memory
     for THIS CURRENT_STATE.
   - It should go up when:
     - state_match is high, AND
     - actionability_value is high, AND
     - pattern_generalizability and outcome_reliability are reasonably high.
   - 0 = do not retrieve; essentially useless or risky.
   - 5 = very strong candidate to retrieve as guidance or warning.

BINARY FLAGS:

- recommend_injection:
  - true  if you think this memory should be retrieved and shown to the agent
    in this CURRENT_STATE.
  - false if it should generally be skipped.

- use_as_warning_only:
  - true  if its main value is as a "do NOT repeat this mistake" warning
    (typically when outcome_type is NEGATIVE).
  - false if it is mainly a positive pattern to imitate, or a balanced mix.

TEXT FEEDBACK:

- one_sentence_summary:
  - One sentence summarizing why this memory is or isn't useful here.

- how_to_use:
  - A short note describing how the selector should use this memory, e.g.:
    - "Use as a positive template for executing a grouped aggregation after schema inspection."
    - "Use only as a warning about executing complex SQL before clarifying the time window."
    - "Skip in most cases; too specific to a different schema."

OUTPUT FORMAT (STRICT):

You must respond with a SINGLE JSON object and nothing else.
Do NOT wrap it in Markdown code fences.

The JSON must match this schema (scores 0–5, reasons are one sentence):

{
  "rubric": {
    "state_match": {
      "score": number,   // 0 to 5
      "reason": string   // one sentence
    },
    "actionability_value": {
      "score": number,   // 0 to 5
      "reason": string
    },
    "pattern_generalizability": {
      "score": number,   // 0 to 5
      "reason": string
    },
    "outcome_reliability": {
      "score": number,   // 0 to 5
      "reason": string
    },
    "clarity_for_agent": {
      "score": number,   // 0 to 5
      "reason": string
    },
    "confidence_in_assessment": {
      "score": number,   // 0 to 5
      "reason": string
    },
    "overall_utility": {
      "score": number,   // 0 to 5
      "reason": string
    }
  },
  "binary_flags": {
    "recommend_injection": boolean,
    "use_as_warning_only": boolean
  },
  "text_feedback": {
    "one_sentence_summary": string,
    "how_to_use": string
  }
}

All scores must be in [0, 5].
Each reason must be a single concise sentence.
Return ONLY this JSON object as plain text.
"""


# Python-side JSON schema (optional validation / reference)
STEP_MEMORY_RUBRIC_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "rubric": {
            "type": "object",
            "properties": {
                "state_match": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "number", "minimum": 0.0, "maximum": 5.0},
                        "reason": {"type": "string"},
                    },
                    "required": ["score", "reason"],
                    "additionalProperties": False,
                },
                "actionability_value": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "number", "minimum": 0.0, "maximum": 5.0},
                        "reason": {"type": "string"},
                    },
                    "required": ["score", "reason"],
                    "additionalProperties": False,
                },
                "pattern_generalizability": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "number", "minimum": 0.0, "maximum": 5.0},
                        "reason": {"type": "string"},
                    },
                    "required": ["score", "reason"],
                    "additionalProperties": False,
                },
                "outcome_reliability": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "number", "minimum": 0.0, "maximum": 5.0},
                        "reason": {"type": "string"},
                    },
                    "required": ["score", "reason"],
                    "additionalProperties": False,
                },
                "clarity_for_agent": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "number", "minimum": 0.0, "maximum": 5.0},
                        "reason": {"type": "string"},
                    },
                    "required": ["score", "reason"],
                    "additionalProperties": False,
                },
                "confidence_in_assessment": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "number", "minimum": 0.0, "maximum": 5.0},
                        "reason": {"type": "string"},
                    },
                    "required": ["score", "reason"],
                    "additionalProperties": False,
                },
                "overall_utility": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "number", "minimum": 0.0, "maximum": 5.0},
                        "reason": {"type": "string"},
                    },
                    "required": ["score", "reason"],
                    "additionalProperties": False,
                },
            },
            "required": [
                "state_match",
                "actionability_value",
                "pattern_generalizability",
                "outcome_reliability",
                "clarity_for_agent",
                "confidence_in_assessment",
                "overall_utility",
            ],
            "additionalProperties": False,
        },
        "binary_flags": {
            "type": "object",
            "properties": {
                "recommend_injection": {"type": "boolean"},
                "use_as_warning_only": {"type": "boolean"},
            },
            "required": ["recommend_injection", "use_as_warning_only"],
            "additionalProperties": False,
        },
        "text_feedback": {
            "type": "object",
            "properties": {
                "one_sentence_summary": {"type": "string"},
                "how_to_use": {"type": "string"},
            },
            "required": ["one_sentence_summary", "how_to_use"],
            "additionalProperties": False,
        },
    },
    "required": ["rubric", "binary_flags", "text_feedback"],
    "additionalProperties": False,
}


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS TO BUILD PROMPTS
# ──────────────────────────────────────────────────────────────────────────────

def _state_to_brief_text(state: StepStateLike) -> str:
    """
    Convert a step 'state blob' into a compact textual summary for the judge.

    Expected keys (optional, best-effort):
      - initial_query
      - current_query_context
      - prev_action
      - prev_obs
    """
    iq = (state.get("initial_query") or "").strip()
    cq = (state.get("current_query_context") or "").strip()
    pa = (state.get("prev_action") or "").strip()
    po = (state.get("prev_obs") or "").strip()

    lines: List[str] = []
    if iq:
        lines.append(f"initial_query: {iq}")
    if cq and cq != iq:
        lines.append(f"current_query_context: {cq}")
    if pa:
        lines.append(f"prev_action: {pa}")
    if po:
        lines.append(f"prev_observation: {po}")

    if not lines:
        # Fallback: just JSON dump the state if nothing else is present
        lines.append(f"(raw_state) {json.dumps(state, ensure_ascii=False)[:500]}")

    return "\n".join(lines)


def _step_memory_to_brief_text(mem: StepMemoryEntryLike) -> str:
    """
    Convert a step-wise memory entry into a compact textual summary for the judge.

    Expected keys:
      - trigger_state_raw
      - action_skeleton
      - action_result_raw
      - outcome_type
      - note
    """
    ts = (mem.get("trigger_state_raw") or "").strip()
    act = (mem.get("action_skeleton") or "").strip()
    res = (mem.get("action_result_raw") or "").strip()
    out = (mem.get("outcome_type") or "UNKNOWN").strip()
    note = (mem.get("note") or "").strip()

    # Light truncation to keep prompts under control
    max_state_chars = 400
    max_res_chars = 400
    max_note_chars = 200

    if len(ts) > max_state_chars:
        ts = ts[: max_state_chars - 3] + "..."
    if len(res) > max_res_chars:
        res = res[: max_res_chars - 3] + "..."
    if len(note) > max_note_chars:
        note = note[: max_note_chars - 3] + "..."

    lines: List[str] = []
    lines.append(f"trigger_state_raw: {ts}")
    lines.append(f"action_skeleton: {act}")
    lines.append(f"action_result_raw: {res}")
    lines.append(f"outcome_type: {out}")
    if note:
        lines.append(f"note: {note}")

    return "\n".join(lines)


def build_step_memory_rubric_user_prompt(
    current_state: StepStateLike,
    candidate_memory: StepMemoryEntryLike,
) -> str:
    """
    Build the 'user' part of the prompt for the step-wise memory rubric LLM.

    Example usage:

        from step_memory_reward_utils import (
            STEP_MEMORY_RUBRIC_SYSTEM_PROMPT,
            build_step_memory_rubric_user_prompt,
        )

        messages = [
            {"role": "system", "content": STEP_MEMORY_RUBRIC_SYSTEM_PROMPT},
            {"role": "user", "content": build_step_memory_rubric_user_prompt(state, mem)},
        ]
        resp = client.chat.completions.create(
            model="gpt-4o-akozubek",
            messages=messages,
            temperature=0.0,
            max_tokens=512,
        )
    """
    state_text = _state_to_brief_text(current_state)
    mem_text = _step_memory_to_brief_text(candidate_memory)

    prompt = f"""
[CURRENT_STATE]
{state_text}

[CANDIDATE_MEMORY_STEP]
{mem_text}

Your job: evaluate how useful this past step is as guidance or warning
for the CURRENT_STATE, using the rubric described in the system message.
For each principle, return a score in [0, 5] and a one-sentence reason.
Return ONLY the JSON object, with the exact schema specified.
""".strip()

    return prompt


def build_step_memory_rubric_messages(
    current_state: StepStateLike,
    candidate_memory: StepMemoryEntryLike,
) -> List[Dict[str, str]]:
    """
    Convenience helper: return the messages list ready to send to Azure/OpenAI.

    Example:

        from step_memory_reward_utils import (
            STEP_MEMORY_RUBRIC_SYSTEM_PROMPT,
            build_step_memory_rubric_messages,
        )

        messages = build_step_memory_rubric_messages(state_blob, step_mem)
        resp = client.chat.completions.create(
            model="gpt-4o-akozubek",
            messages=messages,
            temperature=0.0,
            max_tokens=512,
        )
    """
    return [
        {"role": "system", "content": STEP_MEMORY_RUBRIC_SYSTEM_PROMPT},
        {"role": "user", "content": build_step_memory_rubric_user_prompt(current_state, candidate_memory)},
    ]


# ──────────────────────────────────────────────────────────────────────────────
# RESPONSE PARSER
# ──────────────────────────────────────────────────────────────────────────────

def extract_json_from_generated_text(generated_text: str) -> Optional[Dict[str, Any]]:
    """
    Robustly extract the JSON rubric object from model-generated text.

    Handles:
    - <think>...</think> reasoning blocks (produced by GRPO-trained models)
    - Markdown code fences (```json ... ```)
    - Bare JSON starting with '{'
    - Truncated JSON (repair by balancing braces)

    This matches the extraction logic in prm_eval_scores.py so that LocalPRMScorer
    and prm_eval_scores produce identical parsing behavior.
    """
    text = generated_text

    # Strip thinking block if present.  Handle both <think>...</think> and
    # bare </think> (when the chat template's generation prompt already
    # includes the opening <think> token, e.g. DeepSeek-R1).
    think_end = text.find("</think>")
    if think_end != -1:
        text = text[think_end + len("</think>"):]

    text = text.strip()

    # Try clean Markdown JSON block
    markdown_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if markdown_match:
        return json.loads(markdown_match.group(1))

    # Standard heuristic: first '{' to last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start: end + 1])

    # Repair truncated JSON
    if start != -1:
        candidate = text[start:]
        if candidate.count('"') % 2 != 0:
            candidate += '"'
        open_braces = candidate.count('{')
        close_braces = candidate.count('}')
        if open_braces > close_braces:
            candidate += '}' * (open_braces - close_braces)
        return json.loads(candidate)

    return None


def parse_step_memory_rubric_response(raw_text: str) -> Dict[str, Any]:
    """
    Parse the LLM response for a step-wise memory rubric.

    - Expects `raw_text` to be a JSON string matching STEP_MEMORY_RUBRIC_SCHEMA.
    - If parsing fails, returns a safe default with zeros and recommend_injection=False.

    Returns a dict:

        {
          "rubric": {
            "<principle>": {
              "score": float in [0, 5],
              "reason": str
            },
            ...
          },
          "binary_flags": {...},
          "text_feedback": {...}
        }

    Example of turning this into a scalar reward (normalize 0-5 to 0-1 if you like):

        data = parse_step_memory_rubric_response(resp.choices[0].message.content)
        r = data["rubric"]
        overall = r["overall_utility"]["score"] / 5.0
        state_match = r["state_match"]["score"] / 5.0
        actionability = r["actionability_value"]["score"] / 5.0
        generalizability = r["pattern_generalizability"]["score"] / 5.0
        confidence = r["confidence_in_assessment"]["score"] / 5.0

        reward = (
            0.30 * overall +
            0.25 * state_match +
            0.25 * actionability +
            0.10 * generalizability +
            0.10 * confidence
        )
    """
    # Fallback default
    def _default() -> Dict[str, Any]:
        base_rubric = {
            "state_match": {"score": 0.0, "reason": ""},
            "actionability_value": {"score": 0.0, "reason": ""},
            "pattern_generalizability": {"score": 0.0, "reason": ""},
            "outcome_reliability": {"score": 0.0, "reason": ""},
            "clarity_for_agent": {"score": 0.0, "reason": ""},
            "confidence_in_assessment": {"score": 0.0, "reason": ""},
            "overall_utility": {"score": 0.0, "reason": ""},
        }
        return {
            "rubric": base_rubric,
            "binary_flags": {
                "recommend_injection": False,
                "use_as_warning_only": False,
            },
            "text_feedback": {
                "one_sentence_summary": "Failed to parse step-memory rubric JSON.",
                "how_to_use": "Treat this memory as low-utility by default.",
            },
        }

    try:
        obj = json.loads(raw_text)
    except Exception:
        return _default()

    if not isinstance(obj, dict):
        return _default()

    raw_rubric = obj.get("rubric", {})
    if not isinstance(raw_rubric, dict):
        raw_rubric = {}
    raw_flags = obj.get("binary_flags", {})
    if not isinstance(raw_flags, dict):
        raw_flags = {}
    raw_text_fb = obj.get("text_feedback", {})
    if not isinstance(raw_text_fb, dict):
        raw_text_fb = {}

    # Principles we expect
    principle_names = [
        "state_match",
        "actionability_value",
        "pattern_generalizability",
        "outcome_reliability",
        "clarity_for_agent",
        "confidence_in_assessment",
        "overall_utility",
    ]

    def _get_score(v: Any) -> float:
        try:
            x = float(v)
        except Exception:
            return 0.0
        if x < 0.0:
            return 0.0
        if x > 5.0:
            return 5.0
        return x

    cleaned_rubric: Dict[str, Dict[str, Any]] = {}
    for name in principle_names:
        entry = raw_rubric.get(name, {})
        if not isinstance(entry, dict):
            entry = {}
        score = _get_score(entry.get("score", 0.0))
        reason = str(entry.get("reason", "")).strip()
        cleaned_rubric[name] = {"score": score, "reason": reason}

    cleaned = {
        "rubric": cleaned_rubric,
        "binary_flags": {
            "recommend_injection": bool(raw_flags.get("recommend_injection", False)),
            "use_as_warning_only": bool(raw_flags.get("use_as_warning_only", False)),
        },
        "text_feedback": {
            "one_sentence_summary": str(raw_text_fb.get("one_sentence_summary", "")),
            "how_to_use": str(raw_text_fb.get("how_to_use", "")),
        },
    }

    return cleaned


# ──────────────────────────────────────────────────────────────────────────────
# Local PRM scorer (wraps a trained HuggingFace PRM model)
# ──────────────────────────────────────────────────────────────────────────────

class LocalPRMScorer:
    """
    Wraps a trained process reward model (from prm_grpo.sh) to score
    (state, memory) pairs on the GPU, as a drop-in replacement for the
    LLM-as-Judge API used by StepWiseMemorySystem.judge_memory_candidate().

    The model is loaded once at trainer start-up and reused across episodes.
    It accepts the same rubric-prompt format built by
    build_step_memory_rubric_messages() and produces the same weighted
    reward in [0, 1] as the API judge.

    Return signature mirrors judge_memory_candidate():
        score(state, memory) -> (reward: float, parsed_rubric: dict)
    """

    def __init__(
        self,
        model_path: str,
        device=None,
        max_new_tokens: int = 512,
        tokenizer_name_or_path: Optional[str] = None,
    ):
        import json
        import shutil
        import tempfile
        import torch
        import torch.distributed.tensor  # required for DTensor FSDP shard deserialization
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        if not model_path or not os.path.isdir(model_path):
            raise ValueError(
                f"[LocalPRMScorer] model_path does not exist or is not a directory: {model_path!r}. "
                "Please provide a valid HuggingFace checkpoint path via --prm_model_path."
            )

        self.max_new_tokens = max_new_tokens
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # When set, load tokenizer from this HF model (e.g. base model) instead of
        # from the checkpoint. Avoids Mistral regex warnings and ensures correct
        # tokenization when the PRM was trained from that base.
        if tokenizer_name_or_path and isinstance(tokenizer_name_or_path, str):
            load_tokenizer_from = tokenizer_name_or_path.strip() or None
        else:
            load_tokenizer_from = None

        # Detect verl GRPO checkpoint layout:
        #   model_path/actor/fsdp_config.json  -> FSDP shards
        #   model_path/actor/huggingface/       -> proper HF config.json with model_type
        # Standard HF checkpoints have config.json directly under model_path.
        actor_dir = os.path.join(model_path, "actor")
        hf_dir = os.path.join(actor_dir, "huggingface")
        fsdp_cfg_path = os.path.join(actor_dir, "fsdp_config.json")
        is_grpo_checkpoint = os.path.isfile(fsdp_cfg_path)

        if is_grpo_checkpoint:
            print(f"[LocalPRMScorer] Detected verl GRPO checkpoint at {model_path}")
            if load_tokenizer_from:
                print(f"[LocalPRMScorer] Loading tokenizer from base model: {load_tokenizer_from}")
                self.tokenizer = AutoTokenizer.from_pretrained(load_tokenizer_from, use_fast=False, trust_remote_code=True)
            else:
                print(f"[LocalPRMScorer] Loading tokenizer from {hf_dir} ...")
                # Workaround for transformers 4.57.2 bug: config.json is loaded as a
                # raw dict but `_config.model_type` is accessed as an attribute.
                # This is triggered when `transformers_version` in config.json is
                # <= "4.57.2". Strip it from a temp copy so the buggy branch is skipped.
                with tempfile.TemporaryDirectory() as _tok_tmp:
                    for _fname in os.listdir(hf_dir):
                        _src = os.path.join(hf_dir, _fname)
                        if os.path.isfile(_src):
                            shutil.copy2(_src, os.path.join(_tok_tmp, _fname))
                    _cfg_p = os.path.join(_tok_tmp, "config.json")
                    if os.path.exists(_cfg_p):
                        with open(_cfg_p) as _f:
                            _cfg_data = json.load(_f)
                        _cfg_data.pop("transformers_version", None)
                        with open(_cfg_p, "w") as _f:
                            json.dump(_cfg_data, _f)
                    self.tokenizer = AutoTokenizer.from_pretrained(_tok_tmp, use_fast=False, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            with open(fsdp_cfg_path) as f:
                fsdp_cfg = json.load(f)
            world_size: int = fsdp_cfg["world_size"]
            print(f"[LocalPRMScorer] Merging {world_size} FSDP shards ...")

            rank_dicts = []
            for rank in range(world_size):
                shard_path = os.path.join(actor_dir, f"model_world_size_{world_size}_rank_{rank}.pt")
                if not os.path.exists(shard_path):
                    raise FileNotFoundError(f"[LocalPRMScorer] Shard not found: {shard_path}")
                print(f"[LocalPRMScorer]   Loading shard rank {rank} ...")
                rank_dicts.append(torch.load(shard_path, map_location="cpu", weights_only=False))

            merged_state_dict: Dict[str, torch.Tensor] = {}
            for key in rank_dicts[0].keys():
                shards = []
                shard_dim = 0
                for rank_dict in rank_dicts:
                    dtensor_param = rank_dict[key]
                    local = dtensor_param.to_local()
                    for placement in dtensor_param.placements:
                        placement_str = str(placement)
                        if placement_str.startswith("Shard(dim="):
                            shard_dim = int(placement_str[len("Shard(dim="):-1])
                            break
                    shards.append(local)
                merged_state_dict[key] = torch.cat(shards, dim=shard_dim)

            print(f"[LocalPRMScorer] Instantiating model from config at {hf_dir} ...")
            config = AutoConfig.from_pretrained(hf_dir, trust_remote_code=True)
            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self.model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).to(dtype)
            missing, unexpected = self.model.load_state_dict(merged_state_dict, strict=False)
            if missing:
                print(f"[LocalPRMScorer] Warning: {len(missing)} missing keys in state_dict")
            if unexpected:
                print(f"[LocalPRMScorer] Warning: {len(unexpected)} unexpected keys in state_dict")
            self.model = self.model.to(self.device)
        else:
            if load_tokenizer_from:
                print(f"[LocalPRMScorer] Loading tokenizer from base model: {load_tokenizer_from}")
                self.tokenizer = AutoTokenizer.from_pretrained(load_tokenizer_from, use_fast=False, trust_remote_code=True)
            else:
                print(f"[LocalPRMScorer] Loading tokenizer from {model_path} ...")
                self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            print(f"[LocalPRMScorer] Loading model from {model_path} ...")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto" if torch.cuda.is_available() else "cpu",
                trust_remote_code=True,
            )

        self.model.eval()
        print(f"[LocalPRMScorer] Ready on device={self.device}.")

    def _prompt_text(
        self,
        current_state: Dict[str, Any],
        candidate_memory: Dict[str, Any],
    ) -> str:
        """Build the full prompt text for one (state, memory) pair (for scoring)."""
        state_text = (
            "[STATE]\n"
            f"initial_query: {(current_state.get('initial_query') or '').strip()}\n"
            f"current_query_context: {(current_state.get('current_query_context') or '').strip()}\n"
            f"prev_action: {(current_state.get('prev_action') or '').strip()}\n"
            f"prev_observation: {(current_state.get('prev_obs') or current_state.get('prev_observation') or '').strip()}\n"
        )
        memory_text = (
            "[MEMORY]\n"
            f"trigger_state_raw: {(candidate_memory.get('trigger_state_raw') or '').strip()}\n"
            f"action_skeleton: {(candidate_memory.get('action_skeleton') or '').strip()}\n"
            f"action_result_raw: {(candidate_memory.get('action_result_raw') or '').strip()}\n"
            f"outcome_type: {(candidate_memory.get('outcome_type') or '').strip()}\n"
            f"note: {(candidate_memory.get('note') or '').strip()}\n"
        )
        messages = [
            {"role": "system", "content": STEP_MEMORY_RUBRIC_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "[CURRENT_STATE]\n"
                    + state_text
                    + "\n\n[CANDIDATE_MEMORY_STEP]\n"
                    + memory_text
                    + "\n\nYour job: evaluate how useful this past step is as guidance or "
                    "warning for the CURRENT_STATE, using the rubric described above.\n"
                    "For each principle, return a score in [0, 5] and a one-sentence reason.\n"
                    "Return ONLY the JSON object, with the exact schema specified."
                ),
            },
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return "\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in messages
            ) + "\nASSISTANT:"

    def score(
        self,
        current_state: Dict[str, Any],
        candidate_memory: Dict[str, Any],
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Score a (state, memory) pair using the local PRM model.

        Args:
            current_state: dict with keys initial_query, current_query_context,
                           prev_action, prev_obs (same format as judge_memory_candidate).
            candidate_memory: a step-memory dict with keys trigger_state_raw,
                              action_skeleton, action_result_raw, outcome_type, note.

        Returns:
            (reward, parsed_rubric) matching the API of judge_memory_candidate().
        """
        import torch

        text = self._prompt_text(current_state, candidate_memory)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only the newly generated tokens (not the prompt)
        input_len = inputs.input_ids.shape[1]
        generated_text = self.tokenizer.decode(
            output_ids[0][input_len:],
            skip_special_tokens=True,
        ).strip()

        default = parse_step_memory_rubric_response("{}")

        # Use the robust extractor that handles <think>...</think> blocks and
        # markdown fences — matching the parsing logic in prm_eval_scores.py.
        try:
            obj = extract_json_from_generated_text(generated_text)
            if obj is None:
                raise ValueError("No JSON object found in model output.")
            parsed = parse_step_memory_rubric_response(json.dumps(obj))
            r = parsed["rubric"]
            # "state_match",
            # "actionability_value",
            # "pattern_generalizability",
            # "outcome_reliability",
            # "clarity_for_agent",
            # "confidence_in_assessment",
            # "overall_utility",
            overall = r["overall_utility"]["score"] / 5.0
            state_match = r["state_match"]["score"] / 5.0
            actionability = r["actionability_value"]["score"] / 5.0
            generalizability = r["pattern_generalizability"]["score"] / 5.0
            outcome_reliability = r["outcome_reliability"]["score"] / 5.0
            clarity_for_agent = r["clarity_for_agent"]["score"] / 5.0
            confidence = r["confidence_in_assessment"]["score"] / 5.0

            reward = (
                0.30 * overall
                + 0.25 * state_match
                + 0.25 * actionability
                + 0.10 * generalizability
                + 0.10 * confidence
            )
            return float(reward), parsed
        except Exception as e:
            print(f"[LocalPRMScorer] Rubric parsing failed: {e}")
            print(generated_text)
            return 0.0, default

    def score_batch(
        self,
        pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    ) -> List[Tuple[float, Dict[str, Any]]]:
        """
        Score multiple (state, memory) pairs in one batched forward.

        Args:
            pairs: list of (current_state, candidate_memory) with same shape as score().

        Returns:
            list of (reward, parsed_rubric) in the same order as pairs.
        """
        import torch

        if not pairs:
            return []
        default = parse_step_memory_rubric_response("{}")

        texts = [self._prompt_text(s, m) for s, m in pairs]
        input_ids_list = [
            self.tokenizer(t, return_tensors="pt").input_ids.squeeze(0)
            for t in texts
        ]
        max_len = max(ids.size(0) for ids in input_ids_list)
        pad_id = self.tokenizer.eos_token_id or 0
        padded = torch.full(
            (len(pairs), max_len),
            fill_value=pad_id,
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = torch.zeros((len(pairs), max_len), dtype=torch.long, device=self.device)
        for i, ids in enumerate(input_ids_list):
            ids = ids.to(self.device)
            L = ids.size(0)
            # Left-pad for decoder-only: real tokens at the end so generation is correct
            padded[i, -L:] = ids
            attention_mask[i, -L:] = 1

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=padded,
                attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )

        # With left-padding, new tokens start at max_len for all rows
        results = []
        for i in range(len(pairs)):
            generated_text = self.tokenizer.decode(
                output_ids[i][max_len:],
                skip_special_tokens=True,
            ).strip()
            try:
                obj = extract_json_from_generated_text(generated_text)
                if obj is None:
                    raise ValueError("No JSON object found.")
                parsed = parse_step_memory_rubric_response(json.dumps(obj))
                r = parsed["rubric"]
                reward = float(
                    0.30 * (r["overall_utility"]["score"] / 5.0)
                    + 0.25 * (r["state_match"]["score"] / 5.0)
                    + 0.25 * (r["actionability_value"]["score"] / 5.0)
                    + 0.10 * (r["pattern_generalizability"]["score"] / 5.0)
                    + 0.10 * (r["confidence_in_assessment"]["score"] / 5.0)
                )
                results.append((reward, parsed))
            except Exception:
                results.append((0.0, default))
        return results


class RemotePRMScorer:
    """
    Drop-in replacement for LocalPRMScorer for use in Ray rollout workers
    (CPU-only actors that cannot load the GPU model locally). Delegates
    score() to a queue serviced by a GPU-rank thread.

    Note: The current PPO dual-memory trainer does not use this; PRM scoring
    runs inside StepSelectorService on GPU. Kept for potential reuse elsewhere.
    """

    def __init__(self, queue_handle, timeout_s: float = 120.0):
        """
        Args:
            queue_handle: Ray actor handle for the scoring queue.
            timeout_s: How long to wait for a score response before giving up.
        """
        self._queue = queue_handle
        self.timeout_s = timeout_s

    def score(
        self,
        current_state: Dict[str, Any],
        candidate_memory: Dict[str, Any],
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Enqueue a scoring request and block until the GPU service loop responds.

        Returns:
            (reward, parsed_rubric) — same as LocalPRMScorer.score().
        """
        import ray
        import time

        default = parse_step_memory_rubric_response("{}")

        req = {
            "current_state": current_state,
            "candidate_memory": candidate_memory,
        }

        try:
            request_id = ray.get(self._queue.enqueue.remote(req))
        except Exception as e:
            print(f"[RemotePRMScorer] enqueue failed: {e}")
            return 0.0, default

        start = time.time()
        poll_interval = 0.05
        while True:
            try:
                resp = ray.get(self._queue.get_response.remote(request_id))
            except Exception as e:
                print(f"[RemotePRMScorer] get_response failed: {e}")
                return 0.0, default

            if resp is not None:
                parsed = resp.get("parsed") or default
                return float(resp.get("reward", 0.0)), parsed

            elapsed = time.time() - start
            if self.timeout_s > 0 and elapsed > self.timeout_s:
                print(f"[RemotePRMScorer] Timed out after {elapsed:.1f}s waiting for PRM score.")
                return 0.0, default

            time.sleep(poll_interval)
            poll_interval = min(poll_interval * 1.5, 2.0)

# prm_reward.py
"""
Custom reward function for PRM rubric generation with verl.

Usage in ppo_trainer.yaml (example overrides):

  data:
    train_files: /path/to/prm_train.parquet
    val_files: /path/to/prm_val.parquet
    prompt_key: prompt
    max_prompt_length: 2048
    max_response_length: 2048

  # Use function-based reward (no separate reward model)
  reward_model:
    enable: false

  custom_reward_function:
    path: /absolute/path/to/prm_reward.py
    name: compute_score
    reward_kwargs: {}   # optional extra kwargs

  # GRPO-specific bits (you will tune these)
  algorithm:
    adv_estimator: grpo         # use Group Relative Policy Optimization

  actor_rollout_ref:
    actor:
      use_kl_loss: true         # GRPO uses KL loss
      kl_loss_coef: 0.001
      kl_loss_type: low_var_kl
    rollout:
      n: 4                      # sample 4 responses per prompt for GRPO

You then run PPO/GRPO training with:

  python -m verl.trainer.main_ppo \
      trainer=config/ppo_trainer.yaml \
      actor_rollout_ref.model.path=/path/to/prm_sft_ckpt \
      custom_reward_function.path=/abs/path/to/prm_reward.py \
      custom_reward_function.name=compute_score
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Tuple


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """
    Try to extract the first {...} JSON object from arbitrary text and parse it.
    Includes fallback logic for Markdown blocks and truncated outputs.
    """
    if not text:
        return None

    # 1. Look for a clean Markdown JSON block first (models love doing this)
    markdown_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if markdown_match:
        return json.loads(markdown_match.group(1))

    # 2. Standard heuristic: substring from first '{' to last '}'
    start = text.find("{")
    end = text.rfind("}")
    
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        return json.loads(candidate)

    # 3. Repair logic for truncated outputs (e.g., hit max_response_length)
    if start != -1:
        # Take everything from the first '{' onwards
        candidate = text[start:]
        
        # Basic repair: close dangling strings
        if candidate.count('"') % 2 != 0:
            candidate += '"'
        
        # Basic repair: balance open and closed braces
        open_braces = candidate.count('{')
        close_braces = candidate.count('}')
        if open_braces > close_braces:
            candidate += '}' * (open_braces - close_braces)
            
        try:
            return json.loads(candidate)
        except Exception:
            return None

    return None


def _safe_json_loads(s: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(s)
    except Exception:
        return None


_REQUIRED_RUBRIC_DIMS = [
    "state_match",
    "actionability_value",
    "pattern_generalizability",
    "outcome_reliability",
    "clarity_for_agent",
    "confidence_in_assessment",
    "overall_utility",
]
_REQUIRED_BINARY_FLAGS = ["recommend_injection", "use_as_warning_only"]
_REQUIRED_TEXT_FIELDS = ["one_sentence_summary", "how_to_use"]


def _is_valid_generation(pred_obj: Optional[Dict[str, Any]]) -> bool:
    """
    Returns True iff pred_obj is a fully-formed rubric JSON matching the schema:
      - All 7 rubric dimensions present, each a dict with a numeric 'score'
      - Both binary_flags keys present
      - Both text_feedback keys present
    Any missing field makes the entire generation invalid.
    """
    if not isinstance(pred_obj, dict):
        return False

    rubric = pred_obj.get("rubric", {})
    if not isinstance(rubric, dict):
        return False
    for dim in _REQUIRED_RUBRIC_DIMS:
        dim_val = rubric.get(dim)
        if not isinstance(dim_val, dict):
            return False
        try:
            val = float(dim_val.get("score", None))
            if not (0.0 <= val <= 5.0):
                return False
        except (TypeError, ValueError):
            return False

    binary_flags = pred_obj.get("binary_flags", {})
    if not isinstance(binary_flags, dict):
        return False
    for flag in _REQUIRED_BINARY_FLAGS:
        if flag not in binary_flags:
            return False

    text_feedback = pred_obj.get("text_feedback", {})
    if not isinstance(text_feedback, dict):
        return False
    for field in _REQUIRED_TEXT_FIELDS:
        if field not in text_feedback:
            return False

    return True


def _tokenize(text: str) -> set[str]:
    """
    Very simple tokenization for explanation similarity:
    lowercase, split on non-letters/digits.
    """
    text = text.lower()
    tokens = re.split(r"[^a-z0-9]+", text)
    return {t for t in tokens if t}


# def _jaccard(a: str, b: str) -> float:
#     sa = _tokenize(a)
#     sb = _tokenize(b)
#     if not sa and not sb:
#         return 1.0
#     if not sa or not sb:
#         return 0.0
#     inter = len(sa & sb)
#     union = len(sa | sb)
#     return inter / union if union > 0 else 0.0
def _jaccard(a: str, b: str) -> float:
    """
    Computes Jaccard similarity with an anti-gaming brevity penalty.
    Prevents the model from outputting massive word-salads to inflate the score.
    """
    sa = _tokenize(a)
    sb = _tokenize(b)
    
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
        
    inter = len(sa & sb)
    union = len(sa | sb)
    base_score = inter / union if union > 0 else 0.0
    
    # Anti-gaming: Penalize if prediction has significantly more unique tokens than ground truth
    # We allow a 50% buffer (1.5x). Anything beyond that gets scaled down.
    length_ratio = len(sb) / max(1, len(sa))
    if length_ratio > 1.5:
        # Example: If model outputs 3x the tokens, penalty_factor is 1.5 / 3.0 = 0.5 (cuts score in half)
        penalty_factor = 1.5 / length_ratio
        base_score *= penalty_factor
        
    return base_score

def _score_numeric(gt: float, pred: float, max_score: float = 5.0) -> float:
    """
    Numeric score similarity in [0, 1].
    1 when equal, decreases linearly with absolute error.
    """
    diff = abs(float(gt) - float(pred))
    return max(0.0, 1.0 - diff / max_score)


def _score_boolean(gt: bool, pred: bool) -> float:
    return 1.0 if bool(gt) == bool(pred) else 0.0


def _score_dimension(
    gt_dim: Any,
    pred_dim: Any,
) -> float:
    """
    Score a single rubric dimension like state_match/actionability_value/...
    Combines numeric 'score' and textual 'reason', safely handling malformed types.
    """
    # Safely extract ground truth (trusting teacher data, but playing it safe)
    if isinstance(gt_dim, dict):
        try:
            gt_score = float(gt_dim.get("score", 0.0))
        except (ValueError, TypeError):
            gt_score = 0.0
        gt_reason = str(gt_dim.get("reason", "") or "")
    else:
        gt_score = 0.0
        gt_reason = ""

    # Safely extract prediction (model might output a float, string, or list instead of dict)
    if isinstance(pred_dim, dict):
        try:
            pred_score = float(pred_dim.get("score", 0.0))
        except (ValueError, TypeError):
            pred_score = 0.0
        pred_reason = str(pred_dim.get("reason", "") or "")
    elif isinstance(pred_dim, (float, int)):
        pred_score = float(pred_dim)
        pred_reason = ""
    else:
        pred_score = 0.0
        pred_reason = ""

    numeric = _score_numeric(gt_score, pred_score)
    text = _jaccard(gt_reason, pred_reason)

    # Weighted combination: numeric is more important.
    return 0.7 * numeric + 0.3 * text


def _compute_prm_reward(
    gt_obj: Dict[str, Any],
    pred_obj: Dict[str, Any],
) -> Tuple[float, float, float, float]:
    """
    Core reward: compare predicted rubric JSON to teacher rubric JSON.

    Returns:
        total_reward, rubric_score, flags_score, text_score
    """
    # 1) Rubric dimensions (scores + reasons)
    gt_rubric = gt_obj.get("rubric", {})
    pred_rubric = pred_obj.get("rubric", {})

    if not isinstance(gt_rubric, dict):
        gt_rubric = {}
    if not isinstance(pred_rubric, dict):
        pred_rubric = {}

    dim_scores = []
    for dim_name, gt_dim in gt_rubric.items():
        pred_dim = pred_rubric.get(dim_name, {})
        dim_scores.append(_score_dimension(gt_dim, pred_dim))

    rubric_score = sum(dim_scores) / len(dim_scores) if dim_scores else 0.0

    # 2) Binary flags
    gt_flags = gt_obj.get("binary_flags", {})
    pred_flags = pred_obj.get("binary_flags", {})

    if not isinstance(gt_flags, dict):
        gt_flags = {}
    if not isinstance(pred_flags, dict):
        pred_flags = {}

    flag_keys = ["recommend_injection", "use_as_warning_only"]
    flag_scores = []
    for k in flag_keys:
        if k in gt_flags and k in pred_flags:
            flag_scores.append(_score_boolean(gt_flags[k], pred_flags[k]))
    flags_score = sum(flag_scores) / len(flag_scores) if flag_scores else 0.0

    # 3) Text feedback (one_sentence_summary + how_to_use)
    gt_text = gt_obj.get("text_feedback", {})
    pred_text = pred_obj.get("text_feedback", {})

    if not isinstance(gt_text, dict):
        gt_text = {}
    if not isinstance(pred_text, dict):
        pred_text = {}

    tf_pairs = [
        ("one_sentence_summary", 0.5),
        ("how_to_use", 0.5),
    ]
    tf_scores = []
    for k, weight in tf_pairs:
        if k in gt_text and k in pred_text:
            tf_scores.append(weight * _jaccard(str(gt_text[k]), str(pred_text[k])))

    text_score = (
        sum(tf_scores) / sum(w for _, w in tf_pairs) if tf_scores else 0.0
    )

    # 4) Combine everything into [0, 1] reward
    reward = (
        0.7 * rubric_score
        + 0.2 * flags_score
        + 0.1 * text_score
    )
    total_reward = float(max(0.0, min(1.0, reward)))
    return total_reward, float(rubric_score), float(flags_score), float(text_score)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    Custom reward function entrypoint for Verl.

    Returns a dict so verl can log extra fields:
      - 'score'       : scalar reward actually used for RL
      - 'format_ok'   : 1 if generation is fully valid (all schema fields present), else 0
      - 'only_json'   : 1 if output is exactly a JSON object with no extra text, else 0
      - 'base_reward' : structured reward before only_json penalty
      - 'rubric_score', 'flags_score', 'text_score' : components

    A generation is valid only if it contains all 7 rubric dimensions (each with
    a numeric score), both binary_flags, and both text_feedback fields. Anything
    less returns score=-1.0.
    """
    gt_obj = _safe_json_loads(ground_truth)
    pred_obj = _extract_json_object(solution_str)

    if gt_obj is None:
        # Something is wrong with dataset; better to crash hard than silently mis-train.
        raise ValueError(
            f"Invalid ground_truth JSON in PRM reward: {ground_truth[:200]}"
        )

    # format_ok: fully-valid generation (all required schema fields present).
    format_ok = _is_valid_generation(pred_obj)
    if not format_ok:
        return {
            "score": -1.0,
            "format_ok": 0.0,
            "only_json": 0.0,
            "base_reward": 0.0,
            "rubric_score": 0.0,
            "flags_score": 0.0,
            "text_score": 0.0,
        }

    # Compute structured reward + components.
    base_reward, rubric_score, flags_score, text_score = _compute_prm_reward(
        gt_obj, pred_obj
    )

    # Check if the model produced *only* JSON (no extra text, no <think> blocks).
    stripped = solution_str.strip()
    try:
        parsed_exact = json.loads(stripped)
        only_json = isinstance(parsed_exact, dict)
    except Exception:
        only_json = False

    final_reward = base_reward

    if not only_json:
        # Subtract heavily if there is any text outside the JSON (including <think> blocks).
        final_reward -= 0.5

    # Main reward and extra logging fields.
    return {
        "score": float(max(-1.0, min(1.0, final_reward))),  # what PPO actually uses
        "format_ok": float(format_ok),
        "only_json": 1.0 if only_json else 0.0,
        "base_reward": float(base_reward),
        "rubric_score": float(rubric_score),
        "flags_score": float(flags_score),
        "text_score": float(text_score),
    }
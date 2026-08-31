#!/usr/bin/env python
import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed.tensor  # required for loading DTensor FSDP shards
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Adjust import path so we can use your utils.py
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from prm_training.utils import (
    load_prm_jsonl,
    build_prm_chat_messages,
    PRMExample,
)

SCORE_KEYS = [
    "state_match",
    "actionability_value",
    "pattern_generalizability",
    "outcome_reliability",
    "clarity_for_agent",
    "confidence_in_assessment",
    "overall_utility",
]

REQUIRED_BINARY_FLAGS = ["recommend_injection", "use_as_warning_only"]
REQUIRED_TEXT_FIELDS = ["one_sentence_summary", "how_to_use"]

NUM_CLASSES = 6  # scores 0..5


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate PRM checkpoint on scalar rubric scores (accuracy & F1)."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to HF checkpoint (SFT or GRPO actor).",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help="Optional: path to tokenizer (base model or SFT root). If not set, defaults to model_path.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=4096,   # same as SFT
        help="Max total sequence length for prompt tokenization (same as SFT).",
    )
    parser.add_argument(
        "--jsonl_path",
        type=str,
        required=True,
        help="Path to JSONL dataset (same format as training).",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional: limit number of eval examples.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Generation batch size (keep small if VRAM is limited).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use; 'auto' = cuda if available else cpu.",
    )
    parser.add_argument(
        "--checkpoint_type",
        type=str,
        default="sft",
        choices=["sft", "grpo"],
        help=(
            "Type of checkpoint to load. "
            "'sft' loads a standard HuggingFace checkpoint directly from model_path. "
            "'grpo' loads a verl GRPO actor checkpoint: merges FSDP shards from "
            "{model_path}/actor/ and uses {model_path}/actor/huggingface/ as tokenizer path."
        ),
    )
    return parser.parse_args()


def make_eval_pairs_with_truncation(
    examples: list,
    tokenizer,
    max_length: int,
) -> list:
    """
    Build chat-template prompts for eval, truncating state_text when the full
    prompt would exceed max_length tokens.

    The truncation strategy preserves (in priority order):
      1. The system prompt (rubric instructions) — never touched.
      2. The memory candidate (memory_text) — never touched.
      3. The tail task instructions — never touched.
      4. state_text — truncated from the end when needed, with a marker appended
         so the model knows the observation was cut.

    This is better than hard right-truncation (which silently drops the memory
    candidate and the task instructions from the context).
    """
    # Compute the fixed token cost: everything except state_text.
    # We use an empty state_text placeholder to measure the overhead.
    _dummy_ex = examples[0] if examples else None
    if _dummy_ex is None:
        return []

    def _fixed_token_cost(memory_text: str) -> int:
        msgs = build_prm_chat_messages("", memory_text)
        stub = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        return len(tokenizer.encode(stub))

    TRUNCATION_MARKER = "\n[... prev_observation truncated to fit context window ...]"
    MARKER_TOKENS = len(tokenizer.encode(TRUNCATION_MARKER))
    BUFFER = 16  # small safety margin

    out = []
    for ex in examples:
        msgs = build_prm_chat_messages(ex.state_text, ex.memory_text)
        prompt_text: str = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        prompt_len = len(tokenizer.encode(prompt_text))

        if prompt_len <= max_length:
            out.append({"prompt": prompt_text, "target": json.dumps(ex.rubric_obj)})
            continue

        # Need to truncate state_text.
        fixed_cost = _fixed_token_cost(ex.memory_text)
        available = max_length - fixed_cost - MARKER_TOKENS - BUFFER

        if available <= 0:
            # Even with an empty state the prompt is too long; use empty state.
            truncated_state = ""
            print(
                f"[EVAL] Warning: memory_text alone exceeds max_length={max_length}; "
                "using empty state_text."
            )
        else:
            state_ids = tokenizer.encode(ex.state_text)
            if len(state_ids) > available:
                state_ids = state_ids[:available]
                truncated_state = (
                    tokenizer.decode(state_ids, skip_special_tokens=True)
                    + TRUNCATION_MARKER
                )
                print(
                    f"[EVAL] Truncated state_text from {len(tokenizer.encode(ex.state_text))} "
                    f"to {available} tokens (prompt was {prompt_len} > {max_length})."
                )
            else:
                truncated_state = ex.state_text

        msgs = build_prm_chat_messages(truncated_state, ex.memory_text)
        prompt_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        out.append({"prompt": prompt_text, "target": json.dumps(ex.rubric_obj)})

    return out


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    return torch.device("cpu")


def extract_json_from_output(
    full_output: str,
    prompt_text: str,
) -> Optional[Dict[str, Any]]:
    """
    Extract JSON object from a model output that may contain:
    - The original prompt
    - <think>...</think> reasoning
    - Markdown fences like ```json ... ```
    Includes fallback repair logic for truncated outputs.
    """

    text = full_output

    # 1) Try to remove the prompt if it's there (but don't depend on startswith)
    idx = text.find(prompt_text)
    if idx != -1:
        text = text[idx + len(prompt_text):]

    # 2) Drop any <think>...</think> block, if present
    think_start = text.find("<think>")
    think_end = text.find("</think>")
    if think_start != -1 and think_end != -1 and think_end > think_start:
        text = text[think_end + len("</think>"):]

    text = text.strip()

    # 3) Try a clean Markdown JSON block first via regex
    markdown_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if markdown_match:
        return json.loads(markdown_match.group(1))

    # 4) Standard heuristic: substring from first '{' to last '}'
    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        return json.loads(candidate)

    # 5) Repair logic for truncated outputs (e.g., hit max_response_length)
    if start != -1:
        candidate = text[start:]

        if candidate.count('"') % 2 != 0:
            candidate += '"'

        open_braces = candidate.count('{')
        close_braces = candidate.count('}')
        if open_braces > close_braces:
            candidate += '}' * (open_braces - close_braces)

        try:
            return json.loads(candidate)
        except Exception:
            return None

    return None


def normalize_score(x: Any) -> Optional[int]:
    """
    Convert a raw score from JSON into an int in [0, 5], or None if impossible.

    Handles numbers or numeric strings like "4" / "4.0".
    """
    try:
        val = float(x)
    except Exception:
        return None

    # Round to nearest integer
    val = round(val)
    if 0 <= val <= 5:
        return int(val)
    return None


def is_valid_generation(pred_obj: Optional[Dict[str, Any]]) -> bool:
    """
    Returns True iff pred_obj is a fully-formed rubric JSON matching the schema:
      - All 7 rubric dimensions, each with a score in [0, 5]
      - Both binary_flags keys present
      - Both text_feedback keys present
    Any missing field makes the entire generation invalid.
    """
    if not isinstance(pred_obj, dict):
        return False

    rubric = pred_obj.get("rubric", {})
    if not isinstance(rubric, dict):
        return False
    for dim in SCORE_KEYS:
        dim_val = rubric.get(dim)
        if not isinstance(dim_val, dict):
            return False
        if normalize_score(dim_val.get("score")) is None:
            return False

    binary_flags = pred_obj.get("binary_flags", {})
    if not isinstance(binary_flags, dict):
        return False
    for flag in REQUIRED_BINARY_FLAGS:
        if flag not in binary_flags:
            return False

    text_feedback = pred_obj.get("text_feedback", {})
    if not isinstance(text_feedback, dict):
        return False
    for field in REQUIRED_TEXT_FIELDS:
        if field not in text_feedback:
            return False

    return True


def update_confusion(
    confusion: Dict[str, List[List[int]]],
    gt_rubric: Dict[str, Any],
    pred_rubric: Dict[str, Any],
    stats: Dict[str, Dict[str, int]],
):
    """
    Update confusion matrices and counts for each score dimension.

    confusion[dim] is a NUM_CLASSES x NUM_CLASSES matrix: [true][pred] counts.
    stats[dim]["total"] counts how many examples considered.
    stats[dim]["valid_pred"] counts how many had a fully-valid generation
    (all required schema fields present and scores in range). Pass
    pred_rubric=None to mark the entire generation as invalid for all dims.
    """
    for key in SCORE_KEYS:
        gt_dim = gt_rubric.get(key)
        pred_dim = pred_rubric.get(key) if pred_rubric is not None else None
        if gt_dim is None:
            continue

        gt_score = normalize_score(gt_dim.get("score")) if isinstance(gt_dim, dict) else None
        if gt_score is None:
            continue

        stats[key]["total"] += 1

        pred_score = None
        if isinstance(pred_dim, dict):
            pred_score = normalize_score(pred_dim.get("score"))

        if pred_score is None:
            # Count as incorrect prediction; we can treat as "no prediction".
            # We'll not increment confusion matrix, but it will hurt accuracy via total count.
            # If you want, you can treat it as a separate class; here we just skip.
            continue

        stats[key]["valid_pred"] += 1
        confusion[key][gt_score][pred_score] += 1


def compute_metrics(confusion: Dict[str, List[List[int]]], stats: Dict[str, Dict[str, int]]):
    """
    Compute accuracy, macro-F1, MAE, and MSE for each scalar dimension.
    """

    def calc_acc_and_f1(cm: List[List[int]], total: int) -> Tuple[float, float]:
        # Accuracy = (sum over classes of TP) / total
        correct = sum(cm[i][i] for i in range(NUM_CLASSES))
        accuracy = correct / total if total > 0 else 0.0

        # Macro-F1 over classes 0..5
        f1_per_class = []
        for c in range(NUM_CLASSES):
            tp = cm[c][c]
            fp = sum(cm[r][c] for r in range(NUM_CLASSES) if r != c)
            fn = sum(cm[c][p] for p in range(NUM_CLASSES) if p != c)

            if tp == 0 and fp == 0 and fn == 0:
                f1_per_class.append(0.0)
                continue

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0
            f1_per_class.append(f1)

        macro_f1 = sum(f1_per_class) / len(f1_per_class) if f1_per_class else 0.0
        return accuracy, macro_f1

    results: Dict[str, Dict[str, float]] = {}
    for key in SCORE_KEYS:
        total = stats[key]["total"]
        valid = stats[key]["valid_pred"]
        
        if total == 0:
            results[key] = {
                "accuracy": 0.0, "macro_f1": 0.0, 
                "mae": 0.0, "mse": 0.0, 
                "total": 0, "valid": 0
            }
            continue

        # Accuracy and F1 still penalize invalid formatting (denominator is total)
        acc, f1 = calc_acc_and_f1(confusion[key], total)
        
        # Calculate MAE and MSE (denominator is valid predictions only)
        sum_abs_err = 0
        sum_sq_err = 0
        for true_val in range(NUM_CLASSES):
            for pred_val in range(NUM_CLASSES):
                count = confusion[key][true_val][pred_val]
                if count > 0:
                    sum_abs_err += count * abs(true_val - pred_val)
                    sum_sq_err += count * ((true_val - pred_val) ** 2)
                    
        mae = sum_abs_err / valid if valid > 0 else 0.0
        mse = sum_sq_err / valid if valid > 0 else 0.0

        results[key] = {
            "accuracy": acc,
            "macro_f1": f1,
            "mae": mae,
            "mse": mse,
            "total": total,
            "valid": valid
        }

    return results


def load_grpo_checkpoint(
    model_path: str,
    device: torch.device,
) -> Tuple[AutoModelForCausalLM, str]:
    """
    Load a verl GRPO actor checkpoint saved as FSDP DTensor shards.

    verl saves checkpoints under:
      {model_path}/actor/fsdp_config.json          -- world_size
      {model_path}/actor/model_world_size_N_rank_R.pt  -- per-rank DTensor shards
      {model_path}/actor/huggingface/              -- tokenizer + model config

    Each parameter is a DTensor with placement Shard(dim=0); we reconstruct
    the full tensor by concatenating local shards from all ranks along dim 0.

    Returns:
        model: merged model loaded onto `device`
        hf_dir: path to the huggingface sub-dir (for tokenizer loading)
    """
    actor_dir = os.path.join(model_path, "actor")
    hf_dir = os.path.join(actor_dir, "huggingface")

    fsdp_cfg_path = os.path.join(actor_dir, "fsdp_config.json")
    if not os.path.exists(fsdp_cfg_path):
        raise FileNotFoundError(
            f"FSDP config not found at {fsdp_cfg_path}. "
            "Make sure --model_path points to a verl global_step_XXX directory."
        )
    with open(fsdp_cfg_path) as f:
        fsdp_cfg = json.load(f)
    world_size: int = fsdp_cfg["world_size"]
    print(f"[EVAL] GRPO checkpoint: world_size={world_size}, actor_dir={actor_dir}")

    # Load per-rank shard files
    rank_dicts = []
    for rank in range(world_size):
        shard_path = os.path.join(actor_dir, f"model_world_size_{world_size}_rank_{rank}.pt")
        if not os.path.exists(shard_path):
            raise FileNotFoundError(f"Shard file not found: {shard_path}")
        print(f"[EVAL]   Loading shard rank {rank} ...")
        shard = torch.load(shard_path, map_location="cpu", weights_only=False)
        rank_dicts.append(shard)

    # Merge DTensor shards into full tensors
    print("[EVAL] Merging FSDP shards ...")
    merged_state_dict: Dict[str, torch.Tensor] = {}
    for key in rank_dicts[0].keys():
        shards = []
        shard_dim = 0  # all params use Shard(dim=0) in this setup
        for rank_dict in rank_dicts:
            dtensor_param = rank_dict[key]
            local = dtensor_param.to_local()
            # Infer shard dimension from DTensor placement
            for placement in dtensor_param.placements:
                placement_str = str(placement)
                if placement_str.startswith("Shard(dim="):
                    shard_dim = int(placement_str[len("Shard(dim="):-1])
                    break
            shards.append(local)
        merged_state_dict[key] = torch.cat(shards, dim=shard_dim)

    # Instantiate model from config only (huggingface dir has config.json but no weights),
    # then load the merged state dict directly.
    print(f"[EVAL] Instantiating model from config at {hf_dir}")
    config = AutoConfig.from_pretrained(hf_dir, trust_remote_code=True)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).to(dtype)

    # Load merged weights (strict=False to tolerate minor key mismatches)
    missing, unexpected = model.load_state_dict(merged_state_dict, strict=False)
    if missing:
        print(f"[EVAL] Warning: {len(missing)} missing keys in state_dict")
    if unexpected:
        print(f"[EVAL] Warning: {len(unexpected)} unexpected keys in state_dict")

    # Move to device after loading weights
    model = model.to(device)

    return model, hf_dir


def main():
    args = parse_args()
    device = get_device(args.device)

    print(f"[EVAL] Loading dataset from {args.jsonl_path}")
    all_examples: List[PRMExample] = load_prm_jsonl(args.jsonl_path)
    if args.max_samples is not None:
        all_examples = all_examples[: args.max_samples]
    print(f"[EVAL] Loaded {len(all_examples)} examples")

    print(f"[EVAL] Loading model from {args.model_path} (checkpoint_type={args.checkpoint_type})")

    if args.checkpoint_type == "grpo":
        model, hf_dir = load_grpo_checkpoint(args.model_path, device)
        # Tokenizer: prefer explicit --tokenizer_path, else the huggingface sub-dir
        tok_path = args.tokenizer_path or hf_dir
    else:
        # SFT: load directly from model_path
        tok_path = args.tokenizer_path or args.model_path
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            device_map="auto",
        )

    tokenizer = AutoTokenizer.from_pretrained(
        tok_path,
        use_fast=False,             # same as SFT
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if args.checkpoint_type == "sft":
        model.resize_token_embeddings(len(tokenizer))

    eval_pairs = make_eval_pairs_with_truncation(all_examples, tokenizer, args.max_length)

    model.eval()

    # Initialize confusion matrices and stats
    confusion: Dict[str, List[List[int]]] = {}
    stats: Dict[str, Dict[str, int]] = {}
    for key in SCORE_KEYS:
        confusion[key] = [[0 for _ in range(NUM_CLASSES)] for _ in range(NUM_CLASSES)]
        stats[key] = {"total": 0, "valid_pred": 0}

    # Evaluation loop (batch or single)
    batch_size = max(1, args.batch_size)

    print("[EVAL] Running generation...")
    with torch.no_grad():
        for i in tqdm(range(0, len(all_examples), batch_size)):
            if i >= len(all_examples):
                break

            # indices for this batch
            idxs = list(range(i, min(i + batch_size, len(all_examples))))
            batch_examples = [all_examples[k] for k in idxs]
            prompts = [eval_pairs[k]["prompt"] for k in idxs]  # <-- reuse SFT prompts

            # Tokenize with same max_length as SFT
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            gen_outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                temperature=0.0,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                max_new_tokens=1024,
            )

            # Per-sample post-processing
            for j, ex in enumerate(batch_examples):
                gt_obj = ex.rubric_obj
                gt_rubric = gt_obj.get("rubric", {})

                out_ids = gen_outputs[j]
                full_decoded = tokenizer.decode(out_ids, skip_special_tokens=True)

                # Decode the prompt tokens the same way so that special tokens
                # (e.g. <｜Assistant｜>) are stripped and text.find(prompt_text)
                # matches correctly against full_decoded.
                prompt_ids = input_ids[j]
                prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=True)

                pred_obj = extract_json_from_output(full_decoded, prompt_text)

                # Valid only if the full schema is present (all dims, flags, text).
                if is_valid_generation(pred_obj):
                    pred_rubric = pred_obj.get("rubric", {})
                else:
                    # print(pred_obj, full_decoded)
                    pred_rubric = None

                update_confusion(confusion, gt_rubric, pred_rubric, stats)

    # Compute metrics
    results = compute_metrics(confusion, stats)

    print("\n=== Scalar score evaluation (Acc, Macro-F1, MAE, MSE) ===")
    print(f"{'Dimension':30s} {'Total':>6s} {'Valid':>6s} {'Acc':>8s} {'Mac-F1':>8s} {'MAE':>8s} {'MSE':>8s}")
    print("-" * 82)
    for key in SCORE_KEYS:
        r = results[key]
        print(f"{key:30s} {r['total']:6d} {r['valid']:6d} {r['accuracy']:8.4f} {r['macro_f1']:8.4f} {r['mae']:8.4f} {r['mse']:8.4f}")


if __name__ == "__main__":
    main()

# Evaluate Untuned Qwen-7B
# nohup python prm_eval_scores.py \
#   --checkpoint_type sft \
#   --model_path "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
#   --tokenizer_path "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
#   --jsonl_path ./memory_bank/dual_memory4/epoch1_step_step_reward_combined_10pct_eval_new.jsonl \
#   --batch_size 4 \
#   --max_length 4096 \
#   --max_samples 10000 >./new_loggings_prm/prm_untuned_eval.txt &

# Evaluate SFT checkpoint
# nohup python prm_eval_scores.py \
#   --checkpoint_type sft \
#   --model_path /path/to/checkpoints/prm_sft \
#   --tokenizer_path "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
#   --jsonl_path ./memory_bank/dual_memory4/epoch1_step_step_reward_combined_10pct_eval_new.jsonl \
#   --batch_size 4 \
#   --max_length 4096 \
#   --max_samples 10000 >./new_loggings_prm/prm_sft_eval.txt &

# Evaluate GRPO checkpoint (verl FSDP shards)
# nohup python prm_eval_scores.py \
#   --checkpoint_type grpo \
#   --model_path /path/to/checkpoints/prm_grpo/prm_grpo_run_new_harsh_format/global_step_500 \
#   --tokenizer_path "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
#   --jsonl_path ./memory_bank/dual_memory4/epoch1_step_step_reward_combined_10pct_eval_new.jsonl \
#   --batch_size 4 \
#   --max_length 4096 \
#   --max_samples 10000 >./new_loggings_prm/prm_grpo_harsh_format_eval_500.txt &

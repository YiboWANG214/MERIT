"""
Offline PPO trainer for memory selection (Memory-R1 style baseline).

Trains a memory selector model using PPO in a purely offline setting —
no environment rollouts. Serves as a baseline to demonstrate that online
RL with environment interaction (our approach) is necessary.

Approach (following Memory-R1, adapted for text2sql):
  1. Load a pre-built memory bank and a dataset of (query, episode_outcome).
  2. For each query, retrieve k_candidates via cosine similarity.
  3. The selector model generates a selection (comma-separated IDs).
  4. A reward function scores the selection using logged episode outcomes
     and memory quality signals.
  5. PPO (clipped surrogate + value head baseline) updates the policy.

Usage:
  python experiments/ppo_offline_memory_selector.py \
    --memory_file memory_bank/agent_topick/memory5-final.json \
    --episode_log_dir outputs/zero_shot/20260323_051359/ \
    --data_path ./data/bird-interact-lite/bird_interact_data300.jsonl \
    --model_name Qwen/Qwen3-4B-Instruct-2507 \
    --output_dir /path/to/checkpoints/memoryr1_selector \
    --epochs 3
"""

import os
import re
import json
import glob
import math
import time
import random
import hashlib
import argparse
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from transformers import AutoTokenizer, GenerationConfig, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from trl import AutoModelForCausalLMWithValueHead

from src.llm_utils.config_azure import model_config


def _print(*args, **kwargs):
    """Print wrapper that always flushes (for nohup/redirect compatibility)."""
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


# ---------------------------------------------------------------------------
# Data collection: build (query, candidates, reward) tuples from logs
# ---------------------------------------------------------------------------

def load_memory_bank(memory_file: str) -> Tuple[List[Dict], np.ndarray]:
    """Load memory bank and return (memories_list, embedding_matrix)."""
    with open(memory_file) as f:
        data = json.load(f)
    memories = data.get("memories", [])
    embeddings = []
    valid_memories = []
    for m in memories:
        emb = m.get("query_embedding") or m.get("embedding")
        if emb is not None:
            embeddings.append(np.array(emb, dtype=np.float32))
            valid_memories.append(m)
    if embeddings:
        emb_matrix = np.stack(embeddings)
        norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-10, None)
        emb_matrix = emb_matrix / norms
    else:
        emb_matrix = np.zeros((0, 1536), dtype=np.float32)
    return valid_memories, emb_matrix


def cosine_retrieve(
    query_embedding: np.ndarray,
    emb_matrix: np.ndarray,
    memories: List[Dict],
    k: int,
) -> List[Tuple[float, Dict]]:
    """Retrieve top-k memories by cosine similarity."""
    if emb_matrix.shape[0] == 0:
        return []
    q = query_embedding / max(np.linalg.norm(query_embedding), 1e-10)
    sims = emb_matrix @ q
    top_idx = np.argsort(sims)[::-1][:k]
    return [(float(sims[i]), memories[i]) for i in top_idx]


def _format_memory_entry(idx: int, mem: Dict) -> str:
    """Format one memory entry with full content for distillation."""
    query = mem.get("query", "")
    is_positive = mem.get("is_positive", False)
    outcome = "SUCCESS" if is_positive else "FAILURE"
    p1 = "✓" if mem.get("phase1_completed", False) else "✗"
    p2 = "✓" if mem.get("phase2_completed", False) else "✗"
    strategies = mem.get("success_strategies", [])
    failures = mem.get("failure_reasons", [])
    insights = mem.get("key_insights", "")

    lines = [f"[{idx}] Outcome: {outcome} (Phase1={p1}, Phase2={p2})"]
    lines.append(f"    Query: {query[:300]}")
    if strategies:
        lines.append(f"    Strategies: {'; '.join(strategies[:3])}")
    if failures:
        lines.append(f"    Failures: {'; '.join(failures[:3])}")
    if insights:
        lines.append(f"    Insights: {insights[:200]}")
    return "\n".join(lines)


def format_candidates_prompt(
    query: str,
    candidates: List[Tuple[float, Dict]],
    k_select: int,
) -> Tuple[str, Dict[int, Dict]]:
    """
    Format candidates into a Memory-R1 style distillation prompt.

    The model is asked to:
    1. Analyze candidate memories and select the most relevant ones
    2. Reason about WHY they are relevant (distillation)
    3. Summarize key takeaways for the current task
    """
    candidate_map = {}
    candidate_blocks = []

    for i, (sim, mem) in enumerate(candidates, 1):
        candidate_map[i] = mem
        candidate_blocks.append(_format_memory_entry(i, mem))

    candidates_text = "\n\n".join(candidate_blocks)

    prompt = f"""You are an intelligent memory assistant for Text-to-SQL tasks. You have access to memories from past query-solving episodes.

# CURRENT QUERY
{query}

# CANDIDATE MEMORIES
{candidates_text}

# INSTRUCTIONS
1. Carefully analyze all candidate memories above.
2. Select the {k_select} most relevant memories for solving the current query.
3. For each selected memory, explain briefly WHY it is relevant:
   - Similar task type (counting, ranking, comparison, aggregation, etc.)?
   - Similar schema or data domain?
   - Similar SQL patterns (joins, subqueries, window functions, etc.)?
   - Useful strategies or lessons from its outcome?
4. Summarize the key takeaways that would help solve the current query.
5. Output your final selection.

# APPROACH (Think step by step):
1. Compare the current query's intent and structure to each candidate
2. Identify which memories offer transferable strategies or warn of pitfalls
3. Prefer successful memories with relevant strategies over failed ones (unless the failure lesson is directly applicable)
4. Among relevant memories, prefer diversity over redundancy
5. First output your reasoning and selected memories, then output the final answer

# OUTPUT FORMAT
First, explain your reasoning and which memories you selected.
Then end with exactly one line:
**Selected:** [comma-separated memory IDs]

Your analysis:"""

    return prompt, candidate_map


def get_query_embedding_cached(
    query: str,
    client,
    embedding_model: str,
    cache: Dict[str, np.ndarray],
) -> np.ndarray:
    """Get query embedding with caching."""
    key = hashlib.sha256(query.encode()).hexdigest()
    if key not in cache:
        resp = client.embeddings.create(
            input=[f"Query: {query}"],
            model=embedding_model,
        )
        emb = np.array(resp.data[0].embedding, dtype=np.float32)
        cache[key] = emb
    return cache[key]


def collect_training_data(
    data_path: str,
    episode_log_dir: str,
    memory_file: str,
    k_candidates: int = 10,
    k_select: int = 1,
) -> List[Dict]:
    """
    Build offline training examples from logged episodes + memory bank.

    For each logged episode with a valid outcome:
    - Look up the query from the dataset
    - Retrieve k_candidates from the memory bank
    - Record the episode reward as the ground truth signal
    """
    from openai import AzureOpenAI

    memories, emb_matrix = load_memory_bank(memory_file)
    _print(f"Loaded {len(memories)} memories from {memory_file}")

    query_to_reward = {}
    log_files = glob.glob(os.path.join(episode_log_dir, "**", "*.jsonl"), recursive=True)
    for lf in log_files:
        try:
            with open(lf) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    idx = record.get("idx")
                    reward = record.get("reward", 0)
                    p2 = record.get("phase2_completed", False)
                    if idx is not None:
                        normalized = 1.0 if (reward > 0 and p2) else 0.0
                        if idx not in query_to_reward:
                            query_to_reward[idx] = normalized
                        else:
                            query_to_reward[idx] = max(query_to_reward[idx], normalized)
        except Exception as e:
            _print(f"Skipping {lf}: {e}")
    _print(f"Collected outcomes for {len(query_to_reward)} episodes from logs")

    idx_to_data = {}
    with open(data_path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            idx_to_data[i] = entry

    azure_cfg = model_config.get("azure_openai", {})
    client = AzureOpenAI(
        azure_endpoint=azure_cfg.get("endpoint") or os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=azure_cfg.get("api_key") or os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=azure_cfg.get("api_version") or os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
    )
    embedding_model = "zeev-embeddings"
    emb_cache: Dict[str, np.ndarray] = {}

    examples = []
    for idx, reward in query_to_reward.items():
        entry = idx_to_data.get(idx)
        if entry is None:
            continue

        query = entry.get("amb_user_query", "") or entry.get("query", "")
        if not query:
            continue

        try:
            q_emb = get_query_embedding_cached(query, client, embedding_model, emb_cache)
        except Exception as e:
            _print(f"Embedding failed for idx={idx}: {e}")
            continue

        retrieved = cosine_retrieve(q_emb, emb_matrix, memories, k_candidates)
        if not retrieved:
            continue

        prompt, candidate_map = format_candidates_prompt(query, retrieved, k_select)

        positive_ids = [
            cid
            for cid, mem in candidate_map.items()
            if mem.get("is_positive", False)
        ]

        examples.append({
            "idx": idx,
            "query": query,
            "candidate_prompt": prompt,
            "candidate_map": candidate_map,
            "reward": reward,
            "positive_ids": positive_ids,
            "k_select": k_select,
        })

    n_with_pos = sum(1 for e in examples if e["positive_ids"])
    _print(f"Built {len(examples)} training examples "
           f"({sum(1 for e in examples if e['reward'] > 0)} with successful episodes, "
           f"{sum(1 for e in examples if e['reward'] <= 0)} with failed episodes)")
    _print(f"  {n_with_pos}/{len(examples)} examples have at least one positive memory in candidates")
    return examples


# ---------------------------------------------------------------------------
# Reward function
# ---------------------------------------------------------------------------

def compute_selection_reward(
    selected_ids: List[int],
    example: Dict,
    response_text: str = "",
) -> float:
    """
    Offline proxy reward based on selected memory quality.

    Since we cannot run the full text-to-SQL agent online for each selector
    choice (as Memory-R1's Answer Agent does), we use the memory-level outcome
    labels as a proxy: memories from successful episodes (`is_positive=True`)
    contain useful strategies, so selecting them should be rewarded.

    Reward = fraction of selected memories that are positive, mapped to [-1, 1].
    This gives a clear, signed signal that is causally connected to the
    selector's actual choices (unlike the BM25 episode outcome which is fixed
    regardless of selection).

    Invalid outputs receive a penalty to encourage proper formatting.
    """
    has_valid_format = bool(selected_ids)
    if not has_valid_format:
        return -1.0

    candidate_map = example["candidate_map"]
    valid_ids = [sid for sid in selected_ids if sid in candidate_map]
    if not valid_ids:
        return -1.0

    positive_ids = set(example["positive_ids"])
    n_positive = sum(1 for sid in valid_ids if sid in positive_ids)
    frac_positive = n_positive / len(valid_ids)

    # Map [0, 1] → [-1, 1] so the reward is centered and gives clear signal
    return 2.0 * frac_positive - 1.0


# ---------------------------------------------------------------------------
# PPO helpers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a memory distillation assistant for Text-to-SQL tasks. "
    "You analyze candidate memories from past episodes, select the most "
    "relevant ones, reason about why they help, and summarize key takeaways. "
    "End your response with a line: **Selected:** [comma-separated IDs]"
)


def apply_chat_template(tokenizer, prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def parse_selection(text: str) -> List[int]:
    """
    Parse selected IDs from the model's output.
    Looks for '**Selected:**' line first; falls back to last line with numbers.
    """
    for line in reversed(text.strip().split("\n")):
        if "selected" in line.lower() and re.search(r"\d", line):
            numbers = re.findall(r"\b\d+\b", line)
            if numbers:
                return [int(n) for n in numbers[:10]]
    numbers = re.findall(r"\b\d+\b", text)
    return [int(n) for n in numbers[:10]]


def get_base_causal_lm(model: nn.Module) -> nn.Module:
    """Unwrap to the base causal LM for generation."""
    m = model.module if hasattr(model, "module") else model
    for attr in ("pretrained_model", "model", "base_model", "transformer"):
        if hasattr(m, attr):
            base = getattr(m, attr)
            if base is not None:
                return base
    if hasattr(m, "generate") and hasattr(m, "forward"):
        return m
    raise RuntimeError("Could not resolve base causal LM.")


@torch.no_grad()
def generate_selection_batch(
    model: nn.Module,
    tokenizer,
    prompt_texts: List[str],
    device: torch.device,
    temperature: float = 1.0,
    max_new_tokens: int = 256,
) -> List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Batched generation for multiple prompts in a single model.generate() call.

    Returns list of (response_text, response_tensor, query_tensor, query_mask)
    per prompt.
    """
    if not prompt_texts:
        return []

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    formatted = [apply_chat_template(tokenizer, p) for p in prompt_texts]

    # Left-pad for batched generation so new tokens append at the right edge
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    inputs = tokenizer(
        formatted, return_tensors="pt", padding=True, truncation=False,
    ).to(device)
    tokenizer.padding_side = orig_padding_side

    base_model = get_base_causal_lm(model)

    if temperature > 0:
        gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    else:
        gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = base_model.generate(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        generation_config=gen_config,
    )

    results = []
    for b in range(len(prompt_texts)):
        query_ids = inputs.input_ids[b][inputs.attention_mask[b].bool()]
        query_mask_1d = torch.ones(query_ids.shape[0], device=device, dtype=torch.long)
        resp_ids = generated[b][inputs.input_ids.shape[1]:]
        eos_mask = resp_ids != pad_id
        if eos_mask.any():
            first_pad = (~eos_mask).nonzero()
            if first_pad.numel() > 0:
                resp_ids = resp_ids[: first_pad[0].item()]

        resp_text = tokenizer.decode(resp_ids, skip_special_tokens=True).strip()

        # Keep the full reasoning response as the policy output
        # (Memory-R1 style: reasoning + distillation + selection in one generation)
        resp_tensor = resp_ids
        if resp_tensor.numel() == 0:
            resp_tensor = tokenizer(
                "**Selected:** 1", return_tensors="pt", add_special_tokens=False,
            ).input_ids.squeeze(0).to(device)

        results.append((resp_text, resp_tensor, query_ids, query_mask_1d))

    return results


def forward_policy(
    model: nn.Module,
    query_tensor: torch.Tensor,
    query_mask: torch.Tensor,
    response_tensor: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Forward pass: compute token-level log_probs, entropy, values, and
    response_mask for a single (query, response) pair.

    Returns:
        token_log_probs: (resp_len,) per-token log probs
        token_entropy: (resp_len,) per-token entropy
        token_values: (resp_len,) per-token value predictions
        response_mask: (resp_len,) mask (all ones for valid response tokens)
    """
    q = query_tensor.to(device)
    r = response_tensor.to(device)
    qm = query_mask.to(device)

    full_seq = torch.cat([q, r], dim=0).unsqueeze(0)
    r_mask = torch.ones_like(r)
    full_mask = torch.cat([qm, r_mask], dim=0).unsqueeze(0)

    Q = q.size(0)
    R = r.size(0)
    resp_start = max(0, Q - 1)
    resp_stop = resp_start + R

    base_lm = get_base_causal_lm(model)
    outputs = base_lm(
        input_ids=full_seq,
        attention_mask=full_mask,
        output_hidden_states=True,
        return_dict=True,
    )

    logits = outputs.logits.float()
    hidden_states = outputs.hidden_states

    logits_shifted = logits[:, :-1, :]
    labels = full_seq[:, 1:]

    response_logits = logits_shifted[:, resp_start:resp_stop, :]
    response_labels = labels[:, resp_start:resp_stop]

    log_probs = F.log_softmax(response_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, response_labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs.squeeze(0)  # (resp_len,)

    probs = F.softmax(response_logits, dim=-1)
    token_entropy = (-(probs * log_probs).sum(dim=-1)).squeeze(0)  # (resp_len,)

    core = model.module if hasattr(model, "module") else model
    if not hasattr(core, "v_head"):
        raise RuntimeError("Policy model has no value head (v_head).")
    last_hidden = hidden_states[-1]
    values_seq = core.v_head(last_hidden).squeeze(-1)
    token_values = values_seq[0, resp_start:resp_stop]  # (resp_len,)

    resp_mask = r_mask.float()  # (resp_len,)

    return token_log_probs, token_entropy, token_values, resp_mask


@torch.no_grad()
def forward_policy_batch(
    model: nn.Module,
    items: List[Dict],
    device: torch.device,
    need_value: bool = True,
) -> List[Dict]:
    """
    Batched forward pass over multiple (query, response) pairs.

    Returns list of dicts with token-level tensors (all CPU):
        - "token_log_probs": (resp_len,)
        - "token_values": (resp_len,) or None
        - "response_mask": (resp_len,)
    """
    if not items:
        return []

    seqs = []
    masks = []
    resp_ranges = []
    resp_lengths = []
    for item in items:
        q = item["query_tensor"].to(device)
        r = item["response_tensor"].to(device)
        qm = item["query_mask"].to(device)
        full_seq = torch.cat([q, r], dim=0)
        r_mask = torch.ones_like(r)
        full_mask = torch.cat([qm, r_mask], dim=0)
        Q = q.size(0)
        R = r.size(0)
        resp_start = max(0, Q - 1)
        resp_stop = resp_start + R
        seqs.append(full_seq)
        masks.append(full_mask)
        resp_ranges.append((resp_start, resp_stop))
        resp_lengths.append(R)

    max_len = max(s.size(0) for s in seqs)
    pad_id = 0
    batch_ids = torch.full((len(seqs), max_len), pad_id, dtype=seqs[0].dtype, device=device)
    batch_mask = torch.zeros((len(seqs), max_len), dtype=masks[0].dtype, device=device)
    for i, (s, m) in enumerate(zip(seqs, masks)):
        batch_ids[i, :s.size(0)] = s
        batch_mask[i, :m.size(0)] = m

    base_lm = get_base_causal_lm(model)
    outputs = base_lm(
        input_ids=batch_ids,
        attention_mask=batch_mask,
        output_hidden_states=need_value,
        return_dict=True,
    )

    logits = outputs.logits.float()
    logits_shifted = logits[:, :-1, :]
    labels = batch_ids[:, 1:]

    all_values = None
    if need_value:
        core = model.module if hasattr(model, "module") else model
        hidden = outputs.hidden_states[-1]
        all_values = core.v_head(hidden.detach()).squeeze(-1)

    results = []
    for i, (rstart, rstop) in enumerate(resp_ranges):
        resp_logits_i = logits_shifted[i, rstart:rstop, :]
        resp_labels_i = labels[i, rstart:rstop]

        lp = F.log_softmax(resp_logits_i, dim=-1)
        token_lp = lp.gather(-1, resp_labels_i.unsqueeze(-1)).squeeze(-1)  # (resp_len,)

        r_mask = torch.ones(token_lp.size(0), device=device, dtype=torch.float32)

        val = None
        if all_values is not None:
            val = all_values[i, rstart:rstop].detach().cpu()  # (resp_len,)

        results.append({
            "token_log_probs": token_lp.detach().cpu(),
            "token_values": val,
            "response_mask": r_mask.detach().cpu(),
        })

    return results


def compute_policy_loss(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    cliprange: float = 0.2,
    clip_ratio_c: float = 3.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Clipped PPO policy loss following veRL's implementation.

    All inputs are token-level tensors of shape (response_length,).
    """
    negative_approx_kl = log_prob - old_log_prob
    negative_approx_kl = torch.clamp(negative_approx_kl, min=-20.0, max=20.0)
    ratio = torch.exp(negative_approx_kl)

    masked_count = response_mask.sum().clamp(min=1.0)
    approx_kl = ((-negative_approx_kl) * response_mask).sum() / masked_count

    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)

    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    pg_clipfrac = ((pg_losses2 > pg_losses1).float() * response_mask).sum() / masked_count

    # Dual-clip: lower-bound for negative advantages
    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)

    pg_loss = (pg_losses * response_mask).sum() / masked_count

    entropy = None
    stats = {
        "ppo/policy_loss": float(pg_loss.detach().cpu()),
        "ppo/approx_kl": float(approx_kl.detach().cpu()),
        "ppo/clipfrac": float(pg_clipfrac.detach().cpu()),
        "ppo/ratio_mean": float((ratio * response_mask).sum().detach().cpu() / masked_count),
    }
    return pg_loss, stats


def compute_value_loss(
    vpreds: torch.Tensor,
    returns: torch.Tensor,
    old_values: torch.Tensor,
    response_mask: torch.Tensor,
    cliprange_value: float = 0.2,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Clipped value loss following veRL's implementation.

    All inputs are token-level tensors of shape (response_length,).
    """
    masked_count = response_mask.sum().clamp(min=1.0)

    vpredclipped = torch.clamp(vpreds, old_values - cliprange_value, old_values + cliprange_value)
    vf_losses1 = (vpreds - returns) ** 2
    vf_losses2 = (vpredclipped - returns) ** 2
    clipped_vf_losses = torch.max(vf_losses1, vf_losses2)
    vf_loss = 0.5 * (clipped_vf_losses * response_mask).sum() / masked_count
    vf_clipfrac = ((vf_losses2 > vf_losses1).float() * response_mask).sum() / masked_count

    stats = {
        "ppo/value_loss": float(vf_loss.detach().cpu()),
        "ppo/vf_clipfrac": float(vf_clipfrac.detach().cpu()),
        "ppo/vpred_mean": float((vpreds * response_mask).sum().detach().cpu() / masked_count),
    }
    return vf_loss, stats


def compute_kl_penalty(
    log_prob: torch.Tensor,
    ref_log_prob: torch.Tensor,
    response_mask: torch.Tensor,
    kl_penalty_mode: str = "k3",
) -> torch.Tensor:
    """
    KL penalty following veRL's k3 (low-variance) estimator.

    Returns per-token KL values (always >= 0 for k3).
    """
    if kl_penalty_mode in ("kl", "k1"):
        return log_prob - ref_log_prob
    elif kl_penalty_mode in ("mse", "k2"):
        return 0.5 * (log_prob - ref_log_prob).square()
    elif kl_penalty_mode in ("low_var_kl", "k3"):
        kl = ref_log_prob - log_prob
        kl = torch.clamp(kl, min=-20.0, max=20.0)
        ratio = torch.exp(kl)
        kld = (ratio - kl - 1).contiguous()
        return torch.clamp(kld, min=-10.0, max=10.0)
    elif kl_penalty_mode == "abs":
        return (log_prob - ref_log_prob).abs()
    else:
        raise ValueError(f"Unknown kl_penalty_mode: {kl_penalty_mode}")


# ---------------------------------------------------------------------------
# Multi-GPU worker infrastructure
# ---------------------------------------------------------------------------

def _load_model_on_device(
    model_name: str,
    gpu_id: int,
    lora_config: Optional[LoraConfig] = None,
    resume_from: Optional[str] = None,
    trainable: bool = True,
) -> Tuple[nn.Module, "AutoTokenizer"]:
    """Load a 4-bit model with optional LoRA on a specific GPU."""
    device = torch.device(f"cuda:{gpu_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
    ).to(device)

    if trainable:
        model.pretrained_model = prepare_model_for_kbit_training(model.pretrained_model)
        if hasattr(model.pretrained_model, "config"):
            model.pretrained_model.config.use_cache = False

        if resume_from and os.path.isdir(resume_from):
            model.pretrained_model = PeftModel.from_pretrained(
                model.pretrained_model, resume_from, is_trainable=True
            )
        elif lora_config is not None:
            model.pretrained_model = get_peft_model(model.pretrained_model, lora_config)

        for p in model.v_head.parameters():
            p.requires_grad = True
    else:
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

    return model, tokenizer


def _sync_lora_weights(src_model: nn.Module, dst_model: nn.Module):
    """Copy LoRA + value-head weights from src to dst (different GPUs)."""
    src_sd = {}
    for n, p in src_model.named_parameters():
        if p.requires_grad:
            src_sd[n] = p.data
    for n, p in dst_model.named_parameters():
        if n in src_sd:
            p.data.copy_(src_sd[n].to(p.device))


def _rollout_worker(
    gpu_id: int,
    model: nn.Module,
    tokenizer,
    examples: List[Dict],
    temperature: float,
    max_new_tokens: int,
) -> List[Dict]:
    """
    Batched rollout: generate for all examples in one model.generate() call,
    then compute old log-probs + values with a batched forward pass.
    """
    device = torch.device(f"cuda:{gpu_id}")
    model.eval()

    if not examples:
        return []

    prompts = [ex["candidate_prompt"] for ex in examples]
    gen_results = generate_selection_batch(
        model, tokenizer, prompts, device,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )

    items_for_fwd = []
    rewards = []
    resp_texts = []
    for (resp_text, resp_tensor, q_tensor, q_mask), example in zip(gen_results, examples):
        selected_ids = parse_selection(resp_text)
        reward = compute_selection_reward(selected_ids, example, response_text=resp_text)
        items_for_fwd.append({
            "query_tensor": q_tensor,
            "query_mask": q_mask,
            "response_tensor": resp_tensor,
        })
        rewards.append(reward)
        resp_texts.append(resp_text)

    fwd_results = forward_policy_batch(model, items_for_fwd, device, need_value=True)

    results = []
    for i, (fwd, item) in enumerate(zip(fwd_results, items_for_fwd)):
        results.append({
            "query_tensor": item["query_tensor"].detach().cpu(),
            "query_mask": item["query_mask"].detach().cpu(),
            "response_tensor": item["response_tensor"].detach().cpu(),
            "old_token_log_probs": fwd["token_log_probs"],  # (resp_len,)
            "old_token_values": fwd["token_values"],  # (resp_len,)
            "response_mask": fwd["response_mask"],  # (resp_len,)
            "reward": rewards[i],
            "response_text": resp_texts[i],
        })
    return results


def _ref_logprob_worker(
    gpu_id: int,
    model: nn.Module,
    rollout_items: List[Dict],
) -> List[torch.Tensor]:
    """Batched reference log-probs computation (token-level)."""
    if not rollout_items:
        return []
    device = torch.device(f"cuda:{gpu_id}")
    fwd_results = forward_policy_batch(model, rollout_items, device, need_value=False)
    return [fwd["token_log_probs"] for fwd in fwd_results]


def parallel_rollout(
    policy_models: List[nn.Module],
    policy_tokenizers: List,
    policy_gpu_ids: List[int],
    ref_model: nn.Module,
    ref_gpu_id: int,
    batch: List[Dict],
    temperature: float,
    max_new_tokens: int,
) -> List[Dict]:
    """
    Parallel rollout across policy GPUs with batched generation, then
    batched ref log-probs on the ref GPU (overlapped where possible).
    """
    n_policy = len(policy_models)
    chunks = [[] for _ in range(n_policy)]
    for i, ex in enumerate(batch):
        chunks[i % n_policy].append(ex)

    all_rollout_data = [None] * n_policy
    n_workers = n_policy + 1  # +1 for ref overlap

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        # Launch policy rollouts in parallel
        policy_futures = {}
        for w_idx in range(n_policy):
            if not chunks[w_idx]:
                all_rollout_data[w_idx] = []
                continue
            fut = pool.submit(
                _rollout_worker,
                policy_gpu_ids[w_idx],
                policy_models[w_idx],
                policy_tokenizers[w_idx],
                chunks[w_idx],
                temperature,
                max_new_tokens,
            )
            policy_futures[fut] = w_idx

        for fut in as_completed(policy_futures):
            w_idx = policy_futures[fut]
            all_rollout_data[w_idx] = fut.result()

    # Restore original ordering
    merged = []
    iterators = [iter(rd) for rd in all_rollout_data]
    for i in range(len(batch)):
        merged.append(next(iterators[i % n_policy]))

    # Batched ref log-probs (token-level)
    ref_lps = _ref_logprob_worker(ref_gpu_id, ref_model, merged)
    for item, ref_lp in zip(merged, ref_lps):
        item["ref_token_log_probs"] = ref_lp

    return merged


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Offline PPO training for memory selector (Memory-R1 baseline)"
    )
    # Data
    parser.add_argument("--memory_file", type=str, required=True,
                        help="Path to pre-built memory bank JSON")
    parser.add_argument("--episode_log_dir", type=str, required=True,
                        help="Directory with logged episode JSONL files")
    parser.add_argument("--data_path", type=str,
                        default="./data/bird-interact-lite/bird_interact_data300.jsonl",
                        help="Path to BIRD-Interact training dataset")
    # Model
    parser.add_argument("--model_name", type=str,
                        default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save trained selector checkpoint")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Resume from existing LoRA checkpoint")
    # PPO hyperparams
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Number of examples per PPO step")
    parser.add_argument("--mini_batch_size", type=int, default=4,
                        help="Mini-batch size for gradient accumulation")
    parser.add_argument("--ppo_epochs", type=int, default=1,
                        help="PPO update epochs per batch of rollouts")
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--clip_epsilon", type=float, default=0.2,
                        help="PPO clip range for policy ratio")
    parser.add_argument("--cliprange_value", type=float, default=0.2,
                        help="PPO clip range for value function (veRL style)")
    parser.add_argument("--clip_ratio_c", type=float, default=3.0,
                        help="Dual-clip lower bound ratio for negative advantages")
    parser.add_argument("--value_coef", type=float, default=0.5,
                        help="Value loss coefficient (veRL default: 0.5)")
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--kl_coef", type=float, default=0.02)
    parser.add_argument("--kl_penalty_mode", type=str, default="k3",
                        choices=["kl", "k1", "mse", "k2", "low_var_kl", "k3", "abs"],
                        help="KL penalty estimator (veRL default: k3)")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="GAE discount factor (1.0 for bandit/single-step)")
    parser.add_argument("--lam", type=float, default=1.0,
                        help="GAE lambda (1.0 = Monte Carlo returns)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature during rollout (1.0 for exploration)")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    # Retrieval
    parser.add_argument("--k_candidates", type=int, default=10,
                        help="Number of candidate memories to retrieve per query")
    parser.add_argument("--k_select", type=int, default=1,
                        help="Number of memories the selector should pick")
    # LoRA
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_every", type=int, default=50,
                        help="Save checkpoint every N steps")
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--log_with", type=str, default="none",
                        choices=["none", "wandb"])
    parser.add_argument("--max_examples", type=int, default=None,
                        help="Cap training examples (for debugging)")
    parser.add_argument("--training_data_cache", type=str, default=None,
                        help="Path to cached training data JSON (skip data collection)")

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    n_gpus = torch.cuda.device_count()
    if n_gpus < 1:
        _print("WARNING: No GPU detected, falling back to CPU (very slow)")
    _print(f"Detected {n_gpus} GPU(s)")

    # GPU layout: GPUs 0..(n_gpus-2) for policy replicas, last GPU for ref model.
    # With 4 GPUs: policy on [0,1,2], ref on [3].
    # With 1 GPU:  policy on [0], ref on [0] (no parallelism).
    if n_gpus >= 2:
        policy_gpu_ids = list(range(n_gpus - 1))
        ref_gpu_id = n_gpus - 1
    else:
        policy_gpu_ids = [0] if n_gpus >= 1 else []
        ref_gpu_id = 0

    n_policy_replicas = max(len(policy_gpu_ids), 1)
    device = torch.device(f"cuda:{policy_gpu_ids[0]}" if policy_gpu_ids else "cpu")
    _print(f"Policy GPUs: {policy_gpu_ids}, Ref GPU: {ref_gpu_id}, "
           f"Parallel rollout workers: {n_policy_replicas}")

    # ------------------------------------------------------------------
    # 1. Collect or load training data
    # ------------------------------------------------------------------
    if args.training_data_cache and os.path.exists(args.training_data_cache):
        _print(f"Loading cached training data from {args.training_data_cache}")
        with open(args.training_data_cache) as f:
            examples = json.load(f)
        for ex in examples:
            ex["candidate_map"] = {int(k): v for k, v in ex["candidate_map"].items()}
        _print(f"Loaded {len(examples)} cached examples")
    else:
        _print("Collecting training data from episode logs...")
        examples = collect_training_data(
            data_path=args.data_path,
            episode_log_dir=args.episode_log_dir,
            memory_file=args.memory_file,
            k_candidates=args.k_candidates,
            k_select=args.k_select,
        )
        if args.training_data_cache:
            os.makedirs(os.path.dirname(args.training_data_cache) or ".", exist_ok=True)
            with open(args.training_data_cache, "w") as f:
                serializable = []
                for ex in examples:
                    s_ex = dict(ex)
                    s_ex["candidate_map"] = {
                        str(k): v for k, v in ex["candidate_map"].items()
                    }
                    serializable.append(s_ex)
                json.dump(serializable, f)
            _print(f"Cached training data to {args.training_data_cache}")

    if args.max_examples and len(examples) > args.max_examples:
        examples = examples[: args.max_examples]
        _print(f"Capped to {len(examples)} examples")

    if not examples:
        _print("No training examples found. Check your episode_log_dir and data_path.")
        return

    # ------------------------------------------------------------------
    # 2. Load models on multiple GPUs
    # ------------------------------------------------------------------
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    policy_models = []
    policy_tokenizers = []

    for idx, gpu_id in enumerate(policy_gpu_ids):
        _print(f"Loading policy replica {idx} on GPU {gpu_id}...")
        m, t = _load_model_on_device(
            args.model_name, gpu_id,
            lora_config=lora_cfg,
            resume_from=args.resume_from,
            trainable=True,
        )
        policy_models.append(m)
        policy_tokenizers.append(t)

    master_model = policy_models[0]
    master_tokenizer = policy_tokenizers[0]

    trainable = sum(p.numel() for p in master_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in master_model.parameters())
    _print(f"Trainable params (per replica): {trainable:,} / {total_params:,} "
           f"({100 * trainable / total_params:.2f}%)")

    # Sync initial LoRA weights from master (GPU 0) to other replicas
    for replica in policy_models[1:]:
        _sync_lora_weights(master_model, replica)

    _print(f"Loading reference model on GPU {ref_gpu_id}...")
    ref_model, _ = _load_model_on_device(
        args.model_name, ref_gpu_id, trainable=False
    )

    # ------------------------------------------------------------------
    # 3. Optimizer (only for master model on GPU 0)
    # ------------------------------------------------------------------
    trainable_params = [p for p in master_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, eps=1e-5)

    # ------------------------------------------------------------------
    # 4. Wandb
    # ------------------------------------------------------------------
    if args.log_with == "wandb":
        import wandb
        wandb.init(
            project="memoryr1-offline-selector",
            name=f"ppo_{args.model_name.split('/')[-1]}_{time.strftime('%Y%m%d_%H%M')}",
            config=vars(args),
        )

    # ------------------------------------------------------------------
    # 5. Training loop
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    global_step = 0
    best_reward = -float("inf")

    for epoch in range(args.epochs):
        random.shuffle(examples)
        n_batches = math.ceil(len(examples) / args.batch_size)
        _print(f"\n{'='*60}")
        _print(f"Epoch {epoch + 1}/{args.epochs} — {n_batches} batches, "
               f"{len(examples)} examples, {n_policy_replicas} parallel workers")
        _print(f"{'='*60}")

        epoch_rewards = []
        epoch_total_losses = []
        epoch_policy_losses = []
        epoch_value_losses = []
        epoch_entropies = []
        epoch_approx_kls = []
        epoch_clipfracs = []
        epoch_vf_clipfracs = []
        epoch_grad_norms = []

        batch_pbar = tqdm(
            range(n_batches),
            desc=f"Epoch {epoch+1}/{args.epochs}",
            unit="batch",
            dynamic_ncols=True,
            file=os.sys.stdout,
        )

        for batch_idx in batch_pbar:
            batch_start_time = time.time()
            start = batch_idx * args.batch_size
            end = min(start + args.batch_size, len(examples))
            batch = examples[start:end]

            # ---- Phase 1: Parallel rollout across policy GPUs ----
            for m in policy_models:
                m.eval()

            rollout_start = time.time()
            rollout_data = parallel_rollout(
                policy_models=policy_models,
                policy_tokenizers=policy_tokenizers,
                policy_gpu_ids=policy_gpu_ids,
                ref_model=ref_model,
                ref_gpu_id=ref_gpu_id,
                batch=batch,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
            )
            rollout_time = time.time() - rollout_start

            batch_rewards = [d["reward"] for d in rollout_data]
            epoch_rewards.extend(batch_rewards)

            # ---- Phase 2: Compute GAE advantages & returns (per-token) ----
            # For each example, place the scalar reward on the last response token
            # and compute GAE over the token-level value predictions.
            for d in rollout_data:
                resp_mask = d["response_mask"]  # (resp_len,)
                old_values = d["old_token_values"]  # (resp_len,)
                resp_len = resp_mask.size(0)

                token_rewards = torch.zeros(resp_len, dtype=torch.float32)
                token_rewards[-1] = d["reward"]

                # GAE computation (following veRL)
                with torch.no_grad():
                    advantages_rev = []
                    nextval = 0.0
                    lastgaelam = 0.0
                    for t in reversed(range(resp_len)):
                        delta = token_rewards[t] + args.gamma * nextval - old_values[t]
                        lastgaelam_ = delta + args.gamma * args.lam * lastgaelam
                        nextval = old_values[t].item() * resp_mask[t].item() + (1 - resp_mask[t].item()) * nextval
                        lastgaelam = lastgaelam_ * resp_mask[t].item() + (1 - resp_mask[t].item()) * lastgaelam
                        advantages_rev.append(lastgaelam)
                    advantages_t = torch.tensor(advantages_rev[::-1], dtype=torch.float32)
                    returns_t = advantages_t + old_values

                d["advantages"] = advantages_t  # (resp_len,)
                d["returns"] = returns_t  # (resp_len,)

            # Whiten advantages across the whole batch (veRL style)
            all_adv = torch.cat([d["advantages"] for d in rollout_data])
            all_mask = torch.cat([d["response_mask"] for d in rollout_data])
            masked_sum = (all_adv * all_mask).sum()
            masked_count = all_mask.sum().clamp(min=1.0)
            adv_mean = masked_sum / masked_count
            adv_var = ((all_adv - adv_mean) ** 2 * all_mask).sum() / masked_count
            adv_std = torch.sqrt(adv_var + 1e-8)
            for d in rollout_data:
                d["advantages"] = (d["advantages"] - adv_mean) / adv_std

            # ---- Phase 3: PPO update (on master GPU only) ----
            master_model.train()
            update_start = time.time()

            mb_total_losses = []
            mb_policy_losses = []
            mb_value_losses = []
            mb_entropies = []
            mb_approx_kls = []
            mb_clipfracs = []
            mb_vf_clipfracs = []

            for ppo_epoch in range(args.ppo_epochs):
                indices = list(range(len(rollout_data)))
                random.shuffle(indices)

                for mb_start in range(0, len(indices), args.mini_batch_size):
                    mb_indices = indices[mb_start:mb_start + args.mini_batch_size]

                    mb_loss = torch.tensor(0.0, device=device)
                    mb_n_tokens = 0
                    mb_stats = defaultdict(float)

                    for i in mb_indices:
                        d = rollout_data[i]
                        new_token_lp, token_ent, new_token_vals, resp_mask = forward_policy(
                            master_model,
                            d["query_tensor"],
                            d["query_mask"],
                            d["response_tensor"],
                            device,
                        )

                        old_token_lp = d["old_token_log_probs"].to(device)
                        ref_token_lp = d["ref_token_log_probs"].to(device)
                        adv = d["advantages"].to(device)
                        ret = d["returns"].to(device)
                        old_vals = d["old_token_values"].to(device)
                        r_mask = d["response_mask"].to(device)

                        # Policy loss (veRL style)
                        p_loss, p_stats = compute_policy_loss(
                            old_log_prob=old_token_lp,
                            log_prob=new_token_lp,
                            advantages=adv,
                            response_mask=r_mask,
                            cliprange=args.clip_epsilon,
                            clip_ratio_c=args.clip_ratio_c,
                        )

                        # Value loss (veRL style, clipped)
                        v_loss, v_stats = compute_value_loss(
                            vpreds=new_token_vals,
                            returns=ret,
                            old_values=old_vals,
                            response_mask=r_mask,
                            cliprange_value=args.cliprange_value,
                        )

                        # KL penalty (veRL style k3)
                        kl_per_token = compute_kl_penalty(
                            new_token_lp, ref_token_lp, r_mask,
                            kl_penalty_mode=args.kl_penalty_mode,
                        )
                        n_resp = r_mask.sum().clamp(min=1.0)
                        kl_loss = (kl_per_token * r_mask).sum() / n_resp

                        # Entropy bonus
                        ent_bonus = (token_ent * r_mask).sum() / n_resp

                        # Total loss
                        loss_i = (p_loss
                                  + args.value_coef * v_loss
                                  + args.kl_coef * kl_loss
                                  - args.entropy_coef * ent_bonus)

                        mb_loss = mb_loss + loss_i
                        n_tok = int(r_mask.sum().item())
                        mb_n_tokens += n_tok

                        for k, v in p_stats.items():
                            mb_stats[k] += v
                        for k, v in v_stats.items():
                            mb_stats[k] += v
                        mb_stats["ppo/entropy"] += float(ent_bonus.detach().cpu())
                        mb_stats["ppo/kl_penalty"] += float(kl_loss.detach().cpu())

                    n_mb = len(mb_indices)
                    mb_loss = mb_loss / n_mb
                    mb_loss.backward()

                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1

                    mb_total_losses.append(float(mb_loss.detach().cpu()))
                    mb_policy_losses.append(mb_stats.get("ppo/policy_loss", 0) / n_mb)
                    mb_value_losses.append(mb_stats.get("ppo/value_loss", 0) / n_mb)
                    mb_entropies.append(mb_stats.get("ppo/entropy", 0) / n_mb)
                    mb_approx_kls.append(mb_stats.get("ppo/approx_kl", 0) / n_mb)
                    mb_clipfracs.append(mb_stats.get("ppo/clipfrac", 0) / n_mb)
                    mb_vf_clipfracs.append(mb_stats.get("ppo/vf_clipfrac", 0) / n_mb)
                    epoch_grad_norms.append(float(grad_norm))

            update_time = time.time() - update_start

            # ---- Sync updated LoRA weights from master to replicas ----
            for replica in policy_models[1:]:
                _sync_lora_weights(master_model, replica)

            avg_total_loss = np.mean(mb_total_losses) if mb_total_losses else 0
            avg_policy_loss = np.mean(mb_policy_losses) if mb_policy_losses else 0
            avg_value_loss = np.mean(mb_value_losses) if mb_value_losses else 0
            avg_entropy = np.mean(mb_entropies) if mb_entropies else 0
            avg_approx_kl = np.mean(mb_approx_kls) if mb_approx_kls else 0
            avg_clipfrac = np.mean(mb_clipfracs) if mb_clipfracs else 0
            avg_vf_clipfrac = np.mean(mb_vf_clipfracs) if mb_vf_clipfracs else 0

            epoch_total_losses.append(avg_total_loss)
            epoch_policy_losses.append(avg_policy_loss)
            epoch_value_losses.append(avg_value_loss)
            epoch_entropies.append(avg_entropy)
            epoch_approx_kls.append(avg_approx_kl)
            epoch_clipfracs.append(avg_clipfrac)
            epoch_vf_clipfracs.append(avg_vf_clipfrac)

            batch_time = time.time() - batch_start_time
            batch_reward_mean = np.mean(batch_rewards)
            frac_positive = np.mean([1.0 if r > 0 else 0.0 for r in batch_rewards])

            # ---- Update progress bar ----
            batch_pbar.set_postfix({
                "loss": f"{avg_total_loss:.4f}",
                "p_loss": f"{avg_policy_loss:.4f}",
                "v_loss": f"{avg_value_loss:.4f}",
                "reward": f"{batch_reward_mean:.3f}",
                "kl": f"{avg_approx_kl:.4f}",
                "step": global_step,
            })

            # ---- Periodic text logging ----
            if (batch_idx + 1) % args.log_every == 0:
                recent_r = np.mean(epoch_rewards[-args.batch_size * args.log_every:])
                recent_l = np.mean(epoch_total_losses[-args.log_every:])
                _print(
                    f"  [{epoch+1}] batch {batch_idx+1}/{n_batches} | "
                    f"loss={recent_l:.4f} reward={recent_r:.4f} "
                    f"p_loss={avg_policy_loss:.4f} v_loss={avg_value_loss:.4f} "
                    f"entropy={avg_entropy:.4f} kl={avg_approx_kl:.4f} "
                    f"clipfrac={avg_clipfrac:.3f} vf_clipfrac={avg_vf_clipfrac:.3f} "
                    f"grad_norm={epoch_grad_norms[-1]:.4f} "
                    f"step={global_step} "
                    f"rollout={rollout_time:.1f}s update={update_time:.1f}s"
                )

            # ---- Wandb logging (per batch) ----
            if args.log_with == "wandb":
                import wandb
                log_dict = {
                    "train/epoch": epoch + 1,
                    "train/global_step": global_step,
                    "train/batch_idx": batch_idx + 1,
                    # Reward metrics
                    "reward/batch_mean": batch_reward_mean,
                    "reward/batch_min": float(np.min(batch_rewards)),
                    "reward/batch_max": float(np.max(batch_rewards)),
                    "reward/batch_std": float(np.std(batch_rewards)),
                    "reward/frac_positive": frac_positive,
                    "reward/running_mean": float(np.mean(epoch_rewards)),
                    # Loss metrics (averaged over all mini-batches)
                    "loss/total": avg_total_loss,
                    "loss/policy": avg_policy_loss,
                    "loss/value": avg_value_loss,
                    # PPO diagnostics
                    "ppo/entropy": avg_entropy,
                    "ppo/approx_kl": avg_approx_kl,
                    "ppo/clipfrac": avg_clipfrac,
                    "ppo/vf_clipfrac": avg_vf_clipfrac,
                    "ppo/grad_norm": epoch_grad_norms[-1],
                    # Timing
                    "timing/batch_seconds": batch_time,
                    "timing/rollout_seconds": rollout_time,
                    "timing/update_seconds": update_time,
                    # Learning rate
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                }
                wandb.log(log_dict, step=global_step)

            if args.save_every and global_step > 0 and global_step % args.save_every == 0:
                ckpt_dir = os.path.join(args.output_dir, f"step_{global_step}")
                os.makedirs(ckpt_dir, exist_ok=True)
                master_model.pretrained_model.save_pretrained(ckpt_dir)
                _print(f"  Saved checkpoint to {ckpt_dir}")

        batch_pbar.close()

        # ---- End of epoch ----
        avg_epoch_reward = np.mean(epoch_rewards) if epoch_rewards else 0
        avg_epoch_loss = np.mean(epoch_total_losses) if epoch_total_losses else 0
        _print(f"\nEpoch {epoch+1} summary: "
               f"avg_loss={avg_epoch_loss:.4f}, avg_reward={avg_epoch_reward:.4f}, "
               f"avg_policy_loss={np.mean(epoch_policy_losses):.4f}, "
               f"avg_value_loss={np.mean(epoch_value_losses):.4f}, "
               f"avg_entropy={np.mean(epoch_entropies):.4f}, "
               f"avg_kl={np.mean(epoch_approx_kls):.4f}, "
               f"avg_clipfrac={np.mean(epoch_clipfracs):.3f}")

        if args.log_with == "wandb":
            import wandb
            wandb.log({
                "epoch/avg_reward": avg_epoch_reward,
                "epoch/avg_loss": avg_epoch_loss,
                "epoch/avg_policy_loss": float(np.mean(epoch_policy_losses)),
                "epoch/avg_value_loss": float(np.mean(epoch_value_losses)),
                "epoch/avg_entropy": float(np.mean(epoch_entropies)),
                "epoch/avg_kl": float(np.mean(epoch_approx_kls)),
                "epoch/avg_clipfrac": float(np.mean(epoch_clipfracs)),
                "epoch/avg_vf_clipfrac": float(np.mean(epoch_vf_clipfracs)),
                "epoch/avg_grad_norm": float(np.mean(epoch_grad_norms)),
                "epoch/reward_std": float(np.std(epoch_rewards)),
                "epoch/num": epoch + 1,
            }, step=global_step)

        if avg_epoch_reward > best_reward:
            best_reward = avg_epoch_reward
            best_dir = os.path.join(args.output_dir, "best")
            os.makedirs(best_dir, exist_ok=True)
            master_model.pretrained_model.save_pretrained(best_dir)
            _print(f"  New best model (reward={best_reward:.4f}) saved to {best_dir}")

    # ---- Final save ----
    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    master_model.pretrained_model.save_pretrained(final_dir)
    _print(f"\nTraining complete. Final model saved to {final_dir}")
    _print(f"Best avg reward: {best_reward:.4f} (saved to {os.path.join(args.output_dir, 'best')})")

    if args.log_with == "wandb":
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()

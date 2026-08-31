"""
Offline GRPO trainer for memory selection (Memory-R1 style baseline).

This script trains a memory selector model using Group Relative Policy
Optimization (GRPO) in a purely offline setting — no environment rollouts.

Approach (following Memory-R1, adapted for text2sql):
  1. Load a pre-built memory bank and a dataset of (query, episode_outcome).
  2. For each query, retrieve k_candidates via cosine similarity.
  3. The selector model samples G candidate selections per query.
  4. A frozen reward model scores each selection (proxy for downstream task
     success — uses logged episode outcomes + memory quality signals).
  5. GRPO computes group-relative advantages and updates the policy.

Usage:
  python experiments/grpo_offline_memory_selector.py \
    --memory_file memory_bank/agent_topick/memory5-final.json \
    --episode_log_dir outputs/no_memories/agent_cosine-5/ \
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
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from transformers import AutoTokenizer, GenerationConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from trl import AutoModelForCausalLMWithValueHead


# ---------------------------------------------------------------------------
# Data collection: build (query, candidates, reward) tuples from logs
# ---------------------------------------------------------------------------

class OfflineSelectorDataset(Dataset):
    """
    Each item: {
        "query": str,                  # user's ambiguous query
        "candidate_prompt": str,       # formatted selection prompt with candidates
        "candidate_map": dict,         # {int_id: memory_dict}
        "reward": float,               # logged episode outcome (1.0 success, 0.0 fail)
        "positive_ids": list[int],     # IDs of candidates from successful episodes
    }
    """

    def __init__(
        self,
        examples: List[Dict],
    ):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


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


def format_candidates_prompt(
    query: str,
    candidates: List[Tuple[float, Dict]],
    k_select: int,
) -> Tuple[str, Dict[int, Dict]]:
    """Format candidates into a selection prompt (same format as PPO trainer)."""
    candidate_map = {}
    candidate_lines = []

    for i, (sim, mem) in enumerate(candidates, 1):
        candidate_map[i] = mem
        is_positive = mem.get("is_positive", False)
        p1 = "✓" if mem.get("phase1_completed", False) else "✗"
        p2 = "✓" if mem.get("phase2_completed", False) else "✗"
        cls = "Positive" if is_positive else "Negative"
        candidate_lines.append(
            f"[{i}] Query: {mem.get('query', '')} (Class: {cls}; P1={p1}, P2={p2})"
        )

    shown_ids = list(candidate_map.keys())
    shuffled_ids = shown_ids[:]
    random.shuffle(shuffled_ids)
    ex1 = ", ".join(map(str, shuffled_ids[:min(len(shuffled_ids), k_select)]))
    ex2 = (
        ", ".join(map(str, shuffled_ids[-min(len(shuffled_ids), k_select):]))
        if len(shuffled_ids) > k_select
        else ""
    )

    candidates_text = "\n".join(candidate_lines)

    prompt = f"""You are selecting the top {k_select} most relevant memory ids for a Text-to-SQL task.

[CURRENT QUERY]
{query}

[CANDIDATE MEMORIES]
{candidates_text}

[SELECTION CRITERIA]
Choose memories with:
- Similar task/intent (same type of question or answer: counting, ranking, trend-over-time, comparison, etc.).
- Similar schema/data surface (same or closely related databases, tables, and key columns).
- Similar SQL structure (comparable joins, aggregations, filters, subqueries, window functions, etc.).
- Similar constraints or edge cases (time windows, permissions/tenants, soft deletes, null handling, duplicates, outliers).

Among those, prefer memories that led to a correct final query or clearly improved/fixed a previous failure.

If selecting multiple ids, prefer a diverse set that covers different helpful aspects rather than near-duplicates.

[CRITICAL INSTRUCTION]
Reply with EXACTLY {k_select} id(s) from the brackets above, comma-separated.
Use ONLY the sequential ids in brackets (e.g. 1, 2, 3). Do NOT use the "Original ID".
No explanations. No extra text. Do not invent ids.

Valid examples (using the ids above):
{ex1}
{ex2}

Your selection (ids only):"""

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

    For each logged episode that has a valid outcome:
    - Look up the query from the dataset
    - Retrieve k_candidates from the memory bank
    - Record the episode reward as the ground truth signal
    """
    from openai import AzureOpenAI

    memories, emb_matrix = load_memory_bank(memory_file)
    print(f"Loaded {len(memories)} memories from {memory_file}")

    query_to_reward = {}
    log_files = glob.glob(os.path.join(episode_log_dir, "**", "*.jsonl"), recursive=True)
    for lf in log_files:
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
    print(f"Collected outcomes for {len(query_to_reward)} episodes from logs")

    dataset_entries = {}
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            iid = entry.get("instance_id", "")
            dataset_entries[iid] = entry

    idx_to_data = {}
    with open(data_path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            idx_to_data[i] = entry

    client = AzureOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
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
            print(f"Embedding failed for idx={idx}: {e}")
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

    print(f"Built {len(examples)} training examples "
          f"({sum(1 for e in examples if e['reward'] > 0)} positive, "
          f"{sum(1 for e in examples if e['reward'] <= 0)} negative)")
    return examples


# ---------------------------------------------------------------------------
# Reward function: score a selection given the offline data
# ---------------------------------------------------------------------------

def compute_selection_reward(
    selected_ids: List[int],
    example: Dict,
) -> float:
    """
    Offline reward for a memory selection (Memory-R1 style).

    Combines:
    1. Episode outcome (did the original episode succeed?)
    2. Selection quality (did we pick positive/successful memories?)

    The episode outcome is fixed for all selections of the same query, so
    the contrastive signal comes from (2): among G samples, those that
    select better memories get higher reward.
    """
    candidate_map = example["candidate_map"]
    positive_ids = set(example["positive_ids"])
    k_select = example.get("k_select", 1)

    if not selected_ids:
        return -0.5

    valid_ids = [sid for sid in selected_ids if sid in candidate_map]
    if not valid_ids:
        return -0.5

    n_positive_selected = sum(1 for sid in valid_ids if sid in positive_ids)
    n_total = len(valid_ids)
    selection_quality = n_positive_selected / max(n_total, 1)

    base_reward = example["reward"]

    reward = 0.5 * base_reward + 0.5 * selection_quality
    return reward


# ---------------------------------------------------------------------------
# GRPO training loop
# ---------------------------------------------------------------------------

def apply_chat_template(tokenizer, prompt: str) -> str:
    """Format prompt with chat template."""
    messages = [
        {"role": "system", "content": "You are a memory selection assistant. You only output comma-separated numbers."},
        {"role": "user", "content": prompt},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def parse_selection(text: str) -> List[int]:
    """Parse comma-separated IDs from model output."""
    numbers = re.findall(r"\b\d+\b", text)
    return [int(n) for n in numbers[:5]]


@torch.no_grad()
def sample_group_responses(
    model: nn.Module,
    tokenizer,
    prompt_text: str,
    device: torch.device,
    group_size: int = 8,
    max_new_tokens: int = 30,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> Tuple[List[str], List[torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Sample G candidate responses for one prompt (GRPO group).

    Returns:
        response_texts: list[str] of decoded responses
        response_tensors: list[Tensor] of token IDs per response
        query_tensor: shared query input IDs [Q]
        query_mask: shared query attention mask [Q]
    """
    formatted = apply_chat_template(tokenizer, prompt_text)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    query_tensor = inputs.input_ids.squeeze(0)
    query_mask = inputs.attention_mask.squeeze(0)

    input_ids = inputs.input_ids.expand(group_size, -1)
    attention_mask = inputs.attention_mask.expand(group_size, -1)

    gen_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    generated = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        generation_config=gen_config,
    )

    input_length = inputs.input_ids.shape[1]
    response_texts = []
    response_tensors = []
    for i in range(group_size):
        resp_ids = generated[i][input_length:]
        resp_text = tokenizer.decode(resp_ids, skip_special_tokens=True).strip()
        numbers = re.findall(r"\b\d+\b", resp_text)
        if numbers:
            validated = ", ".join(numbers[:5])
            validated_tensor = tokenizer(
                validated, return_tensors="pt", add_special_tokens=False
            ).input_ids.squeeze(0).to(device)
            response_tensors.append(validated_tensor)
            response_texts.append(validated)
        else:
            fallback = "1"
            fallback_tensor = tokenizer(
                fallback, return_tensors="pt", add_special_tokens=False
            ).input_ids.squeeze(0).to(device)
            response_tensors.append(fallback_tensor)
            response_texts.append(fallback)

    return response_texts, response_tensors, query_tensor, query_mask


def compute_log_probs_for_response(
    model: nn.Module,
    query_tensor: torch.Tensor,
    query_mask: torch.Tensor,
    response_tensor: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute sum of log probs for response tokens conditioned on query.
    Returns scalar tensor.
    """
    q = query_tensor.to(device)
    r = response_tensor.to(device)
    qm = query_mask.to(device)

    full_seq = torch.cat([q, r], dim=0).unsqueeze(0)
    r_mask = torch.ones_like(r)
    full_mask = torch.cat([qm, r_mask], dim=0).unsqueeze(0)

    Q = q.size(0)
    R = r.size(0)

    outputs = model(input_ids=full_seq, attention_mask=full_mask, return_dict=True)
    logits = outputs.logits.float()

    logits_shifted = logits[:, :-1, :]
    labels = full_seq[:, 1:]

    resp_start = max(0, Q - 1)
    resp_stop = resp_start + R

    response_logits = logits_shifted[:, resp_start:resp_stop, :]
    response_labels = labels[:, resp_start:resp_stop]

    log_probs = F.log_softmax(response_logits, dim=-1)
    token_log_probs = log_probs.gather(
        -1, response_labels.unsqueeze(-1)
    ).squeeze(-1)

    return token_log_probs.sum(dim=-1).squeeze(0)


def grpo_step(
    policy_model: nn.Module,
    ref_model: nn.Module,
    tokenizer,
    batch: List[Dict],
    device: torch.device,
    group_size: int = 8,
    clip_epsilon: float = 0.2,
    kl_coef: float = 0.01,
    temperature: float = 0.7,
    max_new_tokens: int = 30,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    One GRPO update step over a batch of examples.

    For each example in the batch:
      1. Sample G responses from the current policy
      2. Score each response (offline reward)
      3. Compute group-relative advantages
      4. Compute GRPO loss with clipped ratio + KL penalty

    Returns (loss, stats_dict).
    """
    policy_model.eval()

    all_query_tensors = []
    all_query_masks = []
    all_response_tensors = []
    all_old_log_probs = []
    all_advantages = []

    total_reward_sum = 0.0
    total_count = 0

    base_model = policy_model
    if hasattr(policy_model, "pretrained_model"):
        base_model = policy_model.pretrained_model
    if hasattr(base_model, "model"):
        base_model_for_gen = base_model
    else:
        base_model_for_gen = base_model

    for example in batch:
        prompt = example["candidate_prompt"]

        response_texts, response_tensors, query_tensor, query_mask = (
            sample_group_responses(
                base_model_for_gen,
                tokenizer,
                prompt,
                device,
                group_size=group_size,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
        )

        rewards = []
        for resp_text in response_texts:
            selected_ids = parse_selection(resp_text)
            r = compute_selection_reward(selected_ids, example)
            rewards.append(r)
            total_reward_sum += r
            total_count += 1

        rewards_t = torch.tensor(rewards, dtype=torch.float32)
        r_mean = rewards_t.mean()
        r_std = rewards_t.std()
        if r_std < 1e-8:
            advantages = torch.zeros_like(rewards_t)
        else:
            advantages = (rewards_t - r_mean) / (r_std + 1e-8)

        with torch.no_grad():
            for i in range(group_size):
                old_lp = compute_log_probs_for_response(
                    base_model_for_gen,
                    query_tensor,
                    query_mask,
                    response_tensors[i],
                    device,
                )
                all_query_tensors.append(query_tensor)
                all_query_masks.append(query_mask)
                all_response_tensors.append(response_tensors[i])
                all_old_log_probs.append(old_lp.detach())
                all_advantages.append(advantages[i])

    if not all_response_tensors:
        return torch.tensor(0.0, device=device, requires_grad=True), {"grpo/loss": 0.0}

    policy_model.train()

    total_loss = torch.tensor(0.0, device=device)
    total_policy_loss = 0.0
    total_kl_loss = 0.0
    total_ratio_sum = 0.0
    N = len(all_response_tensors)

    for i in range(N):
        new_lp = compute_log_probs_for_response(
            base_model_for_gen,
            all_query_tensors[i],
            all_query_masks[i],
            all_response_tensors[i],
            device,
        )

        with torch.no_grad():
            ref_base = ref_model
            if hasattr(ref_model, "pretrained_model"):
                ref_base = ref_model.pretrained_model
            ref_lp = compute_log_probs_for_response(
                ref_base,
                all_query_tensors[i],
                all_query_masks[i],
                all_response_tensors[i],
                device,
            )

        old_lp = all_old_log_probs[i].to(device)
        adv = all_advantages[i].to(device)

        log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)

        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * adv
        policy_loss = -torch.min(surr1, surr2)

        kl = (new_lp - ref_lp).clamp(-10.0, 10.0)

        loss_i = policy_loss + kl_coef * kl
        total_loss = total_loss + loss_i

        total_policy_loss += float(policy_loss.detach().cpu())
        total_kl_loss += float(kl.detach().cpu())
        total_ratio_sum += float(ratio.detach().cpu())

    total_loss = total_loss / N

    stats = {
        "grpo/loss": float(total_loss.detach().cpu()),
        "grpo/policy_loss": total_policy_loss / N,
        "grpo/kl": total_kl_loss / N,
        "grpo/ratio_mean": total_ratio_sum / N,
        "grpo/reward_mean": total_reward_sum / max(total_count, 1),
        "grpo/batch_size": len(batch),
        "grpo/total_samples": N,
    }

    return total_loss, stats


# ---------------------------------------------------------------------------
# Main training script
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Offline GRPO training for memory selector (Memory-R1 baseline)"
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
    # GRPO hyperparams
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Number of examples per GRPO step")
    parser.add_argument("--group_size", type=int, default=8,
                        help="G: number of candidate responses per example (GRPO group)")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--clip_epsilon", type=float, default=0.2)
    parser.add_argument("--kl_coef", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature for GRPO exploration")
    parser.add_argument("--max_new_tokens", type=int, default=30)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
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
    # Pre-collected data
    parser.add_argument("--training_data_cache", type=str, default=None,
                        help="Path to cached training data JSON (skip data collection)")

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ------------------------------------------------------------------
    # 1. Collect or load training data
    # ------------------------------------------------------------------
    if args.training_data_cache and os.path.exists(args.training_data_cache):
        print(f"Loading cached training data from {args.training_data_cache}")
        with open(args.training_data_cache) as f:
            examples = json.load(f)
        print(f"Loaded {len(examples)} cached examples")
    else:
        print("Collecting training data from episode logs...")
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
            print(f"Cached training data to {args.training_data_cache}")

    if args.max_examples and len(examples) > args.max_examples:
        examples = examples[: args.max_examples]
        print(f"Capped to {len(examples)} examples")

    if not examples:
        print("No training examples found. Check your episode_log_dir and data_path.")
        return

    # ------------------------------------------------------------------
    # 2. Load model + tokenizer
    # ------------------------------------------------------------------
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    from transformers import BitsAndBytesConfig
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    policy_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
    ).to(device)

    policy_model.pretrained_model = prepare_model_for_kbit_training(
        policy_model.pretrained_model
    )
    if hasattr(policy_model.pretrained_model, "config"):
        policy_model.pretrained_model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    if args.resume_from and os.path.isdir(args.resume_from):
        print(f"Resuming from checkpoint: {args.resume_from}")
        policy_model.pretrained_model = PeftModel.from_pretrained(
            policy_model.pretrained_model,
            args.resume_from,
            is_trainable=True,
        )
    else:
        policy_model.pretrained_model = get_peft_model(
            policy_model.pretrained_model, lora_config
        )

    for p in policy_model.v_head.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in policy_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in policy_model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    # Reference model (frozen copy for KL)
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
    ).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # ------------------------------------------------------------------
    # 3. Optimizer
    # ------------------------------------------------------------------
    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, eps=1e-5)

    # ------------------------------------------------------------------
    # 4. Wandb
    # ------------------------------------------------------------------
    if args.log_with == "wandb":
        import wandb
        wandb.init(
            project="memoryr1-offline-selector",
            name=f"grpo_{args.model_name.split('/')[-1]}_{time.strftime('%Y%m%d_%H%M')}",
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
        epoch_rewards = []
        epoch_losses = []

        n_batches = math.ceil(len(examples) / args.batch_size)
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{args.epochs} — {n_batches} batches")
        print(f"{'='*60}")

        optimizer.zero_grad()

        for batch_idx in range(n_batches):
            start = batch_idx * args.batch_size
            end = min(start + args.batch_size, len(examples))
            batch = examples[start:end]

            loss, stats = grpo_step(
                policy_model=policy_model,
                ref_model=ref_model,
                tokenizer=tokenizer,
                batch=batch,
                device=device,
                group_size=args.group_size,
                clip_epsilon=args.clip_epsilon,
                kl_coef=args.kl_coef,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
            )

            scaled_loss = loss / args.grad_accum_steps
            scaled_loss.backward()

            if (batch_idx + 1) % args.grad_accum_steps == 0 or batch_idx == n_batches - 1:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

            epoch_rewards.append(stats.get("grpo/reward_mean", 0))
            epoch_losses.append(stats.get("grpo/loss", 0))

            if (batch_idx + 1) % args.log_every == 0:
                avg_r = np.mean(epoch_rewards[-args.log_every:])
                avg_l = np.mean(epoch_losses[-args.log_every:])
                print(
                    f"  [{epoch+1}] batch {batch_idx+1}/{n_batches} | "
                    f"loss={avg_l:.4f} reward={avg_r:.4f} "
                    f"ratio={stats.get('grpo/ratio_mean', 0):.3f} "
                    f"kl={stats.get('grpo/kl', 0):.4f}"
                )

            if args.log_with == "wandb":
                import wandb
                wandb.log(
                    {**stats, "epoch": epoch + 1, "global_step": global_step},
                    step=global_step,
                )

            if args.save_every and global_step > 0 and global_step % args.save_every == 0:
                ckpt_dir = os.path.join(args.output_dir, f"step_{global_step}")
                os.makedirs(ckpt_dir, exist_ok=True)
                policy_model.pretrained_model.save_pretrained(ckpt_dir)
                print(f"  Saved checkpoint to {ckpt_dir}")

        avg_epoch_reward = np.mean(epoch_rewards) if epoch_rewards else 0
        avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else 0
        print(f"\nEpoch {epoch+1} summary: avg_loss={avg_epoch_loss:.4f}, avg_reward={avg_epoch_reward:.4f}")

        if avg_epoch_reward > best_reward:
            best_reward = avg_epoch_reward
            best_dir = os.path.join(args.output_dir, "best")
            os.makedirs(best_dir, exist_ok=True)
            policy_model.pretrained_model.save_pretrained(best_dir)
            print(f"  New best model (reward={best_reward:.4f}) saved to {best_dir}")

    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    policy_model.pretrained_model.save_pretrained(final_dir)
    print(f"\nTraining complete. Final model saved to {final_dir}")
    print(f"Best avg reward: {best_reward:.4f} (saved to {os.path.join(args.output_dir, 'best')})")

    if args.log_with == "wandb":
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()

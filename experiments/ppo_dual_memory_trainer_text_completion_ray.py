# experiments/ppo_dual_memory_trainer_text_completion_ray.py

import sys
import os
import argparse
import random
import re
import time
import hashlib

import queue
from typing import Dict, Tuple, Optional, List, Any
from datetime import timedelta
import copy

# ---- NCCL robustness (safe defaults) ----
os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("NCCL_BLOCKING_WAIT", "1")
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
os.environ.setdefault("RAY_DISABLE_METRICS_COLLECTION", "1")

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np
import torch
from tqdm import tqdm
from accelerate import Accelerator, InitProcessGroupKwargs
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig

from trl import create_reference_model

# ── Matplotlib (headless) for curves ──────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- RAY IMPORTS ---
os.environ["RAY_DEDUP_LOGS"] = "0"

import ray
from src.utils.pg_naming import safe_pg_db_name
from src.utils.ray_utils import (
    init_shared_ray_for_accelerate,
    shared_run_id_from_args,
)


# ---------------------------------------------------------------------------
# Runtime patch: fix TRL value-head state_dict
# ---------------------------------------------------------------------------
import torch.nn as _nn
from trl.models.modeling_value_head import AutoModelForCausalLMWithValueHead as _TRLVHead

def _safe_vhead_state_dict(self, *args, **kwargs):
    base_sd = _nn.Module.state_dict(self, *args, **kwargs)
    v_head_sd = {k: v.detach().clone() for k, v in self.v_head.state_dict().items()}
    for k in list(v_head_sd.keys()):
        v = v_head_sd[k]
        if getattr(v, "dtype", None) == torch.bfloat16:
            v_head_sd[k] = v.float()
    for k, v in v_head_sd.items():
        base_sd[f"v_head.{k}"] = v
    return base_sd

_TRLVHead.state_dict = _safe_vhead_state_dict


# --- Local imports ---
from src.memory.episode_memory_ppo_ray import LongTermMemorySystem as PPOLongTermMemorySystem, EpisodeMemory
from src.memory.step_memory_reward_utils import LocalPRMScorer
from experiments.eval_react_bird_interact_text_completion_ppo_dual_ray import ExperimentWrapper, BudgetTracker
from src.envs.bird_interact_env.token_counter import token_counter

from torch.utils.data import DataLoader

# Optional wandb for direct logging (ensures custom metrics appear in UI)
try:
    import wandb as _wandb
except ImportError:
    _wandb = None


def _log_to_wandb_if_main(accelerator, metrics: dict, step: int, label: str = "metrics"):
    """Log metrics to wandb. Skips accelerator.log to avoid WandBTracker.run AttributeError in some envs."""
    if not accelerator.is_main_process or not metrics:
        return
    try:
        if _wandb is not None and _wandb.run is not None:
            _wandb.log(metrics, step=step, commit=True)
            accelerator.print(f"[Wandb] Logged {label} at step={step}")
    except Exception as e:
        accelerator.print(f"[Wandb] Log failed at step={step}: {e}")


# --- utilities---
from experiments.utils.ppo_trainer_utils import (
    GlobalRateLimiter,
    StepSelectorRequestQueue,
    RayRolloutWorker as _BaseRayRolloutWorker,
    IndexDataset,
    collate_indices,
    get_base_causal_lm,
    run_ppo_environment_step,
    generate_memory_selection_response,
    generate_memory_selection_response_batched,
    compute_ppo_loss,
    load_or_init_selector,
    compute_token_level_logprobs_batched,
    run_step_selector_action_batched,
    safe_save_pretrained,
)


def make_exp_runner(args, external_memory_system=None, *, disable_logging=False, rate_limit_callback=None, rate_limiter_handle=None, prm_scorer=None):
    return ExperimentWrapper(
        args=args,
        external_memory_system=external_memory_system,
        disable_logging=disable_logging,
        rate_limit_callback=rate_limit_callback,
        rate_limiter_handle=rate_limiter_handle,
        prm_scorer=prm_scorer,
    )


_BaseRolloutWorkerPlain = (
    _BaseRayRolloutWorker.__ray_metadata__.modified_class.__ray_actor_class__
)


@ray.remote(max_concurrency=1)
class RayRolloutWorker(_BaseRolloutWorkerPlain):
    """Text-completion variant that uses the text-completion ExperimentWrapper."""

    def _ensure_initialized(self):
        if self.exp_runner is not None:
            return

        def _ray_rate_limit_callback():
            wait_time = ray.get(self._rate_limiter.acquire.remote())
            if wait_time > 0:
                time.sleep(wait_time)

        # Use the TEXT COMPLETION ExperimentWrapper instead of azure response
        self.exp_runner = ExperimentWrapper(
            args=self.args,
            external_memory_system=None,
            disable_logging=True,
            rate_limit_callback=_ray_rate_limit_callback,
            rate_limiter_handle=self._rate_limiter,
            prm_scorer=None,
        )

        self.exp_runner.env.set_db_name_mapper(lambda _base: self.worker_db_name)

        if self._step_queue_name and (self._step_queue is None):
            try:
                self._step_queue = ray.get_actor(self._step_queue_name)
            except Exception as e:
                print(f"[RayRolloutWorker {self.worker_id}] Warning: could not get StepSelectorRequestQueue '{self._step_queue_name}': {e}")
                self._step_queue = None

        if self._step_buffer_name and (self._step_buffer is None):
            try:
                self._step_buffer = ray.get_actor(self._step_buffer_name)
            except Exception as e:
                print(f"[RayRolloutWorker {self.worker_id}] Warning: could not get step buffer actor '{self._step_buffer_name}': {e}")
                self._step_buffer = None


@ray.remote(max_concurrency=32)
class StepTransitionBuffer:
    """
    Shared buffer of step-level transitions for the step-selector PPO.
    Transitions are dicts with:
      - 'q': list[int]
      - 'q_mask': list[int]
      - 'r': list[int]
      - 'old_log_prob': list[float]  (token-level log-probs)
      - 'reward': float
      - 'old_value': float | None (optional; for value loss clipping)

    max_concurrency=32 to avoid the same convoy stall as the queues.
    Internal state is guarded by a lock.
    """

    def __init__(self, max_size: int = 100000):
        import threading
        from collections import deque
        self._lock = threading.Lock()
        self.buffer = deque(maxlen=int(max_size))
        self.max_size = int(max_size)

    def push(self, transition: dict):
        with self._lock:
            self.buffer.append(transition)
            return len(self.buffer)

    def push_batch(self, transitions: list):
        with self._lock:
            self.buffer.extend(transitions)
            return len(self.buffer)

    def pop_batch(self, batch_size: int):
        with self._lock:
            batch_size = min(max(1, int(batch_size)), len(self.buffer))
            batch = [self.buffer.popleft() for _ in range(batch_size)]
            return batch

    def size(self) -> int:
        with self._lock:
            return len(self.buffer)


def _step_selector_service_loop(
    queue_name: str,
    step_policy_model,
    tokenizer,
    device,
    stop_event,
    batch_size: int = 8,
    gpu_lock=None,
    prm_scorer=None,
):
    """
    Background loop running on the main Accelerate process.

    It:
      - pops requests from the StepSelectorRequestQueue,
      - runs the step-selector policy on GPU using run_step_selector_action(),
      - if prm_scorer and (state_blob, cand_map) are in the request, runs PRM
        for each selected memory in the same GPU lock (one round-trip total),
      - writes responses back to the queue.

    Ray workers (CPU) block on get_response(...) while this loop is serving them.
    Combining step selector + PRM in one request reduces CPU<->GPU round-trips
    from 1 + N per turn to 1 per turn.

    If gpu_lock is provided, the loop acquires it before any GPU work and
    releases it afterwards so the main training thread can safely use the
    same GPU for PPO updates without racing this thread.
    """
    import time
    import ray

    try:
        queue = ray.get_actor(queue_name)
    except Exception as e:
        print(f"[StepSelectorService] Could not get StepSelectorRequestQueue '{queue_name}': {e}")
        return

    served_count = 0
    last_heartbeat = time.time()
    HEARTBEAT_INTERVAL_S = 300

    while not stop_event.is_set():
        now = time.time()
        if now - last_heartbeat > HEARTBEAT_INTERVAL_S:
            print(f"[StepSelectorService] heartbeat: served {served_count} requests so far")
            last_heartbeat = now

        try:
            batch = ray.get(queue.pop_batch.remote(batch_size))
        except Exception as e:
            print(f"[StepSelectorService] pop_batch failed: {e}")
            time.sleep(0.1)
            continue

        if not batch:
            time.sleep(0.002)
            continue

        # Hold GPU lock once for the whole batch to reduce lock churn and keep
        # GPU busy; defer set_response until after release to avoid Ray RPC under lock.
        if gpu_lock is not None:
            gpu_lock.acquire()
        responses_to_send = []
        try:
            prompt_texts = [req.get("prompt_text", "") for _, req in batch]
            max_ids_list = [int(req.get("max_ids", 5) or 5) for _, req in batch]
            step_results = run_step_selector_action_batched(
                policy_model=step_policy_model,
                tokenizer=tokenizer,
                prompt_texts=prompt_texts,
                max_ids_per_request=max_ids_list,
                device=device,
            )
            if len(step_results) != len(batch):
                step_results = step_results + [
                    ([], torch.empty(0), torch.empty(0), torch.empty(0), 0.0, 0.0)
                    for _ in range(len(batch) - len(step_results))
                ][: len(batch)]

            # Collect all (state, memory) pairs for batched PRM; record (start, end) per request
            prm_pairs = []
            prm_request_ranges = []
            for (request_id, req), step_result in zip(batch, step_results):
                ids = step_result[0]
                q_cpu = step_result[1]
                q_mask_cpu = step_result[2]
                r_cpu = step_result[3]
                old_lp = step_result[4]
                state_blob = req.get("state_blob")
                cand_map = req.get("cand_map") or {}
                start = len(prm_pairs)
                if prm_scorer is not None and state_blob is not None and cand_map and ids:
                    for vid in ids:
                        mem = cand_map.get(vid) or cand_map.get(str(vid)) or cand_map.get(int(vid) if isinstance(vid, str) else vid)
                        if mem is None:
                            continue
                        entry = {
                            "trigger_state_raw": mem.get("trigger_state_raw", ""),
                            "action_skeleton": mem.get("action_skeleton", ""),
                            "action_result_raw": mem.get("action_result_raw", ""),
                            "outcome_type": mem.get("outcome_type", ""),
                            "note": mem.get("note", "Retrieved step memory."),
                        }
                        prm_pairs.append((state_blob, entry))
                prm_request_ranges.append((start, len(prm_pairs)))

            # One batched PRM call for the whole batch (or per-request loop if no score_batch)
            prm_rewards_flat = []
            if prm_pairs and prm_scorer is not None and hasattr(prm_scorer, "score_batch"):
                try:
                    batch_results = prm_scorer.score_batch(prm_pairs)
                    prm_rewards_flat = [float(r) for r, _ in batch_results]
                except Exception as prm_e:
                    prm_rewards_flat = [0.0] * len(prm_pairs)
            elif prm_pairs and prm_scorer is not None:
                for state_blob, entry in prm_pairs:
                    try:
                        r, _ = prm_scorer.score(current_state=state_blob, candidate_memory=entry)
                        prm_rewards_flat.append(float(r))
                    except Exception:
                        prm_rewards_flat.append(0.0)

            for (request_id, req), step_result, (start, end) in zip(
                batch, step_results, prm_request_ranges
            ):
                try:
                    ids = step_result[0]
                    q_cpu = step_result[1]
                    q_mask_cpu = step_result[2]
                    r_cpu = step_result[3]
                    old_lp = step_result[4]
                    old_value = step_result[5] if len(step_result) > 5 else 0.0
                    judged_reward = None
                    if start < end and prm_rewards_flat:
                        judged_reward = sum(prm_rewards_flat[start:end]) / (end - start)

                    # old_lp is now list[float] (token-level); pass through as-is
                    old_lp_serializable = old_lp if isinstance(old_lp, list) else [float(old_lp)]

                    resp = {
                        "indices": ids,
                        "q": q_cpu.tolist() if q_cpu.numel() > 0 else [],
                        "q_mask": q_mask_cpu.tolist() if q_mask_cpu.numel() > 0 else [],
                        "r": r_cpu.tolist() if r_cpu.numel() > 0 else [],
                        "old_log_prob": old_lp_serializable,
                        "old_value": float(old_value),
                    }
                    if judged_reward is not None:
                        resp["judged_reward"] = float(judged_reward)
                except Exception as e:
                    print(f"[StepSelectorService] Error processing request {request_id}: {e}")
                    resp = {
                        "indices": [],
                        "q": [],
                        "q_mask": [],
                        "r": [],
                        "old_log_prob": [],
                        "old_value": 0.0,
                    }
                responses_to_send.append((request_id, resp))
        finally:
            if gpu_lock is not None:
                gpu_lock.release()

        for request_id, resp in responses_to_send:
            queue.set_response.remote(request_id, resp)
            served_count += 1

    print(f"[StepSelectorService] stop_event set; exiting (served {served_count} total).")


# =============================================================================
# Argparse
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    # Model
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen1.5-8B")
    parser.add_argument("--output_dir", type=str, default="ppo_reranker_v1")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # Training
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--mini_batch_size", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1.41e-5)
    parser.add_argument("--log_with", type=str, default="wandb")
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--init_kl_coef", type=float, default=0.05)
    parser.add_argument("--cliprange", type=float, default=0.15)
    parser.add_argument("--vf_coef", type=float, default=0.1)
    parser.add_argument("--entropy_coef", type=float, default=0.003)
    parser.add_argument(
        "--cliprange_value",
        type=float,
        default=0.2,
        help="Value loss clipping: limit change from V_old (step PPO). 0 = no clipping.",
    )
    parser.add_argument(
        "--normalize_rewards",
        action="store_true",
        help="Normalize rewards to zero mean, unit var per batch (step PPO).",
    )
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--lam", type=float, default=0.95)

    parser.add_argument("--rollouts_per_example", type=int, default=1)

    parser.add_argument("--k_candidates", type=int, default=50)
    parser.add_argument("--k_select", type=int, default=5)
    parser.add_argument(
        "--step_k_select",
        type=int,
        default=5,
        help="Max step-level memories the step selector can pick per turn (analogous to --k_select for episodes).",
    )

    # Environment args
    parser.add_argument("--env", type=str, default="bird_interact_sql")
    parser.add_argument("--kb_path", type=str, default=None)
    parser.add_argument("--db_host", type=str, default="bird-interact-postgresql")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--log_dir", type=str, default="./outputs/ppo_runs/")
    parser.add_argument("--max_turns", type=int, default=15)
    parser.add_argument("--agent_model", type=str, default="gpt-4o-akozubek")
    parser.add_argument("--user_model", type=str, default="gpt-4o-akozubek")
    parser.add_argument(
        "--agent_model_provider",
        type=str,
        default="azure",
        help="LLM backend for the agent: azure, openai, or cortex (Snowflake PAT + config_cortex.py).",
    )
    parser.add_argument("--user_model_provider", type=str, default="azure")
    parser.add_argument("--db_port", type=int, default=5432)
    parser.add_argument("--env_interact_budget", type=int, default=3)
    parser.add_argument("--submit_budget", type=int, default=3)
    parser.add_argument("--user_patience_budget", type=int, default=6)

    # Memory args
    parser.add_argument("--use_memory", action="store_true")
    parser.add_argument("--memory_file", type=str, required=True)
    parser.add_argument("--memory_top_k", type=int, default=3)
    parser.add_argument(
        "--positive_only",
        action="store_true",
        help="When set, episode and step memory retrieval only returns POSITIVE memories. "
             "When omitted (default), both positive and negative memories are retrieved.",
    )
    parser.add_argument(
        "--exclude_self_instance",
        action="store_true",
        help="When set, episode memory retrieval excludes candidates whose query text "
             "(case/whitespace-normalized) matches the current example's query. This "
             "prevents self-retrieval leakage across different dataset files/orderings. "
             "Step memory is unaffected (abstract action skeletons carry no leakage risk). "
             "Recommended for evaluation / reporting runs.",
    )

    # Flags
    parser.add_argument("--reasoning_effort", type=str, default=None,
                        choices=["none", "minimal", "low", "medium", "high", "xhigh"],
                        help="Reasoning effort for reasoning models (e.g., low/medium/high)")
    parser.add_argument("--use_encoder_decoder", action="store_true")
    parser.add_argument("--debug_mode", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--debug_sol_sql", action="store_true")
    parser.add_argument("--human_mode", action="store_true")
    parser.add_argument("--debug_num", type=int, default=None)

    parser.add_argument(
        "--inference_only",
        action="store_true",
        help="Run pure inference (no PPO)."
    )

    # Process Reward Model (PRM) selection
    parser.add_argument(
        "--prm",
        type=str,
        default="API",
        choices=["API", "PRM"],
        help=(
            "Step-wise memory reward source. "
            "'API' uses the existing LLM-as-Judge via Azure OpenAI (default). "
            "'PRM' loads a trained local process reward model from --prm_model_path "
            "and uses it for GPU-local episodes (Ray workers fall back to no judging)."
        ),
    )
    parser.add_argument(
        "--prm_model_path",
        type=str,
        default=None,
        help=(
            "Path to the trained PRM model checkpoint (HuggingFace format). "
            "Required when --prm PRM is set. The model should be trained via "
            "prm_grpo.sh and accept the step-memory rubric prompt format."
        ),
    )
    parser.add_argument(
        "--prm_tokenizer",
        type=str,
        default=None,
        help=(
            "Optional: HuggingFace model name/path for PRM tokenizer (e.g. base model). "
            "If set, the tokenizer is loaded from here instead of the checkpoint; "
            "avoids Mistral regex warnings and ensures correct tokenization when "
            "the PRM was trained from that base."
        ),
    )

    # selector dirs + freeze flags
    parser.add_argument("--episode_selector_dir", type=str, default=None)
    parser.add_argument("--step_selector_dir", type=str, default=None)
    parser.add_argument(
        "--step_selector_batch_size",
        type=int,
        default=8,
        help="Max requests to process per StepSelectorService batch (larger = fewer lock acquisitions, more GPU memory).",
    )
    parser.add_argument("--freeze_episode_selector", action="store_true")
    parser.add_argument("--freeze_step_selector", action="store_true")

    # Ray rollout args
    parser.add_argument(
        "--rollout_parallelism",
        type=int,
        default=0,
        help="TOTAL Ray rollout workers across all ranks. 0 = auto cap."
    )
    parser.add_argument(
        "--rollout_mp_start",
        type=str,
        default="spawn",
        choices=["spawn", "fork", "forkserver"],
        help="Multiprocessing start method (deprecated for Ray, but kept for compat)."
    )
    parser.add_argument(
        "--rollout_timeout_s",
        type=int,
        default=0,
        help="If >0, per-episode timeout (seconds) for rollout workers."
    )
    parser.add_argument(
        "--rollout_actor_cpus",
        type=float,
        default=0.05,
        help="Ray logical CPU reservation per rollout actor. Lower for I/O-bound LLM calls."
    )
    parser.add_argument(
        "--ray_actor_ready_timeout_s",
        type=int,
        default=60,
        help="How long to wait for rollout actors to come up before continuing."
    )

    # Resume from checkpoint
    parser.add_argument(
        "--start_epoch",
        type=int,
        default=0,
        help=(
            "Zero-based epoch index to resume from.  Epochs < start_epoch are "
            "skipped entirely (model weights should already be loaded via "
            "--episode_selector_dir / --step_selector_dir).  "
            "Example: if epochs 1-2 are done, pass --start_epoch 2 --epochs 4 "
            "to run epochs 3-4."
        ),
    )
    parser.add_argument(
        "--resume_global_step",
        type=int,
        default=0,
        help=(
            "Global training step to resume from (affects wandb x-axis and "
            "eval scheduling)."
        ),
    )
    parser.add_argument(
        "--resume_best_eval_reward",
        type=float,
        default=None,
        help=(
            "Best eval reward achieved before this run.  New checkpoints are "
            "only saved when eval reward exceeds this value."
        ),
    )

    # Evaluation / checkpointing
    parser.add_argument(
        "--eval_data_path",
        type=str,
        default="./data/bird-interact-full/bird_interact_data.jsonl",
        help=(
            "Path to evaluation set used for checkpoint selection. "
            "Set equal to --data_path if you don't have a separate eval set."
        ),
    )
    parser.add_argument(
        "--eval_db_host",
        type=str,
        default="bird-interact-postgresql-full",
        help=(
            "Postgres host for the eval DB. "
            "Set equal to --db_host if you don't need a separate eval DB."
        ),
    )
    parser.add_argument(
        "--max_eval_examples",
        type=int,
        default=None,
        help="Optional cap on number of eval examples per epoch (None = full eval set).",
    )
    parser.add_argument(
        "--eval_every_steps",
        type=int,
        default=10,
        help=(
            "Run evaluation every N training steps and save the best model by eval reward (overwrites previous best). "
            "Best checkpoint is written to --episode_selector_dir and --step_selector_dir. "
            "None = only evaluate and save best at end of each epoch."
        ),
    )

    return parser.parse_args()


# =============================================================================
# Per-epoch memory-file helpers
# =============================================================================

def epoch_memory_path(base_path: str, epoch_idx: int) -> str:
    base, ext = os.path.splitext(base_path)
    if ext == "":
        ext = ".jsonl"
    return f"{base}_epoch{epoch_idx+1}{ext}"


def _ensure_rank_shard_exists(memfile_base: str, process_rank: int) -> str:
    base, _ext = os.path.splitext(memfile_base)
    shard = f"{base}_p{process_rank}.jsonl"
    shard_dir = os.path.dirname(shard)
    if shard_dir:
        os.makedirs(shard_dir, exist_ok=True)
    if not os.path.exists(shard):
        open(shard, "a").close()
    return shard


def _episode_memory_writer_loop(
    mem_queue: queue.Queue,
    memory_system_ref: List[Any],
    writer_idle_event,
    accelerator,
):
    """Background thread: consume (res_dict, q_text, meta) and call memory_system.add_memory."""
    while True:
        item = mem_queue.get()
        if item is None:
            mem_queue.task_done()
            break
        res_dict, q_text, meta = item
        ms = memory_system_ref[0] if memory_system_ref else None
        if ms is not None:
            try:
                try:
                    ms.add_memory(res_dict, q_text, meta=meta)
                except TypeError:
                    ms.add_memory(res_dict, q_text)
            except Exception as mem_error:
                if accelerator.is_main_process:
                    accelerator.print(f"⚠️ [EpisodeMemoryWriter] Failed to save memory: {mem_error}")
        mem_queue.task_done()
        if mem_queue.empty():
            writer_idle_event.set()


# =============================================================================
# Evaluation helper (dual-level selectors)
# =============================================================================
def evaluate_inference_reward(
    accelerator,
    episode_policy_model,
    step_policy_model,
    tokenizer,
    eval_runner,
    memory_system,
    args,
    max_eval_examples: Optional[int] = None,
    rollout_workers: Optional[List[Any]] = None,
    log_writer=None,
    ephemeral_step_memory: bool = True,
    write_memories: bool = True,
) -> Tuple[float, float, float]:
    """
    Run pure inference on eval_runner.env using BOTH the episode selector
    (episode_policy_model) and the step selector (step_policy_model).

    If rollout_workers is provided and Ray is initialized, eval episodes are
    dispatched to Ray workers (same as training rollouts) for speed; workers
    are temporarily switched to the eval dataset and restored afterward.

    ephemeral_step_memory: when True (default), retrieved step memories are
    injected only for the current turn (not accumulated into the multi-turn
    prompt). Matches training / inference_only parity.

    write_memories: when False, eval results are NOT written back to the
    memory system.  Set to False during training eval to prevent eval-set
    memories from contaminating the training memory bank.

    Returns:
        avg_reward, avg_phase1_completion_rate, avg_phase2_completion_rate
    (all aggregated across ranks).
    """
    # Remember whether models were in train mode
    was_training_ep = episode_policy_model.training
    was_training_step = step_policy_model.training

    episode_policy_model.eval()
    step_policy_model.eval()

    # ----- Shard eval data across ranks -----
    total_available = len(eval_runner.env.data_loader)
    if max_eval_examples is not None and max_eval_examples > 0:
        total_use = min(total_available, max_eval_examples)
    else:
        total_use = total_available

    all_indices = list(range(total_use))
    my_indices = all_indices[accelerator.process_index :: accelerator.num_processes]

    rollouts_per_example = max(1, getattr(args, "rollouts_per_example", 1))

    # Local accumulators
    local_reward_sum = 0.0
    local_phase1_count = 0.0
    local_phase2_count = 0.0
    local_total_count = 0.0

    # Use the unwrapped episode selector for generation
    unwrapped_episode = accelerator.unwrap_model(episode_policy_model)
    step_selector_for_env = step_policy_model

    use_ray = (
        rollout_workers is not None
        and len(rollout_workers) > 0
        and ray.is_initialized()
    )

    if use_ray:
        # ----- Ray async-streaming eval with online memory accumulation -----
        # Workers are kept saturated: as each finishes, its result is ingested
        # into the memory bank, and the next task (whose retrieval now sees the
        # freshly written memory) is immediately dispatched.  No wave barriers,
        # no straggler penalty — workers are idle only while the driver builds
        # the replacement task (one retrieval + one selector forward pass).
        eval_data_path = getattr(args, "eval_data_path", None) or args.data_path
        train_data_path = args.data_path
        eval_db_host = getattr(args, "eval_db_host", None) or args.db_host
        max_turns = int(getattr(args, "max_turns", 100))

        ray.get([
            w.configure.remote(
                db_host=eval_db_host,
                data_path=eval_data_path,
                ephemeral_step_memory=False,
            )
            for w in rollout_workers
        ])

        num_workers = len(rollout_workers)

        # Flatten the work queue: (idx, rollout_id) pairs
        pending_items = []
        for idx in my_indices:
            for rollout_id in range(rollouts_per_example):
                pending_items.append(idx)
        total_tasks = len(pending_items)
        next_to_submit = 0

        # Track which worker is free and map futures back to workers
        free_workers = list(range(num_workers))
        in_flight: Dict[ray.ObjectRef, int] = {}  # future -> worker index

        def _build_and_dispatch(example_idx: int, worker_idx: int):
            """Retrieve memory, run episode selector, dispatch to a Ray worker."""
            item = eval_runner.env.data_loader.get(example_idx)
            query_text_base = item.get("amb_user_query", "") if isinstance(item, dict) else ""

            candidates = memory_system.retrieve_top_k_candidates(
                query_text_base,
                args.k_candidates,
                dedup_best_per_example=True,
                positive_only=args.positive_only,
                exclude_query_text=query_text_base if args.exclude_self_instance else None,
            )
            if candidates:
                ppo_prompt, candidate_map = memory_system.format_candidates_for_ppo_prompt(
                    query_text_base, candidates, args.k_select
                )
            else:
                ppo_prompt = f"Query: {query_text_base}\nNo previous memories available."
                candidate_map = {}

            with torch.no_grad():
                response_ids = generate_memory_selection_response(
                    None,
                    accelerator.is_main_process,
                    unwrapped_episode,
                    tokenizer,
                    ppo_prompt,
                    accelerator.device,
                    candidate_map,
                )
            action_string = tokenizer.decode(response_ids, skip_special_tokens=True)
            numbers_in_string = re.findall(r"\b(\d+)\b", action_string)
            selected_indices = [int(n) for n in numbers_in_string]
            selected_memories = [candidate_map[j] for j in selected_indices if j in candidate_map]
            if selected_memories and hasattr(memory_system, "format_memories_for_prompt_demo_style"):
                demos = memory_system.format_memories_for_prompt_demo_style(selected_memories)
            elif selected_memories and hasattr(memory_system, "format_memories_for_prompt"):
                demos = memory_system.format_memories_for_prompt(selected_memories)
            else:
                demos = ""

            task = {"idx": int(example_idx), "max_turns": max_turns, "demos": demos}
            w = rollout_workers[worker_idx]
            fut = w.run_episode.remote(task)
            in_flight[fut] = worker_idx

        def _ingest_result(ep_reward, results_dict, err):
            """Accumulate metrics and write memory from one completed episode."""
            nonlocal local_total_count, local_reward_sum
            nonlocal local_phase1_count, local_phase2_count
            if err is not None and accelerator.is_main_process:
                accelerator.print(f"[Eval Ray] Worker error: {err}")
            local_total_count += 1.0
            try:
                local_reward_sum += float(ep_reward)
            except (TypeError, ValueError):
                local_reward_sum += 0.0
            if isinstance(results_dict, dict):
                if results_dict.get("phase2_completed", False):
                    local_phase2_count += 1.0
                    local_phase1_count += 1.0
                elif results_dict.get("phase1_completed", False):
                    local_phase1_count += 1.0
                if log_writer is not None:
                    log_writer.write(results_dict)
                if write_memories and memory_system is not None:
                    try:
                        q = results_dict.get("query", "") or results_dict.get("ambiguous_query", "")
                        memory_system.add_memory(results_dict, q)
                    except Exception as _mem_err:
                        if accelerator.is_main_process:
                            accelerator.print(f"[Eval] Episode memory save failed: {_mem_err}")

        if accelerator.is_main_process:
            pbar_eval = tqdm(total=total_tasks, desc="Eval (async)")
        else:
            pbar_eval = None

        # Seed the pipeline: fill all workers with initial tasks
        while free_workers and next_to_submit < total_tasks:
            widx = free_workers.pop()
            _build_and_dispatch(pending_items[next_to_submit], widx)
            next_to_submit += 1

        # Main loop: wait for any completion, ingest, refill
        while in_flight:
            done, _ = ray.wait(list(in_flight.keys()), num_returns=1)
            for ref in done:
                worker_idx = in_flight.pop(ref)
                ep_reward, results_dict, err = ray.get(ref)
                _ingest_result(ep_reward, results_dict, err)

                if pbar_eval is not None:
                    pbar_eval.update(1)
                    pbar_eval.set_postfix(
                        reward=f"{local_reward_sum / max(local_total_count, 1):.3f}",
                    )

                # Immediately refill this worker with the next task
                if next_to_submit < total_tasks:
                    _build_and_dispatch(pending_items[next_to_submit], worker_idx)
                    next_to_submit += 1

        if pbar_eval is not None:
            pbar_eval.close()

        ray.get([
            w.configure.remote(
                db_host=args.db_host,
                data_path=train_data_path,
                ephemeral_step_memory=False,
            )
            for w in rollout_workers
        ])

        if accelerator.is_main_process:
            accelerator.print(
                f"[Eval] Ray async-streaming: ran {total_tasks} episodes "
                f"on {num_workers} workers"
            )
    else:
        # ----- Sequential eval (no Ray workers) -----
        if accelerator.is_main_process:
            pbar = tqdm(my_indices, desc=f"Eval (rank {accelerator.process_index})")
        else:
            pbar = my_indices

        for idx in pbar:
            item = eval_runner.env.data_loader.get(idx)
            if isinstance(item, dict):
                query_text_base = item.get("amb_user_query", "")
            else:
                query_text_base = ""

            for rollout_id in range(rollouts_per_example):
                candidates = memory_system.retrieve_top_k_candidates(
                    query_text_base,
                    args.k_candidates,
                    dedup_best_per_example=True,
                    positive_only=args.positive_only,
                    exclude_query_text=query_text_base if args.exclude_self_instance else None,
                )
                if candidates:
                    ppo_prompt, candidate_map = memory_system.format_candidates_for_ppo_prompt(
                        query_text_base, candidates, args.k_select
                    )
                else:
                    ppo_prompt = (
                        f"Query: {query_text_base}\n"
                        "No previous memories available."
                    )
                    candidate_map = {}

                with torch.no_grad():
                    response_ids = generate_memory_selection_response(
                        None,
                        accelerator.is_main_process,
                        unwrapped_episode,
                        tokenizer,
                        ppo_prompt,
                        accelerator.device,
                        candidate_map,
                    )
                action_string = tokenizer.decode(response_ids, skip_special_tokens=True)

                with torch.no_grad():
                    ep_reward, results_dict, *_ = run_ppo_environment_step(
                        pbar=None,
                        is_main_process=accelerator.is_main_process,
                        exp_runner=eval_runner,
                        idx=idx,
                        action_string=action_string,
                        candidate_map=candidate_map,
                        policy_model=step_selector_for_env,
                        tokenizer=tokenizer,
                        device=accelerator.device,
                        ephemeral_step_memory=ephemeral_step_memory,
                    )

                local_total_count += 1.0
                local_reward_sum += float(ep_reward)
                if isinstance(results_dict, dict):
                    if results_dict.get("phase2_completed", False):
                        local_phase2_count += 1.0
                        local_phase1_count += 1.0
                    elif results_dict.get("phase1_completed", False):
                        local_phase1_count += 1.0
                    if log_writer is not None:
                        log_writer.write(results_dict)
                    if write_memories and memory_system is not None:
                        try:
                            q = results_dict.get("query", "") or results_dict.get("ambiguous_query", "")
                            memory_system.add_memory(results_dict, q)
                        except Exception as _mem_err:
                            if accelerator.is_main_process:
                                accelerator.print(f"[Eval] Episode memory save failed: {_mem_err}")

    # ----- Reduce across ranks -----
    local_metrics = torch.tensor(
        [
            local_reward_sum,
            local_phase1_count,
            local_phase2_count,
            local_total_count,
        ],
        dtype=torch.float32,
        device=accelerator.device,
    )
    global_metrics = accelerator.reduce(local_metrics, reduction="sum")
    g_sum_rew = float(global_metrics[0].item())
    g_p1 = float(global_metrics[1].item())
    g_p2 = float(global_metrics[2].item())
    g_count = float(global_metrics[3].item())

    if g_count <= 0:
        g_count = 1.0  # avoid divide-by-zero

    avg_reward = g_sum_rew / g_count
    avg_phase1 = g_p1 / g_count
    avg_phase2 = g_p2 / g_count

    if accelerator.is_main_process:
        accelerator.print(
            f"[Eval] Processed {int(g_count)} eval episodes. "
            f"avg_reward={avg_reward:.3f}, "
            f"phase1={avg_phase1:.3f}, phase2={avg_phase2:.3f}"
        )

    # Restore model modes
    if was_training_ep:
        episode_policy_model.train()
    if was_training_step:
        step_policy_model.train()

    return float(avg_reward), float(avg_phase1), float(avg_phase2)


class StepSelectorMicroTrainer:
    def __init__(self, step_policy_model, step_ref_model, step_optimizer, tokenizer, args, step_batch_size: int = 64):
        self.step_policy_model = step_policy_model
        self.step_ref_model = step_ref_model
        self.step_optimizer = step_optimizer
        self.tokenizer = tokenizer
        self.args = args
        self.beta = float(args.init_kl_coef)
        self.step_batch_size = step_batch_size

        # Buffer: (q_cpu, q_mask_cpu, r_cpu, old_lp_cpu, judged_reward) or
        #          (q_cpu, q_mask_cpu, r_cpu, old_lp_cpu, judged_reward, old_value)
        # old_lp_cpu is a 1-D tensor of token-level log-probs (variable length).
        self.buffer: List[Tuple] = []

    def enqueue_transition(
        self,
        q_tensor_cpu: torch.Tensor,
        q_mask_cpu: torch.Tensor,
        r_tensor_cpu: torch.Tensor,
        old_log_prob_cpu: torch.Tensor,
        judged_reward: float,
        old_value: Optional[float] = None,
    ):
        """
        Enqueue a single transition into the PPO buffer.
        old_log_prob_cpu can be a 1-D tensor (token-level) or a scalar tensor.
        """
        entry: Tuple = (
            q_tensor_cpu.detach().clone(),
            q_mask_cpu.detach().clone(),
            r_tensor_cpu.detach().clone(),
            old_log_prob_cpu.detach().clone(),
            float(judged_reward),
        )
        if old_value is not None:
            entry = (*entry, float(old_value))
        self.buffer.append(entry)

    def _run_ppo_update_if_ready(self) -> Optional[Dict[str, float]]:
        """
        If buffer has >= step_batch_size samples, run one PPO update
        on the whole buffer and then clear it.
        Returns stats dict for wandb (step-wise RL metrics) or None if no update ran.
        """
        if self.step_optimizer is None or self.args.freeze_step_selector:
            return None
        if len(self.buffer) < self.step_batch_size:
            return None

        device = next(self.step_policy_model.parameters()).device

        has_old_values = all(len(e) >= 6 for e in self.buffer)
        if has_old_values:
            q_list, m_list, r_list, old_lp_list, rew_list, old_val_list = zip(*self.buffer)
            old_values_tensor = torch.tensor(
                list(old_val_list), dtype=torch.float32, device=device
            )
        else:
            q_list, m_list, r_list, old_lp_list, rew_list = zip(*self.buffer)
            old_values_tensor = None
        q_list = [q.to(device) for q in q_list]
        m_list = [m.to(device) for m in m_list]
        r_list = [r.to(device) for r in r_list]

        # Pad token-level old_log_probs into (B, max_resp_len) 2D tensor
        lp_tensors = []
        for lp in old_lp_list:
            t = lp.to(device=device, dtype=torch.float32)
            if t.dim() == 0:
                t = t.unsqueeze(0)
            lp_tensors.append(t)
        max_lp_len = max(t.size(0) for t in lp_tensors)
        old_lp_tensor = torch.zeros(len(lp_tensors), max_lp_len, device=device, dtype=torch.float32)
        for i, t in enumerate(lp_tensors):
            old_lp_tensor[i, :t.size(0)] = t

        rewards_tensor = torch.tensor(rew_list, dtype=torch.float32, device=device)

        # Ref log-probs batched (token-level)
        pad_id = self.tokenizer.pad_token_id or 0
        with torch.no_grad():
            unwrapped_ref = self.step_ref_model
            if hasattr(unwrapped_ref, "module"):
                unwrapped_ref = unwrapped_ref.module
            ref_base = get_base_causal_lm(unwrapped_ref)

            ref_lp_tensor, _ = compute_token_level_logprobs_batched(
                ref_base, q_list, m_list, r_list,
                device=device, pad_token_id=pad_id,
            )
            ref_lp_tensor = ref_lp_tensor.to(dtype=torch.float32)

        self.step_policy_model.train()
        self.step_optimizer.zero_grad(set_to_none=True)

        total_loss, stats = compute_ppo_loss(
            policy_model=self.step_policy_model,
            query_tensors=q_list,
            query_masks=m_list,
            response_tensors=r_list,
            old_log_probs=old_lp_tensor,
            ref_log_probs=ref_lp_tensor,
            rewards=rewards_tensor,
            clip_epsilon=self.args.cliprange,
            value_coef=self.args.vf_coef,
            entropy_coef=self.args.entropy_coef,
            kl_coef=self.beta,
            advantage_normalize=True,
            cliprange_value=getattr(self.args, "cliprange_value", 0.2),
            normalize_rewards=getattr(self.args, "normalize_rewards", False),
            gamma=getattr(self.args, "gamma", 1.0),
            lam=getattr(self.args, "lam", 0.95),
            accelerator=None,
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.step_policy_model.parameters() if p.requires_grad],
            max_norm=0.5,
        )
        self.step_optimizer.step()
        self.step_policy_model.eval()

        stats["step/raw_reward_mean"] = float(rewards_tensor.mean().detach().cpu())
        stats["custom/kl_beta"] = self.beta

        # 4) Clear buffer after one update
        self.buffer.clear()
        return stats

    def update_single_step(
        self,
        q_tensor_cpu: torch.Tensor,
        q_mask_cpu: torch.Tensor,
        r_tensor_cpu: torch.Tensor,
        old_log_prob_cpu: torch.Tensor,
        judged_reward: float,
        global_step: int,
        old_value: Optional[float] = None,
    ):
        """
        Backwards-compatible entry point used by GPU env steps.
        If old_value is provided, value loss clipping is used in PPO update.
        """
        if self.step_optimizer is None or self.args.freeze_step_selector:
            return

        self.enqueue_transition(
            q_tensor_cpu,
            q_mask_cpu,
            r_tensor_cpu,
            old_log_prob_cpu,
            judged_reward,
            old_value=old_value,
        )
        self._run_ppo_update_if_ready()


def average_model_across_ranks(model, accelerator):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return

    world_size = dist.get_world_size()
    if world_size <= 1:
        return

    with torch.no_grad():
        for p in model.parameters():
            if not p.requires_grad:
                continue
            dist.all_reduce(p.data, op=dist.ReduceOp.SUM)
            p.data /= float(world_size)


# =============================================================================
# Main
# =============================================================================

def _start_step_selector_service(
    step_policy_model, tokenizer, device, step_selector_queue_name, args, prm_scorer=None,
):
    """Start the StepSelectorService background thread and return (gpu_lock, stop_event, thread).

    Returns (None, None, None) if Ray is not initialized or no workers are available.
    """
    if not ray.is_initialized():
        return None, None, None
    import threading

    gpu_lock = threading.Lock()
    stop_event = threading.Event()
    thread = threading.Thread(
        target=_step_selector_service_loop,
        args=(
            step_selector_queue_name,
            step_policy_model,
            tokenizer,
            device,
            stop_event,
        ),
        kwargs={
            "gpu_lock": gpu_lock,
            "prm_scorer": prm_scorer,
            "batch_size": getattr(args, "step_selector_batch_size", 8),
        },
        daemon=True,
    )
    thread.start()
    return gpu_lock, stop_event, thread


def _cleanup_and_shutdown(step_selector_stop_event, step_selector_service_thread, accelerator, timeout=10):
    """Stop the StepSelectorService thread and shut down Ray (rank 0 only)."""
    if step_selector_stop_event is not None:
        step_selector_stop_event.set()
    if step_selector_service_thread is not None:
        step_selector_service_thread.join(timeout=timeout)
    accelerator.wait_for_everyone()
    if accelerator.process_index == 0:
        if ray.is_initialized():
            ray.shutdown()


def _init_tokenizer_and_configs(args):
    """Shared init: tokenizer, BitsAndBytes config, and LoRA config."""
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        if tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    if tokenizer.pad_token == getattr(tokenizer, "eos_token", None) and tokenizer.unk_token is not None:
        tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    return tokenizer, bnb_config, peft_config


def main():
    args = parse_args()
    run_id = shared_run_id_from_args(args)

    os.environ.setdefault("T2SQL_ENFORCE_RUNTIME_DB_ISOLATION", "1")

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    timeout_kwargs = InitProcessGroupKwargs(timeout=timedelta(minutes=180))

    log_with_arg = args.log_with if args.log_with.lower() != "none" else None

    accelerator = Accelerator(
        log_with=log_with_arg,
        kwargs_handlers=[timeout_kwargs]
    )

    # --- Global Ray rate limiter + per-rank queues for GPU work distribution ---
    rate_limiter = None
    limiter_name = f"global_rate_limiter_{run_id}"

    rank_idx = accelerator.process_index
    world_size = accelerator.num_processes

    # Per-rank queue names so each GPU rank serves its own subset of Ray workers
    step_selector_queue_actor = None
    step_selector_queue_name = f"step_selector_queue_{run_id}_rank{rank_idx}"

    step_buffer_actor = None
    step_buffer_name = f"step_transition_buffer_{run_id}_rank{rank_idx}"

    # Background service threads (initialized later, on EVERY rank)
    step_selector_stop_event = None
    step_selector_service_thread = None

    # Start / attach to a single Ray cluster shared by all Accelerate ranks
    ray_coord = init_shared_ray_for_accelerate(
        accelerator,
        args,
        run_id=run_id,
    )
    ray_inited = ray.is_initialized()

    if ray_inited:
        # Global rate limiter: created by rank 0 only
        # T2SQL_INIT_RPM / MIN_RPM / MAX_RPM tune throughput; stay under Azure deployment limits.
        # This is the *global* RPM budget shared by all workers.  AIMD ramps up on success.
        if accelerator.is_main_process:
            try:
                init_rpm = float(os.environ.get("T2SQL_INIT_RPM", "60"))
                min_rpm = float(os.environ.get("T2SQL_MIN_RPM", "5"))
                max_rpm = float(os.environ.get("T2SQL_MAX_RPM", "600"))
                rate_limiter = GlobalRateLimiter.options(
                    name=limiter_name,
                    lifetime="detached",
                ).remote(init_rpm, min_rpm, max_rpm)
                accelerator.print(
                    f"[Ray] Created GlobalRateLimiter actor: {limiter_name} (init_rpm={init_rpm}, max_rpm={max_rpm})"
                )
            except Exception:
                rate_limiter = ray.get_actor(limiter_name)
                accelerator.print(f"[Ray] Reusing existing GlobalRateLimiter actor: {limiter_name}")

        # Per-rank queues: each rank creates its own set
        try:
            step_selector_queue_actor = StepSelectorRequestQueue.options(
                name=step_selector_queue_name,
                lifetime="detached",
            ).remote()
            accelerator.print(f"[Ray] Rank {rank_idx}: Created StepSelectorRequestQueue: {step_selector_queue_name}")
        except Exception as e:
            try:
                step_selector_queue_actor = ray.get_actor(step_selector_queue_name)
                accelerator.print(f"[Ray] Rank {rank_idx}: Reusing StepSelectorRequestQueue: {step_selector_queue_name}")
            except Exception as e2:
                accelerator.print(f"[Ray] Rank {rank_idx}: Could not get StepSelectorRequestQueue: {e2}")
                step_selector_queue_actor = None

        try:
            step_buffer_actor = StepTransitionBuffer.options(
                name=step_buffer_name,
                lifetime="detached",
            ).remote()
            accelerator.print(f"[Ray] Rank {rank_idx}: Created StepTransitionBuffer: {step_buffer_name}")
        except Exception as e:
            try:
                step_buffer_actor = ray.get_actor(step_buffer_name)
                accelerator.print(f"[Ray] Rank {rank_idx}: Reusing StepTransitionBuffer: {step_buffer_name}")
            except Exception as e2:
                accelerator.print(f"[Ray] Rank {rank_idx}: Could not get StepTransitionBuffer: {e2}")
                step_buffer_actor = None

        accelerator.wait_for_everyone()

        if rate_limiter is None:
            try:
                rate_limiter = ray.get_actor(limiter_name)
            except Exception as e:
                accelerator.print(f"[Ray] Could not get GlobalRateLimiter actor: {e}")
                rate_limiter = None
    else:
        accelerator.print("[Ray] Ray not initialized; rollout workers disabled.")
        step_selector_queue_actor = None

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    if args.episode_selector_dir is None:
        args.episode_selector_dir = os.path.join(args.output_dir, "episode_selector")
    if args.step_selector_dir is None:
        args.step_selector_dir = os.path.join(args.output_dir, "step_selector")


    if accelerator.log_with is not None:
        try:
            if accelerator.is_main_process:
                cfg = dict(vars(args))
                cfg["run_id"] = run_id
                accelerator.init_trackers(
                    project_name="ppo_dual_memory_trainer",
                    config=cfg,
                    init_kwargs={
                        "wandb": {
                            "name": f"ppo_{run_id}",
                            "group": f"ppo_{run_id}",
                            "tags": ["ppo", "ray", "db_isolated"],
                        }
                    },
                )
        except Exception as e:
            accelerator.print(f"[Tracking] init_trackers failed: {e}")

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        accelerator.print(f"[Tracking] log_with={accelerator.log_with}")
        accelerator.print(f"[Tracking] num_trackers={len(accelerator.trackers)}")
        for t in accelerator.trackers:
            accelerator.print(f"[Tracking] tracker={t.name} type={type(t).__name__}")


    accelerator.print(f"--- Starting PPO with Ray (Process {accelerator.process_index}) ---\n{args}\n")

    # ──────────────────────────────────────────────────────────────────────────
    # PRM scorer — loaded once per rank, reused across all episodes on that rank.
    # Must be initialised before rollout workers so they can check whether the
    # scorer loaded successfully.
    # Each Accelerate rank loads its own copy on its own GPU so scoring is
    # consistent across all ranks.
    # Ray workers run on CPU and cannot use the GPU model, so they always fall
    # back to the API judge (prm_scorer is never shipped to Ray actors).
    # ──────────────────────────────────────────────────────────────────────────
    prm_scorer: Optional[LocalPRMScorer] = None
    if args.prm == "PRM":
        if not args.prm_model_path:
            accelerator.print(
                "[PRM] WARNING: --prm PRM set but --prm_model_path not provided. "
                "Falling back to API judge."
            )
        else:
            try:
                prm_scorer = LocalPRMScorer(
                    model_path=args.prm_model_path,
                    device=accelerator.device,
                    tokenizer_name_or_path=(args.prm_tokenizer or None),
                )
                accelerator.print(
                    f"[PRM] Rank {accelerator.process_index}: LocalPRMScorer loaded "
                    f"from {args.prm_model_path} on device={accelerator.device}."
                )
            except Exception as _prm_e:
                accelerator.print(
                    f"[PRM] Rank {accelerator.process_index}: Failed to load "
                    f"LocalPRMScorer: {_prm_e}. Falling back to API judge."
                )
                accelerator.print(
                    f"[PRM] ⚠️  WARNING: --prm PRM was requested but the model "
                    f"at '{args.prm_model_path}' could not be loaded.  "
                    f"Ray workers will skip PRM scoring (no service thread will "
                    f"be started).  Verify the checkpoint path exists and is a "
                    f"valid HuggingFace directory."
                )

    # ──────────────────────────────────────────────────────────────────────────
    # Ray rollout workers (env-only; optional)
    # ──────────────────────────────────────────────────────────────────────────
    rollout_workers: List[ray.actor.ActorHandle] = []
    if ray.is_initialized() and args.rollout_parallelism > 0:
        total_workers = args.rollout_parallelism

        # Roughly even split across ranks
        workers_per_rank = max(1, (total_workers + world_size - 1) // world_size)

        base_worker_id = rank_idx * workers_per_rank
        args_dict = dict(vars(args))

        # Each rank creates its own workers, pointing them at THIS rank's
        # step selector queue so GPU work is distributed across all GPUs.
        # PRM scoring is done on-GPU inside StepSelectorService (no separate queue).
        for i in range(workers_per_rank):
            wid = base_worker_id + i
            w = RayRolloutWorker.options(
                num_cpus=args.rollout_actor_cpus
            ).remote(
                worker_id=wid,
                args_dict=args_dict,
                run_id=run_id,
                rate_limiter_handle=rate_limiter,
                step_selector_queue_name=step_selector_queue_name,
                step_buffer_name=step_buffer_name,
            )
            rollout_workers.append(w)

        accelerator.print(
            f"[Ray] Rank {rank_idx} created {len(rollout_workers)} rollout workers "
            f"(total target workers={args.rollout_parallelism}), queue: {step_selector_queue_name}."
        )
    else:
        accelerator.print("[Ray] No rollout workers created (ray not initialized or rollout_parallelism=0).")

    # ──────────────────────────────────────────────────────────────────────────
    # PURE INFERENCE MODE — reuses evaluate_inference_reward (same path as
    # the checkpoint-selection eval during training) for full parity.
    # ──────────────────────────────────────────────────────────────────────────
    if args.inference_only:
        accelerator.print("[Inference] PURE INFERENCE mode: no PPO updates.")

        tokenizer, bnb_config, peft_config = _init_tokenizer_and_configs(args)

        # --- Episode selector (same as training: load_or_init_selector + prepare) ---
        episode_policy_model = load_or_init_selector(
            model_name=args.model_name,
            bnb_config=bnb_config,
            peft_config=peft_config,
            selector_dir=args.episode_selector_dir,
            freeze=True,
            accelerator=accelerator,
        )
        if hasattr(episode_policy_model, "get_input_embeddings"):
            vocab_in_model = episode_policy_model.get_input_embeddings().weight.shape[0]
            if len(tokenizer) > vocab_in_model:
                episode_policy_model.resize_token_embeddings(len(tokenizer))
        episode_policy_model = accelerator.prepare(episode_policy_model)
        episode_policy_model.eval()
        accelerator.print(f"[Inference] Episode selector loaded from {args.episode_selector_dir}")

        # --- Step selector (same as training: load_or_init_selector, no prepare) ---
        step_policy_model = load_or_init_selector(
            model_name=args.model_name,
            bnb_config=bnb_config,
            peft_config=peft_config,
            selector_dir=args.step_selector_dir,
            freeze=True,
            accelerator=accelerator,
        )
        if hasattr(step_policy_model, "get_input_embeddings"):
            vocab_in_model = step_policy_model.get_input_embeddings().weight.shape[0]
            if len(tokenizer) > vocab_in_model:
                step_policy_model.resize_token_embeddings(len(tokenizer))
        step_policy_model.to(accelerator.device)
        step_policy_model.eval()
        accelerator.print(f"[Inference] Step selector loaded from {args.step_selector_dir}")

        # --- Memory system (inference: writes to _inference files, reads all) ---
        base_no_ext, _ext = os.path.splitext(args.memory_file)
        _ext = _ext or ".jsonl"
        _p_match = re.search(r'_p\d+$', base_no_ext)
        if _p_match:
            base_no_ext = base_no_ext[:_p_match.start()]

        infer_memfile = f"{base_no_ext}_inference{_ext}"
        accelerator.print(f"[Inference] Inference memory file (writes): {infer_memfile}")

        memory_system = None
        if args.use_memory:
            try:
                memory_system = PPOLongTermMemorySystem(
                    memory_file=infer_memfile,
                    provider=args.user_model_provider,
                    llm_model=args.user_model,
                    process_rank=accelerator.process_index
                )
                accelerator.print("[Inference] Memory system initialized.")
            except Exception as e:
                accelerator.print(f"[Inference] PPO memory unavailable ({e}). Proceeding without memory.")
                memory_system = None

        # --- Build eval runner using eval_data_path / eval_db_host (matching training eval) ---
        eval_args = copy.deepcopy(args)
        eval_args.data_path = args.eval_data_path or args.data_path
        eval_args.db_host = args.eval_db_host or args.db_host

        eval_runner = ExperimentWrapper(
            args=eval_args,
            external_memory_system=memory_system,
            disable_logging=False,
            rate_limiter_handle=rate_limiter,
            prm_scorer=prm_scorer,
        )
        eval_runner.env.set_db_name_mapper(
            lambda base: safe_pg_db_name(base, f"{run_id}_eval_rank{accelerator.process_index}")
        )

        # --- Configure Ray workers with the inference memory file ---
        if ray.is_initialized() and rollout_workers:
            workers_per_rank = max(1, (args.rollout_parallelism + world_size - 1) // world_size)
            base_worker_id = rank_idx * workers_per_rank
            base_proc_rank = world_size + base_worker_id
            ray.get([
                w.configure.remote(
                    memory_file=infer_memfile,
                    process_rank=base_proc_rank + local_idx,
                    use_memory=True,
                    ephemeral_step_memory=False,
                )
                for local_idx, w in enumerate(rollout_workers)
            ])
            accelerator.print(f"[Inference] Configured {len(rollout_workers)} Ray workers with memory: {infer_memfile} (ephemeral step memory)")

        # --- Optional: start step-selector service for Ray workers ---
        gpu_lock, step_selector_stop_event, step_selector_service_thread = (None, None, None)
        if ray.is_initialized() and rollout_workers:
            gpu_lock, step_selector_stop_event, step_selector_service_thread = _start_step_selector_service(
                step_policy_model, tokenizer, accelerator.device,
                step_selector_queue_name, args, prm_scorer=prm_scorer,
            )
            accelerator.print(
                f"[Inference] StepSelectorService started on rank {rank_idx} "
                f"(queue={step_selector_queue_name})."
            )

        # --- Run evaluation using the same function as training checkpoint selection ---
        max_eval = args.max_eval_examples if args.max_eval_examples is not None else (
            min(args.debug_num, len(eval_runner.env.data_loader))
            if args.debug_num is not None
            else None
        )

        accelerator.print(
            f"[Inference] Running eval on {eval_args.data_path} "
            f"(db_host={eval_args.db_host}, max_examples={max_eval})"
        )

        infer_log_writer = getattr(eval_runner, "log_writer", None)

        avg_reward, avg_phase1, avg_phase2 = evaluate_inference_reward(
            accelerator=accelerator,
            episode_policy_model=episode_policy_model,
            step_policy_model=step_policy_model,
            tokenizer=tokenizer,
            eval_runner=eval_runner,
            memory_system=memory_system,
            args=args,
            max_eval_examples=max_eval,
            rollout_workers=rollout_workers if rollout_workers else None,
            log_writer=infer_log_writer,
            ephemeral_step_memory=False,
        )

        if infer_log_writer is not None:
            infer_log_writer.close()
            accelerator.print(f"[PARITY] Per-episode results written to: {getattr(eval_runner, 'log_path', 'N/A')}")

        if accelerator.is_main_process:
            accelerator.print(f"\n{'=' * 60}")
            accelerator.print(f"Inference Results")
            accelerator.print(f"{'=' * 60}")
            accelerator.print(f"Average Reward:       {avg_reward:.3f}")
            accelerator.print(f"Phase 1 Completion:   {avg_phase1:.3f}")
            accelerator.print(f"Phase 2 Completion:   {avg_phase2:.3f}")
            accelerator.print(f"{'=' * 60}\n")

        # --- Cleanup ---
        _cleanup_and_shutdown(step_selector_stop_event, step_selector_service_thread, accelerator)
        accelerator.print("[Inference] Complete.")
        return

    # ──────────────────────────────────────────────────────────────────────────
    # PPO TRAINING LOOP (Option A: two selectors)
    # ──────────────────────────────────────────────────────────────────────────

    tokenizer, bnb_config, peft_config = _init_tokenizer_and_configs(args)

    # --- Episode selector ---
    accelerator.print("Loading EPISODE selector policy model (with value head)...")
    policy_model = load_or_init_selector(
        model_name=args.model_name,
        bnb_config=bnb_config,
        peft_config=peft_config,
        selector_dir=args.episode_selector_dir,
        freeze=args.freeze_episode_selector,
        accelerator=accelerator,
    )
    if hasattr(policy_model, "get_input_embeddings"):
        vocab_in_model = policy_model.get_input_embeddings().weight.shape[0]
        if len(tokenizer) > vocab_in_model:
            policy_model.resize_token_embeddings(len(tokenizer))

    accelerator.print("Creating EPISODE reference model (frozen)...")
    ref_model = create_reference_model(policy_model)
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model.eval()

    # --- Step selector ---
    accelerator.print("Loading STEP selector policy model (with value head)...")
    step_policy_model = load_or_init_selector(
        model_name=args.model_name,
        bnb_config=bnb_config,
        peft_config=peft_config,
        selector_dir=args.step_selector_dir,
        freeze=args.freeze_step_selector,
        accelerator=accelerator,
    )
    if hasattr(step_policy_model, "get_input_embeddings"):
        vocab_in_model = step_policy_model.get_input_embeddings().weight.shape[0]
        if len(tokenizer) > vocab_in_model:
            step_policy_model.resize_token_embeddings(len(tokenizer))

    accelerator.print("Creating STEP reference model (frozen)...")
    step_ref_model = create_reference_model(step_policy_model)
    for p in step_ref_model.parameters():
        p.requires_grad = False
    step_ref_model.eval()

    # --- Optimizers (skip if frozen) ---
    optimizer = None
    if not args.freeze_episode_selector:
        trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, eps=1e-5)

    step_optimizer = None
    if not args.freeze_step_selector:
        step_trainable_params = [p for p in step_policy_model.parameters() if p.requires_grad]
        step_optimizer = torch.optim.AdamW(step_trainable_params, lr=args.learning_rate, eps=1e-5)

    step_trainer = None
    if step_optimizer is not None:
        step_ppo_batch_size = 64
        step_trainer = StepSelectorMicroTrainer(
            step_policy_model=step_policy_model,
            step_ref_model=step_ref_model,
            step_optimizer=step_optimizer,
            tokenizer=tokenizer,
            args=args,
            step_batch_size=step_ppo_batch_size,
        )
        if accelerator.is_main_process:
            accelerator.print(f"[Step PPO] step_batch_size={step_ppo_batch_size} (step_selector logs when buffer reaches this)")

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(args.episode_selector_dir, exist_ok=True)
        os.makedirs(args.step_selector_dir, exist_ok=True)

    warmup_memfile = epoch_memory_path(args.memory_file, args.start_epoch)
    if accelerator.is_main_process:
        accelerator.print(f"[Memory] Using memory file for warmup (epoch {args.start_epoch + 1}): {warmup_memfile}")
    _ensure_rank_shard_exists(warmup_memfile, accelerator.process_index)

    memory_system = PPOLongTermMemorySystem(
        memory_file=warmup_memfile,
        provider=args.user_model_provider,
        llm_model=args.user_model,
        process_rank=accelerator.process_index
    )

    exp_runner = make_exp_runner(args, memory_system, rate_limiter_handle=rate_limiter, prm_scorer=prm_scorer)
    exp_runner.env.set_db_name_mapper(
        lambda base: safe_pg_db_name(base, f"{run_id}_rank{accelerator.process_index}")
    )

    total_available = len(exp_runner.env.data_loader)
    total_use = min(args.debug_num, total_available) if args.debug_num is not None else total_available

    accelerator.print(f"[Process {accelerator.process_index}] Random seeds set to {seed}")

    # Skip warmup when resuming — previous epochs already populated memory.
    if args.start_epoch > 0:
        total_warmup = 0
        if accelerator.is_main_process:
            accelerator.print("[Resume] Skipping warmup phase (memories exist from prior epochs).")
    else:
        total_warmup = min(4, total_use)

    if total_warmup > 0 and accelerator.is_main_process:
        accelerator.print("\n" + "=" * 60)
        accelerator.print(f"WARMUP PHASE: Collecting {total_warmup} initial memories (parallel across {accelerator.num_processes} ranks)")
        accelerator.print("=" * 60)

    for w_idx in range(total_warmup):
        if (w_idx % accelerator.num_processes) != accelerator.process_index:
            continue
        token_counter.reset()
        exp_runner.budget_tracker = BudgetTracker(
            env_interact_budget=args.env_interact_budget,
            submit_budget=args.submit_budget,
            user_patience_budget=args.user_patience_budget,
        )
        exp_runner.current_encode_decode_info = {}
        results_dict = exp_runner.run_single_episode(
            idx=w_idx,
            max_rounds=exp_runner.args.max_turns,
            ppo_selected_memories=None,
            ephemeral_step_memory=False,
        )
        try:
            query = exp_runner.env.data_loader.get(w_idx).get("amb_user_query", "")
            memory_system.add_memory(results_dict, query)
            accelerator.print(f"[Process {accelerator.process_index}] ✅ Episode Memory Saved (idx={w_idx})")
        except Exception as e:
            accelerator.print(f"[Process {accelerator.process_index}] ❌ Warmup Save Error: {e}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        accelerator.print("\n" + "=" * 50)
        accelerator.print("WARMUP COMPLETED" if total_warmup > 0 else "WARMUP SKIPPED (resume)")
        accelerator.print("=" * 50 + "\n")

    # Template args for eval; we will create an eval_runner each epoch so it
    # always shares the current memory_system.
    eval_template_args = copy.deepcopy(args)
    eval_template_args.data_path = args.eval_data_path or args.data_path
    eval_template_args.db_host = args.eval_db_host or args.db_host

    offset = total_warmup
    dataset = IndexDataset(total_len=total_use, offset=offset)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_indices,
        num_workers=0,
        pin_memory=False
    )

    to_prepare = [policy_model, ref_model, dataloader]
    if optimizer is not None:
        to_prepare.insert(2, optimizer)

    prepared = accelerator.prepare(*to_prepare)

    cursor = 0
    policy_model = prepared[cursor]; cursor += 1
    ref_model = prepared[cursor]; cursor += 1
    if optimizer is not None:
        optimizer = prepared[cursor]; cursor += 1
    dataloader = prepared[cursor]; cursor += 1

    # Step selector models stay *unwrapped*; just move to device
    step_policy_model.to(accelerator.device)
    step_ref_model.to(accelerator.device)

    # Start background service threads on EVERY rank to handle requests
    # from that rank's subset of Ray rollout workers (step selector + PRM scoring).
    # gpu_lock serialises GPU access between the main training thread and
    # the background service threads to prevent concurrent CUDA kernel submissions.
    gpu_lock, step_selector_stop_event, step_selector_service_thread = (None, None, None)
    if ray.is_initialized():
        gpu_lock, step_selector_stop_event, step_selector_service_thread = _start_step_selector_service(
            step_policy_model, tokenizer, accelerator.device,
            step_selector_queue_name, args, prm_scorer=prm_scorer,
        )
        accelerator.print(
            f"[StepSelectorService] Rank {rank_idx}: Started background service loop "
            f"(queue={step_selector_queue_name})."
        )

    # Option A: async episode memory writes (queue + background thread) so add_memory is off the critical path
    episode_memory_queue = None
    episode_memory_system_ref = None
    episode_memory_writer_idle = None
    episode_memory_writer_thread = None
    if args.use_memory:
        import threading
        episode_memory_queue = queue.Queue()
        episode_memory_system_ref = [None]
        episode_memory_writer_idle = threading.Event()
        episode_memory_writer_idle.set()
        episode_memory_writer_thread = threading.Thread(
            target=_episode_memory_writer_loop,
            args=(episode_memory_queue, episode_memory_system_ref, episode_memory_writer_idle, accelerator),
            daemon=True,
        )
        episode_memory_writer_thread.start()
        if accelerator.is_main_process:
            accelerator.print("[EpisodeMemoryWriter] Started background writer (Option A: drain before next batch).")

    global_step = args.resume_global_step
    pending_eval_metrics = None

    epoch_loss_curve: List[float] = []
    train_reward_curve: List[float] = []
    eval_reward_curve: List[float] = []
    best_eval_reward: float = (
        args.resume_best_eval_reward if args.resume_best_eval_reward is not None else -1e9
    )

    if args.start_epoch > 0:
        accelerator.print(
            f"[Resume] Skipping epochs 1-{args.start_epoch}, starting from epoch {args.start_epoch + 1}. "
            f"global_step={global_step}, best_eval_reward={best_eval_reward:.4f}"
        )


    def _sum_across_ranks(val: int) -> int:
        t = torch.tensor([int(val)], device=accelerator.device, dtype=torch.long)
        gathered = accelerator.gather(t)
        if accelerator.is_main_process:
            return int(gathered.sum().item())
        return int(t.item())

    for epoch in range(args.start_epoch, args.epochs):
        memfile_for_epoch = epoch_memory_path(args.memory_file, epoch)
        if accelerator.is_main_process:
            accelerator.print(f"[Memory] Initializing memory file for epoch {epoch+1}: {memfile_for_epoch}")

        _ensure_rank_shard_exists(memfile_for_epoch, accelerator.process_index)

        memory_system = PPOLongTermMemorySystem(
            memory_file=memfile_for_epoch,
            provider=args.user_model_provider,
            llm_model=args.user_model,
            process_rank=accelerator.process_index
        )
        if episode_memory_system_ref is not None:
            episode_memory_system_ref[0] = memory_system
        exp_runner = make_exp_runner(args, memory_system, rate_limiter_handle=rate_limiter, prm_scorer=prm_scorer)
        exp_runner.env.set_db_name_mapper(
            lambda base: safe_pg_db_name(base, f"{run_id}_rank{accelerator.process_index}")
        )
        # --- NEW: configure Ray workers' memory for this epoch ---
        if rollout_workers:
            world_size = accelerator.num_processes
            total_workers = args.rollout_parallelism
            workers_per_rank = max(1, (total_workers + world_size - 1) // world_size)
            base_worker_id = accelerator.process_index * workers_per_rank

            # Give Ray workers process_ranks that don't collide with [0..world_size-1]
            # (those are used by the GPU ranks).
            base_proc_rank = world_size + base_worker_id

            ray.get([
                w.configure.remote(
                    memory_file=memfile_for_epoch,
                    process_rank=base_proc_rank + local_idx,
                    use_memory=True,
                    ephemeral_step_memory=False,
                )
                for local_idx, w in enumerate(rollout_workers)
            ])

        # Fresh eval runner for this epoch, sharing the same memory_system
        eval_args = copy.deepcopy(eval_template_args)
        eval_runner = ExperimentWrapper(
            args=eval_args,
            external_memory_system=memory_system,
            disable_logging=True,
            rate_limiter_handle=rate_limiter,
        )
        eval_runner.env.set_db_name_mapper(
            lambda base: safe_pg_db_name(base, f"{run_id}_eval_rank{accelerator.process_index}")
        )

        if hasattr(dataloader, "sampler") and hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(epoch)

        accelerator.print("\n" + "=" * 60)
        accelerator.print(f"Epoch {epoch+1}/{args.epochs}")
        accelerator.print("=" * 60)

        epoch_rewards: List[float] = []
        epoch_metrics = {
            "num_examples": 0,
            "num_solved": 0,
            "phase1_complete": 0,
            "phase2_complete": 0,
            "total_tokens": 0,
            "total_turns": 0,
            "token_breakdown": {
                "system_input": 0,
                "system_output": 0,
                "user_simulator_input": 0,
                "user_simulator_output": 0
            }
        }

        episode_losses_this_epoch: List[float] = []

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}") if accelerator.is_main_process else dataloader
        batch_count = 0

        for batch_indices in pbar:
            # Overlap: start candidate retrieval while draining the episode
            # memory writer from the previous batch.
            queries_text: List[str] = []
            candidate_maps: List[Dict[int, EpisodeMemory]] = []
            batch_query_texts: List[str] = []
            rollout_index_of: List[Tuple[int, int]] = []

            for idx in batch_indices:
                query_text_base = exp_runner.env.data_loader.get(idx).get("amb_user_query", "")
                for rollout_id in range(max(1, args.rollouts_per_example)):
                    candidates = memory_system.retrieve_top_k_candidates(
                        query_text_base, args.k_candidates, dedup_best_per_example=True,
                        positive_only=args.positive_only,
                        exclude_query_text=query_text_base if args.exclude_self_instance else None,
                    )

                    if not candidates:
                        candidate_map = {}
                        ppo_prompt = f"Query: {query_text_base}\nNo previous memories available. Using default demo."
                    else:
                        ppo_prompt, candidate_map = memory_system.format_candidates_for_ppo_prompt(
                            query_text_base, candidates, args.k_select
                        )

                    queries_text.append(ppo_prompt)
                    candidate_maps.append(candidate_map)
                    batch_query_texts.append(query_text_base)
                    rollout_index_of.append((idx, rollout_id))

            # Drain the writer after retrieval so the next batch sees all memories.
            if batch_count > 0 and episode_memory_queue is not None:
                episode_memory_queue.join()

            # EPISODE selector: batched generation & logprob computation
            policy_model.eval()
            if gpu_lock is not None:
                gpu_lock.acquire()
            try:
              with torch.no_grad():
                is_main_proc = accelerator.is_main_process

                unwrapped_policy = accelerator.unwrap_model(policy_model)
                unwrapped_ref = accelerator.unwrap_model(ref_model)
                gen_base_model = get_base_causal_lm(unwrapped_policy)
                ref_eval_base = get_base_causal_lm(unwrapped_ref)

                response_tensors, query_tensors, query_masks = \
                    generate_memory_selection_response_batched(
                        pbar,
                        is_main_proc,
                        unwrapped_policy,
                        tokenizer,
                        queries_text,
                        accelerator.device,
                        candidate_maps,
                    )

                pad_id = tokenizer.pad_token_id

                old_log_probs, _old_resp_mask = compute_token_level_logprobs_batched(
                    gen_base_model,
                    query_tensors,
                    query_masks,
                    response_tensors,
                    device=accelerator.device,
                    pad_token_id=pad_id,
                )
                old_log_probs = old_log_probs.to(dtype=torch.float32)

                ref_log_probs, _ = compute_token_level_logprobs_batched(
                    ref_eval_base,
                    query_tensors,
                    query_masks,
                    response_tensors,
                    device=accelerator.device,
                    pad_token_id=pad_id,
                )
                ref_log_probs = ref_log_probs.to(dtype=torch.float32)
            finally:
                if gpu_lock is not None:
                    gpu_lock.release()

            # ENV: run all episodes via Ray workers (fully parallel).
            # Each rank's workers use that rank's step-selector and PRM service
            # loops on GPU, so all 4 GPUs stay active.
            B = len(rollout_index_of)
            rewards: List[Optional[float]] = [None] * B
            results_to_save: List[Tuple[Dict[str, Any], str, Dict[str, Any]]] = []

            is_main_proc = accelerator.is_main_process

            # Dispatch all episodes to Ray workers
            ray_futures = []
            ray_task_meta = []

            if rollout_workers:
                num_workers = len(rollout_workers)
                for i in range(B):
                    idx, rollout_id = rollout_index_of[i]
                    response_tensor = response_tensors[i]
                    candidate_map = candidate_maps[i]
                    query_text = batch_query_texts[i]

                    action_string = tokenizer.decode(response_tensor, skip_special_tokens=True)

                    numbers_in_string = re.findall(r"\b(\d+)\b", action_string)
                    selected_indices = [int(n) for n in numbers_in_string]
                    selected_memories = [candidate_map[j] for j in selected_indices if j in candidate_map]

                    if selected_memories and hasattr(memory_system, "format_memories_for_prompt_demo_style"):
                        demos = memory_system.format_memories_for_prompt_demo_style(selected_memories)
                    elif selected_memories and hasattr(memory_system, "format_memories_for_prompt"):
                        demos = memory_system.format_memories_for_prompt(selected_memories)
                    else:
                        demos = ""

                    task = {
                        "idx": int(idx),
                        "max_turns": int(exp_runner.args.max_turns),
                        "demos": demos,
                    }
                    w = rollout_workers[i % num_workers]
                    ray_futures.append(w.run_episode.remote(task))
                    ray_task_meta.append((i, idx, rollout_id, query_text, action_string))

            # Collect results incrementally as episodes finish (avoids straggler blocking)
            if ray_futures:
                future_to_meta = dict(zip(ray_futures, ray_task_meta))
                remaining_futures = list(ray_futures)
                while remaining_futures:
                    done, remaining_futures = ray.wait(remaining_futures, num_returns=1, timeout=10.0)
                    for ref in done:
                        i, idx, rollout_id, query_text, action_string = future_to_meta[ref]
                        ep_reward, results_dict, err = ray.get(ref)

                        if err is not None and is_main_proc and hasattr(pbar, "write"):
                            pbar.write(f"[RayWorker] Error for idx={idx}, rollout={rollout_id}: {err}")

                        rewards[i] = float(ep_reward)
                        epoch_rewards.append(float(ep_reward))

                        if results_dict is not None:
                            meta = {
                                "epoch": int(epoch + 1),
                                "global_step": int(global_step),
                                "rank": int(accelerator.process_index),
                                "rollout": int(rollout_id),
                                "example_idx": int(idx),
                                "reward": float(ep_reward),
                                "action_string": action_string,
                                "timestamp": time.time(),
                                "memory_hash": hashlib.sha256(
                                    f"{idx}|{query_text}|{action_string}".encode("utf-8")
                                ).hexdigest(),
                            }
                            results_to_save.append((results_dict, query_text, meta))

                            epoch_metrics["num_examples"] += 1
                            if results_dict.get("reward", 0) > 0:
                                epoch_metrics["num_solved"] += 1
                            if results_dict.get("phase1_completed", False):
                                epoch_metrics["phase1_complete"] += 1
                            if results_dict.get("phase2_completed", False):
                                epoch_metrics["phase2_complete"] += 1
                            tu = results_dict.get("token_usage", {})
                            if isinstance(tu, dict):
                                epoch_metrics["total_tokens"] += int(sum(tu.values()))
                                for k in epoch_metrics["token_breakdown"].keys():
                                    epoch_metrics["token_breakdown"][k] += int(tu.get(k, 0))
                            ih = results_dict.get("interaction_history", [])
                            epoch_metrics["total_turns"] += len(ih)

                            # Write memory immediately as episodes complete (not batched at end)
                            if episode_memory_queue is not None:
                                episode_memory_queue.put((results_dict, query_text, meta))
                            else:
                                try:
                                    try:
                                        memory_system.add_memory(results_dict, query_text, meta=meta)
                                    except TypeError:
                                        memory_system.add_memory(results_dict, query_text)
                                    if accelerator.is_main_process and hasattr(pbar, "write"):
                                        pbar.write(
                                            f"[Process {accelerator.process_index}] Memory added "
                                            f"(idx={meta['example_idx']}, rollout={meta['rollout']})"
                                        )
                                except Exception as mem_error:
                                    if accelerator.is_main_process and hasattr(pbar, "write"):
                                        pbar.write(f"⚠️ Failed to save memory: {mem_error}")

            # Sanity: fill any missing rewards with a default (e.g., -0.5)
            for i in range(B):
                if rewards[i] is None:
                    rewards[i] = -0.5

            # (Memories are now written incrementally inside ray.wait loop above.)

            rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=accelerator.device)

            # KL penalty is applied at token level inside compute_ppo_loss via kl_coef.
            beta = float(args.init_kl_coef)
            with torch.no_grad():
                _resp_mask_for_kl = (old_log_probs != 0).float()
                _kl_per_token = old_log_probs - ref_log_probs
                _kl_mask_sum = _resp_mask_for_kl.sum().clamp(min=1.0)
                kl_old_mean_for_log = (_kl_per_token * _resp_mask_for_kl).sum() / _kl_mask_sum

            # --- Step-selector PPO: consume transitions from Ray buffer BEFORE barrier ---
            # (Step PPO does not use DDP, so it can run independently per rank.)
            step_transitions_consumed = 0
            step_ppo_ran = False
            step_stats_prefixed = None
            if step_trainer is not None and step_buffer_actor is not None:
                try:
                    trans_batch = ray.get(
                        step_buffer_actor.pop_batch.remote(step_trainer.step_batch_size)
                    )
                except Exception as e:
                    trans_batch = []
                    if accelerator.is_main_process:
                        accelerator.print(
                            f"[Step PPO] Failed to pop transitions from buffer: {e}"
                        )

                if trans_batch:
                    import torch as _torch
                    for t in trans_batch:
                        q = _torch.tensor(t["q"], dtype=_torch.long)
                        q_mask = _torch.tensor(t["q_mask"], dtype=_torch.long)
                        r = _torch.tensor(t["r"], dtype=_torch.long)
                        old_lp = _torch.tensor(t["old_log_prob"], dtype=_torch.float32)
                        rew = float(t["reward"])
                        old_val = t.get("old_value")
                        step_trainer.enqueue_transition(q, q_mask, r, old_lp, rew, old_value=old_val)
                    step_transitions_consumed = len(trans_batch)

                    if gpu_lock is not None:
                        gpu_lock.acquire()
                    try:
                        step_stats = step_trainer._run_ppo_update_if_ready()
                    finally:
                        if gpu_lock is not None:
                            gpu_lock.release()
                    step_ppo_ran = step_stats is not None
                    if step_stats is not None:
                        step_stats_prefixed = {f"step_selector/{k}": v for k, v in step_stats.items()}

            # Synchronize all ranks before episode PPO so every GPU enters the DDP update together.
            accelerator.wait_for_everyone()

            # =========================
            # EPISODE selector PPO update
            # =========================
            # Global reward normalization BEFORE gpu_lock so the NCCL gather
            # is never blocked by the per-rank threading lock.
            episode_rewards_for_ppo = rewards_tensor
            if not args.freeze_episode_selector and getattr(args, "normalize_rewards", False):
                with torch.no_grad():
                    rewards_all = accelerator.gather(episode_rewards_for_ppo)
                    r_mean = rewards_all.mean()
                    r_std = rewards_all.std()
                episode_rewards_for_ppo = (episode_rewards_for_ppo - r_mean) / (torch.clamp(r_std, min=1e-8) + 1e-8)

            if gpu_lock is not None:
                gpu_lock.acquire()
            try:
              if not args.freeze_episode_selector and optimizer is not None:
                policy_model.train()
                all_stats = []
                for _ in range(args.ppo_epochs):
                    optimizer.zero_grad(set_to_none=True)
                    total_loss, stats = compute_ppo_loss(
                        policy_model=policy_model,
                        query_tensors=query_tensors,
                        query_masks=query_masks,
                        response_tensors=response_tensors,
                        old_log_probs=old_log_probs,
                        ref_log_probs=ref_log_probs,
                        rewards=episode_rewards_for_ppo,
                        clip_epsilon=args.cliprange,
                        value_coef=args.vf_coef,
                        entropy_coef=args.entropy_coef,
                        kl_coef=beta,
                        advantage_normalize=True,
                        normalize_rewards=False,
                        gamma=args.gamma,
                        lam=args.lam,
                        accelerator=accelerator,
                    )
                    accelerator.backward(total_loss)
                    accelerator.clip_grad_norm_([p for p in policy_model.parameters() if p.requires_grad], max_norm=0.5)
                    optimizer.step()
                    all_stats.append(stats)

                if accelerator.is_main_process and all_stats:
                    avg_stats = {k: float(np.mean([s[k] for s in all_stats if k in s])) for k in all_stats[0]}

                    avg_stats["episode/raw_reward_mean"] = float(rewards_tensor.mean().detach().cpu())
                    avg_stats["episode/kl_old_per_token_mean"] = float(kl_old_mean_for_log.detach().cpu())
                    avg_stats["custom/kl_beta"] = beta

                    avg_stats = {f"episode_selector/{k}": v for k, v in avg_stats.items()}

                    episode_losses_this_epoch.append(float(np.mean([s["ppo/loss/total"] for s in all_stats])))

                policy_model.eval()
              else:
                avg_stats = None
            finally:
                if gpu_lock is not None:
                    gpu_lock.release()

            # Single combined log per step so step metrics are in the same run/commit as episode metrics.
            # Also fold in any pending eval metrics so we never call wandb.log twice at the same step
            # (duplicate steps cause wandb to drop/overwrite one of the two log calls).
            if accelerator.is_main_process and accelerator.log_with:
                combined = {}
                if avg_stats is not None:
                    combined.update(avg_stats)
                else:
                    combined["episode/raw_reward_mean"] = float(rewards_tensor.mean().detach().cpu())
                    if args.freeze_episode_selector:
                        combined["episode_selector/frozen"] = 1.0
                combined["step/transitions_consumed"] = step_transitions_consumed
                combined["step/buffer_size"] = len(step_trainer.buffer) if step_trainer is not None else 0
                combined["step/ppo_ran"] = 1.0 if step_ppo_ran else 0.0
                if step_stats_prefixed is not None:
                    combined.update(step_stats_prefixed)
                if pending_eval_metrics is not None:
                    combined.update(pending_eval_metrics)
                    pending_eval_metrics = None
                _log_to_wandb_if_main(accelerator, combined, global_step, "episode+step")

            global_step += 1

            # Optional: run eval every N steps and save best model (overwrite previous best).
            # Eval metrics are stashed in pending_eval_metrics and merged into the NEXT
            # episode+step log to avoid two wandb.log calls sharing the same step value.
            if args.eval_every_steps is not None and args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0:
                eval_avg_reward, eval_phase1, eval_phase2 = evaluate_inference_reward(
                    accelerator=accelerator,
                    episode_policy_model=policy_model,
                    step_policy_model=step_policy_model,
                    tokenizer=tokenizer,
                    eval_runner=eval_runner,
                    memory_system=memory_system,
                    args=args,
                    max_eval_examples=args.max_eval_examples,
                    rollout_workers=rollout_workers,
                    write_memories=False,
                )
                if accelerator.is_main_process:
                    pending_eval_metrics = {
                        "eval/avg_reward": eval_avg_reward,
                        "eval/phase1": eval_phase1,
                        "eval/phase2": eval_phase2,
                    }
                    accelerator.print(
                        f"[Eval] Step {global_step} inference avg reward (eval set): {eval_avg_reward:.3f} "
                        f"(phase1: {eval_phase1:.3f}, phase2: {eval_phase2:.3f})"
                    )
                improved = eval_avg_reward > best_eval_reward
                if improved:
                    best_eval_reward = eval_avg_reward
                    if accelerator.is_main_process:
                        accelerator.print(
                            f"🟢 New best *eval* avg reward {best_eval_reward:.3f} at step {global_step}. Saving selectors (overwriting)."
                        )
                        try:
                            safe_save_pretrained(accelerator.unwrap_model(policy_model), args.episode_selector_dir)
                        except Exception as e:
                            accelerator.print(f"❌ Failed to save episode selector: {e}")
                        try:
                            safe_save_pretrained(accelerator.unwrap_model(step_policy_model), args.step_selector_dir)
                        except Exception as e:
                            accelerator.print(f"❌ Failed to save step selector: {e}")
                accelerator.wait_for_everyone()

            accelerator.wait_for_everyone()
            average_model_across_ranks(step_policy_model, accelerator)

            batch_count += 1

        # Option A: drain episode memory queue before next epoch (so ref can switch to new memory_system)
        if episode_memory_queue is not None:
            episode_memory_queue.join()

        total_examples = _sum_across_ranks(epoch_metrics["num_examples"])
        total_solved = _sum_across_ranks(epoch_metrics["num_solved"])
        total_p1 = _sum_across_ranks(epoch_metrics["phase1_complete"])
        total_p2 = _sum_across_ranks(epoch_metrics["phase2_complete"])
        total_tokens = _sum_across_ranks(epoch_metrics["total_tokens"])
        total_turns = _sum_across_ranks(epoch_metrics["total_turns"])

        tb_sums = {}
        for k in epoch_metrics["token_breakdown"].keys():
            tb_sums[k] = _sum_across_ranks(epoch_metrics["token_breakdown"][k])

        if accelerator.is_main_process:
            n = max(1, total_examples)
            avg_turns = total_turns / n
            accelerator.print(f"\n--- Epoch {epoch+1} Metrics ---")
            accelerator.print(f"Processed {total_examples} examples")
            accelerator.print(f"Solved {total_solved}/{total_examples} ({total_solved / n:.2f})")
            accelerator.print(f"Phase 1 completion: {total_p1}/{total_examples} ({total_p1 / n:.2f})")
            accelerator.print(f"Phase 2 completion: {total_p2}/{total_examples} ({total_p2 / n:.2f})")
            accelerator.print(f"Total tokens: {total_tokens}")
            accelerator.print(f"Average tokens per example: {total_tokens / n:.2f}")
            accelerator.print(f"Average number of turns per example: {avg_turns:.2f}")
            accelerator.print(f"Token breakdown: {tb_sums}\n")

            mem_stats = memory_system.get_statistics()
            avg_reward = sum(epoch_rewards) / max(1, len(epoch_rewards))
            accelerator.print(f"--- Epoch {epoch+1} Summary ---")
            accelerator.print(f"Average Episode Reward (raw / training): {avg_reward:.3f}")
            accelerator.print(f"Total Memories (this epoch, all processes): {mem_stats['total_memories']}")

            train_reward_curve.append(avg_reward)
            epoch_loss_curve.append(
                float(np.mean(episode_losses_this_epoch)) if episode_losses_this_epoch else float("nan")
            )
        # ----------------------------
        # Eval on held-out eval set
        # ----------------------------
        eval_avg_reward, eval_phase1, eval_phase2 = evaluate_inference_reward(
            accelerator=accelerator,
            episode_policy_model=policy_model,
            step_policy_model=step_policy_model,
            tokenizer=tokenizer,
            eval_runner=eval_runner,
            memory_system=memory_system,
            args=args,
            max_eval_examples=args.max_eval_examples,
            rollout_workers=rollout_workers,
            write_memories=False,
        )

        if accelerator.is_main_process:
            accelerator.print(f"[Eval] Epoch {epoch+1} inference avg reward (eval set): {eval_avg_reward:.3f}")
            accelerator.print(f"[Eval] Epoch {epoch+1} phase1 completion (eval set): {eval_phase1:.3f}")
            accelerator.print(f"[Eval] Epoch {epoch+1} phase2 completion (eval set): {eval_phase2:.3f}")

            eval_reward_curve.append(eval_avg_reward)

            # Single log for train + eval so epoch-level metrics are not lost (same fix as per-step combined log)
            # Only log when we had at least one batch, so we never reuse step 0 (e.g. empty dataloader).
            if accelerator.log_with and total_examples > 0:
                n_epoch = max(1, total_examples)
                epoch_combined = {
                    "train/avg_reward": avg_reward,
                    "train/epoch_ppo_loss": float(np.mean(episode_losses_this_epoch)) if episode_losses_this_epoch else float("nan"),
                    "train/solved_ratio": total_solved / n_epoch,
                    "train/phase1_ratio": total_p1 / n_epoch,
                    "train/phase2_ratio": total_p2 / n_epoch,
                    "train/total_tokens": float(total_tokens),
                    "train/avg_turns": avg_turns,
                    "eval/avg_reward": eval_avg_reward,
                    "eval/phase1": eval_phase1,
                    "eval/phase2": eval_phase2,
                }
                if pending_eval_metrics is not None:
                    epoch_combined.update(pending_eval_metrics)
                    pending_eval_metrics = None
                _log_to_wandb_if_main(accelerator, epoch_combined, global_step, "train+eval_epoch")

            improved = eval_avg_reward > best_eval_reward
            if improved:
                best_eval_reward = eval_avg_reward
                accelerator.print(
                    f"🟢 New best *eval* avg reward {best_eval_reward:.3f} at epoch {epoch+1}. Saving selectors."
                )

                # Restrict disk writes to the main process
                if accelerator.is_main_process:
                    try:
                        unwrapped_ep = accelerator.unwrap_model(policy_model)
                        safe_save_pretrained(unwrapped_ep, args.episode_selector_dir)
                    except Exception as e:
                        accelerator.print(f"❌ Failed to save episode selector: {e}")

                    try:
                        unwrapped_step = accelerator.unwrap_model(step_policy_model)
                        safe_save_pretrained(unwrapped_step, args.step_selector_dir)
                    except Exception as e:
                        accelerator.print(f"❌ Failed to save step selector: {e}")

            # Wait for Rank 0 to finish saving before moving on
            # accelerator.wait_for_everyone()

        accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        epochs = list(range(1, len(epoch_loss_curve) + 1))

        # Loss curve
        plt.figure()
        plt.plot(epochs, epoch_loss_curve, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Episode PPO Loss")
        plt.title("Episode Selector PPO Loss per Epoch")
        plt.grid(True, linestyle="--", alpha=0.3)
        loss_path = os.path.join(args.output_dir, "loss_curve.png")
        plt.savefig(loss_path, bbox_inches="tight")
        plt.close()

        # Reward curve: train vs eval
        plt.figure()
        if len(train_reward_curve) == len(epochs):
            plt.plot(epochs, train_reward_curve, marker="o", label="train")
        if len(eval_reward_curve) == len(epochs):
            plt.plot(epochs, eval_reward_curve, marker="o", linestyle="--", label="eval")
        plt.xlabel("Epoch")
        plt.ylabel("Average Episode Reward")
        plt.title("Average Episode Reward per Epoch (Train vs Eval)")
        plt.grid(True, linestyle="--", alpha=0.3)
        if (len(train_reward_curve) == len(epochs)) or (len(eval_reward_curve) == len(epochs)):
            plt.legend()
        reward_path = os.path.join(args.output_dir, "reward_curve.png")
        plt.savefig(reward_path, bbox_inches="tight")
        plt.close()

        accelerator.print(f"📈 Saved curves to {loss_path} and {reward_path}")


        accelerator.print("\n" + "=" * 60 + "\nTraining Complete!\n" + "=" * 60)
        accelerator.print(f"✅ Best eval avg reward: {best_eval_reward:.3f}")
        accelerator.print(f"✅ Best episode selector (by eval reward) at {args.episode_selector_dir}")
        accelerator.print(f"✅ Best step selector (by eval reward) at {args.step_selector_dir}")

    # Stop episode memory writer thread
    if episode_memory_queue is not None and episode_memory_writer_thread is not None:
        episode_memory_queue.put(None)
        episode_memory_writer_thread.join(timeout=30.0)

    _cleanup_and_shutdown(step_selector_stop_event, step_selector_service_thread, accelerator, timeout=5)
    accelerator.print("--- Training Finished ---")


if __name__ == "__main__":
    main()

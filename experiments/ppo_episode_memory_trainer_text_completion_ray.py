# experiments/ppo_episode_memory_trainer_text_completion_ray.py
"""
Episode-only memory PPO trainer with text-completion API.

Derived from ppo_dual_memory_trainer_text_completion_ray.py, removing all
step-level memory, step selector, PRM, and StepSelectorMicroTrainer logic.
Uses text-completion ExperimentWrapper and batched generation.
"""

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
from experiments.eval_react_bird_interact_text_completion_ppo_dual_ray import ExperimentWrapper, BudgetTracker
from src.envs.bird_interact_env.token_counter import token_counter

from torch.utils.data import DataLoader

try:
    import wandb as _wandb
except ImportError:
    _wandb = None


def _log_to_wandb_if_main(accelerator, metrics: dict, step: int, label: str = "metrics"):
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
    RayRolloutWorker as _BaseRayRolloutWorker,
    IndexDataset,
    collate_indices,
    get_base_causal_lm,
    generate_memory_selection_response,
    generate_memory_selection_response_batched,
    compute_ppo_loss,
    compute_token_level_logprobs_batched,
    forward_policy_for_response_batched_token_level,
    load_or_init_selector,
    safe_save_pretrained,
)


def _disable_step_memory(runner):
    """Neutralize step-wise memory on an ExperimentWrapper so no step files are created or written."""
    if hasattr(runner, "step_memory") and runner.step_memory is not None:
        for attr in ("memory_file", "reward_dataset_file"):
            path = getattr(runner.step_memory, attr, None)
            if path and os.path.isfile(path) and os.path.getsize(path) == 0:
                os.remove(path)
        runner.step_memory = None
    return runner


def make_exp_runner(args, external_memory_system=None, *, disable_logging=False, rate_limit_callback=None, rate_limiter_handle=None):
    runner = ExperimentWrapper(
        args=args,
        external_memory_system=external_memory_system,
        disable_logging=disable_logging,
        rate_limit_callback=rate_limit_callback,
        rate_limiter_handle=rate_limiter_handle,
        prm_scorer=None,
    )
    _disable_step_memory(runner)
    return runner


# Episode-only rollout worker: uses text-completion ExperimentWrapper
# but does NOT set up step-selector queues or buffers.
_BaseRolloutWorkerPlain = (
    _BaseRayRolloutWorker.__ray_metadata__.modified_class.__ray_actor_class__
)


def compute_episode_reward(results_dict):
    """Compute shaped episode reward.

    phase2 completed -> 1.0
    phase1 completed -> 0.7
    neither          -> valid_actions / (2 * total_actions)  in [0, 0.5]
    """
    if not isinstance(results_dict, dict):
        return 0.0

    if results_dict.get("phase2_completed", False):
        return 1.0
    if results_dict.get("phase1_completed", False):
        return 0.7

    ih = results_dict.get("interaction_history", [])
    total = len(ih)
    if total > 0:
        n_valid = sum(1 for t in ih if t.get("valid_action", False))
        return n_valid / (2.0 * total)
    return 0.0


@ray.remote(max_concurrency=1)
class RayRolloutWorker(_BaseRolloutWorkerPlain):
    """Text-completion variant for episode-only memory (no step selector)."""

    def __init__(
        self,
        worker_id: int,
        args_dict: dict,
        run_id: str,
        rate_limiter_handle,
        **kwargs,
    ):
        # Episode-only: no step selector queue or buffer
        super().__init__(
            worker_id=worker_id,
            args_dict=args_dict,
            run_id=run_id,
            rate_limiter_handle=rate_limiter_handle,
            step_selector_queue_name=None,
            step_buffer_name=None,
        )

    def _ensure_initialized(self):
        if self.exp_runner is not None:
            return

        def _ray_rate_limit_callback():
            wait_time = ray.get(self._rate_limiter.acquire.remote())
            if wait_time > 0:
                time.sleep(wait_time)

        self.exp_runner = ExperimentWrapper(
            args=self.args,
            external_memory_system=None,
            disable_logging=True,
            rate_limit_callback=_ray_rate_limit_callback,
            rate_limiter_handle=self._rate_limiter,
            prm_scorer=None,
        )
        _disable_step_memory(self.exp_runner)

        self.exp_runner.env.set_db_name_mapper(lambda _base: self.worker_db_name)

    def run_episode(self, task: dict):
        """Episode-only: no step_selector_fn or step_post_update_fn."""
        idx = int(task.get("idx", -1))
        max_turns = int(task.get("max_turns", getattr(self.args, "max_turns", 15)))
        demos = task.get("demos", None)

        max_retries = 3
        for attempt in range(max_retries):
            try:
                self._ensure_initialized()

                token_counter.reset()
                self.exp_runner.budget_tracker = BudgetTracker(
                    env_interact_budget=self.args.env_interact_budget,
                    submit_budget=self.args.submit_budget,
                    user_patience_budget=self.args.user_patience_budget
                )
                self.exp_runner.current_encode_decode_info = {}

                results_dict = self.exp_runner.run_single_episode(
                    idx=idx,
                    max_rounds=max_turns,
                    ppo_selected_memories=demos,
                )

                reward = compute_episode_reward(results_dict)
                return float(reward), results_dict, None

            except Exception as e:
                err_str = repr(e)
                is_transient = any(kw in err_str for kw in (
                    "could not translate host name",
                    "could not connect to server",
                    "Connection refused",
                    "Name or service not known",
                    "OperationalError",
                ))
                if is_transient and attempt < max_retries - 1:
                    wait = 10 * (attempt + 1)
                    print(f"[RayWorker] Transient error for idx={idx} "
                          f"(attempt {attempt+1}/{max_retries}), retrying in {wait}s: {err_str}")
                    time.sleep(wait)
                    self.exp_runner.env._close_existing_connections()
                    continue

                try:
                    import traceback
                    err = "".join(traceback.format_exception_only(type(e), e)).strip()
                except Exception:
                    err = err_str
                return 0.0, None, err

        return 0.0, None, "max retries exhausted"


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
        help="Value loss clipping (0 = no clipping).",
    )
    parser.add_argument(
        "--normalize_rewards",
        action="store_true",
        help="Normalize rewards to zero mean, unit var per batch.",
    )
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--entropy_adv_alpha", type=float, default=0.2,
                        help="Entropy advantage shaping coefficient (0 = disabled).")
    parser.add_argument("--entropy_adv_kappa", type=float, default=2.0,
                        help="Entropy advantage shaping clamp divisor.")
    parser.add_argument("--clip_ratio_c", type=float, default=3.0,
                        help="Dual-clip PPO lower-bound ratio (verl default 3.0).")

    parser.add_argument("--rollouts_per_example", type=int, default=1)

    parser.add_argument("--k_candidates", type=int, default=50)
    parser.add_argument("--k_select", type=int, default=5)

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
        help="LLM backend for the agent: azure, openai, or cortex.",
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

    # Flags
    parser.add_argument("--reasoning_effort", type=str, default=None,
                        choices=["none", "minimal", "low", "medium", "high", "xhigh"],
                        help="Reasoning effort for reasoning models")
    parser.add_argument("--use_encoder_decoder", action="store_true")
    parser.add_argument("--debug_mode", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--debug_sol_sql", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--human_mode", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--debug_num", type=int, default=None)

    parser.add_argument(
        "--inference_only",
        action="store_true",
        help="Run pure inference (no PPO)."
    )

    # Kept for shell script compatibility (unused in episode-only mode)
    parser.add_argument("--prm", type=str, default="API", choices=["API", "PRM"])
    parser.add_argument("--prm_model_path", type=str, default=None)
    parser.add_argument("--prm_tokenizer", type=str, default=None)

    parser.add_argument("--warmup_timeout_s", type=int, default=0)

    # Episode selector checkpoint dir
    parser.add_argument("--episode_selector_dir", type=str, default=None)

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
        help="Ray logical CPU reservation per rollout actor."
    )
    parser.add_argument(
        "--ray_actor_ready_timeout_s",
        type=int,
        default=60,
        help="How long to wait for rollout actors to come up before continuing."
    )

    # Evaluation / checkpointing
    parser.add_argument(
        "--eval_data_path",
        type=str,
        default="./data/bird-interact-full/bird_interact_data.jsonl",
        help="Path to evaluation set used for checkpoint selection.",
    )
    parser.add_argument(
        "--eval_db_host",
        type=str,
        default="bird-interact-postgresql-full",
        help="Postgres host for the eval DB.",
    )
    parser.add_argument(
        "--max_eval_examples",
        type=int,
        default=None,
        help="Optional cap on number of eval examples per epoch.",
    )
    parser.add_argument(
        "--eval_every_steps",
        type=int,
        default=10,
        help="Run evaluation every N training steps and save best model by eval reward.",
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
                    accelerator.print(f"[EpisodeMemoryWriter] Failed to save memory: {mem_error}")
        mem_queue.task_done()
        if mem_queue.empty():
            writer_idle_event.set()


# =============================================================================
# Evaluation helper (episode-level selector only)
# =============================================================================
def evaluate_inference_reward(
    accelerator,
    episode_policy_model,
    tokenizer,
    eval_runner,
    memory_system,
    args,
    max_eval_examples: Optional[int] = None,
    rollout_workers: Optional[List[Any]] = None,
    log_writer=None,
) -> Tuple[float, float, float]:
    """
    Run pure inference on eval_runner.env using the episode selector.
    Returns: avg_reward, avg_phase1_completion_rate, avg_phase2_completion_rate
    """
    was_training = episode_policy_model.training
    episode_policy_model.eval()

    total_available = len(eval_runner.env.data_loader)
    if max_eval_examples is not None and max_eval_examples > 0:
        total_use = min(total_available, max_eval_examples)
    else:
        total_use = total_available

    all_indices = list(range(total_use))
    my_indices = all_indices[accelerator.process_index :: accelerator.num_processes]

    rollouts_per_example = max(1, getattr(args, "rollouts_per_example", 1))

    local_reward_sum = 0.0
    local_phase1_count = 0.0
    local_phase2_count = 0.0
    local_total_count = 0.0

    unwrapped_episode = accelerator.unwrap_model(episode_policy_model)

    use_ray = (
        rollout_workers is not None
        and len(rollout_workers) > 0
        and ray.is_initialized()
    )

    if use_ray:
        eval_data_path = getattr(args, "eval_data_path", None) or args.data_path
        train_data_path = args.data_path
        eval_db_host = getattr(args, "eval_db_host", None) or args.db_host
        max_turns = int(getattr(args, "max_turns", 100))

        ray.get([
            w.configure.remote(db_host=eval_db_host, data_path=eval_data_path)
            for w in rollout_workers
        ])

        tasks: List[Dict[str, Any]] = []
        if accelerator.is_main_process:
            pbar_build = tqdm(my_indices, desc="Eval (building tasks)")
        else:
            pbar_build = my_indices

        for idx in pbar_build:
            item = eval_runner.env.data_loader.get(idx)
            query_text_base = item.get("amb_user_query", "") if isinstance(item, dict) else ""

            for _ in range(rollouts_per_example):
                candidates = memory_system.retrieve_top_k_candidates(
                    query_text_base,
                    args.k_candidates,
                    dedup_best_per_example=True,
                    positive_only=True,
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

                tasks.append({
                    "idx": int(idx),
                    "max_turns": max_turns,
                    "demos": demos,
                })

        num_workers = len(rollout_workers)
        ray_futures = []
        for i, task in enumerate(tasks):
            w = rollout_workers[i % num_workers]
            ray_futures.append(w.run_episode.remote(task))

        if ray_futures:
            rollout_results = ray.get(ray_futures)
            for (ep_reward, results_dict, err) in rollout_results:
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
                    if memory_system is not None:
                        try:
                            q = results_dict.get("query", "") or results_dict.get("ambiguous_query", "")
                            memory_system.add_memory(results_dict, q)
                        except Exception as _mem_err:
                            if accelerator.is_main_process:
                                accelerator.print(f"[Eval] Episode memory save failed: {_mem_err}")

        ray.get([
            w.configure.remote(db_host=args.db_host, data_path=train_data_path)
            for w in rollout_workers
        ])

        if accelerator.is_main_process:
            accelerator.print(f"[Eval] Ray: ran {len(tasks)} episodes on {num_workers} workers")
    else:
        if accelerator.is_main_process:
            pbar = tqdm(my_indices, desc=f"Eval (rank {accelerator.process_index})")
        else:
            pbar = my_indices

        for idx in pbar:
            item = eval_runner.env.data_loader.get(idx)
            query_text_base = item.get("amb_user_query", "") if isinstance(item, dict) else ""

            for rollout_id in range(rollouts_per_example):
                candidates = memory_system.retrieve_top_k_candidates(
                    query_text_base,
                    args.k_candidates,
                    dedup_best_per_example=True,
                    positive_only=True,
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

                if selected_memories and hasattr(memory_system, "format_memories_for_prompt"):
                    demos = memory_system.format_memories_for_prompt(selected_memories)
                else:
                    demos = None

                token_counter.reset()
                eval_runner.budget_tracker = BudgetTracker(
                    env_interact_budget=args.env_interact_budget,
                    submit_budget=args.submit_budget,
                    user_patience_budget=args.user_patience_budget,
                )
                eval_runner.current_encode_decode_info = {}
                try:
                    results_dict = eval_runner.run_single_episode(
                        idx=int(idx),
                        max_rounds=int(args.max_turns),
                        ppo_selected_memories=demos,
                    )
                    ep_reward = compute_episode_reward(results_dict)
                except Exception as e:
                    ep_reward = 0.0
                    results_dict = None
                    if accelerator.is_main_process:
                        accelerator.print(f"[Eval] Serial error idx={idx}: {e}")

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
                    if memory_system is not None:
                        try:
                            q = results_dict.get("query", "") or results_dict.get("ambiguous_query", "")
                            memory_system.add_memory(results_dict, q)
                        except Exception as _mem_err:
                            if accelerator.is_main_process:
                                accelerator.print(f"[Eval] Episode memory save failed: {_mem_err}")

    # Reduce across ranks
    local_metrics = torch.tensor(
        [local_reward_sum, local_phase1_count, local_phase2_count, local_total_count],
        dtype=torch.float32,
        device=accelerator.device,
    )
    global_metrics = accelerator.reduce(local_metrics, reduction="sum")
    g_sum_rew = float(global_metrics[0].item())
    g_p1 = float(global_metrics[1].item())
    g_p2 = float(global_metrics[2].item())
    g_count = max(1.0, float(global_metrics[3].item()))

    avg_reward = g_sum_rew / g_count
    avg_phase1 = g_p1 / g_count
    avg_phase2 = g_p2 / g_count

    if accelerator.is_main_process:
        accelerator.print(
            f"[Eval] Processed {int(g_count)} eval episodes. "
            f"avg_reward={avg_reward:.3f}, "
            f"phase1={avg_phase1:.3f}, phase2={avg_phase2:.3f}"
        )

    if was_training:
        episode_policy_model.train()

    return float(avg_reward), float(avg_phase1), float(avg_phase2)


# =============================================================================
# Main
# =============================================================================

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

    rank_idx = accelerator.process_index
    world_size = accelerator.num_processes

    # Rate limiter
    rate_limiter = None
    limiter_name = f"global_rate_limiter_{run_id}"

    ray_coord = init_shared_ray_for_accelerate(accelerator, args, run_id=run_id)
    ray_inited = ray.is_initialized()

    if ray_inited:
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
                    f"[Ray] Created GlobalRateLimiter: {limiter_name} (init_rpm={init_rpm}, max_rpm={max_rpm})"
                )
            except Exception:
                rate_limiter = ray.get_actor(limiter_name)
                accelerator.print(f"[Ray] Reusing existing GlobalRateLimiter: {limiter_name}")

        accelerator.wait_for_everyone()

        if rate_limiter is None:
            try:
                rate_limiter = ray.get_actor(limiter_name)
            except Exception as e:
                accelerator.print(f"[Ray] Could not get GlobalRateLimiter actor: {e}")
                rate_limiter = None
    else:
        accelerator.print("[Ray] Ray not initialized; rollout workers disabled.")

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    if args.episode_selector_dir is None:
        args.episode_selector_dir = os.path.join(args.output_dir, "episode_selector")

    if accelerator.log_with is not None:
        try:
            if accelerator.is_main_process:
                cfg = dict(vars(args))
                cfg["run_id"] = run_id
                accelerator.init_trackers(
                    project_name="ppo_episode_memory_trainer",
                    config=cfg,
                    init_kwargs={
                        "wandb": {
                            "name": f"ppo_{run_id}",
                            "group": f"ppo_{run_id}",
                            "tags": ["ppo", "ray", "episode_only", "text_completion"],
                        }
                    },
                )
        except Exception as e:
            accelerator.print(f"[Tracking] init_trackers failed: {e}")

        if accelerator.is_main_process and _wandb is not None and _wandb.run is not None:
            _wandb.config.update(cfg, allow_val_change=True)
            accelerator.print("[Wandb] Forced config sync to wandb server")

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        accelerator.print(f"[Tracking] log_with={accelerator.log_with}")
        accelerator.print(f"[Tracking] num_trackers={len(accelerator.trackers)}")
        for t in accelerator.trackers:
            accelerator.print(f"[Tracking] tracker={t.name} type={type(t).__name__}")

    accelerator.print(f"--- Starting Episode-Only PPO with Ray (Process {accelerator.process_index}) ---\n{args}\n")

    # ──────────────────────────────────────────────────────────────────────────
    # Ray rollout workers
    # ──────────────────────────────────────────────────────────────────────────
    rollout_workers: List[ray.actor.ActorHandle] = []
    if ray.is_initialized() and args.rollout_parallelism > 0:
        total_workers = args.rollout_parallelism
        workers_per_rank = max(1, (total_workers + world_size - 1) // world_size)
        base_worker_id = rank_idx * workers_per_rank
        args_dict = dict(vars(args))

        for i in range(workers_per_rank):
            wid = base_worker_id + i
            w = RayRolloutWorker.options(
                num_cpus=args.rollout_actor_cpus
            ).remote(
                worker_id=wid,
                args_dict=args_dict,
                run_id=run_id,
                rate_limiter_handle=rate_limiter,
            )
            rollout_workers.append(w)

        accelerator.print(
            f"[Ray] Rank {rank_idx} created {len(rollout_workers)} rollout workers "
            f"(total target={args.rollout_parallelism})."
        )
    else:
        accelerator.print("[Ray] No rollout workers created.")

    # ──────────────────────────────────────────────────────────────────────────
    # PURE INFERENCE MODE
    # ──────────────────────────────────────────────────────────────────────────
    if args.inference_only:
        accelerator.print("[PARITY] PURE INFERENCE mode: episode selector only.")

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

        selector_model = load_or_init_selector(
            model_name=args.model_name,
            bnb_config=bnb_config,
            peft_config=peft_config,
            selector_dir=args.episode_selector_dir,
            freeze=True,
            accelerator=accelerator,
        )
        if hasattr(selector_model, "get_input_embeddings"):
            vocab_in_model = selector_model.get_input_embeddings().weight.shape[0]
            if len(tokenizer) > vocab_in_model:
                selector_model.resize_token_embeddings(len(tokenizer))
        selector_model = accelerator.prepare(selector_model)
        selector_model.eval()
        using_trained_selector = True
        accelerator.print(f"[PARITY] Episode selector loaded via load_or_init_selector from {args.episode_selector_dir}")

        base_no_ext, _ext = os.path.splitext(args.memory_file)
        _ext = _ext or ".jsonl"
        _p_match = re.search(r'_p\d+$', base_no_ext)
        if _p_match:
            base_no_ext = base_no_ext[:_p_match.start()]

        infer_memfile = f"{base_no_ext}_inference{_ext}"
        accelerator.print(f"[PARITY] Inference memory file (writes): {infer_memfile}")

        memory_system = None
        if args.use_memory:
            try:
                memory_system = PPOLongTermMemorySystem(
                    memory_file=infer_memfile,
                    provider=args.agent_model_provider,
                    llm_model=args.user_model,
                    process_rank=accelerator.process_index
                )
                accelerator.print("[PARITY] Using PPO LongTermMemorySystem for retrieval/writing.")
            except Exception as e:
                accelerator.print(f"[PARITY] PPO memory unavailable ({e}). Proceeding with no memory.")
                memory_system = None

        # --- Build eval runner using eval_data_path / eval_db_host (matching training eval) ---
        eval_infer_args = copy.deepcopy(args)
        eval_infer_args.data_path = args.eval_data_path or args.data_path
        eval_infer_args.db_host = args.eval_db_host or args.db_host

        eval_runner = make_exp_runner(eval_infer_args, memory_system, rate_limiter_handle=rate_limiter)
        eval_runner.env.set_db_name_mapper(
            lambda base: safe_pg_db_name(base, f"{run_id}_eval_rank{accelerator.process_index}")
        )

        # --- Configure Ray workers with inference memory file ---
        if rollout_workers:
            workers_per_rank = max(1, (args.rollout_parallelism + world_size - 1) // world_size)
            base_worker_id = rank_idx * workers_per_rank
            base_proc_rank = world_size + base_worker_id
            ray.get([
                w.configure.remote(
                    memory_file=infer_memfile,
                    process_rank=base_proc_rank + local_idx,
                    use_memory=True,
                )
                for local_idx, w in enumerate(rollout_workers)
            ])
            accelerator.print(f"[PARITY] Configured {len(rollout_workers)} Ray workers with memory: {infer_memfile}")

        max_eval = args.max_eval_examples if args.max_eval_examples is not None else (
            min(args.debug_num, len(eval_runner.env.data_loader))
            if args.debug_num is not None
            else None
        )

        accelerator.print(
            f"[PARITY] Running eval on {eval_infer_args.data_path} "
            f"(db_host={eval_infer_args.db_host}, max_examples={max_eval})"
        )

        infer_log_writer = getattr(eval_runner, "log_writer", None)

        avg_reward, avg_phase1, avg_phase2 = evaluate_inference_reward(
            accelerator=accelerator,
            episode_policy_model=selector_model,
            tokenizer=tokenizer,
            eval_runner=eval_runner,
            memory_system=memory_system,
            args=args,
            max_eval_examples=max_eval,
            rollout_workers=rollout_workers if rollout_workers else None,
            log_writer=infer_log_writer,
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

        accelerator.wait_for_everyone()
        if accelerator.process_index == 0 and ray.is_initialized():
            ray.shutdown()

        accelerator.print("[PARITY] Inference run complete.")
        return

    # ──────────────────────────────────────────────────────────────────────────
    # PPO TRAINING LOOP (episode-level selector only)
    # ──────────────────────────────────────────────────────────────────────────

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

    # --- Episode selector ---
    accelerator.print("Loading EPISODE selector policy model (with value head)...")
    policy_model = load_or_init_selector(
        model_name=args.model_name,
        bnb_config=bnb_config,
        peft_config=peft_config,
        selector_dir=args.episode_selector_dir,
        freeze=False,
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

    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, eps=1e-5)

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(args.episode_selector_dir, exist_ok=True)

    warmup_memfile = epoch_memory_path(args.memory_file, 0)
    if accelerator.is_main_process:
        accelerator.print(f"[Memory] Using memory file for warmup (epoch 1): {warmup_memfile}")
    _ensure_rank_shard_exists(warmup_memfile, accelerator.process_index)

    memory_system = PPOLongTermMemorySystem(
        memory_file=warmup_memfile,
        provider=args.agent_model_provider,
        llm_model=args.user_model,
        process_rank=accelerator.process_index
    )

    exp_runner = make_exp_runner(args, memory_system, rate_limiter_handle=rate_limiter)
    exp_runner.env.set_db_name_mapper(
        lambda base: safe_pg_db_name(base, f"{run_id}_rank{accelerator.process_index}")
    )

    total_available = len(exp_runner.env.data_loader)
    total_use = min(args.debug_num, total_available) if args.debug_num is not None else total_available

    accelerator.print(f"[Process {accelerator.process_index}] Random seeds set to {seed}")

    # Warmup
    total_warmup = min(4, total_use)
    if total_warmup > 0 and accelerator.is_main_process:
        accelerator.print("\n" + "=" * 60)
        accelerator.print(f"WARMUP PHASE: Collecting {total_warmup} initial memories")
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
            idx=w_idx, max_rounds=exp_runner.args.max_turns, ppo_selected_memories=None
        )
        try:
            query = exp_runner.env.data_loader.get(w_idx).get("amb_user_query", "")
            memory_system.add_memory(results_dict, query)
            accelerator.print(f"[Process {accelerator.process_index}] Episode Memory Saved (idx={w_idx})")
        except Exception as e:
            accelerator.print(f"[Process {accelerator.process_index}] Warmup Save Error: {e}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        accelerator.print("\n" + "=" * 50)
        accelerator.print("WARMUP COMPLETED")
        accelerator.print("=" * 50 + "\n")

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

    policy_model, ref_model, optimizer, dataloader = accelerator.prepare(
        policy_model, ref_model, optimizer, dataloader
    )

    # Async episode memory writer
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
            accelerator.print("[EpisodeMemoryWriter] Started background writer.")

    global_step = 0

    epoch_loss_curve: List[float] = []
    train_reward_curve: List[float] = []
    eval_reward_curve: List[float] = []
    best_train_reward: float = -1e9
    best_eval_reward: float = -1e9

    def _sum_across_ranks(val):
        t = torch.tensor([int(val)], device=accelerator.device, dtype=torch.long)
        gathered = accelerator.gather(t)
        if accelerator.is_main_process:
            return int(gathered.sum().item())
        return int(t.item())

    for epoch in range(args.epochs):
        memfile_for_epoch = epoch_memory_path(args.memory_file, epoch)
        if accelerator.is_main_process:
            accelerator.print(f"[Memory] Initializing memory file for epoch {epoch+1}: {memfile_for_epoch}")

        _ensure_rank_shard_exists(memfile_for_epoch, accelerator.process_index)

        memory_system = PPOLongTermMemorySystem(
            memory_file=memfile_for_epoch,
            provider=args.agent_model_provider,
            llm_model=args.user_model,
            process_rank=accelerator.process_index
        )
        if episode_memory_system_ref is not None:
            episode_memory_system_ref[0] = memory_system
        exp_runner = make_exp_runner(args, memory_system, rate_limiter_handle=rate_limiter)
        exp_runner.env.set_db_name_mapper(
            lambda base: safe_pg_db_name(base, f"{run_id}_rank{accelerator.process_index}")
        )

        if rollout_workers:
            workers_per_rank = max(1, (args.rollout_parallelism + world_size - 1) // world_size)
            base_worker_id = accelerator.process_index * workers_per_rank
            base_proc_rank = world_size + base_worker_id

            ray.get([
                w.configure.remote(
                    memory_file=memfile_for_epoch,
                    process_rank=base_proc_rank + local_idx,
                    use_memory=True,
                )
                for local_idx, w in enumerate(rollout_workers)
            ])

        eval_args = copy.deepcopy(eval_template_args)
        eval_runner = ExperimentWrapper(
            args=eval_args,
            external_memory_system=memory_system,
            disable_logging=True,
            rate_limiter_handle=rate_limiter,
        )
        _disable_step_memory(eval_runner)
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
            "num_examples": 0, "num_solved": 0, "phase1_complete": 0, "phase2_complete": 0,
            "total_tokens": 0, "total_turns": 0,
            "token_breakdown": {"system_input": 0, "system_output": 0, "user_simulator_input": 0, "user_simulator_output": 0}
        }

        episode_losses_this_epoch: List[float] = []

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}") if accelerator.is_main_process else dataloader
        batch_count = 0

        for batch_indices in pbar:
            queries_text: List[str] = []
            candidate_maps: List[Dict[int, EpisodeMemory]] = []
            batch_query_texts: List[str] = []
            rollout_index_of: List[Tuple[int, int]] = []

            for idx in batch_indices:
                query_text_base = exp_runner.env.data_loader.get(idx).get("amb_user_query", "")
                for rollout_id in range(max(1, args.rollouts_per_example)):
                    candidates = memory_system.retrieve_top_k_candidates(
                        query_text_base, args.k_candidates, dedup_best_per_example=True,
                        positive_only=True,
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

            # Drain writer after retrieval so next batch sees all memories
            if batch_count > 0 and episode_memory_queue is not None:
                episode_memory_queue.join()

            # Batched generation & logprob computation
            policy_model.eval()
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

                # Token-level log-probs from old policy
                old_log_probs, response_mask = compute_token_level_logprobs_batched(
                    gen_base_model,
                    query_tensors,
                    query_masks,
                    response_tensors,
                    device=accelerator.device,
                    pad_token_id=pad_id,
                )

                # Token-level log-probs from reference model
                ref_log_probs, _ = compute_token_level_logprobs_batched(
                    ref_eval_base,
                    query_tensors,
                    query_masks,
                    response_tensors,
                    device=accelerator.device,
                    pad_token_id=pad_id,
                )

                # Old values from policy (detached, for GAE & value clipping)
                _, _, old_values, _ = forward_policy_for_response_batched_token_level(
                    unwrapped_policy,
                    query_tensors,
                    query_masks,
                    response_tensors,
                    device=accelerator.device,
                    pad_token_id=pad_id,
                )

            # ENV: run all episodes via Ray workers
            B = len(rollout_index_of)
            rewards: List[Optional[float]] = [None] * B
            results_to_save: List[Tuple[Dict[str, Any], str, Dict[str, Any]]] = []

            is_main_proc = accelerator.is_main_process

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

                            if episode_memory_queue is not None:
                                episode_memory_queue.put((results_dict, query_text, meta))
                            else:
                                try:
                                    try:
                                        memory_system.add_memory(results_dict, query_text, meta=meta)
                                    except TypeError:
                                        memory_system.add_memory(results_dict, query_text)
                                except Exception as mem_error:
                                    if accelerator.is_main_process and hasattr(pbar, "write"):
                                        pbar.write(f"Failed to save memory: {mem_error}")

            for i in range(B):
                if rewards[i] is None:
                    rewards[i] = 0.0

            rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=accelerator.device)
            beta = float(args.init_kl_coef)
            with torch.no_grad():
                _resp_mask_for_kl = (old_log_probs != 0).float()
                _kl_per_token = old_log_probs - ref_log_probs
                _kl_mask_sum = _resp_mask_for_kl.sum().clamp(min=1.0)
                kl_old_mean_for_log = (_kl_per_token * _resp_mask_for_kl).sum() / _kl_mask_sum

            accelerator.wait_for_everyone()

            # PPO update (token-level, verl-aligned)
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
                    rewards=rewards_tensor,
                    clip_epsilon=args.cliprange,
                    clip_ratio_c=args.clip_ratio_c,
                    value_coef=args.vf_coef,
                    entropy_coef=args.entropy_coef,
                    kl_coef=beta,
                    cliprange_value=getattr(args, "cliprange_value", 0.2),
                    old_values=old_values.detach(),
                    gamma=args.gamma,
                    lam=args.lam,
                    entropy_adv_alpha=args.entropy_adv_alpha,
                    entropy_adv_kappa=args.entropy_adv_kappa,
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
            else:
                avg_stats = None

            policy_model.eval()

            # Build combined metrics dict for this step (single wandb.log call)
            step_metrics = {}
            if avg_stats is not None:
                step_metrics.update(avg_stats)
            else:
                step_metrics["episode/raw_reward_mean"] = float(rewards_tensor.mean().detach().cpu())

            # Optional mid-epoch eval — merge into the same step_metrics dict
            do_mid_eval = (
                args.eval_every_steps is not None
                and args.eval_every_steps > 0
                and (global_step + 1) % args.eval_every_steps == 0
            )
            if do_mid_eval:
                eval_avg_reward, eval_phase1, eval_phase2 = evaluate_inference_reward(
                    accelerator=accelerator,
                    episode_policy_model=policy_model,
                    tokenizer=tokenizer,
                    eval_runner=eval_runner,
                    memory_system=memory_system,
                    args=args,
                    max_eval_examples=args.max_eval_examples,
                    rollout_workers=rollout_workers,
                )
                step_metrics["eval/avg_reward"] = eval_avg_reward
                step_metrics["eval/phase1"] = eval_phase1
                step_metrics["eval/phase2"] = eval_phase2
                if accelerator.is_main_process:
                    accelerator.print(
                        f"[Eval] Step {global_step} inference avg reward (eval set): {eval_avg_reward:.3f} "
                        f"(phase1: {eval_phase1:.3f}, phase2: {eval_phase2:.3f})"
                    )
                    if eval_avg_reward > best_eval_reward:
                        best_eval_reward = eval_avg_reward
                        accelerator.print(
                            f"New best *eval* avg reward {best_eval_reward:.3f} at step {global_step}. Saving selector."
                        )
                        try:
                            safe_save_pretrained(accelerator.unwrap_model(policy_model), args.episode_selector_dir)
                        except Exception as e:
                            accelerator.print(f"Failed to save best selector: {e}")
                accelerator.wait_for_everyone()

            # Single wandb log per step — all metrics in one call, no overwrites
            if accelerator.is_main_process and accelerator.log_with:
                _log_to_wandb_if_main(accelerator, step_metrics, global_step, "step")

            global_step += 1

            accelerator.wait_for_everyone()
            batch_count += 1

        # Drain memory queue before next epoch
        if episode_memory_queue is not None:
            episode_memory_queue.join()

        total_examples = _sum_across_ranks(epoch_metrics["num_examples"])
        total_solved = _sum_across_ranks(epoch_metrics["num_solved"])
        total_p1 = _sum_across_ranks(epoch_metrics["phase1_complete"])
        total_p2 = _sum_across_ranks(epoch_metrics["phase2_complete"])
        total_tokens = _sum_across_ranks(epoch_metrics["total_tokens"])
        total_turns = _sum_across_ranks(epoch_metrics["total_turns"])

        tb_sums = {k: _sum_across_ranks(epoch_metrics["token_breakdown"][k]) for k in epoch_metrics["token_breakdown"]}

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
            accelerator.print(f"Average turns per example: {avg_turns:.2f}")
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

        # End-of-epoch eval
        eval_avg_reward, eval_phase1, eval_phase2 = evaluate_inference_reward(
            accelerator=accelerator,
            episode_policy_model=policy_model,
            tokenizer=tokenizer,
            eval_runner=eval_runner,
            memory_system=memory_system,
            args=args,
            max_eval_examples=args.max_eval_examples,
            rollout_workers=rollout_workers,
        )

        if accelerator.is_main_process:
            accelerator.print(f"[Eval] Epoch {epoch+1} inference avg reward (eval set): {eval_avg_reward:.3f}")
            accelerator.print(f"[Eval] Epoch {epoch+1} phase1 completion (eval set): {eval_phase1:.3f}")
            accelerator.print(f"[Eval] Epoch {epoch+1} phase2 completion (eval set): {eval_phase2:.3f}")

            eval_reward_curve.append(eval_avg_reward)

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
                _log_to_wandb_if_main(accelerator, epoch_combined, global_step, "train+eval_epoch")

            if eval_avg_reward > best_eval_reward:
                best_eval_reward = eval_avg_reward
                accelerator.print(
                    f"New best *eval* avg reward {best_eval_reward:.3f} at epoch {epoch+1}. Saving selector."
                )
                try:
                    unwrapped_ep = accelerator.unwrap_model(policy_model)
                    safe_save_pretrained(unwrapped_ep, args.episode_selector_dir)
                except Exception as e:
                    accelerator.print(f"Failed to save episode selector: {e}")

        global_step += 1
        accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        epochs = list(range(1, len(epoch_loss_curve) + 1))

        plt.figure()
        plt.plot(epochs, epoch_loss_curve, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Episode PPO Loss")
        plt.title("Episode Selector PPO Loss per Epoch")
        plt.grid(True, linestyle="--", alpha=0.3)
        loss_path = os.path.join(args.output_dir, "loss_curve.png")
        plt.savefig(loss_path, bbox_inches="tight")
        plt.close()

        plt.figure()
        if len(train_reward_curve) == len(epochs):
            plt.plot(epochs, train_reward_curve, marker="o", label="train")
        if len(eval_reward_curve) == len(epochs):
            plt.plot(epochs, eval_reward_curve, marker="o", linestyle="--", label="eval")
        plt.xlabel("Epoch")
        plt.ylabel("Average Episode Reward")
        plt.title("Average Episode Reward per Epoch (Train vs Eval)")
        plt.grid(True, linestyle="--", alpha=0.3)
        if train_reward_curve or eval_reward_curve:
            plt.legend()
        reward_path = os.path.join(args.output_dir, "reward_curve.png")
        plt.savefig(reward_path, bbox_inches="tight")
        plt.close()

        accelerator.print(f"Saved curves to {loss_path} and {reward_path}")

        accelerator.print("\n" + "=" * 60 + "\nTraining Complete!\n" + "=" * 60)
        accelerator.print(f"Best eval avg reward: {best_eval_reward:.3f}")
        accelerator.print(f"Best episode selector (by eval reward) at {args.episode_selector_dir}")

    if episode_memory_queue is not None and episode_memory_writer_thread is not None:
        episode_memory_queue.put(None)
        episode_memory_writer_thread.join(timeout=30.0)

    accelerator.wait_for_everyone()
    if accelerator.process_index == 0 and ray.is_initialized():
        ray.shutdown()

    accelerator.print("--- Training Finished ---")


if __name__ == "__main__":
    main()

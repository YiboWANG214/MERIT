# experiments/ppo_step_memory_trainer_text_completion_ray.py
"""
Step-only memory PPO trainer with text-completion API.

Derived from ppo_dual_memory_trainer_text_completion_ray.py, keeping ONLY
the step-level memory selector, step PPO (StepSelectorMicroTrainer), and
PRM scoring.  All episode-level selector logic is removed.

The step selector is served via a background GPU thread that handles
requests from Ray rollout workers.  Step transitions are collected in a
StepTransitionBuffer and consumed by StepSelectorMicroTrainer on the main
training thread.
"""

import sys
import os
import argparse
import random
import re
import time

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
from src.memory.step_memory_reward_utils import LocalPRMScorer
from experiments.eval_react_bird_interact_text_completion_ppo_dual_ray import ExperimentWrapper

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
    StepSelectorRequestQueue,
    RayRolloutWorker as _BaseRayRolloutWorker,
    IndexDataset,
    collate_indices,
    get_base_causal_lm,
    run_ppo_environment_step,
    compute_ppo_loss,
    load_or_init_selector,
    compute_token_level_logprobs_batched,
    run_step_selector_action_batched,
    safe_save_pretrained,
)


def make_exp_runner(args, *, disable_logging=False, rate_limit_callback=None, rate_limiter_handle=None, prm_scorer=None):
    return ExperimentWrapper(
        args=args,
        external_memory_system=None,
        disable_logging=disable_logging,
        rate_limit_callback=rate_limit_callback,
        rate_limiter_handle=rate_limiter_handle,
        prm_scorer=prm_scorer,
    )


_BaseRolloutWorkerPlain = (
    _BaseRayRolloutWorker.__ray_metadata__.modified_class.__ray_actor_class__
)


def compute_episode_reward(results_dict):
    """Compute shaped episode reward (same as dual trainer)."""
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
    """Text-completion variant with step selector queue (step-only, no episode selector)."""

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

            prm_pairs = []
            prm_request_ranges = []
            for (request_id, req), step_result in zip(batch, step_results):
                ids = step_result[0]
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

    # Memory args (kept for ExperimentWrapper compatibility; step-only mode
    # does NOT save/retrieve/update episode-level memories itself)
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

    # Process Reward Model (PRM) selection
    parser.add_argument(
        "--prm",
        type=str,
        default="API",
        choices=["API", "PRM"],
        help=(
            "Step-wise memory reward source. "
            "'API' uses the existing LLM-as-Judge via Azure OpenAI (default). "
            "'PRM' loads a trained local process reward model from --prm_model_path."
        ),
    )
    parser.add_argument(
        "--prm_model_path",
        type=str,
        default=None,
        help="Path to the trained PRM model checkpoint (HuggingFace format).",
    )
    parser.add_argument(
        "--prm_tokenizer",
        type=str,
        default=None,
        help="Optional: HuggingFace model name/path for PRM tokenizer.",
    )

    parser.add_argument("--warmup_timeout_s", type=int, default=0)

    # Step selector dir + freeze flag (no episode selector in step-only mode)
    parser.add_argument("--step_selector_dir", type=str, default=None)
    parser.add_argument(
        "--step_selector_batch_size",
        type=int,
        default=8,
        help="Max requests to process per StepSelectorService batch.",
    )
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
# StepSelectorMicroTrainer (copied from dual trainer)
# =============================================================================

class StepSelectorMicroTrainer:
    def __init__(self, step_policy_model, step_ref_model, step_optimizer, tokenizer, args, step_batch_size: int = 64):
        self.step_policy_model = step_policy_model
        self.step_ref_model = step_ref_model
        self.step_optimizer = step_optimizer
        self.tokenizer = tokenizer
        self.args = args
        self.beta = float(args.init_kl_coef)
        self.step_batch_size = step_batch_size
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
# Evaluation helper (step-level selector only, no episode memory)
# =============================================================================
def evaluate_inference_reward(
    accelerator,
    step_policy_model,
    tokenizer,
    eval_runner,
    args,
    max_eval_examples: Optional[int] = None,
    rollout_workers: Optional[List[Any]] = None,
    log_writer=None,
) -> Tuple[float, float, float]:
    """
    Run pure inference on eval_runner.env using the step selector.
    No episode-level memory is used; demos are empty.

    Returns: avg_reward, avg_phase1_completion_rate, avg_phase2_completion_rate
    """
    was_training_step = step_policy_model.training
    step_policy_model.eval()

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
        for idx in my_indices:
            for _ in range(rollouts_per_example):
                tasks.append({
                    "idx": int(idx),
                    "max_turns": max_turns,
                    "demos": "",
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
            for rollout_id in range(rollouts_per_example):
                action_string = "baseline"
                candidate_map = {}
                with torch.no_grad():
                    ep_reward, results_dict, *_ = run_ppo_environment_step(
                        pbar=None,
                        is_main_process=accelerator.is_main_process,
                        exp_runner=eval_runner,
                        idx=idx,
                        action_string=action_string,
                        candidate_map=candidate_map,
                        policy_model=step_policy_model,
                        tokenizer=tokenizer,
                        device=accelerator.device,
                        step_update_fn=None,
                        global_step=0,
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

    local_metrics = torch.tensor(
        [local_reward_sum, local_phase1_count, local_phase2_count, local_total_count],
        dtype=torch.float32,
        device=accelerator.device,
    )
    global_metrics = accelerator.reduce(local_metrics, reduction="sum")
    g_sum_rew = float(global_metrics[0].item())
    g_p1 = float(global_metrics[1].item())
    g_p2 = float(global_metrics[2].item())
    g_count = float(global_metrics[3].item())

    if g_count <= 0:
        g_count = 1.0

    avg_reward = g_sum_rew / g_count
    avg_phase1 = g_p1 / g_count
    avg_phase2 = g_p2 / g_count

    if accelerator.is_main_process:
        accelerator.print(
            f"[Eval] Processed {int(g_count)} eval episodes. "
            f"avg_reward={avg_reward:.3f}, "
            f"phase1={avg_phase1:.3f}, phase2={avg_phase2:.3f}"
        )

    if was_training_step:
        step_policy_model.train()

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

    rate_limiter = None
    limiter_name = f"global_rate_limiter_{run_id}"

    rank_idx = accelerator.process_index
    world_size = accelerator.num_processes

    step_selector_queue_actor = None
    step_selector_queue_name = f"step_selector_queue_{run_id}_rank{rank_idx}"

    step_buffer_actor = None
    step_buffer_name = f"step_transition_buffer_{run_id}_rank{rank_idx}"

    step_selector_stop_event = None
    step_selector_service_thread = None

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
                    f"[Ray] Created GlobalRateLimiter actor: {limiter_name} (init_rpm={init_rpm}, max_rpm={max_rpm})"
                )
            except Exception:
                rate_limiter = ray.get_actor(limiter_name)
                accelerator.print(f"[Ray] Reusing existing GlobalRateLimiter actor: {limiter_name}")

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

    if args.step_selector_dir is None:
        args.step_selector_dir = os.path.join(args.output_dir, "step_selector")

    if accelerator.log_with is not None:
        try:
            if accelerator.is_main_process:
                cfg = dict(vars(args))
                cfg["run_id"] = run_id
                accelerator.init_trackers(
                    project_name="ppo_step_memory_trainer",
                    config=cfg,
                    init_kwargs={
                        "wandb": {
                            "name": f"ppo_{run_id}",
                            "group": f"ppo_{run_id}",
                            "tags": ["ppo", "ray", "step_only", "text_completion"],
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

    accelerator.print(f"--- Starting Step-Only PPO with Ray (Process {accelerator.process_index}) ---\n{args}\n")

    # ──────────────────────────────────────────────────────────────────────────
    # PRM scorer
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
                step_selector_queue_name=step_selector_queue_name,
                step_buffer_name=step_buffer_name,
            )
            rollout_workers.append(w)

        # Give each Ray worker a unique process_rank so their step-memory
        # shard files don't collide with each other or with GPU ranks [0..world_size).
        base_proc_rank = world_size + base_worker_id
        ray.get([
            w.configure.remote(
                process_rank=base_proc_rank + local_idx,
            )
            for local_idx, w in enumerate(rollout_workers)
        ])

        accelerator.print(
            f"[Ray] Rank {rank_idx} created {len(rollout_workers)} rollout workers "
            f"(process_ranks {base_proc_rank}..{base_proc_rank + len(rollout_workers) - 1}), "
            f"queue: {step_selector_queue_name}."
        )
    else:
        accelerator.print("[Ray] No rollout workers created (ray not initialized or rollout_parallelism=0).")

    # ──────────────────────────────────────────────────────────────────────────
    # PURE INFERENCE MODE (step selector only)
    # ──────────────────────────────────────────────────────────────────────────
    if args.inference_only:
        accelerator.print("[PARITY] PURE INFERENCE mode: step selector only.")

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

        # --- Step selector (same as training: load_or_init_selector) ---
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
        accelerator.print(f"[PARITY] Step selector loaded from {args.step_selector_dir}")

        # --- Build eval runner using eval_data_path / eval_db_host (matching training eval) ---
        eval_args = copy.deepcopy(args)
        eval_args.data_path = args.eval_data_path or args.data_path
        eval_args.db_host = args.eval_db_host or args.db_host

        base_no_ext, _ext = os.path.splitext(args.memory_file)
        _ext = _ext or ".jsonl"
        _p_match = re.search(r'_p\d+$', base_no_ext)
        if _p_match:
            base_no_ext = base_no_ext[:_p_match.start()]
        infer_memfile = f"{base_no_ext}_inference{_ext}"
        eval_args.memory_file = infer_memfile
        accelerator.print(f"[PARITY] Inference memory file (writes): {infer_memfile}")

        eval_runner = make_exp_runner(eval_args, rate_limiter_handle=rate_limiter, prm_scorer=prm_scorer)
        eval_runner.env.set_db_name_mapper(
            lambda base: safe_pg_db_name(base, f"{run_id}_eval_rank{accelerator.process_index}")
        )

        # --- Configure Ray workers with inference memory file ---
        if ray.is_initialized() and rollout_workers:
            workers_per_rank = max(1, (args.rollout_parallelism + world_size - 1) // world_size)
            base_worker_id = rank_idx * workers_per_rank
            base_proc_rank = world_size + base_worker_id
            ray.get([
                w.configure.remote(
                    memory_file=infer_memfile,
                    process_rank=base_proc_rank + local_idx,
                )
                for local_idx, w in enumerate(rollout_workers)
            ])
            accelerator.print(f"[PARITY] Configured {len(rollout_workers)} Ray workers with inference memory: {infer_memfile}")

        # --- Optional: start step-selector service for Ray workers ---
        step_selector_stop_event = None
        step_selector_service_thread = None
        if ray.is_initialized() and rollout_workers:
            import threading

            gpu_lock = threading.Lock()
            step_selector_stop_event = threading.Event()
            step_selector_service_thread = threading.Thread(
                target=_step_selector_service_loop,
                args=(
                    step_selector_queue_name,
                    step_policy_model,
                    tokenizer,
                    accelerator.device,
                    step_selector_stop_event,
                ),
                kwargs={
                    "gpu_lock": gpu_lock,
                    "prm_scorer": prm_scorer,
                    "batch_size": getattr(args, "step_selector_batch_size", 8),
                },
                daemon=True,
            )
            step_selector_service_thread.start()
            accelerator.print(
                f"[PARITY] StepSelectorService started on rank {rank_idx} "
                f"(queue={step_selector_queue_name})."
            )

        max_eval = args.max_eval_examples if args.max_eval_examples is not None else (
            min(args.debug_num, len(eval_runner.env.data_loader))
            if args.debug_num is not None
            else None
        )

        accelerator.print(
            f"[PARITY] Running eval on {eval_args.data_path} "
            f"(db_host={eval_args.db_host}, max_examples={max_eval})"
        )

        infer_log_writer = getattr(eval_runner, "log_writer", None)

        avg_reward, avg_phase1, avg_phase2 = evaluate_inference_reward(
            accelerator=accelerator,
            step_policy_model=step_policy_model,
            tokenizer=tokenizer,
            eval_runner=eval_runner,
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

        if step_selector_stop_event is not None:
            step_selector_stop_event.set()
        if step_selector_service_thread is not None:
            step_selector_service_thread.join(timeout=10)

        accelerator.wait_for_everyone()
        if accelerator.process_index == 0 and ray.is_initialized():
            ray.shutdown()

        accelerator.print("[PARITY] Inference run complete.")
        return

    # ──────────────────────────────────────────────────────────────────────────
    # PPO TRAINING LOOP (step-level selector only)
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

    # --- Step selector (the ONLY RL-trained selector) ---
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

    # --- Optimizer (skip if frozen) ---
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
        os.makedirs(args.step_selector_dir, exist_ok=True)

    exp_runner = make_exp_runner(args, rate_limiter_handle=rate_limiter, prm_scorer=prm_scorer)
    exp_runner.env.set_db_name_mapper(
        lambda base: safe_pg_db_name(base, f"{run_id}_rank{accelerator.process_index}")
    )

    total_available = len(exp_runner.env.data_loader)
    total_use = min(args.debug_num, total_available) if args.debug_num is not None else total_available

    accelerator.print(f"[Process {accelerator.process_index}] Random seeds set to {seed}")

    eval_template_args = copy.deepcopy(args)
    eval_template_args.data_path = args.eval_data_path or args.data_path
    eval_template_args.db_host = args.eval_db_host or args.db_host

    dataset = IndexDataset(total_len=total_use, offset=0)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_indices,
        num_workers=0,
        pin_memory=False
    )

    dataloader = accelerator.prepare(dataloader)

    # Step selector models stay *unwrapped*; just move to device
    step_policy_model.to(accelerator.device)
    step_ref_model.to(accelerator.device)

    # Start background service thread on EVERY rank
    gpu_lock = None
    if ray.is_initialized():
        import threading

        gpu_lock = threading.Lock()

        step_selector_stop_event = threading.Event()
        step_selector_service_thread = threading.Thread(
            target=_step_selector_service_loop,
            args=(
                step_selector_queue_name,
                step_policy_model,
                tokenizer,
                accelerator.device,
                step_selector_stop_event,
            ),
            kwargs={
                "gpu_lock": gpu_lock,
                "prm_scorer": prm_scorer,
                "batch_size": getattr(args, "step_selector_batch_size", 8),
            },
            daemon=True,
        )
        step_selector_service_thread.start()
        accelerator.print(
            f"[StepSelectorService] Rank {rank_idx}: Started background service loop "
            f"(queue={step_selector_queue_name})."
        )

    global_step = 0
    pending_eval_metrics = None

    epoch_loss_curve: List[float] = []
    train_reward_curve: List[float] = []
    eval_reward_curve: List[float] = []
    best_eval_reward: float = -1e9

    def _sum_across_ranks(val: int) -> int:
        t = torch.tensor([int(val)], device=accelerator.device, dtype=torch.long)
        gathered = accelerator.gather(t)
        if accelerator.is_main_process:
            return int(gathered.sum().item())
        return int(t.item())

    for epoch in range(args.epochs):
        eval_args = copy.deepcopy(eval_template_args)
        eval_runner = ExperimentWrapper(
            args=eval_args,
            external_memory_system=None,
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

        step_losses_this_epoch: List[float] = []

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}") if accelerator.is_main_process else dataloader
        batch_count = 0

        for batch_indices in pbar:
            # No episode-level memory; demos are empty
            rollout_index_of: List[Tuple[int, int]] = []

            for idx in batch_indices:
                for rollout_id in range(max(1, args.rollouts_per_example)):
                    rollout_index_of.append((idx, rollout_id))

            # ENV: run all episodes via Ray workers (step selector runs in background service loop)
            B = len(rollout_index_of)
            rewards: List[Optional[float]] = [None] * B

            is_main_proc = accelerator.is_main_process

            ray_futures = []
            ray_task_meta = []

            if rollout_workers:
                num_workers = len(rollout_workers)
                for i in range(B):
                    idx, rollout_id = rollout_index_of[i]

                    task = {
                        "idx": int(idx),
                        "max_turns": int(exp_runner.args.max_turns),
                        "demos": "",
                    }
                    w = rollout_workers[i % num_workers]
                    ray_futures.append(w.run_episode.remote(task))
                    ray_task_meta.append((i, idx, rollout_id))

            if ray_futures:
                future_to_meta = dict(zip(ray_futures, ray_task_meta))
                remaining_futures = list(ray_futures)
                while remaining_futures:
                    done, remaining_futures = ray.wait(remaining_futures, num_returns=1, timeout=10.0)
                    for ref in done:
                        i, idx, rollout_id = future_to_meta[ref]
                        ep_reward, results_dict, err = ray.get(ref)

                        if err is not None and is_main_proc and hasattr(pbar, "write"):
                            pbar.write(f"[RayWorker] Error for idx={idx}, rollout={rollout_id}: {err}")

                        rewards[i] = float(ep_reward)
                        epoch_rewards.append(float(ep_reward))

                        if results_dict is not None:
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

            for i in range(B):
                if rewards[i] is None:
                    rewards[i] = -0.5

            rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=accelerator.device)

            # --- Step-selector PPO: consume transitions from Ray buffer ---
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
                        step_losses_this_epoch.append(float(step_stats.get("ppo/loss/total", 0.0)))

            # Synchronize all ranks
            accelerator.wait_for_everyone()

            # Log metrics
            if accelerator.is_main_process and accelerator.log_with:
                combined = {}
                combined["episode/raw_reward_mean"] = float(rewards_tensor.mean().detach().cpu())
                combined["step/transitions_consumed"] = step_transitions_consumed
                combined["step/buffer_size"] = len(step_trainer.buffer) if step_trainer is not None else 0
                combined["step/ppo_ran"] = 1.0 if step_ppo_ran else 0.0
                if step_stats_prefixed is not None:
                    combined.update(step_stats_prefixed)
                if pending_eval_metrics is not None:
                    combined.update(pending_eval_metrics)
                    pending_eval_metrics = None
                _log_to_wandb_if_main(accelerator, combined, global_step, "step")

            global_step += 1

            # Optional mid-epoch eval
            if args.eval_every_steps is not None and args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0:
                eval_avg_reward, eval_phase1, eval_phase2 = evaluate_inference_reward(
                    accelerator=accelerator,
                    step_policy_model=step_policy_model,
                    tokenizer=tokenizer,
                    eval_runner=eval_runner,
                    args=args,
                    max_eval_examples=args.max_eval_examples,
                    rollout_workers=rollout_workers,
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
                    if eval_avg_reward > best_eval_reward:
                        best_eval_reward = eval_avg_reward
                        accelerator.print(
                            f"New best *eval* avg reward {best_eval_reward:.3f} at step {global_step}. Saving step selector."
                        )
                        try:
                            safe_save_pretrained(accelerator.unwrap_model(step_policy_model), args.step_selector_dir)
                        except Exception as e:
                            accelerator.print(f"Failed to save best step selector: {e}")
                accelerator.wait_for_everyone()

            accelerator.wait_for_everyone()
            average_model_across_ranks(step_policy_model, accelerator)

            batch_count += 1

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
            accelerator.print(f"Average number of turns per example: {avg_turns:.2f}")
            accelerator.print(f"Token breakdown: {tb_sums}\n")

            avg_reward = sum(epoch_rewards) / max(1, len(epoch_rewards))
            accelerator.print(f"--- Epoch {epoch+1} Summary ---")
            accelerator.print(f"Average Episode Reward (raw / training): {avg_reward:.3f}")

            train_reward_curve.append(avg_reward)
            epoch_loss_curve.append(
                float(np.mean(step_losses_this_epoch)) if step_losses_this_epoch else float("nan")
            )

        # End-of-epoch eval
        eval_avg_reward, eval_phase1, eval_phase2 = evaluate_inference_reward(
            accelerator=accelerator,
            step_policy_model=step_policy_model,
            tokenizer=tokenizer,
            eval_runner=eval_runner,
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
                    "train/epoch_step_ppo_loss": float(np.mean(step_losses_this_epoch)) if step_losses_this_epoch else float("nan"),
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
                    f"New best *eval* avg reward {best_eval_reward:.3f} at epoch {epoch+1}. Saving step selector."
                )
                if accelerator.is_main_process:
                    try:
                        unwrapped_step = accelerator.unwrap_model(step_policy_model)
                        safe_save_pretrained(unwrapped_step, args.step_selector_dir)
                    except Exception as e:
                        accelerator.print(f"Failed to save step selector: {e}")

        accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        epochs = list(range(1, len(epoch_loss_curve) + 1))

        plt.figure()
        plt.plot(epochs, epoch_loss_curve, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Step PPO Loss")
        plt.title("Step Selector PPO Loss per Epoch")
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
        accelerator.print(f"Best step selector (by eval reward) at {args.step_selector_dir}")

    if step_selector_stop_event is not None:
        step_selector_stop_event.set()
        if step_selector_service_thread is not None:
            step_selector_service_thread.join(timeout=5.0)

    accelerator.wait_for_everyone()
    if accelerator.process_index == 0:
        if ray.is_initialized():
            ray.shutdown()

    accelerator.print("--- Training Finished ---")


if __name__ == "__main__":
    main()

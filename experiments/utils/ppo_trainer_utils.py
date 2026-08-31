# experiments/utils/ppo_trainer_utils.py
import os
import re
import time
import random
import argparse
from typing import Dict, Tuple, Optional, List, Any, Callable, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ray

from accelerate import Accelerator
from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
from trl import AutoModelForCausalLMWithValueHead

from src.utils.pg_naming import safe_pg_db_name
from src.envs.bird_interact_env.token_counter import token_counter

# These imports are used by Ray rollout workers + env stepping helper
from experiments.eval_react_bird_interact_text_completion_ppo_dual_ray import (
    ExperimentWrapper
)
from src.common.eval_react_utils import BudgetTracker
from src.memory.episode_memory_ppo_ray import EpisodeMemory


# =============================================================================
# Helper: Mini-Batch Index Generator
# =============================================================================
def get_minibatch_indices(total_size: int, minibatch_size: int, shuffle: bool = True):
    """Yields indices for mini-batch updates to save GPU memory."""
    indices = np.arange(total_size)
    if shuffle:
        np.random.shuffle(indices)
    for i in range(0, total_size, minibatch_size):
        yield indices[i: i + minibatch_size]


# =============================================================================
# DB ISOLATION HELPER (Global)
# =============================================================================
def apply_psycopg2_isolation(identity_tag: str, run_id: str):
    """
    Monkey-patches psycopg2.connect to enforce schema isolation.

    Args:
        identity_tag (str): A unique tag for this process (e.g., 'worker_0', 'rank_1')
                            to ensure its schema doesn't collide with others.
        run_id (str): The global run ID.
    """
    import psycopg2
    original_connect = psycopg2.connect

    safe_run_id = re.sub(r"[^a-zA-Z0-9]", "", run_id)
    isolation_schema = f"iso_{safe_run_id}_{identity_tag}"

    def isolated_connect(*args, **kwargs):
        conn = original_connect(*args, **kwargs)
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {isolation_schema};")
            cur.execute(f"SET search_path TO {isolation_schema}, public;")

        def no_op_commit():
            pass

        conn.commit = no_op_commit
        return conn

    psycopg2.connect = isolated_connect


# =============================================================================
# RAY ACTORS FOR EFFICIENCY
# =============================================================================

@ray.remote(max_concurrency=32)
class GlobalRateLimiter:
    """
    Adaptive global rate limiter (AIMD) shared across Ray actors.

    - acquire() returns seconds to wait (pacing + global cooldown)
    - report_success() slowly increases rpm after stable success
    - report_rate_limit(retry_after_s) sets cooldown and reduces rpm

    max_concurrency=32 to prevent worker call queueing.
    Internal state is guarded by a threading.Lock.
    """

    def __init__(self, init_rpm: float = 60.0, min_rpm: float = 5.0, max_rpm: float = 600.0):
        import threading
        self._lock = threading.Lock()
        self.rpm = float(init_rpm)
        self.min_rpm = float(min_rpm)
        self.max_rpm = float(max_rpm)

        self.next_allowed = 0.0
        self.cooldown_until = 0.0

        self.success_streak = 0

        self._last_429_ts = 0.0

    def _ai_step(self) -> float:
        return max(2.0, self.rpm * 0.05)

    def _interval(self) -> float:
        return 60.0 / max(self.rpm, 1e-6)

    def acquire(self) -> float:
        with self._lock:
            now = time.time()
            earliest = max(self.cooldown_until, self.next_allowed, now)
            wait = earliest - now
            self.next_allowed = earliest + self._interval()
            return wait

    def report_success(self) -> float:
        with self._lock:
            self.success_streak += 1
            if self.success_streak >= 10:
                self.rpm = min(self.max_rpm, self.rpm + self._ai_step())
                self.success_streak = 0
            return self.rpm

    def report_rate_limit(self, retry_after_s: float) -> float:
        with self._lock:
            now = time.time()
            retry_after_s = float(max(1.0, retry_after_s))
            self.cooldown_until = max(self.cooldown_until, now + retry_after_s)

            # Deduplicate: only halve RPM once per cooldown window.
            # Multiple workers hitting 429 from the same burst should not
            # each halve RPM — that collapses it to min_rpm in one round.
            if now - self._last_429_ts > 2.0:
                self.rpm = max(self.min_rpm, self.rpm * 0.5)
                self._last_429_ts = now

            self.success_streak = 0
            remaining = max(0.0, self.cooldown_until - time.time())
            return float(remaining)

    def get_state(self) -> dict:
        with self._lock:
            return {
                "rpm": self.rpm,
                "min_rpm": self.min_rpm,
                "max_rpm": self.max_rpm,
                "cooldown_remaining_s": max(0.0, self.cooldown_until - time.time()),
                "next_allowed_in_s": max(0.0, self.next_allowed - time.time()),
            }


@ray.remote(max_concurrency=64)
class StepSelectorRequestQueue:
    """
    Request/response queue for the step selector.

    - enqueue(req: dict) -> int request_id
    - pop_batch(batch_size: int) -> List[(request_id, req_dict)]
    - set_response(request_id: int, resp: dict) -> bool
    - get_response(request_id: int) -> Optional[dict]

    Uses max_concurrency=64 so worker get_response polls don't starve
    the service loop's pop_batch calls.  All internal state is guarded
    by a threading.Lock because Ray async actors may serve concurrent
    requests on different threads.
    """

    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self._next_id = 0
        self._pending_ids = []  # FIFO list of request ids waiting to be served
        self._requests = {}     # request_id -> req dict
        self._responses = {}    # request_id -> resp dict

    def enqueue(self, req: dict) -> int:
        with self._lock:
            rid = self._next_id
            self._next_id += 1
            self._requests[rid] = req
            self._pending_ids.append(rid)
            return rid

    def pop_batch(self, batch_size: int):
        with self._lock:
            batch_size = max(1, int(batch_size))
            if not self._pending_ids:
                return []
            ids = self._pending_ids[:batch_size]
            self._pending_ids = self._pending_ids[batch_size:]
            out = []
            for rid in ids:
                req = self._requests.get(rid)
                if req is not None:
                    out.append((rid, req))
            return out

    def set_response(self, request_id: int, resp: dict) -> bool:
        with self._lock:
            if request_id not in self._requests:
                return False
            self._responses[request_id] = resp
            return True

    def get_response(self, request_id: int):
        """
        Return response if ready, else None.
        If a response is returned, the request/response are removed
        to avoid unbounded growth.
        """
        with self._lock:
            resp = self._responses.pop(request_id, None)
            if resp is not None:
                self._requests.pop(request_id, None)
            return resp


# Used for dual RL only
@ray.remote(max_concurrency=1)
class RayRolloutWorker:
    """
    Persistent rollout worker.
    DB isolation strategy: single per-worker scratch DB name + env db_name_mapper.
    """

    def __init__(
        self,
        worker_id: int,
        args_dict: dict,
        run_id: str,
        rate_limiter_handle,
        step_selector_queue_name: str = None,
        step_buffer_name: str = None,
    ):
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"

        self.worker_id = int(worker_id)
        self.run_id = str(run_id)
        self._rate_limiter = rate_limiter_handle

        # names of shared actors
        self._step_queue_name = step_selector_queue_name
        self._step_queue = None

        self._step_buffer_name = step_buffer_name
        self._step_buffer = None

        # local per-episode step rollout buffer (like on GPU)
        self._step_rollout_buffer = []

        time.sleep(random.uniform(0.1, 2.0))

        self.args = argparse.Namespace(**args_dict)
        self.args.resume = False
        self.args.use_memory = True

        self.worker_db_name = safe_pg_db_name("t2sql_workerdb", f"{self.run_id}_w{self.worker_id}")

        self.exp_runner = None
        self._ephemeral_step_memory=False

    def ping(self):
        return self.worker_id

    def _ensure_initialized(self):
        if self.exp_runner is not None:
            return

        def _ray_rate_limit_callback():
            wait_time = ray.get(self._rate_limiter.acquire.remote())
            if wait_time > 0:
                time.sleep(wait_time)

        # PRM scoring is done on-GPU in StepSelectorService; workers get judged_reward
        # in the step selector response. When PRM=API, fallback uses _judge_with_api.
        self.exp_runner = ExperimentWrapper(
            args=self.args,
            external_memory_system=None,
            disable_logging=True,
            rate_limit_callback=_ray_rate_limit_callback,
            rate_limiter_handle=self._rate_limiter,
            prm_scorer=None,
        )

        self.exp_runner.env.set_db_name_mapper(lambda _base: self.worker_db_name)

        # Attach to shared step-selector request queue
        if self._step_queue_name and (self._step_queue is None):
            try:
                self._step_queue = ray.get_actor(self._step_queue_name)
            except Exception as e:
                print(
                    f"[RayRolloutWorker {self.worker_id}] "
                    f"Warning: could not get StepSelectorRequestQueue '{self._step_queue_name}': {e}"
                )
                self._step_queue = None

        # Attach to shared step-transition buffer
        if self._step_buffer_name and (self._step_buffer is None):
            try:
                self._step_buffer = ray.get_actor(self._step_buffer_name)
            except Exception as e:
                print(
                    f"[RayRolloutWorker {self.worker_id}] "
                    f"Warning: could not get step buffer actor '{self._step_buffer_name}': {e}"
                )
                self._step_buffer = None

    def configure(
        self,
        *,
        data_path: str = None,
        db_host: str = None,
        memory_file: str = None,
        process_rank: int = None,
        use_memory: bool = None,
        ephemeral_step_memory: bool = None,
    ):
        """
        Batch-update worker configuration in a single RPC round-trip.
        Only fields that are not None are updated.  Forces exp_runner
        re-init only if at least one field changed.
        """
        changed = False
        if data_path is not None and self.args.data_path != str(data_path):
            self.args.data_path = str(data_path)
            changed = True
        if db_host is not None and self.args.db_host != str(db_host):
            self.args.db_host = str(db_host)
            changed = True
        if memory_file is not None and self.args.memory_file != memory_file:
            self.args.memory_file = memory_file
            changed = True
        if process_rank is not None and getattr(self.args, "process_rank", None) != int(process_rank):
            self.args.process_rank = int(process_rank)
            changed = True
        if use_memory is not None and self.args.use_memory != use_memory:
            self.args.use_memory = use_memory
            changed = True
        if ephemeral_step_memory is not None:
            self._ephemeral_step_memory = bool(ephemeral_step_memory)
        if changed:
            self.exp_runner = None
        return True

    def set_memory_config(self, memory_file: str, process_rank: int, use_memory: bool = True):
        """
        Configure this worker to use the same episodic/step memory layout as the GPU ranks.

        - memory_file: epoch-specific base path (e.g. '.../episode_mem_epoch1.jsonl')
        - process_rank: unique integer for this worker (no collision with GPU ranks)
        - use_memory: whether to enable memory in ExperimentWrapper
        """
        return self.configure(memory_file=memory_file, process_rank=process_rank, use_memory=use_memory)

    def set_data_path(self, data_path: str):
        """
        Switch this worker to use a different dataset (e.g. eval set).
        Next run_episode will reinitialize exp_runner with the new path.
        """
        return self.configure(data_path=data_path)

    def set_db_host(self, db_host: str):
        """
        Switch this worker to use a different DB host (e.g. eval full DB).
        Next run_episode will reinitialize exp_runner with the new host.
        """
        return self.configure(db_host=db_host)

    def run_episode(self, task: dict):
        idx = int(task.get("idx", -1))
        max_turns = int(task.get("max_turns", getattr(self.args, "max_turns", 15)))
        demos = task.get("demos", None)

        try:
            self._ensure_initialized()

            token_counter.reset()
            self.exp_runner.budget_tracker = BudgetTracker(
                env_interact_budget=self.args.env_interact_budget,
                submit_budget=self.args.submit_budget,
                user_patience_budget=self.args.user_patience_budget
            )
            self.exp_runner.current_encode_decode_info = {}

            # clear any stale transitions from previous episode
            self._step_rollout_buffer = []
            _completed_transitions = []

            def _remote_step_selector_fn(prompt_text, cand_map, state_blob=None):
                """
                Called by ExperimentWrapper to choose step memories.

                It:
                  - enqueues a request to the StepSelectorRequestQueue (including
                    state_blob and cand_map so the GPU can run step selector + PRM
                    in one round-trip),
                  - waits for a response,
                  - stores the returned transition locally,
                  - returns (selected_ids, judged_reward) to the env.

                NOTE: This function runs on CPU in the Ray worker; the actual
                LLM policy and PRM run on GPU inside the trainer process.
                """
                if self._step_queue is None or not cand_map:
                    return [], None

                _step_k = getattr(self.args, "step_k_select", 5)
                max_ids = min(_step_k, len(cand_map))
                req = {
                    "prompt_text": prompt_text,
                    "max_ids": max_ids,
                }
                if state_blob is not None:
                    req["state_blob"] = state_blob
                if cand_map is not None:
                    # Ensure serializable: keys may be int, values are dicts
                    req["cand_map"] = {int(k) if isinstance(k, (str, float)) else k: v for k, v in cand_map.items()}

                try:
                    request_id = ray.get(self._step_queue.enqueue.remote(req))
                except Exception as e:
                    print(f"[RayRolloutWorker {self.worker_id}] Step selector enqueue failed: {e}")
                    return [], None

                start = time.time()
                raw_timeout = getattr(self.args, "rollout_timeout_s", 0) or 0
                timeout_s = raw_timeout if raw_timeout > 0 else 600
                poll_interval = 0.005

                while True:
                    try:
                        resp = ray.get(self._step_queue.get_response.remote(request_id))
                    except Exception as e:
                        print(f"[RayRolloutWorker {self.worker_id}] Step selector get_response failed: {e}")
                        return [], None

                    if resp is not None:
                        break

                    elapsed = time.time() - start
                    if timeout_s > 0 and elapsed > timeout_s:
                        print(
                            f"[RayRolloutWorker {self.worker_id}] "
                            f"Step selector timeout after {elapsed:.1f}s (request_id={request_id})"
                        )
                        return [], None

                    time.sleep(poll_interval)

                if not isinstance(resp, dict):
                    return [], None

                ids = resp.get("indices") or []
                q = resp.get("q") or []
                q_mask = resp.get("q_mask") or []
                r = resp.get("r") or []
                raw_lp = resp.get("old_log_prob", [])
                if isinstance(raw_lp, list):
                    old_lp = [float(v) for v in raw_lp]
                else:
                    old_lp = [float(raw_lp)]
                judged_reward = resp.get("judged_reward")

                filtered_ids = []
                seen = set()
                for v in ids:
                    try:
                        iv = int(v)
                    except Exception:
                        continue
                    if iv in cand_map and iv not in seen:
                        seen.add(iv)
                        filtered_ids.append(iv)

                if not filtered_ids:
                    return [], judged_reward

                self._step_rollout_buffer.append(
                    {
                        "q": q,
                        "q_mask": q_mask,
                        "r": r,
                        "old_log_prob": old_lp,
                        "old_value": resp.get("old_value"),
                    }
                )

                # Small jitter to reduce API call bursts; the rate limiter
                # already serializes calls, so large jitter is unnecessary.
                time.sleep(random.uniform(0.0, 0.05))

                return filtered_ids, judged_reward

            def _remote_step_post_update_fn(step_record: dict):
                """
                Called by ExperimentWrapper after a step is judged.
                Pop the matching transition and accumulate it locally;
                all transitions are batch-pushed at episode end.
                """
                if not self._step_buffer or not self._step_rollout_buffer:
                    return

                data = self._step_rollout_buffer.pop(0)

                judged_reward = float(
                    step_record.get(
                        "judged_reward",
                        step_record.get("immediate_reward", 0.0),
                    )
                )

                transition = {
                    "q": data["q"],
                    "q_mask": data["q_mask"],
                    "r": data["r"],
                    "old_log_prob": data["old_log_prob"],
                    "reward": judged_reward,
                    "old_value": data.get("old_value"),
                }
                _completed_transitions.append(transition)

            results_dict = self.exp_runner.run_single_episode(
                idx=idx,
                max_rounds=max_turns,
                ppo_selected_memories=demos,
                step_selector_fn=_remote_step_selector_fn,
                step_post_update_fn=_remote_step_post_update_fn,
                ephemeral_step_memory=self._ephemeral_step_memory,
            )

            if _completed_transitions and self._step_buffer:
                self._step_buffer.push_batch.remote(_completed_transitions)

            if isinstance(results_dict, dict) and results_dict.get("phase2_completed", False):
                reward = 1.0
            elif isinstance(results_dict, dict) and results_dict.get("phase1_completed", False):
                reward = 0.7
            else:
                ih = results_dict.get("interaction_history", []) if isinstance(results_dict, dict) else []
                total_actions = len(ih)
                valid_actions = sum(1 for h in ih if h.get("valid_action", False))
                reward = valid_actions / (2.0 * total_actions) if total_actions > 0 else 0.0

            return float(reward), results_dict, None

        except BaseException as e:
            try:
                import traceback
                err = "".join(traceback.format_exception_only(type(e), e)).strip()
            except Exception:
                err = repr(e)
            return -1.0, None, err

    def cleanup(self):
        if self.exp_runner is not None and hasattr(self.exp_runner, "env"):
            env = self.exp_runner.env
            if hasattr(env, "_close_existing_connections"):
                env._close_existing_connections()
            if hasattr(env, "set_db_name_mapper"):
                env.set_db_name_mapper(None)

        from psycopg2 import sql
        from src.config.db_config import DEFAULT_USER, DEFAULT_PASSWORD
        import psycopg2

        conn = psycopg2.connect(
            dbname="postgres",
            host=self.args.db_host,
            port=self.args.db_port,
            user=DEFAULT_USER,
            password=DEFAULT_PASSWORD,
        )
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname=%s AND pid<>pg_backend_pid()",
                (self.worker_db_name,)
            )
            cur.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(self.worker_db_name)))
        conn.close()

        return True




# =============================================================================
# Dataset wrapper for indices
# =============================================================================

class IndexDataset(torch.utils.data.Dataset):
    """Yields contiguous dataset indices [offset, offset+length)."""

    def __init__(self, total_len: int, offset: int = 0):
        self.offset = int(offset)
        self.length = max(0, int(total_len) - self.offset)

    def __len__(self):
        return self.length

    def __getitem__(self, i: int) -> int:
        return int(self.offset + i)


def collate_indices(batch: List[int]) -> List[int]:
    return batch


# =============================================================================
# Utilities: unwrap & resolve base causal LM for generate/forward
# =============================================================================

def _unwrap_accelerate(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def get_base_causal_lm(model: nn.Module) -> nn.Module:
    m = _unwrap_accelerate(model)
    for attr in ("pretrained_model", "model", "base_model", "transformer"):
        if hasattr(m, attr):
            base = getattr(m, attr)
            if base is not None:
                return base
    if hasattr(m, "generate") and hasattr(m, "forward"):
        return m
    raise RuntimeError("Could not resolve base causal LM for generation/forward from provided model.")


def _memory_selector_generation_config(base_model: nn.Module, tokenizer, max_new_tokens: int = 30):
    """
    Greedy decode for episode/step memory selector models.

    For greedy decoding (do_sample=False), Transformers ignores temperature/top_p/top_k
    and warns if we set them. Build minimal config with only fields that matter for greedy.
    """
    from transformers import GenerationConfig

    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        base_gc = getattr(base_model, "generation_config", None)
        if base_gc is not None:
            eos_id = getattr(base_gc, "eos_token_id", None)

    # For greedy decoding, only set do_sample=False and generation length.
    # Do NOT set temperature/top_p/top_k (they're ignored and trigger warnings).
    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
    )


# =============================================================================
# Helpers: token/logprob/value computations
# =============================================================================

def _build_full_seq(
    query_tensor: torch.Tensor,
    query_mask: torch.Tensor,
    response_tensor: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    query_tensor = query_tensor.to(device)
    query_mask = query_mask.to(device)
    response_tensor = response_tensor.to(device)

    full_seq = torch.cat([query_tensor, response_tensor], dim=0).unsqueeze(0)
    response_mask = torch.ones_like(response_tensor, device=device)
    full_mask = torch.cat([query_mask, response_mask], dim=0).unsqueeze(0)

    Q = query_tensor.size(0)
    R = response_tensor.size(0)

    resp_start = max(0, Q - 1)
    resp_stop = resp_start + R
    return full_seq, full_mask, resp_start, resp_stop


@torch.no_grad()
def compute_seq_logprob_sum(
    model: nn.Module,
    query_tensor: torch.Tensor,
    query_mask: torch.Tensor,
    response_tensor: torch.Tensor,
    device: torch.device,
    return_entropy: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    model = _unwrap_accelerate(model)
    full_seq, full_mask, resp_start, resp_stop = _build_full_seq(
        query_tensor, query_mask, response_tensor, device
    )
    outputs = model(input_ids=full_seq, attention_mask=full_mask, output_hidden_states=False, return_dict=True)

    logits = getattr(outputs, "logits", None)
    if logits is None:
        if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
            logits = outputs[0]
        else:
            raise RuntimeError("Unable to extract logits from model outputs.")

    logits = logits.float()
    logits_shifted = logits[:, :-1, :]
    labels = full_seq[:, 1:]

    response_logits = logits_shifted[:, resp_start:resp_stop, :]
    response_labels = labels[:, resp_start:resp_stop]

    log_probs = F.log_softmax(response_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, response_labels.unsqueeze(-1)).squeeze(-1)

    resp_len = max(1, response_labels.size(1))
    mean_logprob = token_log_probs.sum(dim=-1).squeeze(0) / resp_len

    entropy = None
    if return_entropy:
        probs = F.softmax(response_logits, dim=-1)
        entropy = (-(probs * log_probs).sum(dim=-1)).mean().squeeze()

    return mean_logprob, entropy


def forward_policy_for_response(
    policy_model: nn.Module,
    query_tensor: torch.Tensor,
    query_mask: torch.Tensor,
    response_tensor: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    base_lm = get_base_causal_lm(policy_model)
    full_seq, full_mask, resp_start, resp_stop = _build_full_seq(
        query_tensor, query_mask, response_tensor, device
    )

    outputs = base_lm(
        input_ids=full_seq,
        attention_mask=full_mask,
        output_hidden_states=True,
        return_dict=True,
    )

    logits = getattr(outputs, "logits", None)
    hidden_states = getattr(outputs, "hidden_states", None)
    if logits is None:
        if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
            logits = outputs[0]
        else:
            raise RuntimeError("Unable to extract logits from base LM outputs.")
    if hidden_states is None:
        raise RuntimeError("Base LM did not return hidden_states; cannot compute value head.")

    logits = logits.float()
    logits_shifted = logits[:, :-1, :]
    labels = full_seq[:, 1:]

    response_logits = logits_shifted[:, resp_start:resp_stop, :]
    response_labels = labels[:, resp_start:resp_stop]

    log_probs = F.log_softmax(response_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, index=response_labels.unsqueeze(-1)).squeeze(-1)
    resp_len = max(1, response_labels.size(1))
    new_mean_logprob = token_log_probs.sum(dim=-1).squeeze(0) / resp_len

    probs = F.softmax(response_logits, dim=-1)
    entropy = (-(probs * log_probs).sum(dim=-1)).mean().squeeze()

    core = _unwrap_accelerate(policy_model)
    if not hasattr(core, "v_head"):
        raise RuntimeError("Policy model has no value head (v_head).")
    last_hidden = hidden_states[-1]
    values_seq = core.v_head(last_hidden.detach()).squeeze(-1)
    value = values_seq[0, resp_start:resp_stop].mean()

    return new_mean_logprob, entropy, value


def forward_policy_for_response_batched(
    policy_model: nn.Module,
    query_tensors: List[torch.Tensor],
    query_masks: List[torch.Tensor],
    response_tensors: List[torch.Tensor],
    device: torch.device,
    pad_token_id: int = 0,
    chunk_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Batched version of forward_policy_for_response.

    Processes samples in padded chunks for GPU efficiency instead of
    one-at-a-time forward passes.  Requires output_hidden_states for
    the value head.

    Returns:
        new_log_probs: [B]  mean per-token log-prob per response
        entropies:     [B]  mean entropy per response
        values:        [B]  mean value-head output per response
    """
    B = len(query_tensors)
    if B == 0:
        empty = torch.empty((0,), device=device, dtype=torch.float32)
        return empty, empty, empty

    base_lm = get_base_causal_lm(policy_model)
    core = _unwrap_accelerate(policy_model)
    if not hasattr(core, "v_head"):
        raise RuntimeError("Policy model has no value head (v_head).")

    concat_ids = []
    resp_ranges = []
    for q, qm, r in zip(query_tensors, query_masks, response_tensors):
        q = q.to(device)
        r = r.to(device)
        seq = torch.cat([q, r], dim=0)
        concat_ids.append(seq)
        Q = q.size(0)
        R = r.size(0)
        resp_ranges.append((max(0, Q - 1), max(0, Q - 1) + R))

    lengths = [s.size(0) for s in concat_ids]
    max_len = max(lengths)

    input_ids = torch.full((B, max_len), fill_value=pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, seq in enumerate(concat_ids):
        L = seq.size(0)
        input_ids[i, :L] = seq
        attention_mask[i, :L] = 1

    all_lps = []
    all_ents = []
    all_vals = []

    for c in range(0, B, chunk_size):
        c_end = min(c + chunk_size, B)
        c_ids = input_ids[c:c_end]
        c_mask = attention_mask[c:c_end]

        outputs = base_lm(
            input_ids=c_ids,
            attention_mask=c_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        logits = getattr(outputs, "logits", None)
        hidden_states = getattr(outputs, "hidden_states", None)
        if logits is None:
            if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
                logits = outputs[0]
            else:
                raise RuntimeError("Unable to extract logits from base LM outputs.")
        if hidden_states is None:
            raise RuntimeError("Base LM did not return hidden_states; cannot compute value head.")

        logits = logits.float()
        last_hidden = hidden_states[-1]
        values_seq = core.v_head(last_hidden.detach()).squeeze(-1)

        logits_shifted = logits[:, :-1, :]
        labels = c_ids[:, 1:]

        for j in range(c_end - c):
            idx = c + j
            resp_start, resp_stop = resp_ranges[idx]

            response_logits = logits_shifted[j:j+1, resp_start:resp_stop, :]
            response_labels = labels[j:j+1, resp_start:resp_stop]

            log_probs = F.log_softmax(response_logits, dim=-1)
            token_log_probs = log_probs.gather(-1, response_labels.unsqueeze(-1)).squeeze(-1)
            resp_len = max(1, response_labels.size(1))
            mean_lp = token_log_probs.sum(dim=-1).squeeze(0) / resp_len

            probs = F.softmax(response_logits, dim=-1)
            ent = (-(probs * log_probs).sum(dim=-1)).mean().squeeze()

            val = values_seq[j, resp_start:resp_stop].mean()

            all_lps.append(mean_lp)
            all_ents.append(ent)
            all_vals.append(val)

    return torch.stack(all_lps), torch.stack(all_ents), torch.stack(all_vals)


# =============================================================================
# Token-level helpers (verl-aligned)
# =============================================================================

def _masked_mean(tensor: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Mean over positions where mask == 1."""
    mask_f = mask.float()
    return (tensor * mask_f).sum(dim=dim) / mask_f.sum(dim=dim).clamp(min=1.0)


def _masked_whiten(
    tensor: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Whiten (zero-mean, unit-var) over all positions where mask == 1.

    Uses Bessel-corrected (unbiased) variance to match verl's masked_whiten /
    masked_var(unbiased=True).
    """
    mask_f = mask.float()
    n = mask_f.sum()
    mean = (tensor * mask_f).sum() / n.clamp(min=1.0)
    var = ((tensor - mean) ** 2 * mask_f).sum() / n.clamp(min=1.0)
    if n > 1:
        var = var * n / (n - 1)
    return (tensor - mean) / (var.sqrt() + eps)


def compute_gae_advantage(
    token_level_rewards: torch.Tensor,
    values: torch.Tensor,
    response_mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute GAE advantages and returns at the token level.
    Matches verl's compute_gae_advantage_return.

    Args:
        token_level_rewards: (bs, response_length)
        values:              (bs, response_length) — value predictions (detached)
        response_mask:       (bs, response_length) — 1 for valid tokens, 0 for padding
        gamma:               discount factor
        lam:                 GAE lambda

    Returns:
        advantages: (bs, response_length)  whitened, masked
        returns:    (bs, response_length)  advantages + values
    """
    with torch.no_grad():
        gen_len = token_level_rewards.shape[-1]
        nextvalues = 0
        lastgaelam = 0
        advantages_reversed = []

        for t in reversed(range(gen_len)):
            delta = token_level_rewards[:, t] + gamma * nextvalues - values[:, t]
            lastgaelam_ = delta + gamma * lam * lastgaelam

            nextvalues = values[:, t] * response_mask[:, t] + (1 - response_mask[:, t]) * nextvalues
            lastgaelam = lastgaelam_ * response_mask[:, t] + (1 - response_mask[:, t]) * lastgaelam

            advantages_reversed.append(lastgaelam)

        advantages = torch.stack(advantages_reversed[::-1], dim=1)
        returns = advantages + values
        advantages = _masked_whiten(advantages, response_mask)
    return advantages, returns


def forward_policy_for_response_batched_token_level(
    policy_model: nn.Module,
    query_tensors: List[torch.Tensor],
    query_masks: List[torch.Tensor],
    response_tensors: List[torch.Tensor],
    device: torch.device,
    pad_token_id: int = 0,
    chunk_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Token-level batched forward pass through the policy model.

    Returns padded tensors of shape (B, max_resp_len) plus a mask:
        token_log_probs:  (B, max_resp_len)  per-token log-prob of chosen action
        token_entropies:  (B, max_resp_len)  per-token categorical entropy
        token_values:     (B, max_resp_len)  per-token value head output
        response_mask:    (B, max_resp_len)  1 for real tokens, 0 for padding
    """
    B = len(query_tensors)
    if B == 0:
        empty = torch.empty((0, 0), device=device, dtype=torch.float32)
        return empty, empty, empty, empty

    base_lm = get_base_causal_lm(policy_model)
    core = _unwrap_accelerate(policy_model)
    if not hasattr(core, "v_head"):
        raise RuntimeError("Policy model has no value head (v_head).")

    concat_ids = []
    resp_ranges = []
    resp_lens = []
    for q, qm, r in zip(query_tensors, query_masks, response_tensors):
        q = q.to(device)
        r = r.to(device)
        seq = torch.cat([q, r], dim=0)
        concat_ids.append(seq)
        Q = q.size(0)
        R = r.size(0)
        resp_ranges.append((max(0, Q - 1), max(0, Q - 1) + R))
        resp_lens.append(R)

    max_resp_len = max(resp_lens)
    lengths = [s.size(0) for s in concat_ids]
    max_len = max(lengths)

    input_ids = torch.full((B, max_len), fill_value=pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, seq in enumerate(concat_ids):
        L = seq.size(0)
        input_ids[i, :L] = seq
        attention_mask[i, :L] = 1

    all_token_lps = torch.zeros((B, max_resp_len), device=device, dtype=torch.float32)
    all_token_ents = torch.zeros((B, max_resp_len), device=device, dtype=torch.float32)
    all_token_vals = torch.zeros((B, max_resp_len), device=device, dtype=torch.float32)
    resp_mask = torch.zeros((B, max_resp_len), device=device, dtype=torch.float32)

    for c in range(0, B, chunk_size):
        c_end = min(c + chunk_size, B)
        c_ids = input_ids[c:c_end]
        c_mask = attention_mask[c:c_end]

        outputs = base_lm(
            input_ids=c_ids,
            attention_mask=c_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        logits = getattr(outputs, "logits", None)
        hidden_states = getattr(outputs, "hidden_states", None)
        if logits is None:
            if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
                logits = outputs[0]
            else:
                raise RuntimeError("Unable to extract logits from base LM outputs.")
        if hidden_states is None:
            raise RuntimeError("Base LM did not return hidden_states; cannot compute value head.")

        logits = logits.float()
        last_hidden = hidden_states[-1]
        values_seq = core.v_head(last_hidden.detach()).squeeze(-1)

        logits_shifted = logits[:, :-1, :]
        labels = c_ids[:, 1:]

        for j in range(c_end - c):
            idx = c + j
            resp_start, resp_stop = resp_ranges[idx]
            R = resp_lens[idx]

            response_logits = logits_shifted[j, resp_start:resp_stop, :]  # (R, V)
            response_labels = labels[j, resp_start:resp_stop]              # (R,)

            log_p = F.log_softmax(response_logits, dim=-1)
            tok_lp = log_p.gather(-1, response_labels.unsqueeze(-1)).squeeze(-1)  # (R,)

            probs = F.softmax(response_logits, dim=-1)
            tok_ent = -(probs * log_p).sum(dim=-1)  # (R,)

            tok_val = values_seq[j, resp_start:resp_stop]  # (R,)

            all_token_lps[idx, :R] = tok_lp
            all_token_ents[idx, :R] = tok_ent
            all_token_vals[idx, :R] = tok_val
            resp_mask[idx, :R] = 1.0

    return all_token_lps, all_token_ents, all_token_vals, resp_mask


@torch.no_grad()
def compute_token_level_logprobs_batched(
    model: nn.Module,
    query_tensors: List[torch.Tensor],
    query_masks: List[torch.Tensor],
    response_tensors: List[torch.Tensor],
    device: torch.device,
    pad_token_id: int = 0,
    chunk_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute token-level log-probs for each response token, padded to max_resp_len.

    Returns:
        token_log_probs:  (B, max_resp_len)  per-token log-prob
        response_mask:    (B, max_resp_len)  1 for real tokens, 0 for padding
    """
    B = len(query_tensors)
    if B == 0:
        empty = torch.empty((0, 0), device=device, dtype=torch.float32)
        return empty, empty

    concat_ids = []
    resp_ranges = []
    resp_lens = []
    for q, qm, r in zip(query_tensors, query_masks, response_tensors):
        q = q.to(device)
        r = r.to(device)
        seq = torch.cat([q, r], dim=0)
        concat_ids.append(seq)
        Q = q.size(0)
        R = r.size(0)
        resp_ranges.append((max(0, Q - 1), max(0, Q - 1) + R))
        resp_lens.append(R)

    max_resp_len = max(resp_lens)
    lengths = [s.size(0) for s in concat_ids]
    max_len = max(lengths)

    input_ids = torch.full((B, max_len), fill_value=pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, seq in enumerate(concat_ids):
        L = seq.size(0)
        input_ids[i, :L] = seq
        attention_mask[i, :L] = 1

    all_token_lps = torch.zeros((B, max_resp_len), device=device, dtype=torch.float32)
    resp_mask = torch.zeros((B, max_resp_len), device=device, dtype=torch.float32)

    for c in range(0, B, chunk_size):
        c_end = min(c + chunk_size, B)
        c_ids = input_ids[c:c_end]
        c_mask = attention_mask[c:c_end]

        outputs = model(input_ids=c_ids, attention_mask=c_mask, output_hidden_states=False, return_dict=True)
        logits = getattr(outputs, "logits", None)
        if logits is None:
            if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
                logits = outputs[0]
            else:
                raise RuntimeError("Unable to extract logits from model outputs.")

        logits = logits.float()
        logits_shifted = logits[:, :-1, :]
        labels = c_ids[:, 1:]

        for j in range(c_end - c):
            idx = c + j
            resp_start, resp_stop = resp_ranges[idx]
            R = resp_lens[idx]

            response_logits = logits_shifted[j, resp_start:resp_stop, :]
            response_labels = labels[j, resp_start:resp_stop]

            log_p = F.log_softmax(response_logits, dim=-1)
            tok_lp = log_p.gather(-1, response_labels.unsqueeze(-1)).squeeze(-1)

            all_token_lps[idx, :R] = tok_lp
            resp_mask[idx, :R] = 1.0

    return all_token_lps, resp_mask


# =============================================================================
# Environment helpers
# =============================================================================

def run_ppo_environment_step(
    pbar: Any,
    is_main_process: bool,
    exp_runner: "ExperimentWrapper",
    idx: int,
    action_string: Optional[str],
    candidate_map: Dict[int, EpisodeMemory],
    policy_model: Optional[nn.Module] = None,
    tokenizer: Any = None,
    device: Optional[torch.device] = None,
    step_update_fn: Optional[
        Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, int],
            None,
        ]
    ] = None,
    global_step: int = 0,
    ephemeral_step_memory: bool = False,
) -> Tuple[
    float,
    Optional[Dict[str, Any]],
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    List[float],
]:
    """
    Runs ONE episode and (optionally) performs per-step PPO updates for the step-wise selector.

    Args:
        pbar: tqdm progress bar (or None).
        is_main_process: whether this rank is the main process.
        exp_runner: ExperimentWrapper instance.
        idx: dataset index to run.
        action_string: episode-level selection string (from episode selector).
        candidate_map: mapping from int -> EpisodeMemory for episode selector.
        policy_model: step-wise selector model (with value head), used only for inference
                      inside step_selector_callback.
        tokenizer: tokenizer used by the step-wise selector.
        device: torch.device for the step-wise selector model.
        step_update_fn: optional callback called AFTER each judged step.
                        Signature:
                          (q_tensor_cpu, q_mask_cpu, r_tensor_cpu, old_log_prob_cpu,
                           judged_reward: float, global_step: int) -> None
        global_step: global training step counter (for logging if you want).

    Returns:
        final_ep_reward: float
        results_dict: episode result dict from ExperimentWrapper
        empty lists for step-level tensors (kept for API compatibility)
    """
    step_rollout_buffer: List[Dict[str, Any]] = []
    step_idx_for_update: int = 0

    try:
        # Reset counters & budgets for this episode
        token_counter.reset()
        exp_runner.budget_tracker = BudgetTracker(
            env_interact_budget=exp_runner.args.env_interact_budget,
            submit_budget=exp_runner.args.submit_budget,
            user_patience_budget=exp_runner.args.user_patience_budget,
        )
        exp_runner.current_encode_decode_info = {}

        # ------------------------------------------------------------------
        # 1) Episode-level memory selection parsing (unchanged)
        # ------------------------------------------------------------------
        if action_string:
            numbers_in_string = re.findall(r"\b(\d+)\b", action_string)
            selected_indices = [int(n) for n in numbers_in_string]
        else:
            selected_indices = []

        selected_memories = [candidate_map[i] for i in selected_indices if i in candidate_map]
        ppo_memory_selection = selected_memories if selected_memories else None

        if is_main_process and hasattr(pbar, "write"):
            if not selected_memories:
                pbar.write("# No Episode memories selected.")
            else:
                pbar.write(f"# Episode Selected: {selected_indices}")

        # ------------------------------------------------------------------
        # 2) Step-wise selector callback (inference-time only)
        # ------------------------------------------------------------------
        def step_selector_callback(
            prompt_text: str, cand_map: Dict[int, EpisodeMemory]
        ) -> List[int]:
            """
            Called by ExperimentWrapper before each step to choose step memories.

            Uses the shared helper run_step_selector_action() to:
              - run the step selector policy on GPU,
              - compute old log-prob,
              - store (q, mask, r, old_log_prob) into step_rollout_buffer,
              - return selected indices for the env to use.
            """
            if policy_model is None or tokenizer is None or device is None:
                return []
            if not cand_map:
                return []

            _step_k = getattr(exp_runner.args, "step_k_select", 5)
            max_ids = min(_step_k, len(cand_map))
            result = run_step_selector_action(
                policy_model=policy_model,
                tokenizer=tokenizer,
                prompt_text=prompt_text,
                device=device,
                max_ids=max_ids,
            )
            ids, q_cpu, q_mask_cpu, r_cpu, old_lp = result[0], result[1], result[2], result[3], result[4]
            old_value = result[5] if len(result) > 5 else None
            if not ids:
                return []

            # Filter ids by available candidates, keeping order & uniqueness
            filtered = []
            seen = set()
            for v in ids:
                try:
                    iv = int(v)
                except Exception:
                    continue
                if iv in cand_map and iv not in seen:
                    seen.add(iv)
                    filtered.append(iv)

            if not filtered:
                return []

            # Store CPU copies for later per-step update (old_value for value loss clipping)
            entry = {
                "query": q_cpu,
                "mask": q_mask_cpu,
                "response": r_cpu,
                "old_log_prob": torch.tensor(old_lp, dtype=torch.float32),
            }
            if old_value is not None:
                entry["old_value"] = old_value
            step_rollout_buffer.append(entry)

            return filtered

        # ------------------------------------------------------------------
        # 3) Per-step post-update hook: match step_records to rollout entries
        # ------------------------------------------------------------------
        def step_post_update_fn(step_record: Dict[str, Any]) -> None:
            """
            Called by ExperimentWrapper AFTER a step is judged (immediate / judged reward known).

            We:
            - Find the corresponding rollout entry from step_rollout_buffer.
            - Extract judged_reward.
            - Call step_update_fn(...) if provided.
            """
            nonlocal step_idx_for_update

            if step_update_fn is None:
                return

            if step_idx_for_update >= len(step_rollout_buffer):
                # No matching rollout entry; nothing to update.
                return

            data = step_rollout_buffer[step_idx_for_update]
            step_idx_for_update += 1

            judged_reward = float(
                step_record.get(
                    "judged_reward",
                    step_record.get("immediate_reward", 0.0),
                )
            )

            # Call the user-provided updater (usually a small PPO micro-trainer)
            old_value = data.get("old_value")
            step_update_fn(
                data["query"],
                data["mask"],
                data["response"],
                data["old_log_prob"],
                judged_reward,
                global_step,
                old_value=old_value,
            )

        # ------------------------------------------------------------------
        # 4) Run the episode with callbacks injected
        # ------------------------------------------------------------------
        results_dict = exp_runner.run_single_episode(
            idx=idx,
            max_rounds=exp_runner.args.max_turns,
            ppo_selected_memories=ppo_memory_selection,
            step_selector_fn=step_selector_callback,
            step_post_update_fn=step_post_update_fn,
            ephemeral_step_memory=ephemeral_step_memory,
        )

        # ------------------------------------------------------------------
        # 5) Compute episode-level reward (for episode selector)
        # ------------------------------------------------------------------
        if isinstance(results_dict, dict) and results_dict.get("phase2_completed", False):
            final_ep_reward = 1.0
        elif isinstance(results_dict, dict) and results_dict.get("phase1_completed", False):
            final_ep_reward = 0.7
        else:
            ih = results_dict.get("interaction_history", []) if isinstance(results_dict, dict) else []
            total_actions = len(ih)
            valid_actions = sum(1 for h in ih if h.get("valid_action", False))
            final_ep_reward = valid_actions / (2.0 * total_actions) if total_actions > 0 else 0.0

        if is_main_process and hasattr(pbar, "write"):
            pbar.write(f"Ep Reward: {final_ep_reward}")

        # Per-step PPO has already been applied via step_update_fn.
        # We return empty lists for step-level tensors for API compatibility.
        return final_ep_reward, results_dict, [], [], [], [], []

    except BaseException as e:
        if is_main_process and hasattr(pbar, "write"):
            pbar.write(f"❌ Error in episode {idx}: {e!r}")
        return -1.0, None, [], [], [], [], []


def run_step_selector_action(
    policy_model: nn.Module,
    tokenizer,
    prompt_text: str,
    device: torch.device,
    max_ids: int = 5,
) -> Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor, List[float], float]:
    """
    Run the step-selector policy on a single prompt.

    Returns:
        indices:     list[int]        parsed ids from model output
        q_tensor:    LongTensor        query tokens (CPU)
        q_mask:      LongTensor        attention mask (CPU)
        r_tensor:    LongTensor        response tokens (CPU)
        old_lp:      list[float]       token-level log-probs (one per response token)
        old_value:   float             value head output at collection time
    """
    if policy_model is None or tokenizer is None:
        return [], torch.empty(0), torch.empty(0), torch.empty(0), [], 0.0

    max_ids = max(1, int(max_ids))

    was_training = policy_model.training
    policy_model.eval()

    messages = [
        {
            "role": "system",
            "content": "You are a memory selection assistant. You only output comma-separated numbers.",
        },
        {"role": "user", "content": prompt_text},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    with torch.no_grad():
        unwrapped = _unwrap_accelerate(policy_model)
        base_gen_model = get_base_causal_lm(unwrapped)
        gen_cfg = _memory_selector_generation_config(base_gen_model, tokenizer, max_new_tokens=30)
        generated_ids = base_gen_model.generate(**model_inputs, generation_config=gen_cfg)

    input_len = model_inputs.input_ids.shape[1]
    output_ids = generated_ids[0][input_len:]
    raw = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

    nums = re.findall(r"\b\d+\b", raw)
    if not nums:
        if was_training:
            policy_model.train()
        return [], torch.empty(0), torch.empty(0), torch.empty(0), [], 0.0

    nums = nums[:max_ids]
    indices: List[int] = []
    for n in nums:
        try:
            indices.append(int(n))
        except Exception:
            continue

    if not indices:
        if was_training:
            policy_model.train()
        return [], torch.empty(0), torch.empty(0), torch.empty(0), [], 0.0

    sanitized = ", ".join(nums)
    resp_tokens = tokenizer(
        sanitized,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.to(device)

    q_tensor = model_inputs.input_ids.squeeze(0)
    q_mask = model_inputs.attention_mask.squeeze(0)
    r_tensor = resp_tokens.squeeze(0)

    _pad_id = getattr(tokenizer, "pad_token_id", 0) or 0

    with torch.no_grad():
        token_lps, _ = compute_token_level_logprobs_batched(
            get_base_causal_lm(_unwrap_accelerate(policy_model)),
            [q_tensor], [q_mask], [r_tensor],
            device=device, pad_token_id=_pad_id, chunk_size=1,
        )
        _, _, token_vals, _ = forward_policy_for_response_batched_token_level(
            policy_model, [q_tensor], [q_mask], [r_tensor],
            device=device, pad_token_id=_pad_id, chunk_size=1,
        )
        old_lp_list = token_lps[0].cpu().tolist()
        value_mean = float(token_vals[0].mean().cpu().item())

    if was_training:
        policy_model.train()

    return (
        indices,
        q_tensor.detach().cpu(),
        q_mask.detach().cpu(),
        r_tensor.detach().cpu(),
        old_lp_list,
        value_mean,
    )


def run_step_selector_action_batched(
    policy_model: nn.Module,
    tokenizer,
    prompt_texts: List[str],
    max_ids_per_request: Optional[List[int]] = None,
    device: torch.device = None,
) -> List[Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor, List[float], float]]:
    """
    Run the step-selector policy on a batch of prompts in one GPU forward.

    Returns a list of (indices, q_tensor_cpu, q_mask_cpu, r_tensor_cpu, old_lp_list, old_value)
    where old_lp_list is a list[float] of token-level log-probs.
    """
    if not prompt_texts or policy_model is None or tokenizer is None:
        return []

    B = len(prompt_texts)
    max_ids_list = max_ids_per_request if max_ids_per_request is not None else [5] * B
    if len(max_ids_list) != B:
        max_ids_list = [5] * B

    was_training = policy_model.training
    policy_model.eval()
    pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0

    input_ids_list = []
    for prompt_text in prompt_texts:
        messages = [
            {"role": "system", "content": "You are a memory selection assistant. You only output comma-separated numbers."},
            {"role": "user", "content": prompt_text},
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(device)
        input_ids_list.append(model_inputs.input_ids.squeeze(0))

    max_len = max(ids.size(0) for ids in input_ids_list)
    padded = torch.full((B, max_len), fill_value=pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, ids in enumerate(input_ids_list):
        L = ids.size(0)
        padded[i, -L:] = ids.to(device)
        attention_mask[i, -L:] = 1

    with torch.no_grad():
        unwrapped = _unwrap_accelerate(policy_model)
        base_gen_model = get_base_causal_lm(unwrapped)
        gen_cfg = _memory_selector_generation_config(base_gen_model, tokenizer, max_new_tokens=30)
        generated_ids = base_gen_model.generate(
            input_ids=padded,
            attention_mask=attention_mask,
            generation_config=gen_cfg,
        )

    results = []
    query_tensors_for_lp = []
    query_masks_for_lp = []
    response_tensors_for_lp = []
    lp_result_indices = []

    for i in range(B):
        output_ids = generated_ids[i][max_len:]
        raw = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        nums = re.findall(r"\b\d+\b", raw)
        max_ids = max(1, int(max_ids_list[i]))
        if not nums:
            results.append(([], torch.empty(0), torch.empty(0), torch.empty(0), [], 0.0))
            continue
        nums = nums[:max_ids]
        indices = []
        for n in nums:
            try:
                indices.append(int(n))
            except Exception:
                continue
        if not indices:
            results.append(([], torch.empty(0), torch.empty(0), torch.empty(0), [], 0.0))
            continue

        sanitized = ", ".join(nums)
        resp_tokens = tokenizer(
            sanitized,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids.to(device)
        q_tensor = input_ids_list[i].to(device)
        q_mask = torch.ones_like(q_tensor, device=device)
        r_tensor = resp_tokens.squeeze(0)
        query_tensors_for_lp.append(q_tensor)
        query_masks_for_lp.append(q_mask)
        response_tensors_for_lp.append(r_tensor)
        lp_result_indices.append(i)
        results.append((indices, q_tensor, q_mask, r_tensor, None, None))

    if query_tensors_for_lp:
        with torch.no_grad():
            base_for_lp = get_base_causal_lm(unwrapped)
            token_lps_batched, _ = compute_token_level_logprobs_batched(
                base_for_lp,
                query_tensors_for_lp,
                query_masks_for_lp,
                response_tensors_for_lp,
                device,
                pad_token_id,
                chunk_size=4,
            )
            _, _, token_vals_batched, resp_mask_batched = \
                forward_policy_for_response_batched_token_level(
                    policy_model,
                    query_tensors_for_lp,
                    query_masks_for_lp,
                    response_tensors_for_lp,
                    device,
                    pad_token_id=pad_token_id,
                    chunk_size=4,
                )

        lp_idx = 0
        for i in range(B):
            r = results[i]
            if r[4] is None:
                resp_len = int(resp_mask_batched[lp_idx].sum().item())
                old_lp_list = token_lps_batched[lp_idx, :resp_len].cpu().tolist()
                val_mean = float(token_vals_batched[lp_idx, :resp_len].mean().cpu().item()) if resp_len > 0 else 0.0
                lp_idx += 1
                indices_r, q_t, q_m, r_t, _, _ = r
                results[i] = (
                    indices_r,
                    q_t.detach().cpu(),
                    q_m.detach().cpu(),
                    r_t.detach().cpu(),
                    old_lp_list,
                    val_mean,
                )
            else:
                indices_r, q_t, q_m, r_t, old_lp, _ = r
                results[i] = (
                    indices_r,
                    q_t.detach().cpu() if hasattr(q_t, "detach") else q_t,
                    q_m.detach().cpu() if hasattr(q_m, "detach") else q_m,
                    r_t.detach().cpu() if hasattr(r_t, "detach") else r_t,
                    old_lp if old_lp is not None else [],
                    0.0,
                )

    if was_training:
        policy_model.train()

    return results


def generate_memory_selection_response(
    pbar: Any,
    is_main_process: bool,
    model: nn.Module,
    tokenizer,
    query_text: str,
    device: torch.device,
    candidate_map: Dict[int, EpisodeMemory],
) -> torch.Tensor:
    messages = [
        {"role": "system", "content": "You are a memory selection assistant. You only output comma-separated numbers."},
        {"role": "user", "content": query_text},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    try:
        with torch.no_grad():
            base_gen_model = get_base_causal_lm(model)
            gen_cfg = _memory_selector_generation_config(base_gen_model, tokenizer, max_new_tokens=30)
            generated_ids = base_gen_model.generate(**model_inputs, generation_config=gen_cfg)

        input_length = model_inputs.input_ids.shape[1]
        output_ids = generated_ids[0][input_length:].tolist()
        response_text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

        # if is_main_process and hasattr(pbar, "write"):
        #     pbar.write(f"Response is {response_text}")

        numbers = re.findall(r"\b\d+\b", response_text)
        if len(numbers) >= 1:
            validated_text = ", ".join(numbers[:5])
            validated_tokens = tokenizer(validated_text, return_tensors="pt", add_special_tokens=False)
            return validated_tokens.input_ids.squeeze(0).to(device)

        if is_main_process and hasattr(pbar, "write"):
            pbar.write("⚠️  Invalid format")

    except Exception as e:
        if is_main_process and hasattr(pbar, "write"):
            pbar.write(f"⚠️  Failed: {e}")

    if is_main_process and hasattr(pbar, "write"):
        pbar.write("🔧 Using random fallback")
    fallback_tokens = tokenizer("1", return_tensors="pt", add_special_tokens=False)
    return fallback_tokens.input_ids.squeeze(0).to(device)


def generate_memory_selection_response_batched(
    pbar: Any,
    is_main_process: bool,
    model: nn.Module,
    tokenizer,
    queries_text: List[str],
    device: torch.device,
    candidate_maps: List[Dict[int, "EpisodeMemory"]],
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Batched version of generate_memory_selection_response.

    Returns (response_tensors, query_tensors, query_masks) for all queries
    in a single batched forward pass, avoiding sequential generate() calls.
    """
    sys_msg = "You are a memory selection assistant. You only output comma-separated numbers."
    all_texts = []
    for query_text in queries_text:
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": query_text},
        ]
        all_texts.append(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )

    base_gen_model = get_base_causal_lm(model)
    fallback_ids = tokenizer("1", return_tensors="pt", add_special_tokens=False).input_ids.squeeze(0).to(device)

    response_tensors: List[torch.Tensor] = []
    query_tensors: List[torch.Tensor] = []
    query_masks: List[torch.Tensor] = []

    n_invalid = 0
    try:
        with torch.no_grad():
            batch_inputs = tokenizer(
                all_texts, return_tensors="pt", padding=True, truncation=False,
            ).to(device)
            input_lengths = (batch_inputs.attention_mask).sum(dim=1).tolist()

            gen_cfg = _memory_selector_generation_config(base_gen_model, tokenizer, max_new_tokens=30)
            generated_ids = base_gen_model.generate(**batch_inputs, generation_config=gen_cfg)

        for i in range(len(queries_text)):
            inp_len = int(input_lengths[i])
            output_ids = generated_ids[i][inp_len:].tolist()
            response_text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

            numbers = re.findall(r"\b\d+\b", response_text)
            if len(numbers) >= 1:
                validated_text = ", ".join(numbers[:5])
                validated_tokens = tokenizer(validated_text, return_tensors="pt", add_special_tokens=False)
                response_tensors.append(validated_tokens.input_ids.squeeze(0).to(device))
            else:
                n_invalid += 1
                response_tensors.append(fallback_ids.clone())

            single_input = tokenizer([all_texts[i]], return_tensors="pt").to(device)
            query_tensors.append(single_input.input_ids.squeeze(0))
            query_masks.append(single_input.attention_mask.squeeze(0))

    except Exception as e:
        if is_main_process and pbar is not None and hasattr(pbar, "write"):
            pbar.write(f"⚠️  Batched generation failed ({e}), falling back to sequential")
        response_tensors = []
        query_tensors = []
        query_masks = []
        for query_text, candidate_map in zip(queries_text, candidate_maps):
            resp = generate_memory_selection_response(
                pbar, is_main_process, model, tokenizer, query_text, device, candidate_map,
            )
            response_tensors.append(resp)
            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": query_text},
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            single_input = tokenizer([text], return_tensors="pt").to(device)
            query_tensors.append(single_input.input_ids.squeeze(0))
            query_masks.append(single_input.attention_mask.squeeze(0))
        return response_tensors, query_tensors, query_masks

    if n_invalid > 0 and is_main_process and pbar is not None and hasattr(pbar, "write"):
        pbar.write(f"⚠️  {n_invalid}/{len(queries_text)} invalid format → random fallback")

    return response_tensors, query_tensors, query_masks


# =============================================================================
# PPO loss
# =============================================================================

def compute_ppo_loss(
    policy_model: nn.Module,
    query_tensors: List[torch.Tensor],
    query_masks: List[torch.Tensor],
    response_tensors: List[torch.Tensor],
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    clip_epsilon: float = 0.2,
    clip_epsilon_low: Optional[float] = None,
    clip_epsilon_high: Optional[float] = None,
    clip_ratio_c: float = 3.0,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    kl_coef: float = 0.0,
    advantage_normalize: bool = True,
    entropy_adv_alpha: float = 0.1,
    entropy_adv_kappa: float = 2.0,
    cliprange_value: float = 0.2,
    normalize_rewards: bool = False,
    old_values: Optional[torch.Tensor] = None,
    gamma: float = 1.0,
    lam: float = 0.95,
    *,
    accelerator: Optional[Accelerator] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Token-level PPO loss with GAE, following verl's formulation.

    All internal computation is at the token level (B, response_length) with
    a response_mask.  old_log_probs and ref_log_probs may be either:
      - (B, response_length) token-level tensors (preferred, must come with
        matching response_mask via old_values shape or internal recomputation), or
      - (B,) sequence-level scalars for backward compatibility — they are
        automatically broadcast to per-token form.

    rewards is always (B,) — a single scalar outcome reward per sequence.
    Internally it is placed on the last valid token of each response to form
    token_level_rewards, then GAE is computed over the token sequence.

    Policy loss uses verl's dual-clip PPO.
    Entropy-based advantage shaping is applied at the token level.
    """
    device = next(policy_model.parameters()).device

    cliprange_low = clip_epsilon_low if clip_epsilon_low is not None else clip_epsilon
    cliprange_high = clip_epsilon_high if clip_epsilon_high is not None else clip_epsilon

    rewards = rewards.to(device=device, dtype=torch.float32)

    if normalize_rewards:
        with torch.no_grad():
            r_mean = rewards.mean()
            r_std = rewards.std()
        rewards = (rewards - r_mean) / (torch.clamp(r_std, min=1e-8) + 1e-8)

    _cfg = getattr(_unwrap_accelerate(policy_model), "config", None)
    _pad_id = getattr(_cfg, "pad_token_id", 0) if _cfg is not None else 0
    _pad_id = _pad_id or 0

    # Token-level forward pass
    new_token_lps, token_ents, token_vals, response_mask = \
        forward_policy_for_response_batched_token_level(
            policy_model, query_tensors, query_masks, response_tensors,
            device, pad_token_id=_pad_id, chunk_size=4,
        )
    B, T = new_token_lps.shape

    # Prepare token-level old_log_probs / ref_log_probs
    old_log_probs = old_log_probs.to(device=device, dtype=torch.float32)
    ref_log_probs = ref_log_probs.to(device=device, dtype=torch.float32)

    if old_log_probs.dim() == 1:
        resp_lens = response_mask.sum(dim=-1).clamp(min=1)
        old_log_probs = (old_log_probs / resp_lens).unsqueeze(-1).expand_as(new_token_lps) * response_mask
    else:
        if old_log_probs.shape[-1] != T:
            old_log_probs = old_log_probs[:, :T]
    if ref_log_probs.dim() == 1:
        resp_lens = response_mask.sum(dim=-1).clamp(min=1)
        ref_log_probs = (ref_log_probs / resp_lens).unsqueeze(-1).expand_as(new_token_lps) * response_mask
    else:
        if ref_log_probs.shape[-1] != T:
            ref_log_probs = ref_log_probs[:, :T]

    # Build token-level reward: place scalar outcome reward on last valid token
    token_level_rewards = torch.zeros_like(new_token_lps)
    resp_lens_int = response_mask.sum(dim=-1).long()
    for i in range(B):
        last_tok = max(0, resp_lens_int[i].item() - 1)
        token_level_rewards[i, last_tok] = rewards[i]

    # KL penalty at token level
    kl_per_token = old_log_probs - ref_log_probs
    token_level_rewards = token_level_rewards - kl_coef * kl_per_token.detach()

    # GAE: use old_values (from before PPO epochs) if provided, else current values
    gae_values = old_values.to(device=device, dtype=torch.float32) if old_values is not None else token_vals.detach()
    if gae_values.shape[-1] != T:
        gae_values = gae_values[:, :T]

    advantages, returns = compute_gae_advantage(
        token_level_rewards, gae_values, response_mask,
        gamma=gamma, lam=lam,
    )

    # Token-level entropy-based advantage shaping
    if entropy_adv_alpha > 0.0:
        with torch.no_grad():
            psi = torch.minimum(
                entropy_adv_alpha * token_ents.detach(),
                advantages.abs() / entropy_adv_kappa,
            )
        advantages = advantages + psi * response_mask

    # Policy ratio and dual-clip surrogate (verl formulation)
    negative_approx_kl = (new_token_lps - old_log_probs).clamp(-20.0, 20.0)
    ratio = torch.exp(negative_approx_kl)

    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - cliprange_low, 1.0 + cliprange_high)
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    mask_f = response_mask.float()
    mask_n = mask_f.sum().clamp(min=1.0)

    pg_clipfrac = (torch.gt(pg_losses2, pg_losses1).float() * mask_f).sum() / mask_n

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = (
        (torch.gt(clip_pg_losses1, pg_losses3).float() * (advantages < 0).float() * mask_f).sum() / mask_n
    )

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    policy_loss = (pg_losses * mask_f).sum() / mask_n

    # Value loss: optionally clipped around old_values (verl-style)
    vf_losses1 = (token_vals - returns) ** 2
    if cliprange_value > 0 and gae_values is not None:
        vpredclipped = gae_values + (token_vals - gae_values).clamp(
            -cliprange_value, cliprange_value
        )
        vf_losses2 = (vpredclipped - returns) ** 2
        clipped_vf_losses = torch.max(vf_losses1, vf_losses2)
        vf_clipfrac = ((vf_losses2 > vf_losses1).float() * mask_f).sum() / mask_n
    else:
        clipped_vf_losses = vf_losses1
        vf_clipfrac = torch.tensor(0.0, device=device)
    value_loss = 0.5 * (clipped_vf_losses * mask_f).sum() / mask_n

    # Entropy loss: token-mean
    entropy = (token_ents * mask_f).sum() / mask_n

    total_loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

    # Diagnostics
    approx_kl = (-negative_approx_kl * mask_f).sum() / mask_n
    with torch.no_grad():
        adv_mean_val = float((advantages * mask_f).sum().cpu() / mask_n.cpu())
        adv_centered = advantages - adv_mean_val
        adv_std_val = float(((adv_centered ** 2 * mask_f).sum() / mask_n).sqrt().cpu())

    stats = {
        "ppo/loss/total": float(total_loss.detach().cpu()),
        "ppo/loss/policy": float(policy_loss.detach().cpu()),
        "ppo/loss/value": float(value_loss.detach().cpu()),
        "ppo/loss/value_scaled": float((value_coef * value_loss).detach().cpu()),
        "ppo/loss/entropy_term_scaled": float((-entropy_coef * entropy).detach().cpu()),
        "ppo/policy/entropy": float(entropy.detach().cpu()),
        "ppo/policy/approx_kl_old": float(approx_kl.detach().cpu()),
        "ppo/policy/clip_fraction": float(pg_clipfrac.detach().cpu()),
        "ppo/policy/clip_fraction_lower": float(pg_clipfrac_lower.detach().cpu()),
        "ppo/policy/ratio_mean": float((ratio * mask_f).sum().detach().cpu() / mask_n.cpu()),
        "ppo/values/mean": float((token_vals * mask_f).sum().detach().cpu() / mask_n.cpu()),
        "ppo/values/clip_fraction": float(vf_clipfrac.detach().cpu()),
        "ppo/returns/mean": float((returns * mask_f).sum().detach().cpu() / mask_n.cpu()),
        "ppo/advantages/mean": adv_mean_val,
        "ppo/advantages/std": adv_std_val,
    }

    return total_loss, stats


# =============================================================================
# Selector model loader (LoRA + value head)
# =============================================================================


def _dir_has_any_files(path: str) -> bool:
    try:
        return bool(path) and os.path.isdir(path) and len(os.listdir(path)) > 0
    except Exception:
        return False


def safe_save_pretrained(model, save_dir):
    """mkdir before save_pretrained to avoid torch.save failing on missing dirs.

    TRL's AutoModelForCausalLMWithValueHead.save_pretrained calls
    torch.save(..., <dir>/pytorch_model.bin) before PEFT creates the
    directory. torch.save raises if the parent dir is absent.
    """
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)


def load_or_init_selector(
    *,
    model_name: str,
    bnb_config,
    peft_config,
    selector_dir: Optional[str],
    freeze: bool,
    accelerator: Optional[Accelerator] = None,
):
    """
    Minimal helper to load/init a TRL value-head model + LoRA adapter.

    - If selector_dir exists and has files -> load adapter weights from selector_dir
    - Else -> initialize a fresh adapter from peft_config

    Returns: AutoModelForCausalLMWithValueHead with .pretrained_model wrapped by PEFT.
    """
    if accelerator is not None:
        accelerator.print(f"[Selector] base={model_name} dir={selector_dir} freeze={freeze}")
    else:
        print(f"[Selector] base={model_name} dir={selector_dir} freeze={freeze}")

    # device_map="auto" breaks accelerator.prepare() under multi-process launch
    # (Accelerate: ValueError about training with device_map='auto'). Pin the
    # full quantized model to local device index 0 (each rank usually sees one GPU).
    if freeze:
        if accelerator is not None and accelerator.num_processes > 1:
            device_map_arg: Optional[Union[str, Dict[str, int]]] = {"": 0}
        else:
            device_map_arg = "auto"
    else:
        device_map_arg = None

    base = AutoModelForCausalLMWithValueHead.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map=device_map_arg,
    )

    # prepare for QLoRA training (skip for frozen/inference models —
    # incompatible with device_map="auto" and unnecessary when not training)
    if not freeze:
        try:
            if hasattr(base, "pretrained_model") and base.pretrained_model is not None:
                base.pretrained_model = prepare_model_for_kbit_training(base.pretrained_model)
                if hasattr(base.pretrained_model, "config"):
                    base.pretrained_model.config.use_cache = False
        except Exception as e:
            if accelerator is not None:
                accelerator.print(f"[Selector] prepare_model_for_kbit_training failed: {e}")
            else:
                print(f"[Selector] prepare_model_for_kbit_training failed: {e}")

    # load adapter if present, otherwise create new
    _log = accelerator.print if accelerator is not None else print
    if _dir_has_any_files(selector_dir):
        # Probe the checkpoint to decide loading strategy before calling PEFT,
        # which emits a spurious "missing adapter keys" warning on broken saves.
        _adapter_path = os.path.join(selector_dir, "adapter_model.safetensors")
        if not os.path.exists(_adapter_path):
            _adapter_path = os.path.join(selector_dir, "adapter_model.bin")

        _needs_prefix_fix = False
        if os.path.exists(_adapter_path):
            from safetensors.torch import load_file as _safe_load
            _raw = (_safe_load(_adapter_path, device="cpu")
                    if _adapter_path.endswith(".safetensors")
                    else torch.load(_adapter_path, map_location="cpu"))
            _needs_prefix_fix = any(k.startswith("pretrained_model.") for k in _raw)

        if _needs_prefix_fix:
            # Checkpoint was saved by AutoModelForCausalLMWithValueHead with the
            # "pretrained_model." prefix.  Create a fresh PEFT wrapper from config
            # and load the remapped weights directly — avoids the misleading PEFT
            # warning entirely.
            _log("[Selector] Detected pretrained_model. prefix in checkpoint — remapping keys.")
            base.pretrained_model = get_peft_model(base.pretrained_model, peft_config)
            _fixed = {}
            for k, v in _raw.items():
                _new_key = re.sub(r"^pretrained_model\.", "", k)
                _new_key = re.sub(r"(lora_[AB])\.weight$", r"\1.default.weight", _new_key)
                _fixed[_new_key] = v
            _load_result = base.pretrained_model.load_state_dict(_fixed, strict=False)
            _missing_lora = [k for k in _load_result.missing_keys if "lora_" in k]
            if _missing_lora:
                _log(f"[Selector] WARNING: {len(_missing_lora)} LoRA keys still missing after remap.")
            else:
                _log(f"[Selector] Successfully loaded {len(_fixed)} adapter weights with prefix fix.")
            if freeze:
                for p in base.pretrained_model.parameters():
                    p.requires_grad = False
        else:
            # Clean checkpoint — use normal PEFT loading path
            try:
                base.pretrained_model = PeftModel.from_pretrained(
                    base.pretrained_model,
                    selector_dir,
                    is_trainable=(not freeze),
                )
            except Exception as e:
                _log(f"[Selector] PeftModel.from_pretrained failed: {e}")
                base.pretrained_model = get_peft_model(base.pretrained_model, peft_config)
    else:
        base.pretrained_model = get_peft_model(base.pretrained_model, peft_config)

    # Tell TRL that the inner model is PEFT-wrapped so that future
    # save_pretrained() calls produce clean adapter checkpoints (without
    # the "pretrained_model." key prefix that breaks reloading).
    base.is_peft_model = True

    # Re-initialize value head to output near the expected return range [0, 1].
    # TRL's default init can land far from the true returns, causing the value
    # head to start at ~2.0 when returns are ~0.5-0.75.  Small weights + bias
    # at 0.5 lets the value head start in-range and converge quickly.
    if hasattr(base, "v_head") and not _dir_has_any_files(selector_dir):
        for name, param in base.v_head.named_parameters():
            if "weight" in name:
                torch.nn.init.normal_(param, mean=0.0, std=0.01)
            elif "bias" in name:
                torch.nn.init.constant_(param, 0.5)

    # freeze if requested
    if freeze:
        for p in base.parameters():
            p.requires_grad = False
    else:
        # ensure value head trainable
        if hasattr(base, "v_head"):
            for p in base.v_head.parameters():
                p.requires_grad = True

    base.train(not freeze)
    return base


# =============================================================================
# ExperimentWrapper maker for step wise
# =============================================================================

def make_exp_runner(
    args,
    external_memory_system=None,
    *,
    disable_logging: bool = False,
    rate_limit_callback=None,
    rate_limiter_handle=None,
    prm_scorer=None,
):
    return ExperimentWrapper(
        args=args,
        external_memory_system=external_memory_system,
        disable_logging=disable_logging,
        rate_limit_callback=rate_limit_callback,
        rate_limiter_handle=rate_limiter_handle,
        prm_scorer=prm_scorer,
    )


@torch.no_grad()
def compute_seq_logprob_sum_batched(
    model,
    query_tensors,      # List[LongTensor], each [Q_i]
    query_masks,        # List[LongTensor], each [Q_i]
    response_tensors,   # List[LongTensor], each [R_i]
    device,
    pad_token_id: int,
    chunk_size: int = 4, # <-- NEW: Fixed chunk size to prevent VRAM spikes
):
    """
    Return a tensor of shape [B] with mean per-token log prob of each response
    conditioned on its query. Processed in chunks to prevent OOM.
    """
    assert len(query_tensors) == len(response_tensors) == len(query_masks)
    B = len(query_tensors)
    
    if B == 0:
        return torch.empty((0,), device=device, dtype=torch.float32)

    # 1. Concatenate query + response for each sample and pad to max length
    lengths = []
    concat_ids = []
    for q, r in zip(query_tensors, response_tensors):
        q = q.to(device)
        r = r.to(device)
        seq = torch.cat([q, r], dim=0)
        concat_ids.append(seq)
        lengths.append(seq.size(0))

    max_len = max(lengths)

    input_ids = torch.full((B, max_len), fill_value=pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    loss_mask = torch.zeros((B, max_len), dtype=torch.bool, device=device)

    for i, (q, r, seq) in enumerate(zip(query_tensors, response_tensors, concat_ids)):
        L = seq.size(0)
        q_len = q.size(0)
        r_len = r.size(0)

        input_ids[i, :L] = seq
        attention_mask[i, :L] = 1
        loss_mask[i, q_len:q_len + r_len] = 1

    # 2. Process in chunks to guarantee bounded VRAM usage
    seq_logprob_sums = []
    
    for i in range(0, B, chunk_size):
        chunk_input_ids = input_ids[i:i + chunk_size]
        chunk_attention_mask = attention_mask[i:i + chunk_size]
        chunk_loss_mask = loss_mask[i:i + chunk_size]

        outputs = model(input_ids=chunk_input_ids, attention_mask=chunk_attention_mask)
        logits = outputs.logits  # [chunk_size, max_len, V]

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = chunk_input_ids[:, 1:].contiguous()
        shift_loss_mask = chunk_loss_mask[:, 1:].contiguous()

        neg_log_probs = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)), 
            shift_labels.view(-1), 
            reduction='none'
        ).view(chunk_input_ids.size(0), -1)  # Reshape back to [chunk_size, T-1]
        
        token_log_probs = -neg_log_probs
        token_log_probs = token_log_probs * shift_loss_mask

        # Mean per-token log-prob per sample (avoid div-by-zero with clamp)
        resp_lens = shift_loss_mask.sum(dim=-1).clamp(min=1).float()
        seq_logprob_sums.append(token_log_probs.sum(dim=-1) / resp_lens)

    return torch.cat(seq_logprob_sums, dim=0)
# experiments/inference_dual_memory_text_completion_ray.py
#
# Pure-inference variant of `ppo_dual_memory_trainer_text_completion_ray.py`.
# It is functionally equivalent to running the PPO trainer with
# `--inference_only` (same selector load path, same Ray rollout fan-out,
# same step-selector + PRM service loop), but with every PPO update path,
# optimizer, reference model, training data loader, warmup, epoch loop,
# checkpoint saving, wandb training metric, and plotting code removed.
#
# Outputs:
#   - args.log_dir/bird_interact_sql_react_*_rank{R}_pid{P}.jsonl
#       Per-episode trajectory JSONL files (one per rank). These are the
#       direct input to `scripts/convert_to_submission.py`.
#   - args.output_dir/ppo_learned_memories_inference_p{R}.jsonl
#       (Only when --use_memory) Memories added during the run.

import os
import sys
import argparse
import copy
import random
import re
import time
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("NCCL_BLOCKING_WAIT", "1")
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
os.environ.setdefault("RAY_DISABLE_METRICS_COLLECTION", "1")
os.environ["RAY_DEDUP_LOGS"] = "0"

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np
import torch
from tqdm import tqdm
from accelerate import Accelerator, InitProcessGroupKwargs
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig

import ray

from src.utils.pg_naming import safe_pg_db_name
from src.utils.ray_utils import (
    init_shared_ray_for_accelerate,
    shared_run_id_from_args,
)
from src.memory.episode_memory_ppo_ray import (
    LongTermMemorySystem as PPOLongTermMemorySystem,
)
from src.memory.step_memory_reward_utils import LocalPRMScorer
from experiments.eval_react_bird_interact_text_completion_ppo_dual_ray import (
    ExperimentWrapper,
)

from experiments.utils.ppo_trainer_utils import (
    GlobalRateLimiter,
    StepSelectorRequestQueue,
    RayRolloutWorker as _BaseRayRolloutWorker,
    generate_memory_selection_response,
    load_or_init_selector,
    run_ppo_environment_step,
    run_step_selector_action_batched,
)


# =============================================================================
# Ray worker: text-completion variant of the base RayRolloutWorker
# =============================================================================

_BaseRolloutWorkerPlain = (
    _BaseRayRolloutWorker.__ray_metadata__.modified_class.__ray_actor_class__
)


@ray.remote(max_concurrency=1)
class RayRolloutWorker(_BaseRolloutWorkerPlain):
    """Text-completion variant that uses the text-completion ExperimentWrapper.

    Identical to the override in `ppo_dual_memory_trainer_text_completion_ray.py`
    — kept here so this module is self-contained.
    """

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
                print(
                    f"[RayRolloutWorker {self.worker_id}] "
                    f"Warning: could not get StepSelectorRequestQueue "
                    f"'{self._step_queue_name}': {e}"
                )
                self._step_queue = None


# =============================================================================
# Step-selector + PRM service loop (CPU-side workers route GPU work here)
# =============================================================================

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
    """Background loop on each Accelerate rank that batches GPU work for the
    step selector (and optionally PRM scoring) on behalf of Ray rollout
    workers. Identical to the trainer's loop, with the training-only
    transition buffer removed (we never push transitions in inference).
    """
    try:
        queue = ray.get_actor(queue_name)
    except Exception as e:
        print(f"[StepSelectorService] Could not get queue '{queue_name}': {e}")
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

            # Batched PRM scoring across the whole micro-batch (one round trip)
            prm_pairs = []
            prm_request_ranges = []
            for (request_id, req), step_result in zip(batch, step_results):
                ids = step_result[0]
                state_blob = req.get("state_blob")
                cand_map = req.get("cand_map") or {}
                start = len(prm_pairs)
                if prm_scorer is not None and state_blob is not None and cand_map and ids:
                    for vid in ids:
                        mem = (
                            cand_map.get(vid)
                            or cand_map.get(str(vid))
                            or cand_map.get(int(vid) if isinstance(vid, str) else vid)
                        )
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

            prm_rewards_flat: List[float] = []
            if prm_pairs and prm_scorer is not None and hasattr(prm_scorer, "score_batch"):
                try:
                    batch_results = prm_scorer.score_batch(prm_pairs)
                    prm_rewards_flat = [float(r) for r, _ in batch_results]
                except Exception:
                    prm_rewards_flat = [0.0] * len(prm_pairs)
            elif prm_pairs and prm_scorer is not None:
                for state_blob, entry in prm_pairs:
                    try:
                        r, _ = prm_scorer.score(
                            current_state=state_blob, candidate_memory=entry
                        )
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

                    old_lp_serializable = (
                        old_lp if isinstance(old_lp, list) else [float(old_lp)]
                    )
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


def _start_step_selector_service(
    step_policy_model, tokenizer, device, step_selector_queue_name, args, prm_scorer=None,
):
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


def _cleanup_and_shutdown(stop_event, thread, accelerator, timeout: int = 10):
    if stop_event is not None:
        stop_event.set()
    if thread is not None:
        thread.join(timeout=timeout)
    accelerator.wait_for_everyone()
    if accelerator.process_index == 0:
        if ray.is_initialized():
            ray.shutdown()


# =============================================================================
# Argparse — inference-only knobs
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Pure-inference runner for dual-memory (episode + step) "
                    "selectors with Ray rollouts."
    )

    # Model + selector dirs
    parser.add_argument("--model_name", type=str, required=True,
                        help="HuggingFace base model used by the selectors (e.g. Qwen/Qwen3-4B-Instruct-2507).")
    parser.add_argument("--episode_selector_dir", type=str, required=True,
                        help="Directory containing the trained episode selector checkpoint.")
    parser.add_argument("--step_selector_dir", type=str, required=True,
                        help="Directory containing the trained step selector checkpoint.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory (memory shards, run artifacts).")

    # LoRA + 4-bit configs only used as fall-backs by load_or_init_selector when
    # the selector_dir does NOT already contain an adapter; pretrained
    # checkpoints loaded from disk override these.
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # Episode-memory retrieval
    parser.add_argument("--k_candidates", type=int, default=10)
    parser.add_argument("--k_select", type=int, default=2)
    parser.add_argument("--step_k_select", type=int, default=2)
    parser.add_argument("--rollouts_per_example", type=int, default=1)
    parser.add_argument("--positive_only", action="store_true")
    parser.add_argument("--exclude_self_instance", action="store_true")

    # Memory bank
    parser.add_argument("--use_memory", action="store_true")
    parser.add_argument("--memory_file", type=str, required=True,
                        help="Base path of the memory bank (an `_inference` "
                             "suffix is appended for writes; existing learned "
                             "shards in the same directory are read).")
    parser.add_argument("--memory_top_k", type=int, default=3)

    # Environment
    parser.add_argument("--env", type=str, default="bird_interact_sql")
    parser.add_argument("--kb_path", type=str, default=None)
    parser.add_argument("--data_path", type=str, required=True,
                        help="(Unused at inference but kept for ExperimentWrapper compat).")
    parser.add_argument("--eval_data_path", type=str, required=True,
                        help="JSONL path of tasks to run inference on.")
    parser.add_argument("--db_host", type=str, default="bird-interact-postgresql-full")
    parser.add_argument("--eval_db_host", type=str, default="bird-interact-postgresql-full")
    parser.add_argument("--db_port", type=int, default=5432)
    parser.add_argument("--log_dir", type=str, required=True,
                        help="Per-episode trajectory JSONL files are written here. "
                             "This is the directory passed as --input_dir to "
                             "scripts/convert_to_submission.py.")
    parser.add_argument("--max_turns", type=int, default=100)
    parser.add_argument("--user_patience_budget", type=int, default=6)
    parser.add_argument("--env_interact_budget", type=int, default=3)
    parser.add_argument("--submit_budget", type=int, default=3)

    # Agent / user simulator LLMs
    parser.add_argument("--agent_model", type=str, default="gpt-4o-akozubek")
    parser.add_argument("--user_model", type=str, default="gpt-4o-akozubek")
    parser.add_argument("--agent_model_provider", type=str, default="azure",
                        choices=["azure", "openai", "cortex"])
    parser.add_argument("--user_model_provider", type=str, default="azure",
                        choices=["azure", "openai", "cortex"])
    parser.add_argument("--reasoning_effort", type=str, default=None,
                        choices=["none", "minimal", "low", "medium", "high", "xhigh"])
    parser.add_argument("--use_encoder_decoder", action="store_true")
    parser.add_argument("--debug_mode", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--debug_sol_sql", action="store_true")
    parser.add_argument("--human_mode", action="store_true")
    parser.add_argument("--debug_num", type=int, default=None,
                        help="If set, caps the number of inference examples.")
    parser.add_argument("--max_eval_examples", type=int, default=None,
                        help="Explicit cap on examples; overrides --debug_num.")

    # PRM (step-reward model)
    parser.add_argument("--prm", type=str, default="API", choices=["API", "PRM"])
    parser.add_argument("--prm_model_path", type=str, default=None)
    parser.add_argument("--prm_tokenizer", type=str, default=None)

    # Ray rollout knobs
    parser.add_argument("--rollout_parallelism", type=int, default=32)
    parser.add_argument("--rollout_mp_start", type=str, default="spawn",
                        choices=["spawn", "fork", "forkserver"])
    parser.add_argument("--rollout_timeout_s", type=int, default=3600)
    parser.add_argument("--rollout_actor_cpus", type=float, default=0.05)
    parser.add_argument("--ray_actor_ready_timeout_s", type=int, default=60)
    parser.add_argument("--step_selector_batch_size", type=int, default=8)

    # Internal: these are referenced by helpers but always True at inference.
    parser.add_argument("--inference_only", action="store_true", default=True,
                        help=argparse.SUPPRESS)
    parser.add_argument("--freeze_episode_selector", action="store_true", default=True,
                        help=argparse.SUPPRESS)
    parser.add_argument("--freeze_step_selector", action="store_true", default=True,
                        help=argparse.SUPPRESS)

    return parser.parse_args()


# =============================================================================
# Inference helpers
# =============================================================================

def _init_tokenizer_and_configs(args):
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
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    return tokenizer, bnb_config, peft_config


def run_inference(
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
) -> Tuple[float, float, float]:
    """Run pure inference on `eval_runner.env` using BOTH selectors.

    Mirrors the inference path of `evaluate_inference_reward` in the trainer:
      - retrieve top-K candidates -> episode selector picks K' -> format demos
      - dispatch the episode to a Ray worker; the worker calls the
        step-selector + PRM service loop for each turn
      - append the per-episode result to `log_writer` (the JSONL trajectory
        file used downstream by scripts/convert_to_submission.py)
    """
    episode_policy_model.eval()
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

    unwrapped_episode = accelerator.unwrap_model(episode_policy_model)
    step_selector_for_env = step_policy_model

    use_ray = (
        rollout_workers is not None
        and len(rollout_workers) > 0
        and ray.is_initialized()
    )

    if use_ray:
        eval_data_path = args.eval_data_path or args.data_path
        eval_db_host = args.eval_db_host or args.db_host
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
        pending_items: List[int] = []
        for idx in my_indices:
            for _ in range(rollouts_per_example):
                pending_items.append(idx)
        total_tasks = len(pending_items)
        next_to_submit = 0

        free_workers = list(range(num_workers))
        in_flight: Dict[ray.ObjectRef, int] = {}

        def _build_and_dispatch(example_idx: int, worker_idx: int):
            item = eval_runner.env.data_loader.get(example_idx)
            query_text_base = item.get("amb_user_query", "") if isinstance(item, dict) else ""

            candidates = memory_system.retrieve_top_k_candidates(
                query_text_base,
                args.k_candidates,
                dedup_best_per_example=True,
                positive_only=args.positive_only,
                exclude_query_text=query_text_base if args.exclude_self_instance else None,
            ) if memory_system is not None else []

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
            selected_memories = [
                candidate_map[j] for j in selected_indices if j in candidate_map
            ]

            if selected_memories and memory_system is not None and hasattr(
                memory_system, "format_memories_for_prompt_demo_style"
            ):
                demos = memory_system.format_memories_for_prompt_demo_style(selected_memories)
            elif selected_memories and memory_system is not None and hasattr(
                memory_system, "format_memories_for_prompt"
            ):
                demos = memory_system.format_memories_for_prompt(selected_memories)
            else:
                demos = ""

            task = {"idx": int(example_idx), "max_turns": max_turns, "demos": demos}
            w = rollout_workers[worker_idx]
            fut = w.run_episode.remote(task)
            in_flight[fut] = worker_idx

        def _ingest_result(ep_reward, results_dict, err):
            nonlocal local_total_count, local_reward_sum
            nonlocal local_phase1_count, local_phase2_count
            if err is not None and accelerator.is_main_process:
                accelerator.print(f"[Inference Ray] Worker error: {err}")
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
                            accelerator.print(f"[Inference] add_memory failed: {_mem_err}")

        pbar_eval = (
            tqdm(total=total_tasks, desc="Inference (async)")
            if accelerator.is_main_process else None
        )

        # Seed pipeline.
        while free_workers and next_to_submit < total_tasks:
            widx = free_workers.pop()
            _build_and_dispatch(pending_items[next_to_submit], widx)
            next_to_submit += 1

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
                if next_to_submit < total_tasks:
                    _build_and_dispatch(pending_items[next_to_submit], worker_idx)
                    next_to_submit += 1

        if pbar_eval is not None:
            pbar_eval.close()

        if accelerator.is_main_process:
            accelerator.print(
                f"[Inference] Ray async-streaming: ran {total_tasks} episodes "
                f"on {num_workers} workers"
            )
    else:
        # Sequential fallback (no Ray workers).
        pbar = (
            tqdm(my_indices, desc=f"Inference (rank {accelerator.process_index})")
            if accelerator.is_main_process else my_indices
        )

        for idx in pbar:
            item = eval_runner.env.data_loader.get(idx)
            query_text_base = item.get("amb_user_query", "") if isinstance(item, dict) else ""

            for _ in range(rollouts_per_example):
                candidates = memory_system.retrieve_top_k_candidates(
                    query_text_base,
                    args.k_candidates,
                    dedup_best_per_example=True,
                    positive_only=args.positive_only,
                    exclude_query_text=query_text_base if args.exclude_self_instance else None,
                ) if memory_system is not None else []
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
                        ephemeral_step_memory=False,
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
                    if memory_system is not None:
                        try:
                            q = results_dict.get("query", "") or results_dict.get("ambiguous_query", "")
                            memory_system.add_memory(results_dict, q)
                        except Exception as _mem_err:
                            if accelerator.is_main_process:
                                accelerator.print(f"[Inference] add_memory failed: {_mem_err}")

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
            f"[Inference] Processed {int(g_count)} episodes. "
            f"avg_reward={avg_reward:.3f}, phase1={avg_phase1:.3f}, phase2={avg_phase2:.3f}"
        )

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
    accelerator = Accelerator(kwargs_handlers=[timeout_kwargs])

    rank_idx = accelerator.process_index
    world_size = accelerator.num_processes

    # ---- Ray cluster + global rate limiter + per-rank step queues ----
    init_shared_ray_for_accelerate(accelerator, args, run_id=run_id)
    ray_inited = ray.is_initialized()

    rate_limiter = None
    limiter_name = f"global_rate_limiter_{run_id}"
    step_selector_queue_name = f"step_selector_queue_{run_id}_rank{rank_idx}"

    if ray_inited:
        if accelerator.is_main_process:
            try:
                init_rpm = float(os.environ.get("T2SQL_INIT_RPM", "60"))
                min_rpm = float(os.environ.get("T2SQL_MIN_RPM", "5"))
                max_rpm = float(os.environ.get("T2SQL_MAX_RPM", "600"))
                rate_limiter = GlobalRateLimiter.options(
                    name=limiter_name, lifetime="detached",
                ).remote(init_rpm, min_rpm, max_rpm)
                accelerator.print(
                    f"[Ray] Created GlobalRateLimiter: {limiter_name} "
                    f"(init_rpm={init_rpm}, max_rpm={max_rpm})"
                )
            except Exception:
                rate_limiter = ray.get_actor(limiter_name)
                accelerator.print(f"[Ray] Reusing GlobalRateLimiter: {limiter_name}")

        try:
            StepSelectorRequestQueue.options(
                name=step_selector_queue_name, lifetime="detached",
            ).remote()
            accelerator.print(
                f"[Ray] Rank {rank_idx}: Created StepSelectorRequestQueue: {step_selector_queue_name}"
            )
        except Exception:
            accelerator.print(
                f"[Ray] Rank {rank_idx}: Reusing StepSelectorRequestQueue: {step_selector_queue_name}"
            )

        accelerator.wait_for_everyone()
        if rate_limiter is None:
            try:
                rate_limiter = ray.get_actor(limiter_name)
            except Exception:
                rate_limiter = None
    else:
        accelerator.print("[Ray] Ray not initialized; running sequentially.")

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(args.log_dir, exist_ok=True)

    accelerator.print(f"--- Starting INFERENCE (Process {rank_idx}/{world_size}) ---\n{args}\n")

    # ---- PRM scorer (optional) ----
    prm_scorer: Optional[LocalPRMScorer] = None
    if args.prm == "PRM":
        if not args.prm_model_path:
            accelerator.print(
                "[PRM] --prm PRM set but --prm_model_path missing; falling back to API judge."
            )
        else:
            try:
                prm_scorer = LocalPRMScorer(
                    model_path=args.prm_model_path,
                    device=accelerator.device,
                    tokenizer_name_or_path=args.prm_tokenizer or None,
                )
                accelerator.print(
                    f"[PRM] Rank {rank_idx}: LocalPRMScorer loaded from "
                    f"{args.prm_model_path} on device={accelerator.device}."
                )
            except Exception as e:
                accelerator.print(
                    f"[PRM] Rank {rank_idx}: Failed to load LocalPRMScorer: {e}. "
                    f"Continuing without PRM."
                )

    # ---- Ray rollout workers ----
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
                step_buffer_name=None,
            )
            rollout_workers.append(w)

        accelerator.print(
            f"[Ray] Rank {rank_idx}: created {len(rollout_workers)} rollout workers "
            f"(target total={args.rollout_parallelism}), queue: {step_selector_queue_name}."
        )
    else:
        accelerator.print("[Ray] No rollout workers created.")

    # ---- Tokenizer + LoRA / 4-bit configs ----
    tokenizer, bnb_config, peft_config = _init_tokenizer_and_configs(args)

    # ---- Episode selector (frozen) ----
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

    # ---- Step selector (frozen, kept unwrapped on device) ----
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

    # ---- Memory system (writes go to an `_inference` shard so we don't
    # corrupt the source memory bank used for retrieval) ----
    base_no_ext, _ext = os.path.splitext(args.memory_file)
    _ext = _ext or ".jsonl"
    _p_match = re.search(r"_p\d+$", base_no_ext)
    if _p_match:
        base_no_ext = base_no_ext[: _p_match.start()]
    infer_memfile = f"{base_no_ext}_inference{_ext}"
    accelerator.print(f"[Inference] Inference memory file (writes): {infer_memfile}")

    memory_system = None
    if args.use_memory:
        try:
            memory_system = PPOLongTermMemorySystem(
                memory_file=infer_memfile,
                provider=args.user_model_provider,
                llm_model=args.user_model,
                process_rank=accelerator.process_index,
            )
            accelerator.print("[Inference] Memory system initialized.")
        except Exception as e:
            accelerator.print(
                f"[Inference] Memory system unavailable ({e}); continuing without memory."
            )
            memory_system = None

    # ---- Build eval runner (logs trajectories to args.log_dir) ----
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
        lambda base: safe_pg_db_name(base, f"{run_id}_eval_rank{rank_idx}")
    )

    # ---- Push memory + dataset config out to Ray workers ----
    if ray.is_initialized() and rollout_workers:
        workers_per_rank = max(1, (args.rollout_parallelism + world_size - 1) // world_size)
        base_worker_id = rank_idx * workers_per_rank
        base_proc_rank = world_size + base_worker_id
        ray.get([
            w.configure.remote(
                memory_file=infer_memfile,
                process_rank=base_proc_rank + local_idx,
                use_memory=bool(args.use_memory),
                ephemeral_step_memory=False,
            )
            for local_idx, w in enumerate(rollout_workers)
        ])
        accelerator.print(
            f"[Inference] Configured {len(rollout_workers)} Ray workers "
            f"with memory: {infer_memfile}"
        )

    # ---- Start the step-selector + PRM service loop for Ray workers ----
    gpu_lock, step_selector_stop_event, step_selector_service_thread = (None, None, None)
    if ray.is_initialized() and rollout_workers:
        gpu_lock, step_selector_stop_event, step_selector_service_thread = (
            _start_step_selector_service(
                step_policy_model, tokenizer, accelerator.device,
                step_selector_queue_name, args, prm_scorer=prm_scorer,
            )
        )
        accelerator.print(
            f"[Inference] StepSelectorService started on rank {rank_idx} "
            f"(queue={step_selector_queue_name})."
        )

    # ---- Determine example cap ----
    if args.max_eval_examples is not None:
        max_eval = args.max_eval_examples
    elif args.debug_num is not None:
        max_eval = min(args.debug_num, len(eval_runner.env.data_loader))
    else:
        max_eval = None

    accelerator.print(
        f"[Inference] Running on {eval_args.data_path} "
        f"(db_host={eval_args.db_host}, max_examples={max_eval})"
    )

    infer_log_writer = getattr(eval_runner, "log_writer", None)

    avg_reward, avg_phase1, avg_phase2 = run_inference(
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
    )

    if infer_log_writer is not None:
        infer_log_writer.close()
        accelerator.print(
            f"[Inference] Per-episode results: {getattr(eval_runner, 'log_path', 'N/A')}"
        )

    if accelerator.is_main_process:
        accelerator.print(f"\n{'=' * 60}")
        accelerator.print("Inference Results")
        accelerator.print(f"{'=' * 60}")
        accelerator.print(f"Average Reward:     {avg_reward:.3f}")
        accelerator.print(f"Phase 1 Completion: {avg_phase1:.3f}")
        accelerator.print(f"Phase 2 Completion: {avg_phase2:.3f}")
        accelerator.print(f"{'=' * 60}\n")
        accelerator.print(
            f"Next step: feed `{args.log_dir}` to scripts/convert_to_submission.py."
        )

    _cleanup_and_shutdown(step_selector_stop_event, step_selector_service_thread, accelerator)
    accelerator.print("[Inference] Complete.")


if __name__ == "__main__":
    main()

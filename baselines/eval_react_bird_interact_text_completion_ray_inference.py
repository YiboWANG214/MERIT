"""
Ray-parallelized inference wrapper around eval_react_bird_interact_text_completion.py.

Distributes episodes across Ray workers for parallel API calls while keeping
all original logic unchanged.  Each worker gets its own Postgres runtime DB
name to avoid cross-worker conflicts.

This is identical to eval_react_bird_interact_azure_response_ray_inference.py
except it wraps the text-completion variant (chat.completions with accumulated
prompt history) instead of the Responses API variant.
"""

import sys
import os
import time
import random
import hashlib
import argparse
import tempfile
import copy

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import ray
import jsonlines
from tqdm import tqdm

from src.config.db_config import set_global_db_config, reset_global_db_config
from src.utils.pg_naming import safe_pg_db_name
from src.envs.bird_interact_env.token_counter import token_counter


# ---------------------------------------------------------------------------
# Argument parsing  (superset of the original script's args + Ray knobs)
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ray-parallel ReAct evaluation for BIRD-Interact (text completion)")

    # original args
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--env", choices=["bird_interact_sql"], default="bird_interact_sql")
    p.add_argument("--log_dir", type=str, required=True)
    p.add_argument("--max_turns", type=int, default=100)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--agent_model", type=str, default="gpt-3.5-turbo")
    p.add_argument("--user_model", type=str, default="gpt-3.5-turbo")
    p.add_argument("--user_model_provider", type=str, default="openai")
    p.add_argument("--agent_model_provider", type=str, default="openai")
    p.add_argument("--kb_path", type=str, default=None)
    p.add_argument("--env_interact_budget", type=int, default=3)
    p.add_argument("--submit_budget", type=int, default=3)
    p.add_argument("--user_patience_budget", type=int, default=6)
    p.add_argument("--use_encoder_decoder", action="store_true")
    p.add_argument("--debug_mode", action="store_true")
    p.add_argument("--debug_num", type=int, default=None)
    p.add_argument("--debug_sol_sql", action="store_true")
    p.add_argument("--human_mode", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--db_host", type=str, default="bird-interact-postgresql-full")
    p.add_argument("--db_port", type=int, default=5432)
    p.add_argument("--reasoning_effort", type=str, default=None,
                   choices=["none", "minimal", "low", "medium", "high", "xhigh"],
                   help="Reasoning effort for reasoning models (e.g., low/medium/high)")
    p.add_argument("--use_memory", action="store_true")
    p.add_argument("--memory_file", type=str, default="src/memory/episode_memories.json")
    p.add_argument("--memory_top_k", type=int, default=3)
    p.add_argument("--memory_retrieval", type=str, default="cosine",
                   choices=["cosine", "bm25", "topicK", "memoryr1", "memento", "memrl"],
                   help="Retrieval method: cosine, bm25, topicK, memoryr1, memento, or memrl")
    p.add_argument("--topick_artifact_dir", type=str, default=None,
                   help="Directory with TopicK artifacts (required when --memory_retrieval=topicK)")
    p.add_argument("--memoryr1_model_path", type=str, default=None,
                   help="Trained LoRA checkpoint for memoryr1 selector")
    p.add_argument("--memoryr1_base_model", type=str, default="Qwen/Qwen3-4B-Instruct-2507",
                   help="Base model for memoryr1 selector")
    p.add_argument("--memoryr1_candidate_num", type=int, default=10,
                   help="Cosine candidates before learned memoryr1 selection")
    p.add_argument("--memoryr1_num_gpus", type=int, default=0,
                   help="Number of GPUs for parallel memoryr1 inference (0 = single-GPU inside SharedMemoryStore)")
    p.add_argument("--memento_model_path", type=str, default=None,
                   help="Trained Memento retriever checkpoint (.pt)")
    p.add_argument("--memento_pool_path", type=str, default=None,
                   help="Memento memory_pool.jsonl (optional)")
    p.add_argument("--memento_encoder_name", type=str, default="princeton-nlp/sup-simcse-roberta-base",
                   help="SimCSE encoder model for Memento retriever")
    p.add_argument("--memento_candidate_num", type=int, default=20,
                   help="Cosine candidates before Memento parametric scoring")
    # MemRL-specific args
    p.add_argument("--memrl_alpha", type=float, default=0.1,
                   help="MemRL Q-learning step size (default: 0.1)")
    p.add_argument("--memrl_gamma", type=float, default=0.0,
                   help="MemRL discount factor (default: 0.0, single-step)")
    p.add_argument("--memrl_epsilon", type=float, default=0.1,
                   help="MemRL epsilon-greedy exploration rate (default: 0.1)")
    p.add_argument("--memrl_success_reward", type=float, default=1.0,
                   help="MemRL reward for task success (default: 1.0)")
    p.add_argument("--memrl_failure_reward", type=float, default=-1.0,
                   help="MemRL reward for task failure (default: -1.0)")
    p.add_argument("--memrl_weight_sim", type=float, default=0.5,
                   help="MemRL weight for similarity in hybrid score (default: 0.5)")
    p.add_argument("--memrl_weight_q", type=float, default=0.5,
                   help="MemRL weight for Q-value in hybrid score (default: 0.5)")
    p.add_argument("--memrl_candidate_num", type=int, default=50,
                   help="MemRL cosine candidates before Q re-ranking (default: 50)")
    p.add_argument("--memrl_sim_norm_mean", type=float, default=0.0,
                   help="MemRL precomputed corpus sim mean for z-norm (0 = per-call)")
    p.add_argument("--memrl_sim_norm_std", type=float, default=0.0,
                   help="MemRL precomputed corpus sim std for z-norm (0 = per-call)")
    p.add_argument("--memrl_q_floor", type=float, default=None,
                   help="MemRL optional minimum Q-value (default: None = disabled)")
    p.add_argument("--memrl_recency_boost", type=float, default=0.0,
                   help="MemRL additive boost for recently-used memories (default: 0)")
    p.add_argument("--memrl_phase", type=str, default="train", choices=["train", "eval"],
                   help="MemRL phase: 'train' (update Q + write memories + explore) or 'eval' (frozen, no explore)")

    # Ray-specific args
    p.add_argument("--rollout_parallelism", type=int, default=16,
                   help="Number of Ray rollout workers")
    p.add_argument("--rollout_timeout_s", type=int, default=3600,
                   help="Per-episode timeout (seconds). 0 disables.")
    p.add_argument("--rollout_actor_cpus", type=float, default=0.05,
                   help="Logical CPUs per rollout actor")
    p.add_argument("--ray_actor_ready_timeout_s", type=float, default=120.0,
                   help="Timeout waiting for actors to be ready")
    p.add_argument("--rate_limiter_init_rpm", type=float, default=120.0,
                   help="Initial RPM for the global rate limiter (proactive pacing)")
    p.add_argument("--rate_limiter_max_rpm", type=float, default=600.0,
                   help="Max RPM for the global rate limiter")
    p.add_argument("--rate_limiter_min_rpm", type=float, default=5.0,
                   help="Min RPM after 429 backoff (dual_ppo uses env T2SQL_MIN_RPM)")
    return p


# ---------------------------------------------------------------------------
# Stable run ID
# ---------------------------------------------------------------------------

def _make_run_id(args) -> str:
    tag = os.environ.get("T2SQL_RUN_TAG") or os.environ.get("SLURM_JOB_ID") or ""
    key = f"{tag}|{os.path.abspath(args.log_dir)}|{os.getpid()}"
    return hashlib.sha1(key.encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------
# Global Rate Limiter (Ray actor) – AIMD like run_experiment_dual_ppo_ray / ppo_trainer_utils
# ---------------------------------------------------------------------------

def _parse_retry_after_from_error(exc: Exception):
    """Extract retry-after seconds from 429 error (Azure may send in body/headers)."""
    import re
    msg = str(exc).lower()
    m = re.search(r"retry[-_]after[-_\s:]+(\d+(?:\.\d+)?)\s*(?:s|sec)?", msg, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m = re.search(r"retry[-_]after[-_]ms[-_\s:]+(\d+)", msg, re.IGNORECASE)
    if m:
        return float(m.group(1)) / 1000.0
    if hasattr(exc, "response") and exc.response is not None:
        headers = getattr(exc.response, "headers", None) or {}
        ra = headers.get("Retry-After") or headers.get("retry-after")
        if ra is not None:
            return float(ra)
    return None


@ray.remote(max_concurrency=64)
class GlobalRateLimiter:
    """
    Adaptive global rate limiter (AIMD) shared across Ray workers, aligned with
    run_experiment_dual_ppo_ray (ppo_trainer_utils.GlobalRateLimiter).

    - acquire() returns seconds to wait (proactive pacing + global cooldown on 429).
    - report_success() slowly increases rpm after stable success.
    - report_rate_limit(retry_after_s) sets cooldown and reduces rpm.
    """

    def __init__(self, init_rpm: float = 120.0, min_rpm: float = 5.0, max_rpm: float = 600.0):
        import threading
        self._lock = threading.Lock()
        self.rpm = float(init_rpm)
        self.min_rpm = float(min_rpm)
        self.max_rpm = float(max_rpm)
        self.next_allowed = 0.0
        self.cooldown_until = 0.0
        self.success_streak = 0
        self.ai_step = max(1.0, self.rpm * 0.02)

    def _interval(self) -> float:
        return 60.0 / max(self.rpm, 1e-6)

    def acquire(self) -> float:
        with self._lock:
            now = time.time()
            wait = max(self.cooldown_until, self.next_allowed) - now
            if wait < 0:
                wait = 0.0
            self.next_allowed = max(self.next_allowed, now) + self._interval()
            return wait

    def report_success(self) -> float:
        with self._lock:
            self.success_streak += 1
            if self.success_streak >= 50:
                self.rpm = min(self.max_rpm, self.rpm + self.ai_step)
                self.success_streak = 0
            return self.rpm

    def report_rate_limit(self, retry_after_s: float) -> float:
        with self._lock:
            now = time.time()
            retry_after_s = float(max(1.0, retry_after_s))
            self.cooldown_until = max(self.cooldown_until, now + retry_after_s)
            self.rpm = max(self.min_rpm, self.rpm * 0.5)
            self.success_streak = 0
            return max(0.0, self.cooldown_until - time.time())


# ---------------------------------------------------------------------------
# MemoryR1 GPU replica – one per GPU, handles model inference only
# ---------------------------------------------------------------------------

@ray.remote(num_gpus=1, max_concurrency=8)
class MemoryR1GPUReplica:
    """Loads a 4-bit Qwen + LoRA model on a single GPU assigned by Ray."""

    def __init__(self, model_path: str, base_model: str, replica_id: int):
        import torch
        from transformers import AutoTokenizer, BitsAndBytesConfig
        from trl import AutoModelForCausalLMWithValueHead
        from peft import PeftModel

        self._replica_id = replica_id
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[MemoryR1 GPU {replica_id}] Loading on {self._device} "
              f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'N/A')})")

        self._tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLMWithValueHead.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            device_map=None,
            trust_remote_code=True,
        ).to(self._device)
        model.pretrained_model = PeftModel.from_pretrained(
            model.pretrained_model, model_path, is_trainable=False
        )
        model.eval()
        self._model = model
        print(f"[MemoryR1 GPU {replica_id}] Ready")

    def generate(self, prompt: str) -> str:
        import torch
        from transformers import GenerationConfig

        messages = [
            {"role": "system", "content": "You are a memory selection assistant. You only output comma-separated numbers."},
            {"role": "user", "content": prompt},
        ]
        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(text, return_tensors="pt").to(self._device)

        gen_config = GenerationConfig(
            max_new_tokens=30,
            do_sample=False,
            pad_token_id=self._tokenizer.pad_token_id,
            eos_token_id=self._tokenizer.eos_token_id,
        )
        with torch.no_grad():
            generated = self._model.pretrained_model.generate(
                **inputs, generation_config=gen_config
            )
        input_length = inputs.input_ids.shape[1]
        output_ids = generated[0][input_length:]
        return self._tokenizer.decode(output_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Shared Memory Store (Ray actor) – single source of truth for all workers
# ---------------------------------------------------------------------------

@ray.remote(max_concurrency=64)
class SharedMemoryStore:
    """Centralised read-heavy store (CPU-only). Holds memories, does cosine
    shortlisting, and dispatches GPU inference to MemoryR1GPUReplica actors.
    """

    def __init__(self, memory_file: str, top_k: int, retrieval_method: str,
                 topick_artifact_dir: str = None,
                 memoryr1_model_path: str = None,
                 memoryr1_base_model: str = "Qwen/Qwen3-4B-Instruct-2507",
                 memoryr1_candidate_num: int = 10,
                 memoryr1_gpu_replicas: list = None,
                 memento_model_path: str = None,
                 memento_pool_path: str = None,
                 memento_encoder_name: str = "princeton-nlp/sup-simcse-roberta-base",
                 memento_candidate_num: int = 20,
                 memrl_alpha: float = 0.1,
                 memrl_gamma: float = 0.0,
                 memrl_epsilon: float = 0.1,
                 memrl_success_reward: float = 1.0,
                 memrl_failure_reward: float = -1.0,
                 memrl_weight_sim: float = 0.5,
                 memrl_weight_q: float = 0.5,
                 memrl_candidate_num: int = 50,
                 memrl_sim_norm_mean: float = 0.0,
                 memrl_sim_norm_std: float = 0.0,
                 memrl_q_floor: float = None,
                 memrl_recency_boost: float = 0.0,
                 memrl_phase: str = "train"):
        memoryr1_inference_fn = None
        if memoryr1_gpu_replicas:
            self._gpu_replicas = memoryr1_gpu_replicas
            self._gpu_next = 0
            memoryr1_inference_fn = self._call_gpu_replica
            memoryr1_model_path = None

        from src.memory.episode_memory import LongTermMemorySystem
        self._mem = LongTermMemorySystem(
            memory_file=memory_file,
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            top_k=top_k,
            retrieval_method=retrieval_method,
            topick_artifact_dir=topick_artifact_dir,
            memoryr1_model_path=memoryr1_model_path,
            memoryr1_base_model=memoryr1_base_model,
            memoryr1_candidate_num=memoryr1_candidate_num,
            memoryr1_inference_fn=memoryr1_inference_fn,
            memento_model_path=memento_model_path,
            memento_pool_path=memento_pool_path,
            memento_encoder_name=memento_encoder_name,
            memento_candidate_num=memento_candidate_num,
            memrl_alpha=memrl_alpha,
            memrl_gamma=memrl_gamma,
            memrl_epsilon=memrl_epsilon,
            memrl_success_reward=memrl_success_reward,
            memrl_failure_reward=memrl_failure_reward,
            memrl_weight_sim=memrl_weight_sim,
            memrl_weight_q=memrl_weight_q,
            memrl_candidate_num=memrl_candidate_num,
            memrl_sim_norm_mean=memrl_sim_norm_mean,
            memrl_sim_norm_std=memrl_sim_norm_std,
            memrl_q_floor=memrl_q_floor,
            memrl_recency_boost=memrl_recency_boost,
            memrl_phase=memrl_phase,
        )
        self._retrieval_method = (retrieval_method or "").lower()
        self._memrl_phase = memrl_phase
        extra = ""
        if memoryr1_gpu_replicas:
            extra = f", memoryr1 on {len(self._gpu_replicas)} GPUs"
        if self._retrieval_method == "memento":
            extra = f", memento encoder={memento_encoder_name}"
        if self._retrieval_method == "memrl":
            extra = (f", memrl phase={memrl_phase} α={memrl_alpha} ε={memrl_epsilon} "
                     f"w_sim={memrl_weight_sim} w_q={memrl_weight_q}")
        print(f"SharedMemoryStore: loaded {len(self._mem.memories)} memories{extra}")

    def _call_gpu_replica(self, prompt: str) -> str:
        replica = self._gpu_replicas[self._gpu_next % len(self._gpu_replicas)]
        self._gpu_next += 1
        return ray.get(replica.generate.remote(prompt))

    def retrieve_formatted(self, query: str, positive_only: bool = True) -> str:
        """Retrieve relevant memories and return pre-formatted prompt text (XML-tag demo format)."""
        mems = self._mem.retrieve_relevant_memories(query, positive_only=positive_only)
        if not mems:
            return ""
        return self._mem.format_memories_as_demo(mems)

    def retrieve_with_metadata(self, query: str, positive_only: bool = True) -> dict:
        """Retrieve memories and return both formatted text and structured metadata
        for training data collection (Memento-style query-case pairs)."""
        mems = self._mem.retrieve_relevant_memories(query, positive_only=positive_only)
        if not mems:
            return {"formatted": "", "retrieved_memories": []}
        formatted = self._mem.format_memories_as_demo(mems)
        meta = []
        for m in mems:
            meta.append({
                "idx": m.idx,
                "query": m.query,
                "is_positive": m.is_positive,
                "reward": m.reward,
                "success_strategies": m.success_strategies,
                "failure_reasons": m.failure_reasons,
                "key_insights": m.key_insights,
            })
        return {"formatted": formatted, "retrieved_memories": meta}

    def ingest_memory_dict(self, mem_dict: dict):
        """Accept a fully-processed EpisodeMemory dict (no LLM calls)."""
        from src.memory.episode_memory import EpisodeMemory
        mem = EpisodeMemory.from_dict(mem_dict)
        self._mem.memories.append(mem)
        if len(self._mem.memories) > self._mem.max_memories:
            self._mem.memories.sort(
                key=lambda m: ((m.reward or 0), m.timestamp), reverse=True
            )
            self._mem.memories = self._mem.memories[:self._mem.max_memories]
        self._mem.save_memories()
        if getattr(self._mem, "retrieval_method", None) == "topick":
            self._mem._rebuild_topick_memory_index()

    def memrl_update_q(self, success: bool):
        """Update Q-values for memories retrieved in the most recent retrieval (MemRL only)."""
        if self._retrieval_method == "memrl":
            self._mem.memrl_update_q_values(success)

    def num_memories(self) -> int:
        return len(self._mem.memories)


@ray.remote(max_concurrency=8)
class MemoryWriter:
    """Handles the slow part: LLM insight extraction + embedding, then pushes
    the finished EpisodeMemory dict to the SharedMemoryStore."""

    def __init__(self, memory_file: str, store_handle):
        from src.memory.episode_memory import LongTermMemorySystem
        self._mem = LongTermMemorySystem(
            memory_file=memory_file,
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            top_k=1,
            retrieval_method="bm25",
        )
        self._store = store_handle

    def process_and_push(self, episode_data: dict, query: str):
        """Extract insights + embedding (slow), then push to store (fast)."""
        si, fr, ki, igr = self._mem._extract_insights_from_episode(episode_data)
        p1 = episode_data.get("phase1_completed", False)
        p2 = episode_data.get("phase2_completed", False)
        from src.memory.episode_memory import EpisodeMemory
        mem = EpisodeMemory(
            idx=episode_data["idx"],
            query=query,
            interaction_history=episode_data.get("interaction_history", []),
            reward=episode_data.get("reward", 0),
            phase1_completed=p1,
            phase2_completed=p2,
            success_strategies=si,
            failure_reasons=fr,
            key_insights=ki,
            is_positive=(p1 or p2),
            info_gaps_resolved=igr,
        )
        mem.query_embedding = self._mem._get_embedding(mem.get_query_for_embedding())
        ray.get(self._store.ingest_memory_dict.remote(mem.to_dict()))


class _MemoryProxy:
    """Lightweight local object that workers use in place of LongTermMemorySystem.

    Forwards retrieval to the SharedMemoryStore Ray actor so every worker
    sees the latest memories without holding a local copy.
    """

    def __init__(self, shared_store_handle):
        self._store = shared_store_handle
        self.last_retrieved_metadata = []

    def retrieve_relevant_memories(self, query, k=None, positive_only=True):
        result = ray.get(self._store.retrieve_with_metadata.remote(query, positive_only))
        self.last_retrieved_metadata = result.get("retrieved_memories", [])
        formatted = result.get("formatted", "")
        if not formatted:
            return []
        return [formatted]

    def format_memories_for_prompt(self, memories):
        return memories[0] if memories else ""

    def format_memories_as_demo(self, memories):
        return memories[0] if memories else ""

    def get_last_retrieved_metadata(self):
        """Return metadata from the most recent retrieval (for logging)."""
        return self.last_retrieved_metadata


# ---------------------------------------------------------------------------
# Ray Rollout Worker
# ---------------------------------------------------------------------------

@ray.remote
class InferenceRolloutWorker:
    """
    Each worker owns one ExperimentWrapper with its own per-worker Postgres DB name
    (run_id + worker_id) so workers never share DB state and avoid conflicts.
    Episodes are run sequentially within a worker but in parallel across workers.
    """

    def __init__(self, worker_id: int, args_dict: dict, run_id: str,
                 rate_limiter_handle, shared_memory_handle=None):
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"

        self.worker_id = int(worker_id)
        self.run_id = str(run_id)
        self._rate_limiter = rate_limiter_handle
        self._shared_memory = shared_memory_handle
        self.worker_db_name = safe_pg_db_name(
            "t2sql_infer", f"{self.run_id}_w{self.worker_id}"
        )

        self.args = argparse.Namespace(**args_dict)
        self.args.resume = False

        self.exp_runner = None
        time.sleep(random.uniform(0.1, 1.5))

    def ping(self):
        return self.worker_id

    def _build_synthetic_argv(self):
        """Build a fake sys.argv that the original module's argparse will accept."""
        a = self.args
        argv = [
            "worker",
            "--data_path", str(a.data_path),
            "--env", str(a.env),
            "--log_dir", str(a.log_dir),
            "--max_turns", str(a.max_turns),
            "--agent_model", str(a.agent_model),
            "--user_model", str(a.user_model),
            "--user_model_provider", str(a.user_model_provider),
            "--agent_model_provider", str(a.agent_model_provider),
            "--env_interact_budget", str(a.env_interact_budget),
            "--submit_budget", str(a.submit_budget),
            "--user_patience_budget", str(a.user_patience_budget),
            "--db_host", str(a.db_host),
            "--db_port", str(a.db_port),
            "--memory_file", str(a.memory_file),
            "--memory_top_k", str(a.memory_top_k),
            "--memory_retrieval", str(getattr(a, "memory_retrieval", "cosine")),
        ]
        if getattr(a, "kb_path", None):
            argv += ["--kb_path", str(a.kb_path)]
        if getattr(a, "verbose", False):
            argv.append("--verbose")
        if getattr(a, "use_encoder_decoder", False):
            argv.append("--use_encoder_decoder")
        if getattr(a, "debug_mode", False):
            argv.append("--debug_mode")
        if getattr(a, "debug_num", None) is not None:
            argv += ["--debug_num", str(a.debug_num)]
        if getattr(a, "debug_sol_sql", False):
            argv.append("--debug_sol_sql")
        if getattr(a, "human_mode", False):
            argv.append("--human_mode")
        if getattr(a, "use_memory", False) and self._shared_memory is None:
            argv.append("--use_memory")
        if getattr(a, "topick_artifact_dir", None) is not None:
            argv += ["--topick_artifact_dir", str(a.topick_artifact_dir)]
        if getattr(a, "memento_model_path", None) is not None:
            argv += ["--memento_model_path", str(a.memento_model_path)]
        if getattr(a, "memento_pool_path", None) is not None:
            argv += ["--memento_pool_path", str(a.memento_pool_path)]
        if getattr(a, "memento_encoder_name", None) is not None:
            argv += ["--memento_encoder_name", str(a.memento_encoder_name)]
        if getattr(a, "memento_candidate_num", None) is not None:
            argv += ["--memento_candidate_num", str(a.memento_candidate_num)]
        if getattr(a, "reasoning_effort", None) is not None:
            argv += ["--reasoning_effort", str(a.reasoning_effort)]
        return argv

    def _ensure_initialized(self):
        if self.exp_runner is not None:
            return

        set_global_db_config(host=self.args.db_host, port=self.args.db_port)

        real_argv = sys.argv
        sys.argv = self._build_synthetic_argv()
        try:
            import baselines.eval_react_bird_interact_text_completion as orig_mod
        finally:
            sys.argv = real_argv

        orig_mod.args = self.args

        from src.llm_utils.llm_provider_azure import LLMProvider
        from src.envs.bird_interact_env.token_counter import token_counter as _tc
        orig_mod.agent_llm_provider = LLMProvider(
            provider=self.args.agent_model_provider,
            model_id=self.args.agent_model,
            token_counter=_tc,
        )
        orig_mod.user_llm_provider = LLMProvider(
            provider=self.args.user_model_provider,
            model_id=self.args.user_model,
            azure_deployment=self.args.user_model,
            token_counter=_tc,
        )

        if self._shared_memory is not None:
            init_args = copy.copy(self.args)
            init_args.use_memory = False
            self.exp_runner = orig_mod.ExperimentWrapper(init_args)
            self.exp_runner.memory_system = _MemoryProxy(self._shared_memory)
        else:
            self.exp_runner = orig_mod.ExperimentWrapper(self.args)

        self.exp_runner.env.set_db_name_mapper(lambda _base: self.worker_db_name)

        limiter = self._rate_limiter
        max_429_retries = 5

        def _rate_limited_create(orig_create, **kwargs):
            for attempt in range(max_429_retries + 1):
                wait = ray.get(limiter.acquire.remote())
                if wait > 0.01:
                    time.sleep(wait)
                try:
                    out = orig_create(**kwargs)
                    ray.get(limiter.report_success.remote())
                    return out
                except Exception as e:
                    low = str(e).lower()
                    if "429" in low or "too many requests" in low or "rate limit" in low:
                        retry_after = _parse_retry_after_from_error(e)
                        if retry_after is None:
                            retry_after = 10.0
                        retry_after = max(2.0, min(float(retry_after), 120.0))
                        try:
                            remaining = ray.get(limiter.report_rate_limit.remote(retry_after))
                            if remaining > 0:
                                time.sleep(min(remaining, 60.0))
                        except Exception:
                            time.sleep(10.0)
                        if attempt < max_429_retries:
                            continue
                    raise
            return None  # unreachable

        # Patch agent model: text completion uses chat.completions.create
        _agent_create = self.exp_runner.agent.llm_provider.client.chat.completions.create
        self.exp_runner.agent.llm_provider.client.chat.completions.create = (
            lambda **kw: _rate_limited_create(_agent_create, **kw)
        )

        # Patch user model API so both agent and user go through the same limiter.
        if hasattr(self.exp_runner, "user_env") and getattr(
            self.exp_runner.user_env, "llm_provider", None
        ) is not None:
            _user_client = self.exp_runner.user_env.llm_provider.client
            if hasattr(_user_client, "chat") and hasattr(_user_client.chat, "completions"):
                _user_create = _user_client.chat.completions.create
                _user_client.chat.completions.create = (
                    lambda **kw: _rate_limited_create(_user_create, **kw)
                )

    def run_episode(self, idx: int, max_turns: int):
        try:
            self._ensure_initialized()

            token_counter.reset()

            from baselines.eval_react_bird_interact_text_completion import BudgetTracker
            self.exp_runner.budget_tracker = BudgetTracker(
                env_interact_budget=self.args.env_interact_budget,
                submit_budget=self.args.submit_budget,
                user_patience_budget=self.args.user_patience_budget,
            )
            self.exp_runner.current_encode_decode_info = {}

            result = self.exp_runner.run_single_episode(idx, max_turns)

            # Attach retrieved memory metadata for training data collection
            # NOTE: ambiguous_query is already set in _finalize_episode_results
            # (captured before phase transition can overwrite it)
            mem_sys = getattr(self.exp_runner, "memory_system", None)
            if mem_sys is not None and hasattr(mem_sys, "get_last_retrieved_metadata"):
                result["retrieved_memories_metadata"] = mem_sys.get_last_retrieved_metadata()

            return result

        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"[Worker {self.worker_id}] Episode {idx} failed: {e}\n{tb}")
            return {
                "idx": idx,
                "error": str(e),
                "done": False,
                "reward": 0,
                "phase1_completed": False,
                "phase2_completed": False,
            }

    def cleanup(self):
        if self.exp_runner and hasattr(self.exp_runner, "log_writer"):
            self.exp_runner.log_writer.close()
        reset_global_db_config()
        return True


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main():
    parser = build_parser()
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)

    run_id = _make_run_id(args)
    print(f"Run ID: {run_id}")
    print(f"Log dir: {args.log_dir}")

    # --- Validate DB connection before starting Ray ----------------------
    set_global_db_config(host=args.db_host, port=args.db_port)
    print("Testing database connection...")
    try:
        import psycopg2
        conn = psycopg2.connect(
            host=args.db_host, port=args.db_port,
            user="postgres", password="123123", database="postgres",
        )
        print("Database connection successful!")
        conn.close()
    except Exception as e:
        print(f"Database connection failed: {e}")
        sys.exit(1)
    finally:
        reset_global_db_config()

    # --- Figure out how many examples to run -----------------------------
    with jsonlines.open(args.data_path, mode="r") as reader:
        total_examples = sum(1 for _ in reader)
    num_examples = min(args.debug_num, total_examples) if args.debug_num else total_examples
    print(f"Total examples in dataset: {total_examples}, running: {num_examples}")

    # --- Load completed indices if resuming ------------------------------
    log_file_name = (
        f"{args.env}_react_{args.max_turns}_turns_user_patience_{args.user_patience_budget}.jsonl"
    )
    log_path = os.path.join(args.log_dir, log_file_name)
    completed_indices = set()
    if args.resume and os.path.exists(log_path):
        with jsonlines.open(log_path, mode="r") as reader:
            for record in reader:
                if "idx" in record:
                    completed_indices.add(record["idx"])
        print(f"Resuming: {len(completed_indices)} already completed")

    indices_to_run = [i for i in range(num_examples) if i not in completed_indices]
    print(f"Episodes to run: {len(indices_to_run)}")
    if not indices_to_run:
        print("Nothing to do.")
        return

    # --- Start Ray -------------------------------------------------------
    print("Cleaning up zombie Ray processes...")
    os.system("ray stop --force 2>/dev/null || true")
    time.sleep(1)

    ray_temp = os.path.join(tempfile.gettempdir(), f"ray_infer_{run_id}")
    os.makedirs(ray_temp, exist_ok=True)
    memoryr1_num_gpus = getattr(args, "memoryr1_num_gpus", 0)
    ray_num_gpus = memoryr1_num_gpus if memoryr1_num_gpus > 0 else 0
    ray.init(
        include_dashboard=False,
        ignore_reinit_error=True,
        _temp_dir=ray_temp,
        num_gpus=ray_num_gpus,
        namespace=f"infer_{run_id}",
    )
    print(f"Ray initialized: {ray.cluster_resources()}")

    # --- Create shared AIMD rate limiter --
    num_workers = min(args.rollout_parallelism, len(indices_to_run))
    init_rpm = getattr(args, "rate_limiter_init_rpm", 120.0)
    min_rpm = getattr(args, "rate_limiter_min_rpm", 5.0)
    max_rpm = getattr(args, "rate_limiter_max_rpm", 600.0)
    max_safe_rpm = float(os.environ.get("T2SQL_MAX_SAFE_RPM", "2400"))
    effective_max_rpm = min(max_safe_rpm, max_rpm * max(1, num_workers))
    init_rpm_scaled = min(effective_max_rpm, init_rpm * max(1, num_workers))
    if init_rpm_scaled != init_rpm or effective_max_rpm != max_rpm:
        print(f"Rate limiter: init_rpm {init_rpm} -> {init_rpm_scaled} for {num_workers} workers (effective max_rpm={effective_max_rpm}, base max_rpm={max_rpm})")
    rate_limiter = GlobalRateLimiter.options(
        name=f"rate_limiter_{run_id}",
        namespace=f"infer_{run_id}",
        max_concurrency=64,
    ).remote(init_rpm_scaled, min_rpm, effective_max_rpm)

    # --- Launch MemoryR1 GPU replicas (if requested) ---------------------
    memoryr1_replicas = None
    retrieval_method = getattr(args, "memory_retrieval", "cosine")
    if (args.use_memory and retrieval_method == "memoryr1"
            and memoryr1_num_gpus > 0
            and getattr(args, "memoryr1_model_path", None)):
        model_path = args.memoryr1_model_path
        base_model = getattr(args, "memoryr1_base_model", "Qwen/Qwen3-4B-Instruct-2507")
        print(f"Launching {memoryr1_num_gpus} MemoryR1 GPU replicas...")
        memoryr1_replicas = []
        for gpu_id in range(memoryr1_num_gpus):
            r = MemoryR1GPUReplica.options(
                name=f"memoryr1_gpu_{gpu_id}_{run_id}",
                namespace=f"infer_{run_id}",
            ).remote(model_path, base_model, gpu_id)
            memoryr1_replicas.append(r)
        ray.get([r.generate.remote("warmup") for r in memoryr1_replicas])
        print(f"All {memoryr1_num_gpus} MemoryR1 GPU replicas ready")

    # --- Create shared memory actor (if memory enabled) -----------------
    shared_memory = None
    memory_writer = None
    if args.use_memory:
        shared_memory = SharedMemoryStore.options(
            name=f"shared_memory_{run_id}",
            namespace=f"infer_{run_id}",
            max_concurrency=64,
        ).remote(
            memory_file=args.memory_file,
            top_k=args.memory_top_k,
            retrieval_method=retrieval_method,
            topick_artifact_dir=getattr(args, "topick_artifact_dir", None),
            memoryr1_model_path=getattr(args, "memoryr1_model_path", None),
            memoryr1_base_model=getattr(args, "memoryr1_base_model", "Qwen/Qwen3-4B-Instruct-2507"),
            memoryr1_candidate_num=getattr(args, "memoryr1_candidate_num", 10),
            memoryr1_gpu_replicas=memoryr1_replicas,
            memento_model_path=getattr(args, "memento_model_path", None),
            memento_pool_path=getattr(args, "memento_pool_path", None),
            memento_encoder_name=getattr(args, "memento_encoder_name", "princeton-nlp/sup-simcse-roberta-base"),
            memento_candidate_num=getattr(args, "memento_candidate_num", 20),
            memrl_alpha=getattr(args, "memrl_alpha", 0.1),
            memrl_gamma=getattr(args, "memrl_gamma", 0.0),
            memrl_epsilon=getattr(args, "memrl_epsilon", 0.1),
            memrl_success_reward=getattr(args, "memrl_success_reward", 1.0),
            memrl_failure_reward=getattr(args, "memrl_failure_reward", -1.0),
            memrl_weight_sim=getattr(args, "memrl_weight_sim", 0.5),
            memrl_weight_q=getattr(args, "memrl_weight_q", 0.5),
            memrl_candidate_num=getattr(args, "memrl_candidate_num", 50),
            memrl_sim_norm_mean=getattr(args, "memrl_sim_norm_mean", 0.0),
            memrl_sim_norm_std=getattr(args, "memrl_sim_norm_std", 0.0),
            memrl_q_floor=getattr(args, "memrl_q_floor", None),
            memrl_recency_boost=getattr(args, "memrl_recency_boost", 0.0),
            memrl_phase=getattr(args, "memrl_phase", "train"),
        )
        memrl_eval_mode = (retrieval_method == "memrl" and getattr(args, "memrl_phase", "train") == "eval")
        if memrl_eval_mode:
            print("[MemRL eval] Memory bank is frozen: skipping memory_writer creation")
        else:
            memory_writer = MemoryWriter.options(
                name=f"memory_writer_{run_id}",
                namespace=f"infer_{run_id}",
                max_concurrency=8,
            ).remote(
                memory_file=args.memory_file,
                store_handle=shared_memory,
            )
        n_mem = ray.get(shared_memory.num_memories.remote())
        print(f"Shared memory store: {n_mem} existing memories")

    # --- Spawn workers ---------------------------------------------------
    num_workers = min(args.rollout_parallelism, len(indices_to_run))
    args_dict = vars(args).copy()

    workers = []
    for wid in range(num_workers):
        w = InferenceRolloutWorker.options(
            num_cpus=args.rollout_actor_cpus,
        ).remote(
            worker_id=wid,
            args_dict=args_dict,
            run_id=run_id,
            rate_limiter_handle=rate_limiter,
            shared_memory_handle=shared_memory,
        )
        workers.append(w)

    # wait for actors
    print(f"Waiting for {num_workers} workers to become ready...")
    ping_refs = [w.ping.remote() for w in workers]
    ready, not_ready = ray.wait(
        ping_refs, num_returns=len(ping_refs),
        timeout=args.ray_actor_ready_timeout_s,
    )
    print(f"Workers ready: {len(ready)}, not ready: {len(not_ready)}")
    if not_ready:
        print("WARNING: some workers did not become ready in time, proceeding anyway")

    # --- Dispatch episodes round-robin -----------------------------------
    timeout_s = args.rollout_timeout_s if args.rollout_timeout_s > 0 else None

    pending = {}  # ray_ref -> (worker_idx, episode_idx)
    task_queue = list(indices_to_run)
    random.shuffle(task_queue)

    # seed initial work
    for wid, w in enumerate(workers):
        if not task_queue:
            break
        ep_idx = task_queue.pop()
        ref = w.run_episode.remote(ep_idx, args.max_turns)
        pending[ref] = (wid, ep_idx)

    # --- Collect results -------------------------------------------------
    metrics = {
        "num_examples": 0,
        "num_solved": 0,
        "phase1_complete": 0,
        "phase2_complete": 0,
    }

    log_writer = jsonlines.open(log_path, mode="a")

    pending_memory_refs = []

    pbar = tqdm(total=len(indices_to_run), desc="Processing examples")

    while pending:
        done_refs, _ = ray.wait(list(pending.keys()), num_returns=1,
                                timeout=timeout_s)

        if not done_refs:
            print("Global timeout reached. Cancelling remaining tasks.")
            for ref in list(pending):
                ray.cancel(ref, force=True)
                wid, ep_idx = pending.pop(ref)
                error_result = {
                    "idx": ep_idx,
                    "error": "Timeout",
                    "done": False,
                    "reward": 0,
                    "phase1_completed": False,
                    "phase2_completed": False,
                }
                log_writer.write(error_result)
                pbar.update(1)
            break

        for ref in done_refs:
            wid, ep_idx = pending.pop(ref)
            try:
                result = ray.get(ref)
            except Exception as e:
                result = {
                    "idx": ep_idx,
                    "error": str(e),
                    "done": False,
                    "reward": 0,
                    "phase1_completed": False,
                    "phase2_completed": False,
                }

            log_writer.write(result)

            metrics["num_examples"] += 1
            if result.get("reward", 0) > 0:
                metrics["num_solved"] += 1
            if result.get("phase1_completed", False):
                metrics["phase1_complete"] += 1
            if result.get("phase2_completed", False):
                metrics["phase2_complete"] += 1

            # MemRL online Q-value update: update Q for the memories just used
            if (shared_memory is not None
                    and retrieval_method == "memrl"
                    and result.get("idx") is not None):
                success = bool(result.get("phase1_completed") or result.get("phase2_completed"))
                ray.get(shared_memory.memrl_update_q.remote(success), timeout=30)

            if memory_writer is not None and result.get("idx") is not None:
                query = result.get("ambiguous_query") or ""
                ref = memory_writer.process_and_push.remote(
                    copy.deepcopy(result), query
                )
                pending_memory_refs.append(ref)

            pbar.update(1)

            if metrics["num_examples"] % 5 == 0:
                n = metrics["num_examples"]
                print(
                    f"\nMetrics after {n}: "
                    f"solved={metrics['num_solved']}/{n} "
                    f"({metrics['num_solved']/n:.2%}), "
                    f"p1={metrics['phase1_complete']}/{n} "
                    f"({metrics['phase1_complete']/n:.2%}), "
                    f"p2={metrics['phase2_complete']}/{n} "
                    f"({metrics['phase2_complete']/n:.2%})"
                )

            if task_queue:
                next_idx = task_queue.pop()
                ref2 = workers[wid].run_episode.remote(next_idx, args.max_turns)
                pending[ref2] = (wid, next_idx)

    pbar.close()
    log_writer.close()

    if pending_memory_refs:
        print(f"Waiting for {len(pending_memory_refs)} pending memory writes...")
        ray.get(pending_memory_refs, timeout=600.0)

    # --- Final metrics ---------------------------------------------------
    n = metrics["num_examples"] or 1
    print("\n" + "=" * 60)
    print("Final Metrics:")
    print(f"  Processed: {metrics['num_examples']}")
    print(f"  Solved: {metrics['num_solved']}/{n} ({metrics['num_solved']/n:.2%})")
    print(f"  Phase 1: {metrics['phase1_complete']}/{n} ({metrics['phase1_complete']/n:.2%})")
    print(f"  Phase 2: {metrics['phase2_complete']}/{n} ({metrics['phase2_complete']/n:.2%})")
    print(f"  Log file: {log_path}")
    print("=" * 60)

    # --- Cleanup ---------------------------------------------------------
    for w in workers:
        ray.get(w.cleanup.remote(), timeout=10)

    ray.shutdown()
    print("Done.")


if __name__ == "__main__":
    main()

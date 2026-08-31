"""
Ray-parallelized vanilla (one-shot) text-to-SQL evaluation for BIRD-Interact.

Each worker gets its own Postgres runtime DB name to avoid cross-worker
conflicts.  No agent loop, no memory, no tools — just prompt + LLM + SQL
evaluation.
"""

import sys
import os
import time
import random
import hashlib
import argparse
import tempfile

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import ray
import jsonlines
from tqdm import tqdm

from src.config.db_config import set_global_db_config, reset_global_db_config
from src.utils.pg_naming import safe_pg_db_name
from src.envs.bird_interact_env.token_counter import token_counter


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ray-parallel vanilla (one-shot) evaluation for BIRD-Interact"
    )

    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--env", choices=["bird_interact_sql"], default="bird_interact_sql")
    p.add_argument("--log_dir", type=str, required=True)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--agent_model", type=str, default="gpt-5")
    p.add_argument("--agent_model_provider", type=str, default="azure")
    p.add_argument("--user_model", type=str, default="gpt-4o-akozubek")
    p.add_argument("--user_model_provider", type=str, default="azure")
    p.add_argument("--use_encoder_decoder", action="store_true")
    p.add_argument("--debug_mode", action="store_true")
    p.add_argument("--debug_num", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--db_host", type=str, default="bird-interact-postgresql-full")
    p.add_argument("--db_port", type=int, default=5432)
    p.add_argument("--reasoning_effort", type=str, default=None,
                   choices=["none", "minimal", "low", "medium", "high", "xhigh"])

    # Ray-specific
    p.add_argument("--rollout_parallelism", type=int, default=16)
    p.add_argument("--rollout_timeout_s", type=int, default=3600)
    p.add_argument("--rollout_actor_cpus", type=float, default=0.05)
    p.add_argument("--ray_actor_ready_timeout_s", type=float, default=120.0)
    p.add_argument("--rate_limiter_init_rpm", type=float, default=120.0)
    p.add_argument("--rate_limiter_max_rpm", type=float, default=600.0)
    p.add_argument("--rate_limiter_min_rpm", type=float, default=5.0)
    return p


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_run_id(args) -> str:
    tag = os.environ.get("T2SQL_RUN_TAG") or os.environ.get("SLURM_JOB_ID") or ""
    key = f"{tag}|{os.path.abspath(args.log_dir)}|{os.getpid()}"
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def _parse_retry_after_from_error(exc: Exception):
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


# ---------------------------------------------------------------------------
# Global Rate Limiter (Ray actor)
# ---------------------------------------------------------------------------

@ray.remote(max_concurrency=64)
class GlobalRateLimiter:
    def __init__(self, init_rpm=120.0, min_rpm=5.0, max_rpm=600.0):
        import threading
        self._lock = threading.Lock()
        self.rpm = float(init_rpm)
        self.min_rpm = float(min_rpm)
        self.max_rpm = float(max_rpm)
        self.next_allowed = 0.0
        self.cooldown_until = 0.0
        self.success_streak = 0
        self.ai_step = max(1.0, self.rpm * 0.02)

    def _interval(self):
        return 60.0 / max(self.rpm, 1e-6)

    def acquire(self):
        with self._lock:
            now = time.time()
            wait = max(self.cooldown_until, self.next_allowed) - now
            if wait < 0:
                wait = 0.0
            self.next_allowed = max(self.next_allowed, now) + self._interval()
            return wait

    def report_success(self):
        with self._lock:
            self.success_streak += 1
            if self.success_streak >= 50:
                self.rpm = min(self.max_rpm, self.rpm + self.ai_step)
                self.success_streak = 0
            return self.rpm

    def report_rate_limit(self, retry_after_s):
        with self._lock:
            now = time.time()
            retry_after_s = float(max(1.0, retry_after_s))
            self.cooldown_until = max(self.cooldown_until, now + retry_after_s)
            self.rpm = max(self.min_rpm, self.rpm * 0.5)
            self.success_streak = 0
            return max(0.0, self.cooldown_until - time.time())


# ---------------------------------------------------------------------------
# Ray Rollout Worker
# ---------------------------------------------------------------------------

@ray.remote
class VanillaRolloutWorker:
    """
    Each worker owns one VanillaExperimentWrapper with its own per-worker
    Postgres DB name.
    """

    def __init__(self, worker_id, args_dict, run_id, rate_limiter_handle):
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"

        self.worker_id = int(worker_id)
        self.run_id = str(run_id)
        self._rate_limiter = rate_limiter_handle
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
        a = self.args
        argv = [
            "worker",
            "--data_path", str(a.data_path),
            "--env", str(a.env),
            "--log_dir", str(a.log_dir),
            "--agent_model", str(a.agent_model),
            "--agent_model_provider", str(a.agent_model_provider),
            "--user_model", str(a.user_model),
            "--user_model_provider", str(a.user_model_provider),
            "--db_host", str(a.db_host),
            "--db_port", str(a.db_port),
        ]
        if getattr(a, "verbose", False):
            argv.append("--verbose")
        if getattr(a, "use_encoder_decoder", False):
            argv.append("--use_encoder_decoder")
        if getattr(a, "debug_mode", False):
            argv.append("--debug_mode")
        if getattr(a, "debug_num", None) is not None:
            argv += ["--debug_num", str(a.debug_num)]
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
            import baselines.eval_vanilla_text_completion as vanilla_mod
        finally:
            sys.argv = real_argv

        vanilla_mod.args = self.args

        from src.llm_utils.llm_provider_azure import LLMProvider
        from src.envs.bird_interact_env.token_counter import token_counter as _tc
        vanilla_mod.agent_llm_provider = LLMProvider(
            provider=self.args.agent_model_provider,
            model_id=self.args.agent_model,
            token_counter=_tc,
        )
        vanilla_mod.user_llm_provider = LLMProvider(
            provider=self.args.user_model_provider,
            model_id=self.args.user_model,
            azure_deployment=self.args.user_model,
            token_counter=_tc,
        )

        self.exp_runner = vanilla_mod.VanillaExperimentWrapper(self.args)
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
            return None

        # Patch agent LLM provider
        _agent_create = vanilla_mod.agent_llm_provider.client.chat.completions.create
        vanilla_mod.agent_llm_provider.client.chat.completions.create = (
            lambda **kw: _rate_limited_create(_agent_create, **kw)
        )

        # Patch user LLM provider (for submit evaluation)
        if hasattr(self.exp_runner, "user_env") and getattr(
            self.exp_runner.user_env, "llm_provider", None
        ) is not None:
            _user_client = self.exp_runner.user_env.llm_provider.client
            if hasattr(_user_client, "chat") and hasattr(_user_client.chat, "completions"):
                _user_create = _user_client.chat.completions.create
                _user_client.chat.completions.create = (
                    lambda **kw: _rate_limited_create(_user_create, **kw)
                )

    def run_episode(self, idx):
        try:
            self._ensure_initialized()
            token_counter.reset()
            result = self.exp_runner.run_single_episode(idx)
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
# Main
# ---------------------------------------------------------------------------

def main():
    parser = build_parser()
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)

    run_id = _make_run_id(args)
    print(f"Run ID: {run_id}")
    print(f"Log dir: {args.log_dir}")

    # Validate DB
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

    # Count examples
    with jsonlines.open(args.data_path, mode="r") as reader:
        total_examples = sum(1 for _ in reader)
    num_examples = min(args.debug_num, total_examples) if args.debug_num else total_examples
    print(f"Total examples: {total_examples}, running: {num_examples}")

    # Resume support
    log_file_name = f"{args.env}_vanilla_one_shot.jsonl"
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

    # Start Ray
    print("Cleaning up zombie Ray processes...")
    os.system("ray stop --force 2>/dev/null || true")
    time.sleep(1)

    ray_temp = os.path.join(tempfile.gettempdir(), f"ray_vanilla_{run_id}")
    os.makedirs(ray_temp, exist_ok=True)
    ray.init(
        include_dashboard=False,
        ignore_reinit_error=True,
        _temp_dir=ray_temp,
        namespace=f"vanilla_{run_id}",
    )
    print(f"Ray initialized: {ray.cluster_resources()}")

    # Rate limiter
    num_workers = min(args.rollout_parallelism, len(indices_to_run))
    init_rpm = getattr(args, "rate_limiter_init_rpm", 120.0)
    min_rpm = getattr(args, "rate_limiter_min_rpm", 5.0)
    max_rpm = getattr(args, "rate_limiter_max_rpm", 600.0)
    max_safe_rpm = float(os.environ.get("T2SQL_MAX_SAFE_RPM", "2400"))
    effective_max_rpm = min(max_safe_rpm, max_rpm * max(1, num_workers))
    init_rpm_scaled = min(effective_max_rpm, init_rpm * max(1, num_workers))
    rate_limiter = GlobalRateLimiter.options(
        name=f"rate_limiter_{run_id}",
        namespace=f"vanilla_{run_id}",
        max_concurrency=64,
    ).remote(init_rpm_scaled, min_rpm, effective_max_rpm)

    # Spawn workers
    args_dict = vars(args).copy()
    workers = []
    for wid in range(num_workers):
        w = VanillaRolloutWorker.options(
            num_cpus=args.rollout_actor_cpus,
        ).remote(
            worker_id=wid,
            args_dict=args_dict,
            run_id=run_id,
            rate_limiter_handle=rate_limiter,
        )
        workers.append(w)

    print(f"Waiting for {num_workers} workers to become ready...")
    ping_refs = [w.ping.remote() for w in workers]
    ready, not_ready = ray.wait(
        ping_refs, num_returns=len(ping_refs),
        timeout=args.ray_actor_ready_timeout_s,
    )
    print(f"Workers ready: {len(ready)}, not ready: {len(not_ready)}")

    # Dispatch
    timeout_s = args.rollout_timeout_s if args.rollout_timeout_s > 0 else None
    pending = {}
    task_queue = list(indices_to_run)
    random.shuffle(task_queue)

    for wid, w in enumerate(workers):
        if not task_queue:
            break
        ep_idx = task_queue.pop()
        ref = w.run_episode.remote(ep_idx)
        pending[ref] = (wid, ep_idx)

    # Collect results
    metrics = {
        "num_examples": 0,
        "num_solved": 0,
        "phase1_complete": 0,
        "phase2_complete": 0,
    }

    log_writer = jsonlines.open(log_path, mode="a")
    pbar = tqdm(total=len(indices_to_run), desc="Processing examples")

    while pending:
        done_refs, _ = ray.wait(list(pending.keys()), num_returns=1,
                                timeout=timeout_s)

        if not done_refs:
            print("Global timeout reached. Cancelling remaining tasks.")
            for ref in list(pending):
                ray.cancel(ref, force=True)
                wid, ep_idx = pending.pop(ref)
                log_writer.write({
                    "idx": ep_idx, "error": "Timeout", "done": False,
                    "reward": 0, "phase1_completed": False, "phase2_completed": False,
                })
                pbar.update(1)
            break

        for ref in done_refs:
            wid, ep_idx = pending.pop(ref)
            try:
                result = ray.get(ref)
            except Exception as e:
                result = {
                    "idx": ep_idx, "error": str(e), "done": False,
                    "reward": 0, "phase1_completed": False, "phase2_completed": False,
                }

            log_writer.write(result)

            metrics["num_examples"] += 1
            if result.get("reward", 0) > 0:
                metrics["num_solved"] += 1
            if result.get("phase1_completed", False):
                metrics["phase1_complete"] += 1
            if result.get("phase2_completed", False):
                metrics["phase2_complete"] += 1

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
                ref2 = workers[wid].run_episode.remote(next_idx)
                pending[ref2] = (wid, next_idx)

    pbar.close()
    log_writer.close()

    # Final metrics
    n = metrics["num_examples"] or 1
    print("\n" + "=" * 60)
    print("Final Metrics:")
    print(f"  Processed: {metrics['num_examples']}")
    print(f"  Solved: {metrics['num_solved']}/{n} ({metrics['num_solved']/n:.2%})")
    print(f"  Phase 1: {metrics['phase1_complete']}/{n} ({metrics['phase1_complete']/n:.2%})")
    print(f"  Phase 2: {metrics['phase2_complete']}/{n} ({metrics['phase2_complete']/n:.2%})")
    print(f"  Log file: {log_path}")
    print("=" * 60)

    # Cleanup
    for w in workers:
        ray.get(w.cleanup.remote(), timeout=10)
    ray.shutdown()
    print("Done.")


if __name__ == "__main__":
    main()

from __future__ import annotations

import os
import time
import json
import random
import socket
import tempfile
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import ray


# ---------------------------
# Atomic JSON helpers
# ---------------------------

def atomic_write_json(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{random.randint(0, 1_000_000_000)}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def read_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


# ---------------------------
# Run ID helpers
# ---------------------------

def job_unique_tag() -> str:
    """
    Stable-ish run tag across ranks in managed clusters.
    For local multi-rank runs, set T2SQL_RUN_TAG yourself.
    """
    for k in [
        "SLURM_JOB_ID",
        "SLURM_STEP_ID",
        "PBS_JOBID",
        "LSB_JOBID",
        "AWS_BATCH_JOB_ID",
        "KUBERNETES_POD_UID",
        "T2SQL_RUN_TAG",
    ]:
        v = os.getenv(k)
        if v:
            return str(v).strip()

    # Fallback: try to be stable across ranks of a single run
    master = f"{os.environ.get('MASTER_ADDR','')}:{os.environ.get('MASTER_PORT','')}"
    return f"local_{socket.gethostname()}_{master}"

def shared_run_id_from_args(args) -> str:
    job = job_unique_tag()
    key = (
        f"job={job}"
        f"|master={os.environ.get('MASTER_ADDR','')}:{os.environ.get('MASTER_PORT','')}"
        f"|out={os.path.abspath(getattr(args, 'output_dir', '.'))}"
    )
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]

def ray_namespace_for_run(run_id: str) -> str:
    return f"ppo_run_{run_id}"


# ---------------------------
# Ray coordination
# ---------------------------

@dataclass(frozen=True)
class RayCoord:
    run_id: str
    namespace: str
    coord_path: str
    temp_dir: str
    address: str


def init_shared_ray_for_accelerate(accelerator, args, *, run_id: Optional[str] = None) -> RayCoord:
    """
    Rank0 starts Ray; others join via coord file.
    Safe against "zombie" Ray sessions by using a per-run temp dir and namespace.
    """
    if ray.is_initialized():
        ray.shutdown()

    rid = run_id or shared_run_id_from_args(args)
    namespace = ray_namespace_for_run(rid)
    unique_ray_temp_dir = os.path.join(tempfile.gettempdir(), f"ray_run_{rid}")
    coord_path = os.path.join(tempfile.gettempdir(), f"ray_coord_{rid}.json")

    if accelerator.process_index == 0:
        os.makedirs(unique_ray_temp_dir, exist_ok=True)

        ctx = ray.init(
            include_dashboard=False,
            ignore_reinit_error=False,
            _temp_dir=unique_ray_temp_dir,
            num_gpus=0,
            namespace=namespace,
        )

        ai = getattr(ctx, "address_info", {}) or {}
        address = ai.get("address") or ai.get("gcs_address") or ai.get("redis_address")
        if not address:
            raise RuntimeError(f"Could not determine Ray address from address_info keys={list(ai.keys())}")

        atomic_write_json(coord_path, {
            "address": address,
            "namespace": namespace,
            "temp_dir": unique_ray_temp_dir,
            "run_id": rid,
        })

    accelerator.wait_for_everyone()

    if accelerator.process_index != 0:
        # Wait for coord file
        for _ in range(120):
            if os.path.exists(coord_path):
                break
            time.sleep(0.5)
        if not os.path.exists(coord_path):
            raise RuntimeError(f"Ray coord file not found: {coord_path}")

        info = read_json(coord_path)

        ray.init(
            address=info["address"],
            include_dashboard=False,
            ignore_reinit_error=False,
            namespace=info["namespace"],
        )
        rid = info.get("run_id", rid)
        namespace = info["namespace"]
        unique_ray_temp_dir = info.get("temp_dir", unique_ray_temp_dir)
        address = info["address"]
    else:
        # Rank0 already has it
        info = read_json(coord_path)
        address = info["address"]

    accelerator.wait_for_everyone()

    return RayCoord(
        run_id=rid,
        namespace=namespace,
        coord_path=coord_path,
        temp_dir=unique_ray_temp_dir,
        address=address,
    )


# ---------------------------
# Named actor helpers
# ---------------------------

def get_or_create_actor(actor_name: str, namespace: str, actor_cls, *, ctor_args: Tuple = (), ctor_kwargs: Dict[str, Any] = None, actor_options: Dict[str, Any] = None):
    """
    Ensure a named actor exists; create if missing.
    actor_cls must be a @ray.remote class.
    """
    ctor_kwargs = ctor_kwargs or {}
    actor_options = actor_options or {}
    try:
        return ray.get_actor(actor_name, namespace=namespace)
    except ValueError:
        opts = dict(actor_options)
        return actor_cls.options(name=actor_name, namespace=namespace, **opts).remote(*ctor_args, **ctor_kwargs)

def wait_actors_ready(actors: List[Any], timeout_s: float = 60.0, ping_method: str = "ping") -> Tuple[int, int]:
    """
    Calls actor.ping.remote() for each actor. Returns (ready_count, not_ready_count).
    """
    refs = []
    for a in actors:
        m = getattr(a, ping_method, None)
        if m is None:
            # If no ping, consider it ready (or you can treat as not ready)
            continue
        refs.append(m.remote())

    if not refs:
        return (len(actors), 0)

    ready, not_ready = ray.wait(refs, num_returns=len(refs), timeout=float(timeout_s))
    return (len(ready), len(not_ready))

def lookup_named_actors(name_prefix: str, num: int, namespace: str, timeout_s: float = 60.0) -> Tuple[List[Any], List[str]]:
    """
    Try to find name_prefix_{i} for i in range(num), retrying until timeout.
    Returns (found_handles, missing_names).
    """
    workers: List[Any] = []
    missing = [f"{name_prefix}_{i}" for i in range(int(num))]
    deadline = time.time() + float(timeout_s)

    while missing and time.time() < deadline:
        still_missing = []
        for wname in missing:
            try:
                workers.append(ray.get_actor(wname, namespace=namespace))
            except ValueError:
                still_missing.append(wname)
        missing = still_missing
        if missing:
            time.sleep(0.5)

    return workers, missing

def cleanup_named_actors(name_prefix: str, num: int, namespace: str, *, call_cleanup: bool = True, kill: bool = True) -> None:
    """
    Best-effort cleanup for name_prefix_{i}. Optionally calls .cleanup() then ray.kill.
    """
    for i in range(int(num)):
        name = f"{name_prefix}_{i}"
        try:
            a = ray.get_actor(name, namespace=namespace)
        except ValueError:
            continue

        if call_cleanup:
            if hasattr(a, "cleanup"):
                ray.get(a.cleanup.remote())

        if kill:
            ray.kill(a)

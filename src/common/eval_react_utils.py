# src/common/eval_react_utils.py

"""
Utilities extracted from:
  experiments/eval_react_bird_interact_text_completion_ppo_dual_ray.py

Contains:
- Optional Ray-backed global rate limiter glue
- Cross-process cooldown file logic
- retry_api_call decorator (exponential backoff + global cooldown + Ray limiter integration)
- BudgetTracker

This module is intentionally dependency-light and safe to import in Ray workers.
"""

import os
import json
import time
import random
import re
from functools import wraps
from typing import Optional, Dict

# ---------------------------------------------------------------------------
# Optional Ray-backed global limiter (shared across cluster)
# ---------------------------------------------------------------------------
try:
    import ray  # type: ignore
except Exception:
    ray = None  # allows running without Ray

_RAY_GLOBAL_LIMITER = None


def set_ray_rate_limiter(handle) -> None:
    """Called once per process (e.g., inside ExperimentWrapper) to attach Ray limiter handle."""
    global _RAY_GLOBAL_LIMITER
    _RAY_GLOBAL_LIMITER = handle


def _ray_acquire_slot() -> None:
    """Proactive pacing using Ray limiter (no-op if not set)."""
    if ray is None or _RAY_GLOBAL_LIMITER is None:
        return
    try:
        wait_s = ray.get(_RAY_GLOBAL_LIMITER.acquire.remote())
        if wait_s and wait_s > 0:
            time.sleep(float(wait_s))
    except Exception:
        # best-effort
        return


def _ray_report_success() -> None:
    if ray is None or _RAY_GLOBAL_LIMITER is None:
        return
    try:
        _RAY_GLOBAL_LIMITER.report_success.remote()
    except Exception:
        return


def _ray_report_rate_limit(wait_s: float) -> float:
    """
    Tell limiter we hit 429; returns cooldown seconds to sleep.
    Falls back to local wait if limiter unavailable.
    """
    wait_s = float(max(1.0, wait_s))
    if ray is None or _RAY_GLOBAL_LIMITER is None:
        return wait_s
    try:
        remaining = ray.get(_RAY_GLOBAL_LIMITER.report_rate_limit.remote(wait_s))
        return float(max(0.0, remaining))
    except Exception:
        return wait_s


# ---------------------------------------------------------------------------
# Global rate-limit safety: cross-process cooldown file
# ---------------------------------------------------------------------------
_GLOBAL_API_COOLDOWN_ENV = "GLOBAL_API_COOLDOWN_FILE"


def _cooldown_file_path() -> str:
    """Return the shared cooldown file path (best-effort)."""
    p = os.getenv(_GLOBAL_API_COOLDOWN_ENV)
    if p:
        return p
    # Fallback: local working dir (single-process / dev)
    return os.path.join(os.getcwd(), ".global_api_cooldown.json")


def _read_cooldown_until(path: str) -> float:
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return float(data.get("cooldown_until", 0.0))
    except FileNotFoundError:
        return 0.0
    except Exception:
        # Corrupt file or partial write: ignore
        return 0.0


def _atomic_write_json(path: str, obj: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{random.randint(0, 1_000_000_000)}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _set_global_cooldown(seconds: float, *, reason: str, where: str) -> float:
    """Set a shared cooldown; returns the effective cooldown_until timestamp."""
    path = _cooldown_file_path()
    now = time.time()
    seconds = float(max(0.0, seconds))
    new_until = now + seconds

    old_until = _read_cooldown_until(path)
    effective_until = max(old_until, new_until)

    if effective_until > old_until + 1e-6:
        payload = {
            "cooldown_until": effective_until,
            "updated_at": now,
            "reason": reason,
            "where": where,
            "pid": os.getpid(),
            "rank": os.getenv("RANK") or os.getenv("LOCAL_RANK") or os.getenv("SLURM_PROCID"),
        }
        _atomic_write_json(path, payload)

    return effective_until


def _maybe_wait_for_global_cooldown() -> None:
    path = _cooldown_file_path()
    until = _read_cooldown_until(path)
    now = time.time()
    if until > now:
        sleep_s = until - now
        # Small jitter to avoid "thundering herd" wakeups across ranks
        sleep_s += random.uniform(0.0, min(1.0, sleep_s * 0.10))
        time.sleep(sleep_s)


def _extract_retry_after_seconds(exc: Exception) -> Optional[float]:
    """Best-effort extraction of Retry-After from exception object or message."""
    # 1) If openai error exposes response headers
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        ra = headers.get("Retry-After") or headers.get("retry-after")
        if ra is not None:
            return float(ra)
        ra_ms = headers.get("retry-after-ms") or headers.get("Retry-After-ms")
        if ra_ms is not None:
            return float(ra_ms) / 1000.0

    # 2) Parse common textual hints
    msg = str(exc)
    m = re.search(r"retry[- ]after\s*[:=]?\s*(\d+(?:\.\d+)?)\s*s", msg, flags=re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return None
    m = re.search(r"try again in\s*(\d+(?:\.\d+)?)\s*second", msg, flags=re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return None
    return None


def retry_api_call(max_retries=10, base_delay=2.0, max_delay=600.0):
    """
    Decorator for robust API calls with exponential backoff + cross-process cooldown.

    - On 429/rate-limit: writes a shared cooldown timestamp to GLOBAL_API_COOLDOWN_FILE
      so that all ranks / rollout workers back off together.
    - If Ray limiter is attached (set_ray_rate_limiter), uses cluster-global AIMD limiter instead.
    - On transient errors (5xx/timeout/connection): local exponential backoff only.
    - Fails fast on fatal errors (context length, auth, invalid request, content filter).
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            where = f"{func.__module__}.{func.__name__}"
            for attempt in range(int(max_retries)):
                # If another worker hit rate limit recently, respect shared cooldown
                # If Ray limiter is attached, use it (cluster-global). Otherwise fallback to file cooldown.
                if _RAY_GLOBAL_LIMITER is not None and ray is not None:
                    _ray_acquire_slot()
                else:
                    _maybe_wait_for_global_cooldown()

                try:
                    result = func(*args, **kwargs)
                    # Successful request -> let limiter slowly increase rpm
                    if _RAY_GLOBAL_LIMITER is not None and ray is not None:
                        _ray_report_success()
                    return result
                except Exception as e:
                    low = str(e).lower()

                    # Rate-limit (429) and transient errors — check BEFORE fatal
                    # because Azure sometimes returns 429 with type=invalid_request_error
                    is_rate_limit = ("429" in low) or ("rate limit" in low) or ("too many requests" in low) or ("throttle" in low)
                    is_transient = any(t in low for t in ["500", "502", "503", "504", "timeout", "connection", "temporarily unavailable", "server error", "backend error"])

                    if not (is_rate_limit or is_transient):
                        # FATAL ERRORS: do not retry
                        fatal_errors = [
                            "context_length_exceeded",
                            "content_filter",
                            "invalid_request_error",
                            "authentication_error",
                            "permission_denied",
                            "unauthorized",
                        ]
                        if any(f in low for f in fatal_errors):
                            raise

                    is_retryable = is_rate_limit or is_transient
                    if (not is_retryable) or (attempt >= int(max_retries) - 1):
                        raise

                    retry_after = _extract_retry_after_seconds(e) if is_rate_limit else None
                    wait_s = float(retry_after) if retry_after is not None else float(base_delay) * (2 ** attempt)
                    wait_s = min(max(1.0, wait_s), float(max_delay))

                    # Jitter to spread retries
                    wait_s = wait_s + random.uniform(0.0, min(5.0, wait_s * 0.10))

                    if is_rate_limit:
                        if _RAY_GLOBAL_LIMITER is not None and ray is not None:
                            # Report a short cooldown to the global limiter (halves RPM + brief pause for other workers),
                            # but this worker sleeps its full retry-after. Avoids one 429 freezing all workers for 30s.
                            _ray_report_rate_limit(min(wait_s, 5.0))
                            remaining = wait_s
                            print(f"[API Warning] Rate limit in {where}. Worker sleeping ~{remaining:.1f}s (attempt {attempt+1}/{max_retries}).")
                            time.sleep(remaining)
                        else:
                            # Fallback: file-based cooldown (single machine / shared filesystem)
                            effective_until = _set_global_cooldown(wait_s, reason="rate_limit", where=where)
                            remaining = max(0.0, effective_until - time.time())
                            print(f"[API Warning] Rate limit in {where}. Cooling down for ~{remaining:.1f}s (attempt {attempt+1}/{max_retries}).")
                            time.sleep(remaining)
                    else:
                        print(f"[API Warning] Transient API error in {where}: '{low[:80]}...'. Retrying in {wait_s:.1f}s (attempt {attempt+1}/{max_retries})")
                        time.sleep(wait_s)

            # Should not reach here
            raise RuntimeError(f"{where}: exceeded retries unexpectedly")
        return wrapper
    return decorator


class BudgetTracker:
    """Class to track and manage the agent cost budget."""

    def __init__(
        self,
        env_interact_budget=3,
        submit_budget=3,
        amb_resolve_budget=0,  # Will be calculated based on ambiguities
        user_patience_budget=10
    ):
        self.env_interact_budget = env_interact_budget
        self.submit_budget = submit_budget
        self.amb_resolve_budget = amb_resolve_budget
        self.user_patience_budget = user_patience_budget

        self.total_budget = (
            self.env_interact_budget +
            self.submit_budget +
            self.amb_resolve_budget +
            self.user_patience_budget
        )

        self.remaining_budget = self.total_budget
        self.env_interact_used = 0
        self.submit_used = 0
        self.amb_resolve_used = 0
        self.user_patience_used = 0
        self.force_submit = False

        self.action_costs = {
            "ask": 2,
            "submit": 3,
            "execute": 1,
            "get_schema": 1,
            "get_all_column_meanings": 1,
            "get_column_meaning": 0.5,
            "get_all_external_knowledge_names": 0.5,
            "get_knowledge_definition": 0.5,
            "get_all_knowledge_definitions": 1
        }

    def calculate_amb_resolve_budget(self, amb_data, verbose):
        amb_count = 0
        if "user_query_ambiguity" in amb_data:
            if "critical_ambiguity" in amb_data["user_query_ambiguity"]:
                amb_count += len(amb_data["user_query_ambiguity"]["critical_ambiguity"])
        if "knowledge_ambiguity" in amb_data:
            amb_count += len(amb_data["knowledge_ambiguity"])

        self.amb_resolve_budget = amb_count * 2

        self.total_budget = (
            self.env_interact_budget +
            self.submit_budget +
            self.amb_resolve_budget +
            self.user_patience_budget
        )

        if verbose:
            print(f"""
                Total budget: {self.total_budget}
                Remaining budget: {self.remaining_budget}
                Env interact budget: {self.env_interact_budget}
                Submit budget: {self.submit_budget}
                Amb resolve budget: {self.amb_resolve_budget}
                User patience budget: {self.user_patience_budget}
                """)

        self.remaining_budget = self.total_budget
        return self.amb_resolve_budget

    def update_budget(self, action):
        action_type = action.split("(")[0] if "(" in action else action
        cost = self.action_costs.get(action_type, 0)

        if self.force_submit:
            if action_type != "submit":
                return self.remaining_budget
            self.submit_used += cost
            self.remaining_budget -= cost
            return self.remaining_budget

        if action_type in [
            "execute", "get_schema", "get_all_column_meanings",
            "get_column_meaning", "get_all_external_knowledge_names",
            "get_knowledge_definition", "get_all_knowledge_definitions"
        ]:
            self.env_interact_used += cost
        elif action_type == "submit":
            self.submit_used += cost
        elif action_type == "ask":
            self.user_patience_used += cost

        self.remaining_budget -= cost
        return self.remaining_budget

    def get_budget_info(self):
        return {"total_budget": self.total_budget, "remaining_budget": self.remaining_budget}

    def is_depleted(self):
        return self.remaining_budget <= 0

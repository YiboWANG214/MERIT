# episode_memory_ppo_ray.py

import json
import time
import random
import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import os
import glob
from openai import AzureOpenAI, OpenAI
import re

from src.llm_utils.config_azure import model_config as azure_model_config
from src.llm_utils.config_openai import model_config as openai_model_config
from src.llm_utils.config_cortex import model_config as cortex_model_config

def _parse_proc_rank_from_filename(path: str) -> int:
    m = re.search(r"_p(\d+)\.jsonl$", os.path.basename(path))
    return int(m.group(1)) if m else -1


class EpisodeMemory:
    """Represents a single episode's memory entry."""

    def __init__(
        self,
        idx: int,
        query: str,
        interaction_history: List[Dict],
        reward: Optional[float],
        phase1_completed: Optional[bool],
        phase2_completed: Optional[bool],
        success_strategies: List[str],
        failure_reasons: List[str],
        key_insights: str,
        timestamp: str = None,
        is_positive: bool = False,
        info_gaps_resolved: Optional[List[Dict]] = None,
        is_partial_positive: bool = False,
        meta: Optional[Dict] = None
    ):
        self.idx = idx
        self.query = query
        self.interaction_history = interaction_history
        self.reward = reward
        self.phase1_completed = phase1_completed
        self.phase2_completed = phase2_completed
        self.success_strategies = success_strategies
        self.failure_reasons = failure_reasons
        self.key_insights = key_insights
        self.timestamp = timestamp or datetime.now().isoformat()
        self.query_embedding = None
        self.is_positive = is_positive
        self.info_gaps_resolved = info_gaps_resolved or []
        self.is_partial_positive = is_partial_positive
        self.meta = meta or {}

    def to_dict(self):
        """Convert to dictionary for storage."""
        return {
            "idx": self.idx,
            "query": self.query,
            "interaction_history": self.interaction_history,
            "reward": self.reward,
            "phase1_completed": self.phase1_completed,
            "phase2_completed": self.phase2_completed,
            "success_strategies": self.success_strategies,
            "failure_reasons": self.failure_reasons,
            "key_insights": self.key_insights,
            "timestamp": self.timestamp,
            "query_embedding": self.query_embedding.tolist() if self.query_embedding is not None else None,
            "is_positive": self.is_positive,
            "info_gaps_resolved": self.info_gaps_resolved,
            "is_partial_positive": self.is_partial_positive,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: Dict):
        """Create from dictionary."""
        memory = cls(
            idx=data["idx"],
            query=data["query"],
            interaction_history=data["interaction_history"],
            reward=data.get("reward", None),
            phase1_completed=data.get("phase1_completed", None),
            phase2_completed=data.get("phase2_completed", None),
            success_strategies=data.get("success_strategies", []),
            failure_reasons=data.get("failure_reasons", []),
            key_insights=data.get("key_insights", ""),
            timestamp=data.get("timestamp"),
            is_positive=data.get("is_positive", False),
            info_gaps_resolved=data.get("info_gaps_resolved", []),
            is_partial_positive=data.get("is_partial_positive", False),
            meta=data.get("meta", {}),  # <--- LOAD IT
        )
        if data.get("query_embedding"):
            memory.query_embedding = np.array(data["query_embedding"])
        elif data.get("embedding"):
            memory.query_embedding = np.array(data["embedding"])
        return memory

    def get_query_for_embedding(self):
        """Text for retrieval embedding - query only."""
        return f"Query: {self.query}"


class LongTermMemorySystem:
    """
    Long-term memory system using process-specific JSONL files for distributed training.
    Each process writes to its own file, enabling parallel training without conflicts.

    Implementation-side efficiency improvements:
      - Incremental on-demand loader: only reads newly appended bytes per shard.
      - Cached, normalized embedding matrix for fast cosine similarity via dot-product.
      - Small LRU-ish cache for query embeddings to reduce Azure embedding calls.
    """

    def __init__(
        self,
        memory_file: str,
        provider: str = "openai",
        client=None,
        llm_model: str = None,
        embedding_model: str = None,
        azure_endpoint: str = None,
        api_key: str = None,
        api_version: str = "",
        max_memories: int = 1000,
        top_k: int = 5,
        process_rank: int = 0
    ):
        """
        Initialize the memory system with process-specific file handling.

        Args:
            memory_file: Base path for memory files (e.g., "memories.json")
            provider: LLM provider, either "openai" or "azure". Used to pick the
                right config and embedding model default when client is not provided.
            client: Pre-built OpenAI/AzureOpenAI client. If provided, it is used
                directly and all config/key/endpoint args are ignored.
            embedding_model: Embedding model name. Defaults to "zeev-embeddings" for azure if not specified.
            azure_endpoint: Endpoint URL (base_url for openai, azure_endpoint for azure).
                Ignored when client is provided.
            api_key: API key. Ignored when client is provided.
            api_version: API version. Ignored when client is provided.
            max_memories: Maximum number of memories to keep (legacy, not enforced)
            top_k: Number of top memories to retrieve
            process_rank: Process rank for distributed training (default 0)
        """
        # Store base path and derive process-specific path
        self.memory_file_base = memory_file
        self.process_rank = process_rank

        # Directory
        self.base_dir = os.path.dirname(memory_file) or "."

        # Get the filename without extension, e.g., "ppo_learned_memories" or "ppo_learned_memories_epoch1_p0"
        temp_base_name = os.path.splitext(os.path.basename(memory_file))[0]

        # First strip process suffix _p<digits> to get base_name
        # e.g. "ppo_learned_memories_epoch1_p0" -> "ppo_learned_memories_epoch1"
        p_match = re.search(r'_p\d+$', temp_base_name)
        if p_match:
            self.base_name = temp_base_name[:p_match.start()]
        else:
            self.base_name = temp_base_name

        # Now strip epoch suffix _epoch<digits> from base_name to get global_base_name
        # e.g. "ppo_learned_memories_epoch1" -> "ppo_learned_memories"
        epoch_match = re.search(r'_epoch\d+$', self.base_name)
        if epoch_match:
            self.global_base_name = self.base_name[:epoch_match.start()]
        else:
            self.global_base_name = self.base_name

        # Create process-specific filename using the *cleaned* base name
        # Example: "./outputs/ppo_runs/ppo_learned_memories_epoch1_p0.jsonl"
        self.memory_file = os.path.join(
            self.base_dir,
            f"{self.base_name}_p{process_rank}.jsonl"
        )

        self.provider = provider.lower()
        self.max_memories = max_memories
        self.top_k = top_k

        if not llm_model:
            raise ValueError("llm_model must be specified for LongTermMemorySystem (used in insight extraction)")
        self.llm_model = llm_model

        if client is not None:
            self.client = client
            if self.provider == "azure":
                self.embedding_model = embedding_model or azure_model_config.get("azure_openai", {}).get("embedding_model") or "zeev-embeddings"
            elif self.provider == "cortex":
                self.embedding_model = embedding_model or "zeev-embeddings"
            else:
                self.embedding_model = embedding_model or openai_model_config.get("openai", {}).get("embedding_model")
                if not self.embedding_model:
                    raise ValueError("embedding_model must be set either as an argument or via config_openai.py 'openai.embedding_model'")
        elif self.provider == "azure":
            cfg = azure_model_config.get("azure_openai", {})
            self.embedding_model = embedding_model or cfg.get("embedding_model") or "zeev-embeddings"
            self.client = AzureOpenAI(
                azure_endpoint=azure_endpoint or cfg.get("endpoint") or os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("AZURE_OPENAI_BASE"),
                api_key=api_key or cfg.get("api_key") or os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_KEY"),
                api_version=api_version or cfg.get("api_version") or os.getenv("AZURE_OPENAI_API_VERSION") or "2024-02-15-preview",
            )
        elif self.provider == "cortex":
            cortex_cfg = cortex_model_config.get("cortex", {})
            self.client = OpenAI(
                api_key=api_key or cortex_cfg.get("api_key") or os.getenv("SNOWFLAKE_PAT"),
                base_url=azure_endpoint or cortex_cfg.get("base_url") or os.getenv("SNOWFLAKE_CORTEX_BASE_URL"),
            )
            azure_cfg = azure_model_config.get("azure_openai", {})
            self.embedding_model = embedding_model or azure_cfg.get("embedding_model") or "zeev-embeddings"
            self._embedding_client = AzureOpenAI(
                azure_endpoint=azure_cfg.get("endpoint") or os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("AZURE_OPENAI_BASE"),
                api_key=azure_cfg.get("api_key") or os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_KEY"),
                api_version=azure_cfg.get("api_version") or os.getenv("AZURE_OPENAI_API_VERSION") or "2024-02-15-preview",
            )
        else:  # "openai"
            cfg = openai_model_config.get("openai", {})
            self.embedding_model = embedding_model or cfg.get("embedding_model")
            if not self.embedding_model:
                raise ValueError("embedding_model must be set either as an argument or via config_openai.py 'openai.embedding_model'")
            self.client = OpenAI(
                api_key=api_key or cfg.get("api_key") or os.getenv("OPENAI_API_KEY"),
                base_url=azure_endpoint or cfg.get("base_url") or os.getenv("OPENAI_BASE_URL"),
                default_headers={"api_version": api_version or cfg.get("api_version") or os.getenv("OPENAI_API_VERSION") or "2024-02-15-preview"},
            )

        self._mem_cache: List[EpisodeMemory] = []
        self._emb_matrix: Optional[np.ndarray] = None     # shape (N, D), float32, L2-normalized rows
        self._file_offsets: Dict[str, int] = {}           # per-file byte offsets (binary)
        self._embedding_dim: int = 1536                   # fallback; updated on first real embedding
        self._query_emb_cache: Dict[str, np.ndarray] = {} # text -> embedding (float32)
        self._query_emb_cache_order: List[str] = []       # simple FIFO for eviction
        self._query_emb_cache_max: int = 2048

        print(f"[Process {process_rank}] Memory system initialized")
        print(f"[Process {process_rank}] Writing to: {self.memory_file}")
        if self.global_base_name != self.base_name:
            print(
                f"[Process {process_rank}] Reading from pattern: "
                f"{self.base_dir}/{self.global_base_name}_epoch*_p*.jsonl"
            )
        else:
            print(
                f"[Process {process_rank}] Reading from pattern: "
                f"{self.base_dir}/{self.base_name}_p*.jsonl"
            )
        if self.base_name.endswith("_inference"):
            print(f"[Process {process_rank}] Also reading training files (inference mode)")

    _GLOBAL_API_COOLDOWN_ENV = "GLOBAL_API_COOLDOWN_FILE"

    def _derive_names(self, memory_file: str) -> Tuple[str, str, str]:
        """
        Given a memory_file path (possibly containing _epochN and/or _pR),
        return (base_dir, base_name, global_base_name) exactly like __init__ does.
        """
        base_dir = os.path.dirname(memory_file) or "."
        temp_base_name = os.path.splitext(os.path.basename(memory_file))[0]

        # strip _p<digits>
        p_match = re.search(r"_p\d+$", temp_base_name)
        if p_match:
            base_name = temp_base_name[:p_match.start()]
        else:
            base_name = temp_base_name

        # strip _epoch<digits>
        epoch_match = re.search(r"_epoch\d+$", base_name)
        if epoch_match:
            global_base_name = base_name[:epoch_match.start()]
        else:
            global_base_name = base_name

        return base_dir, base_name, global_base_name

    def set_write_path(self, memory_file: str, *, process_rank: Optional[int] = None) -> None:
        """
        Rotate the *writer* file to a new epoch file WITHOUT resetting caches.
        This is the key fix: keep _file_offsets/_mem_cache/_emb_matrix across epochs.
        """
        if process_rank is not None:
            self.process_rank = int(process_rank)

        base_dir, base_name, global_base_name = self._derive_names(memory_file)

        self.memory_file_base = memory_file
        self.base_dir = base_dir
        self.base_name = base_name
        self.global_base_name = global_base_name

        self.memory_file = os.path.join(self.base_dir, f"{self.base_name}_p{self.process_rank}.jsonl")

        os.makedirs(os.path.dirname(self.memory_file) or ".", exist_ok=True)
        if not os.path.exists(self.memory_file):
            open(self.memory_file, "a").close()

        # Initialize offset for this new writer file if we haven't seen it yet.
        # (Do NOT touch offsets for old files; those are what prevent rereads.)
        if self.memory_file not in self._file_offsets:
            try:
                self._file_offsets[self.memory_file] = int(os.path.getsize(self.memory_file))
            except Exception:
                self._file_offsets[self.memory_file] = 0

        print(f"[Process {self.process_rank}] Switched writing to: {self.memory_file}")

    def _cooldown_file_path(self) -> str:
        """Shared cooldown file across ranks/rollout workers (best-effort)."""
        p = os.getenv(self._GLOBAL_API_COOLDOWN_ENV)
        if p:
            return p
        # Fallback: colocate next to memory files for single-node runs
        return os.path.join(self.base_dir, "api_cooldown.json")

    def _read_cooldown_until(self) -> float:
        path = self._cooldown_file_path()
        try:
            with open(path, "r") as f:
                data = json.load(f)
            return float(data.get("cooldown_until", 0.0))
        except FileNotFoundError:
            return 0.0
        except Exception:
            return 0.0

    def _atomic_write_json(self, path: str, obj: Dict) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}.{random.randint(0, 1_000_000_000)}"
        with open(tmp, "w") as f:
            json.dump(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _set_global_cooldown(self, seconds: float, *, reason: str, where: str) -> float:
        path = self._cooldown_file_path()
        now = time.time()
        seconds = float(max(0.0, seconds))
        new_until = now + seconds

        old_until = self._read_cooldown_until()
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
            self._atomic_write_json(path, payload)

        return effective_until

    def _maybe_wait_for_global_cooldown(self) -> None:
        until = self._read_cooldown_until()
        now = time.time()
        if until > now:
            sleep_s = until - now
            # add small jitter
            sleep_s += random.uniform(0.0, min(1.0, sleep_s * 0.10))

            # IMPORTANT: show when we're sleeping for a noticeable amount of time
            if sleep_s >= 5.0:
                print(f"[API Cooldown] Sleeping {sleep_s:.1f}s due to global cooldown file: {self._cooldown_file_path()}")

            time.sleep(sleep_s)


    @staticmethod
    def _extract_retry_after_seconds(exc: Exception) -> Optional[float]:
        """Best-effort Retry-After extraction from exception object or message."""
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None) if resp is not None else None
        if headers:
            ra = headers.get("Retry-After") or headers.get("retry-after")
            if ra is not None:
                return float(ra)
            ra_ms = headers.get("retry-after-ms") or headers.get("Retry-After-ms")
            if ra_ms is not None:
                return float(ra_ms) / 1000.0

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

    def _call_with_retry(self, fn, *, what: str, max_retries: int = 6, base_delay: float = 2.0, max_delay: float = 120.0):
        """Retry wrapper with shared cooldown on rate limits."""
        where = f"LongTermMemorySystem.{what}"
        for attempt in range(int(max_retries)):
            self._maybe_wait_for_global_cooldown()
            try:
                return fn()
            except Exception as e:
                low = str(e).lower()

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

                is_rate_limit = ("429" in low) or ("rate limit" in low) or ("too many requests" in low) or ("throttle" in low)
                is_transient = any(t in low for t in ["500", "502", "503", "504", "timeout", "connection", "temporarily unavailable", "server error"])
                is_retryable = is_rate_limit or is_transient

                if (not is_retryable) or (attempt >= int(max_retries) - 1):
                    raise

                retry_after = self._extract_retry_after_seconds(e) if is_rate_limit else None
                wait_s = float(retry_after) if retry_after is not None else float(base_delay) * (2 ** attempt)
                wait_s = min(max(1.0, wait_s), float(max_delay))
                wait_s = wait_s + random.uniform(0.0, min(5.0, wait_s * 0.10))

                if is_rate_limit:
                    effective_until = self._set_global_cooldown(wait_s, reason="rate_limit", where=where)
                    remaining = max(0.0, effective_until - time.time())
                    print(f"[API Warning] Rate limit in {where}. Cooling down for ~{remaining:.1f}s (attempt {attempt+1}/{max_retries}).")
                    time.sleep(remaining)
                else:
                    print(f"[API Warning] Transient API error in {where}: '{low[:80]}...'. Retrying in {wait_s:.1f}s (attempt {attempt+1}/{max_retries})")
                    time.sleep(wait_s)

        raise RuntimeError(f"{where}: exceeded retries unexpectedly")
    def _get_embedding_uncached(self, text: str) -> np.ndarray:
        """Get embedding for text using Azure OpenAI (uncached)."""
        emb_client = getattr(self, "_embedding_client", self.client)
        try:
            response = self._call_with_retry(
                lambda: emb_client.embeddings.create(
                    input=text,
                    model=self.embedding_model,
                ),
                what="embeddings",
            )
            emb = np.array(response.data[0].embedding, dtype=np.float32)
            if emb.size > 0:
                self._embedding_dim = int(emb.size)
            return emb
        except Exception as e:
            print(f"Error getting embedding: {e}")
            return np.zeros(self._embedding_dim, dtype=np.float32)

    def _get_embedding(self, text: str) -> np.ndarray:
        """
        Cached embedding getter (keeps original name to minimize changes elsewhere).
        Small FIFO cache avoids repeated Azure calls for repeated queries.
        """
        emb = self._query_emb_cache.get(text)
        if emb is not None:
            return emb

        emb = self._get_embedding_uncached(text)
        # Insert into cache
        self._query_emb_cache[text] = emb
        self._query_emb_cache_order.append(text)
        # Evict old entries if needed
        if len(self._query_emb_cache_order) > self._query_emb_cache_max:
            old = self._query_emb_cache_order.pop(0)
            self._query_emb_cache.pop(old, None)
        return emb

    @staticmethod
    def _normalize_vec(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        if n <= 1e-12:
            return v.astype(np.float32, copy=False)
        return (v / n).astype(np.float32, copy=False)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    def _extract_insights_from_episode(self, episode_data: Dict) -> Tuple[List[str], List[str], str, List[Dict]]:
        """
        Use GPT-4o to analyze an episode with truncated history.
        Returns: (success_strategies, failure_reasons, key_insights, info_gaps_resolved)
        """
        try:
            # Create a condensed version of interaction history
            condensed_history = []
            seen_schemas = False
            seen_column_meanings = False

            for turn in episode_data.get("interaction_history", []):
                turn_summary = {
                    "turn": turn.get("turn"),
                    "function": turn.get("function_name"),
                    "action": turn.get("action", "")[:200],
                }

                func_name = turn.get("function_name", "")

                if func_name == "get_schema":
                    if not seen_schemas:
                        turn_summary["observation"] = "Retrieved database schema (truncated)"
                        seen_schemas = True
                    else:
                        continue

                elif func_name == "get_all_column_meanings":
                    if not seen_column_meanings:
                        turn_summary["observation"] = "Retrieved column meanings (truncated)"
                        seen_column_meanings = True
                    else:
                        continue

                elif func_name == "execute":
                    obs = turn.get("observation", "")
                    lines = obs.split('\n')[:5]
                    turn_summary["sql"] = turn.get("function_args", {}).get("sql", "")[:500]
                    turn_summary["observation"] = '\n'.join(lines)

                elif func_name == "ask":
                    turn_summary["question"] = turn.get("function_args", {}).get("question", "")
                    obs = turn.get("observation", "")
                    turn_summary["user_response"] = obs.split("[SYSTEM NOTE")[0][:300]

                elif func_name == "submit":
                    turn_summary["sql"] = turn.get("function_args", {}).get("sql", "")
                    turn_summary["observation"] = turn.get("observation", "")[:500]

                else:
                    obs = turn.get("observation", "")
                    turn_summary["observation"] = obs.split("[SYSTEM NOTE")[0][:200]

                condensed_history.append(turn_summary)

            interaction_summary = json.dumps(condensed_history, indent=2, ensure_ascii=False)

            # Truncate if too long
            max_chars = 50000
            if len(interaction_summary) > max_chars:
                interaction_summary = (
                    interaction_summary[:max_chars//2] +
                    "\n\n... [MIDDLE TRUNCATED] ...\n\n" +
                    interaction_summary[-max_chars//2:]
                )

            reward = episode_data.get("reward", 0)
            phase1 = episode_data.get("phase1_completed", False)
            phase2 = episode_data.get("phase2_completed", False)
            query_text = episode_data.get("query", "")

            system_prompt = (
                "You are an expert LLM coach analyzing the behavior of an autonomous SQL reasoning agent.\n"
                "The agent can operate in two contexts:\n"
                "  • **Environment tools**: execute, get_schema, get_all_column_meanings, "
                "get_column_meaning, get_all_external_knowledge_names, get_knowledge_definition, "
                "get_all_knowledge_definitions.\n"
                "  • **User tools**: ask (ask clarification), submit (final submission).\n\n"
                "Your goal is to extract reasoning insights that help the agent learn *how to plan tool usage* "
                "based on the query type and difficulty.\n\n"
                "You will analyze one complete episode that includes:\n"
                " - The query and reward results.\n"
                " - A chronological record of the agent's tool calls and observations.\n\n"
                "Your analysis must address:\n"
                "1. **Success Strategies** – short bullet points (2–4) summarizing what the agent did right.\n"
                "2. **Failure Reasons** – short bullet points (2–4) describing what went wrong.\n"
                "3. **Key Insights** – a concise paragraph that integrates:\n"
                "   • Whether the query was **read-only** or **CRUD**.\n"
                "   • Whether it was **easy** or **difficult**.\n"
                "   • The agent's **behavioral mode**: conservative (asks user clarifications) "
                "or aggressive (experiments and self-corrects).\n"
                "   • Guidance for future similar queries: when to clarify vs. when to explore.\n\n"
                "Additionally, extract **info_gaps** resolved in this episode. Only include a gap if:\n"
                " - The agent explicitly used `ask(...)` to request clarification, AND\n"
                " - The user answered clearly with information that changed SQL semantics or plan.\n"
                "For each gap, emit a compact object:\n"
                "{\n"
                '  "gap_key": "<normalized label like bin_boundaries|metric_definition|time_window|join_key|null_handling|stdev_variant|timezone>",\n'
                '  "agent_question": "<short paraphrase of ask()>",\n'
                '  "user_answer": "<short distilled answer>",\n'
                '  "why_important": "<one sentence on how it affects SQL>",\n'
                '  "resolution_signature": "<normalized key:value pairs, e.g., bins=low<50,mid50-80,high>80>",\n'
                '  "confidence": "low|medium|high",\n'
                '  "scope": "query_specific|reusable"\n'
                "}\n\n"
                "Respond in **JSON only**:\n"
                "{\n"
                '  "success_strategies": ["..."],\n'
                '  "failure_reasons": ["..."],\n'
                '  "key_insights": "...",\n'
                '  "info_gaps_resolved": [\n'
                '    {\n'
                '      "key": "snake_case label describing the gap. Prefer one of: '
                'classification_scheme, metric_definition, grouping_rules, bin_boundaries, '
                'time_window, join_keys, null_handling, deduplication_rule, filter_scope, '
                'timezone_granularity. If none fit, use a precise, custom snake_case label '
                '(e.g., stdev_variant, sampling_ratio, outlier_policy). Do NOT use generic '
                'values like \\"other\\".",\n'
                '      "question": "short agent question",\n'
                '      "user_answer": "short canonical answer",\n'
                '      "why_useful": "how it changed SQL/logic",\n'
                '      "used_in": "brief evidence (e.g., final SQL CASE bins)",\n'
                '      "scope": "generalizable | this_query_only",\n'
                '      "confidence": "high | medium | low"\n'
                '    }\n'
                '  ]\n'
                "}"
            )

            user_prompt = (
                f"Query: {query_text}\n\n"
                f"Episode Info:\n"
                f"- Reward: {reward}\n"
                f"- Phase 1 Completed: {phase1}\n"
                f"- Phase 2 Completed: {phase2}\n\n"
                f"Condensed Interaction History:\n{interaction_summary}"
            )

            response = self._call_with_retry(
                lambda: self.client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.4,
                max_completion_tokens=2000,
            ),
            what="insights",
            )

            # raw_content = response.choices[0].message.content.strip()
            if hasattr(response, 'choices'):
                raw_content = response.choices[0].message.content.strip()
            elif isinstance(response, str):
                # Fallback if the client wrapper returns a string directly
                raw_content = response.strip()
            else:
                # Fallback for unknown object structure
                raw_content = str(response)

            cleaned = re.sub(r"^```(?:json)?|```$", "", raw_content, flags=re.MULTILINE).strip()

            try:
                result = json.loads(cleaned)
            except json.JSONDecodeError:
                print("⚠️ GPT output was not valid JSON. Raw content below:")
                print(raw_content)
                result = {
                    "success_strategies": [],
                    "failure_reasons": ["JSON parsing failed"],
                    "key_insights": raw_content,
                    "info_gaps_resolved": []
                }

            success_strategies = result.get("success_strategies", [])
            failure_reasons = result.get("failure_reasons", [])
            key_insights = result.get("key_insights", "")
            info_gaps_resolved = result.get("info_gaps_resolved", [])

            return success_strategies, failure_reasons, key_insights, info_gaps_resolved

        except Exception as e:
            import traceback
            print("❌ Exception in _extract_insights_from_episode:")
            print(traceback.format_exc())
            return [], ["LLM insight extraction failed"], "Failed to generate insights from GPT", []


    def _list_memory_files(self) -> List[str]:
        """
        Load all the files from training (all epochs) (and inference).
        """
        patterns: List[str] = []
        patterns.append(os.path.join(self.base_dir, f"{self.base_name}_p*.jsonl"))
        patterns.append(os.path.join(self.base_dir, f"{self.global_base_name}_epoch*_p*.jsonl"))

        if self.base_name.endswith("_inference"):
            train_base = self.base_name[:-len("_inference")]
            if train_base.endswith("_"):
                train_base = train_base[:-1]
            patterns.append(os.path.join(self.base_dir, f"{train_base}_p*.jsonl"))
            patterns.append(os.path.join(self.base_dir, f"{train_base}_epoch*_p*.jsonl"))

        files = sorted({p for pat in patterns for p in glob.glob(pat)})

        # 🔧 NEW: exclude step-wise memory shards, which have a different schema
        filtered = []
        for p in files:
            base = os.path.basename(p)
            # step-wise shards look like "..._step_p{rank}.jsonl"
            if "_step_" in base:
                continue
            filtered.append(p)

        return filtered

    def _refresh_cache(self) -> None:
        process_files = self._list_memory_files()
        if not process_files:
            return

        new_mems: List[EpisodeMemory] = []
        new_embs: List[np.ndarray] = []

        for process_file in process_files:
            if not os.path.exists(process_file):
                continue

            m = re.search(r"_p(\d+)\.jsonl$", os.path.basename(process_file))
            file_proc_rank = int(m.group(1)) if m else -1

            offset = int(self._file_offsets.get(process_file, 0))
            file_size = os.path.getsize(process_file)
            if offset >= file_size:
                continue

            with open(process_file, "rb") as f:
                f.seek(offset)

                while True:
                    line_start = f.tell()
                    line = f.readline()
                    if not line:
                        break

                    # partial write at EOF => rewind and retry later
                    if not line.endswith(b"\n"):
                        f.seek(line_start)
                        break

                    raw = line.strip()
                    if not raw:
                        continue

                    try:
                        mem_data = json.loads(raw.decode("utf-8"))
                    except json.JSONDecodeError:
                        print(f"⚠️ Corrupt JSON line in {process_file} @ byte {line_start}, skipping.")
                        continue

                    try:
                        memory = EpisodeMemory.from_dict(mem_data)
                    except Exception as e:
                        print(f"⚠️ Bad memory object in {process_file} @ byte {line_start}: {e}")
                        continue

                    setattr(memory, "_process_rank", file_proc_rank)
                    new_mems.append(memory)

                    emb = getattr(memory, "query_embedding", None)
                    if emb is not None:
                        emb = np.asarray(emb, dtype=np.float32)
                        if emb.size > 0:
                            if self._embedding_dim != int(emb.size):
                                self._embedding_dim = int(emb.size)
                            new_embs.append(self._normalize_vec(emb))
                        else:
                            new_embs.append(np.zeros(self._embedding_dim, dtype=np.float32))
                    else:
                        new_embs.append(np.zeros(self._embedding_dim, dtype=np.float32))

                # IMPORTANT: always advance offset to current read position
                self._file_offsets[process_file] = int(f.tell())

        if not new_mems:
            return

        self._mem_cache.extend(new_mems)

        if new_embs:
            # If you ever had mixed embedding dims, this would explode.
            # In practice embeddings should be consistent (e.g. 1536).
            new_mat = np.vstack(new_embs).astype(np.float32, copy=False)
            if self._emb_matrix is None:
                self._emb_matrix = new_mat
            else:
                self._emb_matrix = np.concatenate([self._emb_matrix, new_mat], axis=0)


    def _append_memory_to_file(self, memory: EpisodeMemory):
        """
        Append a single memory to the process-specific JSONL file.
        JSONL format: one JSON object per line, easy to append.
        Thread-safe for single process (no locking needed across processes).
        """
        os.makedirs(os.path.dirname(self.memory_file) or ".", exist_ok=True)

        with open(self.memory_file, 'a', encoding="utf-8") as f:
            json.dump(memory.to_dict(), f, ensure_ascii=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())

        # Update local cache immediately (avoid re-reading our own line)
        self._file_offsets[self.memory_file] = int(os.path.getsize(self.memory_file))

        # Local cache update
        setattr(memory, "_process_rank", self.process_rank)
        self._mem_cache.append(memory)
        emb = getattr(memory, "query_embedding", None)
        if emb is not None:
            emb = np.asarray(emb, dtype=np.float32)
            if emb.size > 0:
                if self._embedding_dim != int(emb.size):
                    self._embedding_dim = int(emb.size)
                row = self._normalize_vec(emb).reshape(1, -1)
            else:
                row = np.zeros((1, self._embedding_dim), dtype=np.float32)
        else:
            row = np.zeros((1, self._embedding_dim), dtype=np.float32)

        if self._emb_matrix is None:
            self._emb_matrix = row
        else:
            self._emb_matrix = np.concatenate([self._emb_matrix, row], axis=0)


    def add_memory(self, episode_data: Dict, query: str, meta: Optional[Dict] = None):
            """
            Add a new episode to memory - IMMEDIATELY write to disk.
            """
            success_strategies, failure_reasons, key_insights, info_gaps_resolved = \
                self._extract_insights_from_episode(episode_data)

            phase1_completed = episode_data.get("phase1_completed", False)
            phase2_completed = episode_data.get("phase2_completed", False)

            is_positive = bool(phase1_completed and phase2_completed)
            is_partial_positive = bool((phase1_completed or phase2_completed) and not (phase1_completed and phase2_completed))

            memory = EpisodeMemory(
                idx=episode_data["idx"],
                query=query,
                interaction_history=episode_data.get("interaction_history", []),
                reward=episode_data.get("reward", 0),
                phase1_completed=phase1_completed,
                phase2_completed=phase2_completed,
                success_strategies=success_strategies,
                failure_reasons=failure_reasons,
                key_insights=key_insights,
                is_positive=is_positive,
                info_gaps_resolved=info_gaps_resolved,
                is_partial_positive=is_partial_positive,
                meta=meta  # <--- PASS IT
            )

            query_text = memory.get_query_for_embedding()
            memory.query_embedding = self._get_embedding(query_text)

            self._append_memory_to_file(memory)
            print(f"[Process {self.process_rank}] Memory added (idx={episode_data['idx']})")

    def add_memory_cold_start(self, episode_data: Dict, query: str):
        """
        Add a cold-start episode - IMMEDIATELY write to disk.
        Cold-start memories have no outcome/insights.
        """
        memory = EpisodeMemory(
            idx=episode_data["idx"],
            query=query,
            interaction_history=episode_data.get("interaction_history", []),
            reward=None,
            phase1_completed=None,
            phase2_completed=None,
            success_strategies=[],
            failure_reasons=[],
            key_insights="",
            is_positive=False,
            info_gaps_resolved=[],
            is_partial_positive=False
        )

        query_text = memory.get_query_for_embedding()
        memory.query_embedding = self._get_embedding(query_text)

        self._append_memory_to_file(memory)
        print(f"[Process {self.process_rank}] Cold-start memory added (idx={episode_data['idx']})")

    # def _load_all_memories_from_disk(self) -> List[EpisodeMemory]:
    #     """
    #     Backward-compatible full loader (now uses the incremental cache under the hood).
    #     """
    #     self._refresh_cache()
    #     return list(self._mem_cache)

    def retrieve_top_k_candidates(
        self,
        query: str,
        k_candidates: int = 50,
        dedup_best_per_example: bool = True,
        positive_only: bool = True,
        exclude_query_text: Optional[str] = None,
    ) -> List[EpisodeMemory]:
        """
        Retrieve top-k candidates with robust tie-breaking.
        Hierarchy: Similarity > Reward > Recency (Epoch)

        Self-retrieval is suppressed by text matching: candidates whose stored
        ``query`` text (case/whitespace-normalized) matches the current query
        are dropped.  This is robust across different dataset files/orderings
        (unlike positional-index matching which breaks when training and eval
        use different data files).
        """
        self._refresh_cache()
        if not self._mem_cache or self._emb_matrix is None or self._emb_matrix.shape[0] == 0:
            return []

        # Normalize exclusion text once
        norm_excl_q: Optional[str] = None
        if exclude_query_text is not None:
            norm_excl_q = re.sub(r"\s+", " ", exclude_query_text).strip().lower()
            if not norm_excl_q:
                norm_excl_q = None

        # 1. Compute Similarity Scores
        q = self._normalize_vec(self._get_embedding(f"Query: {query}").astype(np.float32, copy=False))
        sims = self._emb_matrix @ q  # Shape: (N,)

        # 2. Build a rich list for sorting
        candidates = []
        for i, score in enumerate(sims):
            mem = self._mem_cache[i]

            if positive_only and (not mem.is_positive):
                continue

            if norm_excl_q is not None:
                mem_q_norm = re.sub(r"\s+", " ", mem.query or "").strip().lower()
                if mem_q_norm == norm_excl_q:
                    continue

            # Meta data extraction for sorting (Default to -1/0 if missing)
            reward = mem.reward if mem.reward is not None else -1.0
            epoch = mem.meta.get('epoch', -1) if mem.meta else -1
            
            candidates.append({
                'mem': mem,
                'score': float(score),
                'reward': float(reward),
                'epoch': int(epoch)
            })

        # 3. Sort with strict hierarchy (Descending order)
        #    Key 1: Similarity Score
        #    Key 2: Reward (Prefer successful memories)
        #    Key 3: Epoch (Prefer newer memories)
        candidates.sort(key=lambda x: (x['score'], x['reward'], x['epoch']), reverse=True)

        # 4. Deduplicate (Keep the "Best" one per problem ID)
        final_list = []
        if dedup_best_per_example:
            seen_idxs = set()
            for item in candidates:
                idx = item['mem'].idx
                if idx not in seen_idxs:
                    final_list.append(item['mem'])
                    seen_idxs.add(idx)
                    
                if len(final_list) >= k_candidates:
                    break
        else:
            final_list = [x['mem'] for x in candidates[:k_candidates]]

        return final_list

    def retrieve_relevant_memories(
        self,
        query: str,
        k: Optional[int] = None,
        positive_only: bool = True
    ) -> List[EpisodeMemory]:
        """
        Retrieve top-k most relevant memories for a query.
        """
        self._refresh_cache()
        if not self._mem_cache or self._emb_matrix is None or self._emb_matrix.shape[0] == 0:
            return []

        k = int(k or self.top_k)
        k = max(1, k)

        q = self._normalize_vec(self._get_embedding(f"Query: {query}").astype(np.float32, copy=False))
        sims = self._emb_matrix @ q

        if positive_only:
            pos_idx = np.array([i for i, m in enumerate(self._mem_cache) if m.is_positive], dtype=np.int64)
            if pos_idx.size == 0:
                return []
            sims_pos = sims[pos_idx]
            kk = int(min(k, sims_pos.shape[0]))
            top_local = np.argpartition(-sims_pos, kth=kk-1)[:kk]
            top_local = top_local[np.argsort(-sims_pos[top_local])]
            top_idx = pos_idx[top_local]
        else:
            kk = int(min(k, sims.shape[0]))
            top_idx = np.argpartition(-sims, kth=kk-1)[:kk]
            top_idx = top_idx[np.argsort(-sims[top_idx])]

        return [self._mem_cache[i] for i in top_idx.tolist()]

    def get_statistics(self) -> Dict:
        """
        Get memory system statistics by loading incrementally from disk.
        """
        self._refresh_cache()
        all_memories = self._mem_cache

        if not all_memories:
            return {
                "total_memories": 0,
                "success_rate": 0,
                "avg_reward": 0,
                "successful_episodes": 0,
                "failed_episodes": 0,
                "phase1_completion_rate": 0,
                "phase2_completion_rate": 0,
                "positive_examples": 0,
                "negative_examples": 0,
                "positive_rate": 0
            }

        successful = sum(1 for m in all_memories if (m.reward or 0) > 0)
        total_reward = sum((m.reward or 0) for m in all_memories)
        positive_examples = sum(1 for m in all_memories if m.is_positive)

        denom = len(all_memories)
        return {
            "total_memories": denom,
            "successful_episodes": successful,
            "failed_episodes": denom - successful,
            "success_rate": successful / denom if denom else 0,
            "avg_reward": total_reward / denom if denom else 0,
            "phase1_completion_rate": sum(1 for m in all_memories if (m.phase1_completed or False)) / denom if denom else 0,
            "phase2_completion_rate": sum(1 for m in all_memories if (m.phase2_completed or False)) / denom if denom else 0,
            "positive_examples": positive_examples,
            "negative_examples": denom - positive_examples,
            "positive_rate": positive_examples / denom if denom else 0
        }

    def save_memories(self):
        """
        DEPRECATED: Memories are saved immediately on add_memory().
        This method is kept for backward compatibility but does nothing.
        """
        print(f"[Process {self.process_rank}] save_memories() called (no-op: memories auto-saved)")

    def load_memories(self):
        """
        DEPRECATED: Memories are loaded on-demand during retrieval.
        This method is kept for backward compatibility but does nothing.
        """
        print(f"[Process {self.process_rank}] load_memories() called (no-op: using lazy loading)")

    @staticmethod
    def _is_cold_start_memory(mem: EpisodeMemory) -> bool:
        """Check if memory is from cold-start (no outcomes/insights)."""
        return (
            isinstance(mem, EpisodeMemory)
            and mem.reward is None
            and mem.phase1_completed is None
            and mem.phase2_completed is None
        )

    def format_memories_for_prompt(self, memories: List[EpisodeMemory]) -> str:
        """
        Format retrieved memories for the agent prompt.
        Includes full details for online memories, minimal for cold-start.
        """
        if not memories:
            return ""

        formatted = []

        for mem_idx, mem in enumerate(memories, 1):
            is_cold = self._is_cold_start_memory(mem)

            # Header with three-way classification
            if is_cold:
                formatted.append(f"### Past Experience {mem_idx} ###\n")
            else:
                if mem.is_positive:
                    example_type = "POSITIVE EXAMPLE ✓"
                elif mem.is_partial_positive:
                    example_type = "PARTIAL POSITIVE EXAMPLE △"
                else:
                    example_type = "NEGATIVE EXAMPLE ✗"
                formatted.append(f"### Past Experience {mem_idx} [{example_type}] ###\n")

            formatted.append(f"User's Question: {mem.query}\n")

            # Turn-by-turn interaction
            for turn in mem.interaction_history:
                turn_num = turn.get("turn", 0)
                thought = turn.get("thought", "")
                function_name = turn.get("function_name", "")
                function_args = turn.get("function_args", {})
                observation = turn.get("observation", "")

                if function_name in ["error", "none", "no_action"]:
                    continue

                formatted.append(f"**Turn {turn_num}:**")
                formatted.append(f"Agent: {thought}\n")

                # Function call
                if function_name == "execute":
                    sql = function_args.get("sql", "")
                    formatted.append(f'[Function Call: execute("{sql}")]\n')
                elif function_name == "submit":
                    sql = function_args.get("sql", "")
                    formatted.append(f'[Function Call: submit("{sql}")]\n')
                elif function_name == "ask":
                    question = function_args.get("question", "")
                    formatted.append(f'[Function Call: ask("{question}")]\n')
                elif function_name == "get_column_meaning":
                    table = function_args.get("table_name", "")
                    column = function_args.get("column", "")
                    formatted.append(f'[Function Call: get_column_meaning("{table}", "{column}")]\n')
                elif function_name == "get_knowledge_definition":
                    knowledge = function_args.get("knowledge_name", "")
                    formatted.append(f'[Function Call: get_knowledge_definition("{knowledge}")]\n')
                elif function_name == "get_schema":
                    formatted.append(f"[Function Call: get_schema()]\n")
                elif function_name == "get_all_column_meanings":
                    formatted.append(f"[Function Call: get_all_column_meanings()]\n")
                elif function_name == "get_all_external_knowledge_names":
                    formatted.append(f"[Function Call: get_all_external_knowledge_names()]\n")
                elif function_name == "get_all_knowledge_definitions":
                    formatted.append(f"[Function Call: get_all_knowledge_definitions()]\n")
                else:
                    args_str = ', '.join([f'{k}={repr(v)}' for k, v in function_args.items()])
                    formatted.append(f"[Function Call: {function_name}({args_str})]\n")

                # Observation
                if observation:
                    clean_obs = observation.split("[SYSTEM NOTE")[0].strip()
                    clean_obs = clean_obs.split("\n\n[SYSTEM NOTE")[0].strip()
                    clean_obs = ' '.join(clean_obs.split('\n')[:5])
                    formatted.append(f"Observation: {clean_obs}\n")

            # Outcome and insights (only for online memories)
            if not is_cold:
                outcome = "Success" if (mem.reward or 0) > 0 else "Failed"
                phases = []
                if mem.phase1_completed:
                    phases.append("Phase 1")
                if mem.phase2_completed:
                    phases.append("Phase 2")
                classification = "Positive" if mem.is_positive else ("Partial Positive" if mem.is_partial_positive else "Negative")
                formatted.append(f"\n**Outcome**: {outcome} | **Classification**: {classification}")

                if mem.is_positive:
                    formatted.append(f"**Why Positive**: Completed Phase 1 and Phase 2")
                elif mem.is_partial_positive:
                    formatted.append(f"**Why Partial**: Completed {', '.join(phases) if phases else '—'} but not both phases")
                else:
                    formatted.append(f"**Why Negative**: Failed to complete Phase 1 and Phase 2")

                if mem.success_strategies:
                    formatted.append(f"**What Worked**: {', '.join(mem.success_strategies)}")

                if (not (mem.phase1_completed and mem.phase2_completed)) and mem.failure_reasons:
                    formatted.append(f"**What Failed**: {', '.join(mem.failure_reasons)}")

                formatted.append(f"**Key Insights**: {mem.key_insights}")

                # Info gaps
                gaps = getattr(mem, "info_gaps_resolved", [])
                if gaps:
                    formatted.append("**Info Gaps Resolved:**")
                    for gap in gaps[:5]:
                        key = (gap.get("key") or gap.get("gap_key") or "unknown_key")
                        ans = (gap.get("user_answer") or "").strip()
                        why = (gap.get("why_useful") or gap.get("why_important") or "").strip()
                        used_in = (gap.get("used_in") or gap.get("resolution_signature") or "").strip()
                        conf = gap.get("confidence", "medium")
                        bullet = f"- {key}: {ans}"
                        tail = []
                        if why:
                            tail.append(why)
                        if used_in:
                            tail.append(f"used in {used_in}")
                        if tail:
                            bullet += f" — {'; '.join(tail)}"
                        bullet += f". (confidence: {conf})"
                        formatted.append(bullet)

            formatted.append(f"\n### End Past Experience {mem_idx} ###\n")

        return "\n".join(formatted)

    def format_memories_for_prompt_demo_style(self, memories: List[EpisodeMemory]) -> str:
        """
        Format retrieved memories using the same <thought>/<interaction_object>/<action>
        tag format used in the demo (TemplateReActUserBirdInteract.get_demos()),
        so the model sees a consistent format between demo examples and retrieved memories.
        """
        if not memories:
            return ""

        formatted = []

        for mem_idx, mem in enumerate(memories, 1):
            is_cold = self._is_cold_start_memory(mem)

            if is_cold:
                formatted.append(f"### Past Experience {mem_idx} ###\n")
            else:
                if mem.is_positive:
                    example_type = "POSITIVE EXAMPLE ✓"
                elif mem.is_partial_positive:
                    example_type = "PARTIAL POSITIVE EXAMPLE △"
                else:
                    example_type = "NEGATIVE EXAMPLE ✗"
                formatted.append(f"### Past Experience {mem_idx} [{example_type}] ###\n")

            formatted.append(f"User's Question: {mem.query}\n")

            for turn in mem.interaction_history:
                thought = turn.get("thought", "")
                function_name = turn.get("function_name", "")
                function_args = turn.get("function_args", {})
                observation = turn.get("observation", "")
                interaction_obj = turn.get("interaction_object", "") or turn.get("interaction_type", "")

                if function_name in ["error", "none", "no_action"]:
                    continue

                formatted.append(f"<thought>\n{thought}\n</thought>")

                if not interaction_obj:
                    interaction_obj = "User" if function_name in ("ask", "submit") else "Environment"
                formatted.append(f"<interaction_object>\n{interaction_obj}\n</interaction_object>")

                action_str = self._build_action_string(function_name, function_args)
                formatted.append(f"<action>\n{action_str}\n</action>\n")

                if observation:
                    clean_obs = observation.split("[SYSTEM NOTE")[0].strip()
                    clean_obs = clean_obs.split("\n\n[SYSTEM NOTE")[0].strip()
                    obs_lines = clean_obs.split('\n')[:5]
                    clean_obs = ' '.join(obs_lines)
                    formatted.append(f"Observation: {clean_obs}\n")

            if not is_cold:
                outcome = "Success" if (mem.reward or 0) > 0 else "Failed"
                phases = []
                if mem.phase1_completed:
                    phases.append("Phase 1")
                if mem.phase2_completed:
                    phases.append("Phase 2")
                classification = "Positive" if mem.is_positive else ("Partial Positive" if mem.is_partial_positive else "Negative")
                formatted.append(f"\nOutcome: {outcome} | Classification: {classification}")

                if mem.is_positive:
                    formatted.append("Why Positive: Completed Phase 1 and Phase 2")
                elif mem.is_partial_positive:
                    formatted.append(f"Why Partial: Completed {', '.join(phases) if phases else '—'} but not both phases")
                else:
                    formatted.append("Why Negative: Failed to complete Phase 1 and Phase 2")

                if mem.success_strategies:
                    formatted.append(f"What Worked: {', '.join(mem.success_strategies)}")

                if (not (mem.phase1_completed and mem.phase2_completed)) and mem.failure_reasons:
                    formatted.append(f"What Failed: {', '.join(mem.failure_reasons)}")

                formatted.append(f"Key Insights: {mem.key_insights}")

                gaps = getattr(mem, "info_gaps_resolved", [])
                if gaps:
                    formatted.append("Info Gaps Resolved:")
                    for gap in gaps[:5]:
                        key = (gap.get("key") or gap.get("gap_key") or "unknown_key")
                        ans = (gap.get("user_answer") or "").strip()
                        why = (gap.get("why_useful") or gap.get("why_important") or "").strip()
                        used_in = (gap.get("used_in") or gap.get("resolution_signature") or "").strip()
                        conf = gap.get("confidence", "medium")
                        bullet = f"- {key}: {ans}"
                        tail = []
                        if why:
                            tail.append(why)
                        if used_in:
                            tail.append(f"used in {used_in}")
                        if tail:
                            bullet += f" — {'; '.join(tail)}"
                        bullet += f". (confidence: {conf})"
                        formatted.append(bullet)

            formatted.append(f"\n### End Past Experience {mem_idx} ###\n")

        return "\n".join(formatted)

    @staticmethod
    def _build_action_string(function_name: str, function_args: dict) -> str:
        """Build an action string matching the demo format (e.g. get_schema(), execute(\"...\"))."""
        if function_name == "execute":
            sql = function_args.get("sql", "")
            return f"execute(\"{sql}\")"
        elif function_name == "submit":
            sql = function_args.get("sql", "")
            return f"submit('{sql}')"
        elif function_name == "ask":
            question = function_args.get("question", "")
            return f"ask('{question}')"
        elif function_name == "get_column_meaning":
            table = function_args.get("table_name", "")
            column = function_args.get("column", "")
            return f"get_column_meaning('{table}', '{column}')"
        elif function_name == "get_knowledge_definition":
            knowledge = function_args.get("knowledge_name", "")
            return f"get_knowledge_definition('{knowledge}')"
        elif function_name == "get_schema":
            return "get_schema()"
        elif function_name == "get_all_column_meanings":
            return "get_all_column_meanings()"
        elif function_name == "get_all_external_knowledge_names":
            return "get_all_external_knowledge_names()"
        elif function_name == "get_all_knowledge_definitions":
            return "get_all_knowledge_definitions()"
        else:
            args_str = ', '.join([f'{k}={repr(v)}' for k, v in function_args.items()])
            return f"{function_name}({args_str})"

    def format_candidates_for_ppo_prompt(
        self,
        query: str,
        candidates: List[EpisodeMemory],
        top_k: int = 1
    ) -> Tuple[str, Dict[int, EpisodeMemory]]:
        """
        Format candidates using sequential IDs (1, 2, 3...) to avoid dictionary 
        collisions, while preserving the original selection criteria instructions.
        """
        if not candidates:
            return "No candidates available. Output: 0", {}

        # 1. Use Integer keys (1, 2, 3...) for the selection map
        candidate_map: Dict[int, EpisodeMemory] = {}
        candidate_lines: List[str] = []

        # 2. Enumerate generates a unique ID 'i' for every memory
        for i, mem in enumerate(candidates, 1):
            candidate_map[i] = mem  # No overwriting possible!

            # Status Formatting (Preserving your original detail level)
            if mem.is_positive:
                cls = "Positive"
            elif mem.is_partial_positive:
                cls = "Partial"
            else:
                cls = "Negative"
            
            p1 = "✓" if mem.phase1_completed else "✗"
            p2 = "✓" if mem.phase2_completed else "✗"
            
            candidate_lines.append(
                f"[{i}] Query: {mem.query} (Class: {cls}; P1={p1}, P2={p2})"
            )

        # Generate examples based on the NEW sequential IDs
        shown_ids = list(candidate_map.keys()) # [1, 2, 3, ...]
        # print("This is shown_ids: ", shown_ids)
        
        # Safe slicing for examples
        # ex1 = ", ".join(map(str, shown_ids[:min(len(shown_ids), top_k)]))
        # ex2 = ", ".join(map(str, shown_ids[-min(len(shown_ids), top_k):])) if len(shown_ids) > top_k else ""
        shuffled_ids = shown_ids[:] 
        random.shuffle(shuffled_ids)
        ex1 = ", ".join(map(str, shuffled_ids[:min(len(shuffled_ids), top_k)]))
        ex2 = ", ".join(map(str, shuffled_ids[-min(len(shuffled_ids), top_k):])) if len(shuffled_ids) > top_k else ""

        candidates_text = "\n".join(candidate_lines)

        # 3. Reconstruct the prompt with YOUR original criteria + New ID instructions
        prompt = f"""You are selecting the top {top_k} most relevant memory ids for a Text-to-SQL task.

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
                Reply with EXACTLY {top_k} id(s) from the brackets above, comma-separated.
                Use ONLY the sequential ids in brackets (e.g. 1, 2, 3). Do NOT use the "Original ID".
                No explanations. No extra text. Do not invent ids.

                Valid examples (using the ids above):
                {ex1}
                {ex2}

                Your selection (ids only):"""

        return prompt, candidate_map
# src/memory/dual_memory_ppo_ray.py

import json
import numpy as np
from typing import List, Dict, Optional, Tuple, Any, Callable
import os
import glob
import re
from src.llm_utils.config_openai import model_config as openai_model_config

model_config = openai_model_config  # default; kept for any other usages in this file
import sqlglot
from sqlglot import exp
import random

from src.memory.step_memory_reward_utils import (
    build_step_memory_rubric_messages,
    parse_step_memory_rubric_response,
    LocalPRMScorer,
)


class StepWiseMemorySystem:
    """
    'Compass' step-wise memory for procedural knowledge.
    """
    def __init__(
        self,
        memory_file: str = "step_wise_memories.jsonl",
        azure_client=None,
        embedding_client=None,
        provider: str = "openai",
        embedding_model: str = None,
        llm_model: str = None,
        process_rank: int = 0,
        use_llm_judge: bool = False,
        rate_limit_callback: Optional[Callable[[], None]] = None,
        prm_scorer: Optional[LocalPRMScorer] = None,
        disable_reward_dataset: bool = False,
    ):
        self.client = azure_client
        self._embedding_client = embedding_client or azure_client
        self.provider = provider.lower()
        if not llm_model:
            raise ValueError("llm_model must be specified for StepWiseMemorySystem")
        if self.provider == "azure":
            self.embedding_model = embedding_model or "zeev-embeddings"
        elif self.provider == "cortex":
            self.embedding_model = embedding_model or "zeev-embeddings"
        else:
            cfg_model = openai_model_config.get("openai", {}).get("embedding_model")
            self.embedding_model = embedding_model or cfg_model
            if not self.embedding_model:
                raise ValueError("embedding_model must be set either as an argument or via config_openai.py 'openai.embedding_model'")
        self.llm_model = llm_model
        self.process_rank = int(process_rank)
        # use_llm_judge gates all judging; prm_scorer selects the backend.
        # When prm_scorer is set, judge_memory_candidate uses the local model
        # instead of the API even if use_llm_judge was originally True.
        self.use_llm_judge = bool(use_llm_judge) or (prm_scorer is not None)
        self.prm_scorer: Optional[LocalPRMScorer] = prm_scorer
        # Disable reward dataset writing when PRM mode is active globally but this
        # worker can't use the GPU model (e.g. Ray CPU workers with prm_scorer=None).
        self.disable_reward_dataset: bool = disable_reward_dataset or (prm_scorer is not None)
        self.rate_limit_callback = rate_limit_callback

        self.base_dir = os.path.dirname(memory_file) or "."
        temp_base_name = os.path.splitext(os.path.basename(memory_file))[0]
        m = re.search(r"_p\d+$", temp_base_name)
        self.base_name = temp_base_name[:m.start()] if m else temp_base_name
        self.memory_file = os.path.join(self.base_dir, f"{self.base_name}_p{self.process_rank}.jsonl")

        self._train_base_name = None
        self._root_base_name = None
        if "_inference" in self.base_name:
            self._train_base_name = self.base_name.replace("_inference", "")
            if self._train_base_name.endswith("_"):
                self._train_base_name = self._train_base_name[:-1]
            root = self._train_base_name
            if root.endswith("_step"):
                root = root[:-len("_step")]
            self._root_base_name = root

        os.makedirs(self.base_dir, exist_ok=True)
        open(self.memory_file, "a").close()
        print(f"[StepMemory p{self.process_rank}] Writing to: {self.memory_file}")
        print(f"[StepMemory p{self.process_rank}] Reading from: {self.base_dir}/{self.base_name}_p*.jsonl")
        if self._train_base_name:
            print(f"[StepMemory p{self.process_rank}] Also reading training files: {self.base_dir}/{self._train_base_name}_p*.jsonl")
        if self._root_base_name:
            print(f"[StepMemory p{self.process_rank}] Also reading epoch step files: {self.base_dir}/{self._root_base_name}_epoch*_step_p*.jsonl")

        # per-rank reward-dataset JSONL for step-wise process reward model
        # Skip reward dataset entirely in inference mode — it's only for PRM training.
        if self._train_base_name:
            self.reward_dataset_file = None
            self.disable_reward_dataset = True
        else:
            self.reward_dataset_file = os.path.join(
                self.base_dir,
                f"{self.base_name}_step_reward_dataset_p{self.process_rank}.jsonl"
            )
            open(self.reward_dataset_file, "a").close()
            print(f"[StepMemory p{self.process_rank}] Reward dataset -> {self.reward_dataset_file}")

        self._embedding_cache: Dict[str, np.ndarray] = {}
        self._embedding_cache_maxsize = 512

        self._mem_file_mtimes: Dict[str, float] = {}
        self._mem_emb_matrix: Optional[np.ndarray] = None  # (N, dim) float32
        self._mem_outcome_types: List[str] = []
        self._mem_locations: List[Tuple[str, int]] = []  # (filepath, line_number) for lazy loading

    def _maybe_throttle(self):
        """Optional global throttle hook (e.g., Ray rate limiter)."""
        if self.rate_limit_callback is None:
            return
        try:
            self.rate_limit_callback()
        except Exception:
            return

    def _refresh_memory_index(self) -> None:
        """
        Build/refresh a compact in-memory index of all step memories.

        Caches only embedding vectors (as a contiguous float32 numpy matrix),
        outcome_type strings, and (filepath, line_number) locations.  Full
        dicts are loaded lazily for top-K candidates only, keeping RAM usage
        proportional to N * dim * 4 bytes rather than N * ~55KB.

        Re-reads from disk only when file mtimes change.
        """
        patterns = [os.path.join(self.base_dir, f"{self.base_name}_p*.jsonl")]
        if self._train_base_name:
            patterns.append(os.path.join(self.base_dir, f"{self._train_base_name}_p*.jsonl"))
        if self._root_base_name:
            patterns.append(os.path.join(self.base_dir, f"{self._root_base_name}_epoch*_step_p*.jsonl"))
        files = sorted({p for pat in patterns for p in glob.glob(pat)})
        if not files:
            self._mem_emb_matrix = None
            self._mem_outcome_types = []
            self._mem_locations = []
            return

        needs_reload = False
        for path in files:
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = 0.0
            if path not in self._mem_file_mtimes or self._mem_file_mtimes[path] != mtime:
                needs_reload = True
                break
        if not needs_reload and self._mem_emb_matrix is not None:
            return

        embeddings: List[np.ndarray] = []
        outcome_types: List[str] = []
        locations: List[Tuple[str, int]] = []
        new_mtimes: Dict[str, float] = {}
        for path in files:
            try:
                new_mtimes[path] = os.path.getmtime(path)
            except OSError:
                new_mtimes[path] = 0.0
            try:
                with open(path, "r") as f:
                    for line_no, line in enumerate(f):
                        if not line.strip():
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        raw_emb = obj.get("trigger_embedding")
                        if raw_emb:
                            embeddings.append(np.array(raw_emb, dtype=np.float32))
                        else:
                            embeddings.append(np.zeros(1536, dtype=np.float32))
                        outcome_types.append(obj.get("outcome_type", ""))
                        locations.append((path, line_no))
            except Exception:
                continue

        if embeddings:
            self._mem_emb_matrix = np.stack(embeddings)
        else:
            self._mem_emb_matrix = None
        self._mem_outcome_types = outcome_types
        self._mem_locations = locations
        self._mem_file_mtimes = new_mtimes

    def _load_dicts_at(self, indices: List[int]) -> List[Dict[str, Any]]:
        """
        Lazily load full memory dicts for the given index positions.
        Groups reads by file to minimise I/O.
        """
        if not indices:
            return []
        by_file: Dict[str, List[Tuple[int, int]]] = {}
        for idx in indices:
            path, line_no = self._mem_locations[idx]
            by_file.setdefault(path, []).append((idx, line_no))

        result_map: Dict[int, Dict[str, Any]] = {}
        for path, pairs in by_file.items():
            target_lines = {line_no: idx for idx, line_no in pairs}
            try:
                with open(path, "r") as f:
                    for cur_line_no, line in enumerate(f):
                        if cur_line_no in target_lines:
                            try:
                                result_map[target_lines[cur_line_no]] = json.loads(line)
                            except Exception:
                                result_map[target_lines[cur_line_no]] = {}
                            if len(result_map) == len(indices):
                                break
            except Exception:
                continue
        return [result_map.get(i, {}) for i in indices]

    # ---------- Normalization helpers ----------

    def _normalize_sql(self, sql: str) -> str:
        if not sql:
            return "NO_SQL"
        try:
            parsed = sqlglot.parse_one(sql)
            for node in parsed.find_all(exp.Table):
                node.replace(sqlglot.to_identifier("TAB"))
            for node in parsed.find_all(exp.Column):
                node.replace(sqlglot.to_identifier("COL"))
            for node in parsed.find_all(exp.Literal):
                node.replace(sqlglot.to_identifier("VAL"))
            return parsed.sql()
        except Exception:
            return "SQL_PARSE_ERROR"

    def _normalize_action_str(self, action_str: str) -> str:
        if not action_str:
            return "START"
        if "(" not in action_str:
            return action_str
        func_name = action_str.split("(")[0].strip().lower()
        if func_name in ["execute", "submit"]:
            return f"TOOL:{func_name.upper()} [SQL_OP]"
        elif func_name == "ask":
            return f"TOOL:{func_name.upper()} [CLARIFICATION]"
        else:
            return f"TOOL:{func_name.upper()}"

    def _normalize_func_call(self, func_name: str, func_args: dict) -> str:
        try:
            fn = (func_name or "").lower()
            if fn in ["execute", "submit"]:
                sql = (func_args or {}).get("sql", "")
                return f"TOOL:{fn.upper()} SQL:[{self._normalize_sql(sql)}]"
            elif fn == "ask":
                return f"TOOL:{fn.upper()} [QUESTION]"
            elif fn in ["get_schema", "get_all_column_meanings"]:
                return f"TOOL:{fn.upper()} ARGS:[ALL]"
            else:
                return f"TOOL:{fn.upper()} ARGS:[SPECIFIC]"
        except Exception:
            return f"TOOL:{func_name} NORM_ERROR"

    def _get_embedding(self, text: str) -> np.ndarray:
        text = (text or "").replace("\n", " ")[:8000]
        cached = self._embedding_cache.get(text)
        if cached is not None:
            return cached
        try:
            emb = np.array(self._embedding_client.embeddings.create(input=[text], model=self.embedding_model).data[0].embedding)
        except Exception as e:
            print(f"Embedding error: {e}")
            emb = np.zeros(1536, dtype=float)
        if len(self._embedding_cache) >= self._embedding_cache_maxsize:
            self._embedding_cache.pop(next(iter(self._embedding_cache)))
        self._embedding_cache[text] = emb
        return emb

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _topk_cosine(
        self,
        query_vec: np.ndarray,
        k: int,
        positive_only: bool = False,
    ) -> Tuple[List[int], List[float]]:
        """
        Vectorized top-K cosine similarity against the cached embedding matrix.
        Returns (list_of_global_indices, list_of_scores) sorted desc.
        """
        if self._mem_emb_matrix is None or len(self._mem_emb_matrix) == 0:
            return [], []

        mat = self._mem_emb_matrix  # (N, dim)
        mask = np.ones(len(mat), dtype=bool)
        if positive_only:
            for i, ot in enumerate(self._mem_outcome_types):
                if ot != "POSITIVE":
                    mask[i] = False
        eligible_idx = np.where(mask)[0]
        if len(eligible_idx) == 0:
            return [], []
        mat = mat[eligible_idx]

        q = np.asarray(query_vec, dtype=np.float32).ravel()
        q_norm = np.linalg.norm(q)
        if q_norm == 0.0:
            return [], []
        norms = np.linalg.norm(mat, axis=1)
        norms[norms == 0.0] = 1.0
        scores = mat.dot(q) / (norms * q_norm)

        actual_k = min(k, len(scores))
        if actual_k <= 0:
            return [], []
        top_local = np.argpartition(-scores, actual_k)[:actual_k]
        top_local = top_local[np.argsort(-scores[top_local])]

        top_global = eligible_idx[top_local].tolist()
        top_scores = scores[top_local].tolist()
        return top_global, top_scores

    def _construct_state_string(self, state: Dict) -> str:
        init_q = (state.get("initial_query") or "")[:160]
        q_norm = (state.get("current_query_context") or "")[:200]
        p_act_norm = self._normalize_action_str(state.get("prev_action", ""))
        p_obs_norm = (state.get("prev_obs") or "")[:200]
        return f"STATE_SIG: INIT:[{init_q}] Q:[{q_norm}] PREV_ACT:[{p_act_norm}] PREV_OBS:[{p_obs_norm}]"

    def _append_reward_training_example(
        self,
        current_state: Dict[str, Any],
        candidate_memory: Dict[str, Any],
        rubric: Dict[str, Any],
    ) -> None:
        """
        Log one (state, memory, rubric) triple into JSONL for reward-model training.
        """
        state_block = {
            "initial_query": (current_state.get("initial_query") or ""),
            "current_query_context": (current_state.get("current_query_context") or ""),
            "prev_action": (current_state.get("prev_action") or ""),
            "prev_observation": (
                current_state.get("prev_obs")
                or current_state.get("prev_observation")
                or ""
            ),
        }

        # Memory fields come directly from the step-memory entry
        memory_block = {
            "trigger_state_raw": candidate_memory.get("trigger_state_raw", ""),
            "action_skeleton": candidate_memory.get("action_skeleton", ""),
            "action_result_raw": candidate_memory.get("action_result_raw", ""),
            "outcome_type": candidate_memory.get("outcome_type", ""),
            "note": candidate_memory.get("note", ""),
        }

        # Text form in the exact format you specified
        state_text = (
            "[STATE]\n"
            f"initial_query: {state_block['initial_query']}\n"
            f"current_query_context: {state_block['current_query_context']}\n"
            f"prev_action: {state_block['prev_action']}\n"
            f"prev_observation: {state_block['prev_observation']}\n"
        )

        memory_text = (
            "[MEMORY]\n"
            f"trigger_state_raw: {memory_block['trigger_state_raw']}\n"
            f"action_skeleton: {memory_block['action_skeleton']}\n"
            f"action_result_raw: {memory_block['action_result_raw']}\n"
            f"outcome_type: {memory_block['outcome_type']}\n"
            f"note: {memory_block['note']}\n"
        )

        record = {
            "state": state_block,
            "memory": memory_block,
            "rubric": rubric,         # full rubric JSON
            "state_text": state_text, # nice textual prompt
            "memory_text": memory_text,
        }

        # Only log reward dataset when using the API judge and PRM mode is not
        # active globally. Ray workers have prm_scorer=None even when PRM="PRM"
        # is configured (the GPU model can't be shipped to CPU workers), so we
        # rely on disable_reward_dataset to suppress writes in that case.
        if not self.disable_reward_dataset:
            with open(self.reward_dataset_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ---------- NEW: format candidates for policy step selector ----------

    def format_candidates_for_step_selector_prompt(
        self,
        state: Dict[str, Any],
        *,
        top_k: int = 5,
        min_sim: float = 0.80,
        positive_only: bool = False,
    ) -> Tuple[Optional[str], Dict[int, Dict[str, Any]]]:
        """
        Build a policy prompt + candidate_map for PPO step selector.
        candidate_map maps ephemeral ids 1..K -> memory dict.
        """
        self._refresh_memory_index()
        if self._mem_emb_matrix is None:
            return None, {}

        state_str = self._construct_state_string(state)
        query_vec = self._get_embedding(state_str)

        top_indices, top_scores = self._topk_cosine(
            query_vec, top_k, positive_only=positive_only,
        )
        if not top_indices:
            return None, {}

        filtered = [(idx, sc) for idx, sc in zip(top_indices, top_scores) if sc >= min_sim]
        if not filtered:
            return None, {}
        top_indices, top_scores = zip(*filtered)
        top_indices, top_scores = list(top_indices), list(top_scores)

        top_dicts = self._load_dicts_at(top_indices)

        candidate_map: Dict[int, Dict[str, Any]] = {}
        lines = []
        valid_ids = []
        for i, (sim, mem) in enumerate(zip(top_scores, top_dicts), 1):
            candidate_map[i] = mem
            valid_ids.append(str(i))
            trigger = mem.get("trigger_state_raw", "")
            if len(trigger) > 160:
                trigger = trigger[:157] + "..."
            lines.append(f"[{i}] (Sim {sim:.2f}) {trigger}")


        # Generate examples based on the NEW sequential IDs
        shown_ids = list(candidate_map.keys()) # [1, 2, 3, ...]
        # print(f"shown_ids: {shown_ids}")
        shuffled_ids = shown_ids[:] 
        random.shuffle(shuffled_ids)
        ex1 = ", ".join(map(str, shuffled_ids[:min(len(shuffled_ids), top_k)]))
        ex2 = ", ".join(map(str, shuffled_ids[-min(len(shuffled_ids), top_k):])) if len(shuffled_ids) > top_k else ""
        # print(f"ex1: {ex1}")
        # print(f"ex2: {ex2}")

        candidates_text = "\n".join(lines)
        prompt = f"""You are selecting the top {top_k} most relevant memory ids for a Text-to-SQL task.
        Your job is to decide which past step memories, if any, should be shown to the agent in the CURRENT STATE as guidance or warning.

        [CURRENT STATE]
        {state_str}

        [CANDIDATE STEP MEMORIES]
        {candidates_text}

        [SELECTION CRITERIA]
        Treat each step memory as a snapshot:
        - INIT: the initial query.
        - Q: the current query after de-ambiguity.
        - PREV_ACT: the last action taken.
        - PREV_OBS: what was observed or learned from that action.

        Choose memories with:
        - Strong LOCAL-STATE MATCH: Similar local task/intent in INIT and Q (e.g. choosing tables/columns, designing a join path, shaping an aggregation, fixing a specific error, or refining filters).
        - Strong LOCAL-STATE MATCH: Similar tool call in PREV_ACT.
        - DATA & OPERATION MATCH: Similar schema context (same or closely related tables, columns, or domain concepts mentioned in the step).
        - DATA & OPERATION MATCH: Similar SQL operation being decided or adjusted (comparable joins, grouping keys, aggregations, filters, subqueries, or window functions).
        - FEEDBACK / ISSUE PATTERN: Similar type of tool feedback or clarification in PREV_OBS.
        - FEEDBACK / ISSUE PATTERN: Similar type of error or problem(e.g. missing column, type mismatch, wrong join logic, wrong aggregation level, unexpected results).

        Among those, prefer memories with HIGH GUIDANCE UTILITY.

        If selecting multiple ids, prefer steps that cover complementary aspects.

        [CRITICAL INSTRUCTION]
        Reply with EXACTLY {top_k} id(s) from the brackets above, comma-separated.
        Use ONLY the sequential ids in brackets (e.g. 1, 2, 3). Do NOT use the "Original ID".
        No explanations. No extra text. Do not invent ids.

        Valid examples (using the ids above):
        {ex1}
        {ex2}

        Your selection (ids only):"""
        return prompt, candidate_map


    # LLM-as-judge for a single step
    # def judge_step(
    #     self,
    #     state: Dict[str, Any],
    #     action: Dict[str, Any],
    #     outcome: str,
    #     note: str = "Auto-saved step memory.",
    # ) -> Tuple[float, Dict[str, Any]]:
    #     if not self.use_llm_judge or self.client is None:
    #         default = parse_step_memory_rubric_response("{}")
    #         return 0.0, default

    #     try:
    #         trigger_state_raw = self._construct_state_string(state)
    #         action_skeleton = self._normalize_func_call(
    #             action.get("func_name"),
    #             action.get("func_args") or {},
    #         )
    #         action_result_raw = (action.get("observation") or "")[:300]
    #         outcome_type = outcome

    #         candidate_entry = {
    #             "trigger_state_raw": trigger_state_raw,
    #             "action_skeleton": action_skeleton,
    #             "action_result_raw": action_result_raw,
    #             "outcome_type": outcome_type,
    #             "note": note,
    #         }

    #         messages = build_step_memory_rubric_messages(
    #             current_state={
    #                 "initial_query": state.get("initial_query"),
    #                 "current_query_context": state.get("current_query_context"),
    #                 "prev_action": state.get("prev_action"),
    #                 "prev_obs": state.get("prev_obs"),
    #             },
    #             candidate_memory=candidate_entry,
    #         )

    #         self._maybe_throttle()
    #         resp = self.client.chat.completions.create(
    #             model=self.llm_model,
    #             messages=messages,
    #             temperature=0.0,
    #             max_tokens=512,
    #         )
    #         raw = (resp.choices[0].message.content or "").strip()

    #         parsed = parse_step_memory_rubric_response(raw)
    #         r = parsed["rubric"]

    #         overall = r["overall_utility"]["score"] / 5.0
    #         state_match = r["state_match"]["score"] / 5.0
    #         actionability = r["actionability_value"]["score"] / 5.0
    #         generalizability = r["pattern_generalizability"]["score"] / 5.0
    #         confidence = r["confidence_in_assessment"]["score"] / 5.0

    #         reward = (
    #             0.30 * overall +
    #             0.25 * state_match +
    #             0.25 * actionability +
    #             0.10 * generalizability +
    #             0.10 * confidence
    #         )

    #         # log this (state, memory, rubric) triple for reward-model training
    #         try:
    #             self._append_reward_training_example(
    #                 state=state,
    #                 candidate_entry=candidate_entry,
    #                 rubric=parsed,
    #             )
    #         except Exception as _log_err:
    #             print(f"[StepMemory p{self.process_rank}] Reward log error: {_log_err}")

    #         return float(reward), parsed

    #     except Exception as e:
    #         print(f"[StepMemory p{self.process_rank}] LLM judge failed: {e}")
    #         default = parse_step_memory_rubric_response("{}")
    #         return 0.0, default

    def judge_memory_candidate(
        self,
        current_state: Dict[str, Any],
        candidate_memory: Dict[str, Any],
        note: str = "Retrieved step memory.",
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Score (current_state, candidate_memory) using whichever backend is configured.

        Backend priority:
          1. Local PRM model  — when self.prm_scorer is set (--prm PRM)
          2. LLM-as-Judge API — when self.client is set     (--prm API, default)
        """
        candidate_entry = {
            "trigger_state_raw": candidate_memory.get("trigger_state_raw", ""),
            "action_skeleton": candidate_memory.get("action_skeleton", ""),
            "action_result_raw": candidate_memory.get("action_result_raw", ""),
            "outcome_type": candidate_memory.get("outcome_type", ""),
            "note": candidate_memory.get("note", note),
        }

        default = parse_step_memory_rubric_response("{}")

        if self.prm_scorer is not None:
            return self._judge_with_prm(current_state, candidate_entry, default)
        return self._judge_with_api(current_state, candidate_entry, default)

    def _judge_with_prm(
        self,
        current_state: Dict[str, Any],
        candidate_entry: Dict[str, Any],
        default: Dict[str, Any],
    ) -> Tuple[float, Dict[str, Any]]:
        """Score using the locally loaded PRM model."""
        try:
            reward, parsed = self.prm_scorer.score(
                current_state=current_state,
                candidate_memory=candidate_entry,
            )
            return float(reward), parsed
        except Exception as e:
            print(f"[StepMemory p{self.process_rank}] PRM scorer failed: {e}")
            return 0.0, default

    def _judge_with_api(
        self,
        current_state: Dict[str, Any],
        candidate_entry: Dict[str, Any],
        default: Dict[str, Any],
    ) -> Tuple[float, Dict[str, Any]]:
        """Score using the LLM-as-Judge API."""
        try:
            state_for_prompt = {
                "initial_query": current_state.get("initial_query"),
                "current_query_context": current_state.get("current_query_context"),
                "prev_action": current_state.get("prev_action"),
                "prev_obs": current_state.get("prev_obs"),
            }

            messages = build_step_memory_rubric_messages(
                current_state=state_for_prompt,
                candidate_memory=candidate_entry,
            )

            self._maybe_throttle()
            resp = self.client.chat.completions.create(
                model=self.llm_model,
                messages=messages,
                temperature=0.0,
                max_tokens=512,
            )
            raw = (resp.choices[0].message.content or "").strip()

            parsed = parse_step_memory_rubric_response(raw)
            r = parsed["rubric"]

            overall = r["overall_utility"]["score"] / 5.0
            state_match = r["state_match"]["score"] / 5.0
            actionability = r["actionability_value"]["score"] / 5.0
            generalizability = r["pattern_generalizability"]["score"] / 5.0
            confidence = r["confidence_in_assessment"]["score"] / 5.0

            reward = (
                0.30 * overall
                + 0.25 * state_match
                + 0.25 * actionability
                + 0.10 * generalizability
                + 0.10 * confidence
            )

            self._append_reward_training_example(
                current_state=current_state,
                candidate_memory=candidate_entry,
                rubric=parsed,
            )
            return float(reward), parsed

        except Exception as e:
            print(f"[StepMemory p{self.process_rank}] LLM judge (memory candidate) failed: {e}")
            self._append_reward_training_example(
                current_state=current_state,
                candidate_memory=candidate_entry,
                rubric=default,
            )
            return 0.0, default

    # ---------- Write path ----------

    def add_step_memory(self, state: Dict, action: Dict, outcome: str, note: str = ""):
        if outcome != "POSITIVE":
            return

        state_str = self._construct_state_string(state)
        vector = self._get_embedding(state_str)
        act_skel = self._normalize_func_call(action.get("func_name"), action.get("func_args") or {})

        entry = {
            "trigger_state_raw": state_str,
            "trigger_embedding": vector.tolist(),
            "action_skeleton": act_skel,
            "action_result_raw": (action.get("observation") or "")[:300],
            "outcome_type": outcome,
            "note": note,
        }

        os.makedirs(os.path.dirname(self.memory_file) or ".", exist_ok=True)
        with open(self.memory_file, "a") as f:
            f.write(json.dumps(entry) + "\n")

    # ---------- Read path (legacy: returns directive text) ----------

    def retrieve_and_rank(self, state: Dict, remaining_budget: int, total_budget: int, top_k: int = 5) -> Optional[str]:
        self._refresh_memory_index()
        if self._mem_emb_matrix is None:
            return None

        state_str = self._construct_state_string(state)
        query_vec = self._get_embedding(state_str)

        top_indices, top_scores = self._topk_cosine(query_vec, top_k)
        if not top_indices or top_scores[0] < 0.80:
            return None

        top_dicts = self._load_dicts_at(top_indices)
        top_candidates = list(zip(top_scores, top_dicts))
        return self._llm_rank_candidates(state_str, top_candidates)

    def _llm_rank_candidates(self, current_state_str: str, candidates: list) -> Optional[str]:
        buf = []
        for i, (score, mem) in enumerate(candidates):
            buf.append(
                f"Option {i+1} (Sim: {score:.2f}) [{mem.get('outcome_type','NEUTRAL')}]:\n"
                f"  - Action Taken: {mem.get('action_skeleton','')}\n"
                f"  - Result: {mem.get('action_result_raw','')}\n"
                f"  - Note: {mem.get('note','')}\n"
            )
        prompt = (
            f"You are an AI Guide. The agent is in the following state:\n{current_state_str}\n\n"
            f"Here are historical outcomes from similar states:\n{''.join(buf)}\n\n"
            "Based on history, provide a concise directive.\n"
            '- If the best match is NEGATIVE, output a WARNING (e.g., "Do not use X, it causes error Y").\n'
            '- If the best match is POSITIVE, output a RECOMMENDATION (e.g., "Action X is valid here").\n\n'
            'Return ONLY the directive. If irrelevant, return "None".'
        )
        try:
            self._maybe_throttle()
            resp = self.client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            out = resp.choices[0].message.content.strip()
            return None if "None" in out else out
        except Exception:
            return None

    # ---------- ID-selection pathway without selector ----------

    def select_ids(
        self,
        state: Dict,
        remaining_budget: int,
        total_budget: int,
        top_k: int = 5,
        select_m: int = 1,
        min_sim: float = 0.80,
        positive_only: bool = False,
    ) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
        """
        Return (selected_ids, id2mem) where selected_ids are ephemeral ids ("1","2",...)
        and id2mem maps those ids to the underlying memory dicts. If no relevant
        candidate passes the threshold, returns ([], {}).
        """
        self._refresh_memory_index()
        if self._mem_emb_matrix is None:
            return [], {}

        state_str = self._construct_state_string(state)
        query_vec = self._get_embedding(state_str)

        top_indices, top_scores = self._topk_cosine(
            query_vec, top_k, positive_only=positive_only,
        )
        if not top_indices or top_scores[0] < float(min_sim):
            return [], {}

        top_dicts = self._load_dicts_at(top_indices)

        lines = []
        id2mem: Dict[str, Dict[str, Any]] = {}
        valid_ids = []
        for i, (sim, mem) in enumerate(zip(top_scores, top_dicts), 1):
            oid = str(i)
            valid_ids.append(oid)
            id2mem[oid] = mem
            action = mem.get("action_skeleton", "")
            result = (mem.get("action_result_raw", "") or "").replace("\n", " ")
            if len(result) > 160:
                result = result[:157] + "..."
            outcome = mem.get("outcome_type", "NEUTRAL")
            lines.append(f"[{oid}] (Sim {sim:.2f}) [{outcome}] {action} -> {result}")

        candidates_text = "\n".join(lines)
        pick_prompt = f"""You are ranking step-level memories for a Text-to-SQL agent.

[CURRENT STATE]
{state_str}

[CANDIDATES]
{candidates_text}

[SELECTION RULES]
- Prefer the most similar NEGATIVE memory if it can prevent a likely error now.
- Otherwise pick the highest-similarity POSITIVE memory.
- If tie, prefer the higher similarity.
- Output EXACTLY {select_m} id(s) from the brackets above, comma-separated.
- Use ONLY these ids: {", ".join(valid_ids)}.
- If none are relevant, reply "0".
Your answer (ids only):"""

        try:
            self._maybe_throttle()
            resp = self.client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": pick_prompt}],
                temperature=0.0,
            )
            raw = (resp.choices[0].message.content or "").strip()
        except Exception:
            return [], {}

        if raw == "0":
            return [], {}
        parts = [p.strip() for p in re.split(r"[,\s]+", raw) if p.strip()]
        picked = [p for p in parts if p in id2mem][:select_m]
        return picked, id2mem

    def format_selected_for_agent(
        self,
        selected_ids: List[str],
        id2mem: Dict[str, Dict[str, Any]],
        *,
        max_items: int = 2
    ) -> str:
        """
        Render the selected memories into a compact snippet for the *main* agent.
        Keep it short to control token usage.
        """
        if not selected_ids:
            return ""
        out = []
        out.append("### Retrieved step memories (most similar) ###")
        for sid in selected_ids[:max_items]:
            m = id2mem.get(sid, {})
            outcome = m.get("outcome_type", "NEUTRAL")
            badge = "POSITIVE ✓" if outcome == "POSITIVE" else ("NEGATIVE ✗" if outcome == "NEGATIVE" else "NEUTRAL")
            act = m.get("action_skeleton", "")
            # res = (m.get("action_result_raw", "") or "").strip().splitlines()[0]
            raw_res = (m.get("action_result_raw", "") or "").strip()
            lines = raw_res.splitlines()
            res = lines[0] if lines else ""

            if len(res) > 160:
                res = res[:157] + "..."
            note = (m.get("note") or "").strip()
            if len(note) > 120:
                note = note[:117] + "..."
            out.append(f"- [{badge}] {act}")
            if res:
                out.append(f"  Result: {res}")
            if note:
                out.append(f"  Note: {note}")
        out.append("### End retrieved memories ###")
        return "\n".join(out)


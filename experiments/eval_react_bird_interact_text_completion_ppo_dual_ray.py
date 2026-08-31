# experiments/eval_react_bird_interact_text_completion_ppo_dual_ray.py
"""
Text-completion ReAct agent with dual-level (episode + turn) memory PPO on BIRD-Interact.

Uses chat.completions.create with a multi-turn messages list and XML-tag parsing.

All other logic (BudgetTracker from eval_react_utils, environment wrappers,
dual memory system, step_selector_fn, step_post_update_fn, evolving query context,
_execute_sql with connection handling, retry_api_call, etc.) is kept identical.
"""

import sys
import os
import jsonlines
import ast

# Add the project root directory to the Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import re
from src.envs import (
    BirdInteractSqlEnv, ACTION_EXEC
)
from src.envs.user_simulator.us_env_bird_interact import UserSimulatorBirdInteractEnv
from src.envs.bird_interact_env.token_counter import token_counter
from typing import Dict, List, Tuple, Optional, Any, Union
from src.common.prompts0 import TemplateReActUserBirdInteract
from src.llm_utils.llm_provider_azure import LLMProvider
from src.llm_utils.human_agent import HumanAgent
from src.llm_utils.llm_agent_azure import LLMAgent
from typing import Callable

from src.memory.episode_memory_ppo_ray import LongTermMemorySystem, EpisodeMemory
from src.memory.dual_memory_ppo_ray import StepWiseMemorySystem
from src.utils.pg_naming import safe_pg_db_name

from src.common.eval_react_utils import (
    set_ray_rate_limiter,
    retry_api_call,
    BudgetTracker,
)


def strip_outer_quotes(s: str) -> str:
    """Remove one matching pair of outer quotes (triple or single) from a string."""
    if (s.startswith('"""') and s.endswith('"""')) or (s.startswith("'''") and s.endswith("'''")):
        return s[3:-3]
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    return s


def parse_action_arg(action: str, prefix: str) -> str:
    """Extract the string argument from action text like 'execute("...")'."""
    match = re.search(rf'{re.escape(prefix)}\((.*)\)', action, re.DOTALL)
    if match:
        raw = match.group(1).strip()
    else:
        raw = action[len(prefix)+1:-1].strip()
    result = ast.literal_eval(raw)
    if isinstance(result, str):
        return result
    return strip_outer_quotes(raw)


SETTING_MAP = {
    "bird_interact_sql": "PostgreSQL Database",
}


def _strip_line_comment(line: str) -> str:
    """Remove a ``--`` line comment from *line* while respecting string literals.

    Walks the line character-by-character, tracking whether we are inside a
    single-quoted string (the only quoting style relevant to SQL).  A ``--``
    that appears outside a string starts a comment; everything from there to
    end-of-line is stripped.  Escaped single quotes (``''``) inside strings
    are handled correctly.
    """
    in_string = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_string:
            if ch == "'" and i + 1 < n and line[i + 1] == "'":
                i += 2  # escaped quote
                continue
            if ch == "'":
                in_string = False
        else:
            if ch == "'":
                in_string = True
            elif ch == "-" and i + 1 < n and line[i + 1] == "-":
                return line[:i].rstrip()
        i += 1
    return line


class ExperimentWrapper():
    def __init__(
        self,
        args,
        external_memory_system: Optional[LongTermMemorySystem] = None,
        *,
        disable_logging: bool = False,
        rate_limit_callback: Optional[Callable[[], None]] = None,
        rate_limiter_handle: Any = None,
        prm_scorer=None,
    ):
        """
        Wrapper for a single BIRD-Interact episode runner.

        Added (non-breaking):
        - disable_logging: prevents shared-file collisions in multi-process / Ray contexts.
        - rate_limit_callback / rate_limiter_handle: optional global throttling hook
          (e.g., Ray-based rate limiter) to reduce 429s in distributed rollouts.
        """
        self.args = args
        self.rate_limit_callback = rate_limit_callback
        self.rate_limiter_handle = rate_limiter_handle
        self._prm_scorer = prm_scorer
        if self.rate_limiter_handle is not None:
            set_ray_rate_limiter(self.rate_limiter_handle)

        agent_llm_provider = LLMProvider(
            provider=args.agent_model_provider,
            model_id=args.agent_model,
            token_counter=token_counter
        )
        user_llm_provider = LLMProvider(
            provider=args.user_model_provider,
            model_id=args.user_model,
            azure_deployment=args.user_model,
            token_counter=token_counter
        )
        print(f"Agent model: {args.agent_model_provider.capitalize()} {args.agent_model}")
        print(f"User model: {args.user_model_provider.capitalize()} {args.user_model}")

        # Set environments (No logging for env)
        self.env = None
        self.user_env = None
        if args.env == 'bird_interact_sql':
            self.env = BirdInteractSqlEnv(data_path=args.data_path, kb_path=args.kb_path, db_host=args.db_host, db_port=args.db_port)
            os.environ.setdefault("T2SQL_ENFORCE_RUNTIME_DB_ISOLATION", "1")
            rank = os.getenv("RANK") or os.getenv("LOCAL_RANK") or os.getenv("SLURM_PROCID") or "0"
            run_tag = (
                os.getenv("T2SQL_RUN_TAG")
                or os.getenv("SLURM_JOB_ID")
                or os.getenv("PBS_JOBID")
                or os.getenv("LSB_JOBID")
                or os.getenv("AWS_BATCH_JOB_ID")
                or os.getenv("KUBERNETES_POD_UID")
                or "local"
            )
            runtime_db = safe_pg_db_name("t2sql_rt", f"{run_tag}_rank{rank}_pid{os.getpid()}")
            if hasattr(self.env, "set_db_name_mapper"):
                self.env.set_db_name_mapper(lambda _base: runtime_db)
            self._t2sql_rank = rank
            self._t2sql_runtime_db = runtime_db
        else:
            raise ValueError(f'Environment {args.env} not recognized')

        # Initialize agent (either human or LLM)
        if args.human_mode:
            self.agent = HumanAgent(verbose=True)
            print("Running in human agent mode")
        else:
            self.agent = LLMAgent(
                llm_provider=agent_llm_provider,
                model_id=args.agent_model
            )
            print(f"Running with {args.agent_model_provider.capitalize()} {args.agent_model}")

        self.user_env = UserSimulatorBirdInteractEnv(
            llm_provider=user_llm_provider,
            model_id=args.user_model,
            use_encoder_decoder=args.use_encoder_decoder,
            debug_mode=args.debug_mode
        )

        # Initialize budget tracker
        self.budget_tracker = BudgetTracker(
            env_interact_budget=args.env_interact_budget,
            submit_budget=args.submit_budget,
            user_patience_budget=args.user_patience_budget
        )

        if args.env == 'bird_interact_sql':
            self.user_env.set_sql_env(self.env)

        # Define log file name and path
        self.log_writer = None
        self.log_path = None
        if not disable_logging:
            if not os.path.exists(args.log_dir):
                os.makedirs(args.log_dir, exist_ok=True)

            rank_tag = getattr(self, "_t2sql_rank", os.getenv("RANK") or os.getenv("LOCAL_RANK") or "0")
            log_file_name = (
                f"{args.env}_react_{args.max_turns}_turns_user_patience_{args.user_patience_budget}"
                f"_rank{rank_tag}_pid{os.getpid()}.jsonl"
            )

            self.log_path = os.path.join(args.log_dir, log_file_name)
            print(f"Log file: {self.log_path}")

        self.metrics = {
            "num_examples": 0,
            "num_solved": 0,
            "phase1_complete": 0,
            "phase2_complete": 0,
            "total_tokens": 0,
            "token_breakdown": {
                "system_input": 0,
                "system_output": 0,
                "user_simulator_input": 0,
                "user_simulator_output": 0
            }
        }

        self.completed_indices = set()

        # Open log file for writing
        if not disable_logging and self.log_path:
            self.log_writer = jsonlines.open(self.log_path, mode='a')

        self.template = TemplateReActUserBirdInteract(args.env, SETTING_MAP[args.env])

        self.tool_callables = {
            "execute": self._execute_sql,
            "get_schema": self._get_schema,
            "get_all_column_meanings": self._get_all_column_meanings,
            "get_column_meaning": self._get_column_meaning,
            "get_all_external_knowledge_names": self._get_all_external_knowledge_names,
            "get_knowledge_definition": self._get_knowledge_definition,
            "get_all_knowledge_definitions": self._get_all_knowledge_definitions,
            "ask": self._ask_user,
            "submit": self._submit_sql
        }

        self.current_encode_decode_info = {}

        # evolving query context tracking
        self.initial_query_text = ""
        self.current_query_context_text = ""
        self.clarification_history = []

        self.memory_system = None
        if external_memory_system:
            self.memory_system = external_memory_system
            print(f"[ExperimentWrapper] Using externally provided memory system (Rank: {self.memory_system.process_rank}).")
        elif args.use_memory:
            print(f"[ExperimentWrapper] Creating its own memory system (Standalone Mode).")
            proc_rank = getattr(args, "process_rank", 0)
            self.memory_system = LongTermMemorySystem(
                memory_file=args.memory_file,
                provider=args.agent_model_provider,
                llm_model=args.user_model,
                top_k=args.memory_top_k,
                process_rank=proc_rank,
            )
            print(f"Memory statistics: {self.memory_system.get_statistics()}")

        # Step-wise memory derived from episode shard
        self.step_memory = None
        if args.use_memory:
            ep_path = getattr(self.memory_system, "memory_file", None) if self.memory_system else None
            ep_rank = int(getattr(self.memory_system, "process_rank", 0)) if self.memory_system else int(getattr(args, "process_rank", 0))
            base_dir = os.path.dirname(ep_path) if ep_path else (os.path.dirname(args.memory_file) or ".")
            if ep_path:
                fname = os.path.basename(ep_path)
                m = re.match(r"^(.*)_p(\d+)\.jsonl$", fname)
                if m:
                    base = m.group(1)
                    step_path = os.path.join(base_dir, f"{base}_step_p{ep_rank}.jsonl")
                else:
                    stem, _ = os.path.splitext(ep_path)
                    step_path = f"{stem}_step_p{ep_rank}.jsonl"
            else:
                base_name = os.path.splitext(os.path.basename(args.memory_file))[0]
                step_path = os.path.join(base_dir, f"{base_name}_step_p{ep_rank}.jsonl")

            _standalone_prm_mode = (
                self._prm_scorer is None
                and getattr(args, "prm", "API") == "PRM"
            )
            _step_client = (
                self.memory_system.client
                if self.memory_system
                else self.agent.llm_provider.client
            )
            _step_emb_client = (
                getattr(self.memory_system, "_embedding_client", _step_client)
                if self.memory_system
                else _step_client
            )
            self.step_memory = StepWiseMemorySystem(
                memory_file=step_path,
                azure_client=_step_client,
                embedding_client=_step_emb_client,
                provider=args.agent_model_provider,
                llm_model=args.user_model,
                process_rank=ep_rank,
                use_llm_judge=True,
                rate_limit_callback=self.rate_limit_callback,
                prm_scorer=self._prm_scorer,
                disable_reward_dataset=_standalone_prm_mode,
            )
            open(self.step_memory.memory_file, "a").close()

    # ------------------------------------------------------------------
    # Action parsing (XML tags from free-text response)
    # ------------------------------------------------------------------

    def _parse_action_to_function_call(self, action_str: str) -> Tuple[Optional[str], Optional[Dict], bool]:
        """Parse action string to (function_name, function_args, is_valid) for tool_callables."""
        if action_str.startswith("execute("):
            sql = parse_action_arg(action_str, "execute")
            if sql:
                return "execute", {"sql": sql}, True
            return None, None, False
        elif action_str.startswith("get_schema("):
            return "get_schema", {}, True
        elif action_str.startswith("get_all_column_meanings("):
            return "get_all_column_meanings", {}, True
        elif action_str.startswith("get_column_meaning("):
            match = re.search(r'get_column_meaning\((.*)\)', action_str, re.DOTALL)
            if match:
                params = match.group(1).strip()
                parsed = ast.literal_eval("(" + params + ")")
                if len(parsed) >= 2:
                    return "get_column_meaning", {"table_name": str(parsed[0]), "column": str(parsed[1])}, True
                parts = [p.strip().strip('"\'') for p in params.split(",", 1)]
                if len(parts) >= 2:
                    return "get_column_meaning", {"table_name": parts[0], "column": parts[1]}, True
            return None, None, False
        elif action_str.startswith("get_all_external_knowledge_names("):
            return "get_all_external_knowledge_names", {}, True
        elif action_str.startswith("get_knowledge_definition("):
            match = re.search(r'get_knowledge_definition\((.*)\)', action_str, re.DOTALL)
            if match:
                param = strip_outer_quotes(match.group(1).strip())
                return "get_knowledge_definition", {"knowledge_name": param}, True
            return None, None, False
        elif action_str.startswith("get_all_knowledge_definitions("):
            return "get_all_knowledge_definitions", {}, True
        elif action_str.startswith("ask("):
            match = re.search(r'ask\((.*)\)', action_str, re.DOTALL)
            if match:
                question = strip_outer_quotes(match.group(1).strip())
                return "ask", {"question": question}, True
            return None, None, False
        elif action_str.startswith("submit("):
            sql = parse_action_arg(action_str, "submit")
            if sql:
                return "submit", {"sql": sql}, True
            return None, None, False
        return None, None, False

    def parse_agent_response(self, response: str) -> Tuple[str, str, str]:
        """Parse the agent's response into thought, interaction object, and action."""
        thought_match = re.search(r'<thought>(.*?)</thought>', response, re.DOTALL)
        if thought_match:
            thought = thought_match.group(1).strip()
        else:
            thought = response.split("\n")[0]

        object_match = re.search(r'<interaction_object>(.*?)</interaction_object>', response, re.DOTALL)
        if object_match:
            interaction_object = object_match.group(1).strip()
        else:
            if "ask(" in response or "submit(" in response:
                interaction_object = "User"
            else:
                interaction_object = "Environment"

        action_match = re.search(r'<action>(.*?)</action>', response, re.DOTALL)
        if action_match:
            action = action_match.group(1).strip()
        else:
            for line in response.split("\n"):
                if line.strip().startswith(("execute(", "get_schema(", "get_all_column_meanings(",
                                          "get_column_meaning(", "get_all_external_knowledge_names(",
                                          "get_knowledge_definition(", "get_all_knowledge_definitions(",
                                          "ask(", "submit(")):
                    action = line.strip()
                    break
            else:
                action = response.split("\n")[-1]

        return thought, interaction_object, action

    def _finalize_episode_results(self, idx: int, interaction_history: list, record: dict, error: str = None):
        query = record.get("amb_user_query", "") or record.get("query", "") or ""
        phase1_completed = self.user_env.phase1_completed
        phase2_completed = self.user_env.phase2_completed

        total_reward = 0
        if phase1_completed:
            total_reward += self.user_env.phase_rewards[1]
        if phase2_completed:
            total_reward += self.user_env.phase_rewards[2]

        subtask_1_sql_list = []
        subtask_2_sql_list = []
        debug_step_1 = -1
        debug_step_2 = -1
        for step in interaction_history:
            if step.get("function_name") == "submit":
                submitted_sql = step.get("function_args", {}).get("sql", "")
                if not subtask_1_sql_list:
                    subtask_1_sql_list = [submitted_sql] if submitted_sql else []
                    debug_step_1 = step.get("turn", -1)
                else:
                    subtask_2_sql_list = [submitted_sql] if submitted_sql else []
                    debug_step_2 = step.get("turn", -1)

        instance_id = record.get("instance_id", record.get("question_id", str(idx)))

        return {
            "idx": idx,
            "instance_id": instance_id,
            "query": query,
            "interaction_history": interaction_history,
            "reward": total_reward,
            "done": True,
            "phase1_completed": phase1_completed,
            "phase2_completed": phase2_completed,
            "total_reward": total_reward,
            "budget": self.budget_tracker.get_budget_info(),
            "error": error,
            "token_usage": token_counter.get_counts(),
            "subtask_1_predicted_sql": subtask_1_sql_list,
            "subtask_2_predicted_sql": subtask_2_sql_list,
            "debug_step_1": debug_step_1,
            "debug_step_2": debug_step_2,
            "model": getattr(self.args, "agent_model", "unknown"),
            "user_simulator": getattr(self.args, "user_model", "unknown"),
        }

    # evolving query context utilities
    def _reset_query_context(self, record: dict) -> None:
        self.initial_query_text = record.get("amb_user_query", "") or record.get("query", "") or ""
        self.current_query_context_text = self.initial_query_text
        self.clarification_history = []

    def _refine_query_context(self, question: str, user_answer: str, keep_last: int = 5) -> str:
        q = (question or "").strip()
        a = (user_answer or "").strip()
        if q or a:
            self.clarification_history.append((q, a))
            if len(self.clarification_history) > keep_last:
                self.clarification_history = self.clarification_history[-keep_last:]
        if self.clarification_history:
            clar_parts = [f"{i+1}) {qq} → {aa}" for i, (qq, aa) in enumerate(self.clarification_history)]
            composed = f"{self.initial_query_text} | Clarifications: " + " ; ".join(clar_parts)
        else:
            composed = self.initial_query_text
        self.current_query_context_text = composed[:800]
        return self.current_query_context_text

    def _current_query_context(self, record: dict) -> str:
        return self.current_query_context_text or self.initial_query_text or record.get("amb_user_query", "") or ""

    @staticmethod
    def _clean_sql(sql: str) -> str:
        """Remove SQL line comments (--) while respecting string literals."""
        if not sql:
            return sql

        cleaned_lines = []
        for line in sql.split('\n'):
            cleaned_lines.append(_strip_line_comment(line))
        cleaned_sql = '\n'.join(cleaned_lines)
        cleaned_sql = re.sub(r'\n\s*\n\s*\n+', '\n\n', cleaned_sql)
        return cleaned_sql.strip()

    def _execute_sql(self, sql: str):
        action_str = f"execute({sql})"
        connection = getattr(self.env.cur, "connection", None)

        rollback_each_execute = os.getenv("T2SQL_ROLLBACK_EXECUTE", "0") == "1"

        old_autocommit = None
        try:
            if connection is not None:
                old_autocommit = connection.autocommit
                connection.autocommit = False

            if rollback_each_execute:
                self.env.cur.execute("BEGIN")
                observation, reward, done, info = self.env.step(action_str)

                self.env.cur.execute("ROLLBACK")
                if connection is not None:
                    connection.commit()

                if "executed successfully" in str(observation).lower() or "rows affected" in str(observation).lower():
                    observation = f"{observation} (Changes rolled back for exploration safety)"

                return {
                    "observation": observation,
                    "reward": reward,
                    "done": done,
                    "valid_action": info.get(ACTION_EXEC, True),
                    "interaction_type": "Environment"
                }

            observation, reward, done, info = self.env.step(action_str)
            ok = bool(info.get(ACTION_EXEC, True))

            if connection is not None:
                if ok:
                    connection.commit()
                else:
                    connection.rollback()

            return {
                "observation": observation,
                "reward": reward,
                "done": done,
                "valid_action": ok,
                "interaction_type": "Environment"
            }
        except Exception:
            if connection is not None:
                connection.rollback()
            raise

        finally:
            if connection is not None and old_autocommit is not None:
                connection.autocommit = old_autocommit

    def _env_action(self, action_str: str) -> dict:
        """Generic wrapper: send an action string to the environment and return a standard result dict."""
        observation, reward, done, info = self.env.step(action_str)
        return {
            "observation": observation,
            "reward": reward,
            "done": done,
            "valid_action": info.get(ACTION_EXEC, True),
            "interaction_type": "Environment"
        }

    def _get_schema(self):
        return self._env_action("get_schema()")

    def _get_all_column_meanings(self):
        return self._env_action("get_all_column_meanings()")

    def _get_column_meaning(self, table_name: str, column: str):
        return self._env_action(f"get_column_meaning({table_name}, {column})")

    def _get_all_external_knowledge_names(self):
        return self._env_action("get_all_external_knowledge_names()")

    def _get_knowledge_definition(self, knowledge_name: str):
        return self._env_action(f"get_knowledge_definition({knowledge_name})")

    def _get_all_knowledge_definitions(self):
        return self._env_action("get_all_knowledge_definitions()")

    @retry_api_call(max_retries=10)
    def _safe_user_env_step(self, action_str):
        """Executes the user environment step with automatic retries for rate limits."""
        return self.user_env.step(action_str)

    def _ask_user(self, question: str):
        """Ask user a question with proper encoder-decoder handling."""
        action_str = f"ask({question})"
        response_text, reward, done = self._safe_user_env_step(action_str)
        if self.args.use_encoder_decoder:
            self.current_encode_decode_info = {"encoded_action": self.user_env.info.get("encoded_action", "")}
        else:
            self.current_encode_decode_info = {}

        if "\n\n[SYSTEM NOTE" in response_text:
            observation = response_text.split("\n\n[SYSTEM NOTE")[0]
        else:
            observation = response_text

        self._refine_query_context(question, observation)

        return {
            "observation": observation,
            "reward": reward,
            "done": done,
            "valid_action": True,
            "interaction_type": "User"
        }

    def _submit_sql(self, sql: str):
        """Submit final SQL solution."""
        if hasattr(self.env, 'close_test_connection'):
            self.env.close_test_connection()

        action_str = f"submit({sql})"
        response_text, reward, done = self._safe_user_env_step(action_str)

        if "\n\n[SYSTEM NOTE" in response_text:
            observation = response_text.split("\n\n[SYSTEM NOTE")[0]
        else:
            observation = response_text

        return {
            "observation": observation,
            "reward": reward,
            "done": done,
            "valid_action": True,
            "interaction_type": "User"
        }

    def _try_emergency_submit(
        self, round_num: int, assistant_text: Optional[str],
        interaction_history: list, idx: int, record: dict,
        step_records: list, thought: str, error_msg: str = None,
        update_budget: bool = True,
    ) -> Optional[dict]:
        """Attempt an emergency SQL submission. Returns finalized result dict on success, None on failure."""
        emergency_sql = "SELECT 1;"
        source_text = assistant_text or ""
        sql_match = re.search(r'(SELECT\s+.*?;)', source_text, re.IGNORECASE | re.DOTALL)
        if sql_match:
            emergency_sql = sql_match.group(1).strip()
            if self.args.verbose:
                print(f"Extracted SQL for emergency submit: {emergency_sql}")

        try:
            if update_budget:
                self.budget_tracker.update_budget("submit")
            function_response = self._submit_sql(emergency_sql)
            observation = function_response["observation"]
            observation += f"\n\n[EMERGENCY SUBMISSION: {thought}]"

            _emerg_action_str = f"submit(sql='{emergency_sql}')"
            interaction_record = {
                "turn": round_num + 1,
                "thought": thought,
                "interaction_object": "User",
                "action": _emerg_action_str,
                "function_name": "submit",
                "function_args": {"sql": emergency_sql},
                "observation": observation,
                "reward": function_response["reward"],
                "valid_action": True,
                "interaction_type": "User",
                "budget": self.budget_tracker.get_budget_info(),
                "emergency_submission": True,
                "model": getattr(self.args, "agent_model", "unknown"),
                "user_simulator": getattr(self.args, "user_model", "unknown"),
                "prompt": thought,
                "response": _emerg_action_str,
                "remaining_budget": self.budget_tracker.get_budget_info()["remaining_budget"],
                "action_input_tokens": token_counter.count_tokens(_emerg_action_str),
                "action_output_tokens": token_counter.count_tokens(str(observation)),
                "action_cost": self.budget_tracker.action_costs.get("submit", 3),
            }
            if error_msg:
                interaction_record["error"] = error_msg
            interaction_history.append(interaction_record)

            if self.args.verbose:
                print(f"Episode completed - Emergency submission ({thought})")
            res = self._finalize_episode_results(idx, interaction_history, record)
            res["step_records"] = step_records
            return res
        except Exception as e:
            if self.args.verbose:
                print(f"Emergency submission failed: {e}")
            return None

    def _run_debug_episode(self, idx: int, record: dict):
        """Handle debug mode episode."""
        interaction_history = []

        if not self.user_env.phase1_completed:
            sol_sql = "\n".join(record['sol_sql']) if isinstance(record['sol_sql'], list) else record['sol_sql']
            result = self._submit_sql(sol_sql)
            function_name = "submit"
            function_args = {"sql": sol_sql}
        else:
            result = self._ask_user("Hi! To better answer your question, could you tell me what do you mean by AOI?")
            function_name = "ask"
            function_args = {"question": "Hi! To better answer your question, could you tell me what do you mean by AOI?"}

        _debug_action_str = f"{function_name}({', '.join([f'{k}={repr(v)}' for k, v in function_args.items()])})"
        interaction_history.append({
            "turn": 1,
            "thought": f"Debug mode: Using {function_name}",
            "interaction_object": result["interaction_type"],
            "action": _debug_action_str,
            "function_name": function_name,
            "function_args": function_args,
            "observation": result["observation"],
            "reward": result["reward"],
            "valid_action": result["valid_action"],
            "interaction_type": result["interaction_type"],
            "budget": self.budget_tracker.get_budget_info(),
            "model": getattr(self.args, "agent_model", "unknown"),
            "user_simulator": getattr(self.args, "user_model", "unknown"),
            "prompt": f"Debug mode: {function_name}",
            "response": result["observation"],
            "remaining_budget": self.budget_tracker.get_budget_info()["remaining_budget"],
            "action_input_tokens": token_counter.count_tokens(_debug_action_str),
            "action_output_tokens": token_counter.count_tokens(str(result["observation"])),
            "action_cost": self.budget_tracker.action_costs.get(function_name, 0),
        })

        res = self._finalize_episode_results(idx, interaction_history, record)
        res["step_records"] = []
        return res

    # ------------------ MAIN EPISODE RUNNER ------------------

    def run_single_episode(
        self,
        idx: int,
        max_rounds: int = 100,
        ppo_selected_memories: Optional[Union[List["EpisodeMemory"], str]] = None,
        step_selector_fn=None,
        step_post_update_fn=None,
        ephemeral_step_memory: bool = False,
    ):
        """Run a single episode using chat.completions with multi-turn messages and XML tag parsing."""
        observation = self.env.reset(idx)
        record = self.env.data_loader.get(idx)

        if self.args.debug_sol_sql:
            return self._run_debug_episode(idx, record)

        self.user_env.set_sql_env(self.env)
        self.budget_tracker.calculate_amb_resolve_budget(record, self.args.verbose)
        clarification_json = {
            "user_query_ambiguity": record.get("user_query_ambiguity", {}),
            "knowledge_ambiguity": record.get("knowledge_ambiguity", []),
        }
        self.user_env.reset(
            ambiguous_query=record["amb_user_query"],
            clarification_json=clarification_json,
            reference_sql=record["sol_sql"],
            follow_up_query=record.get("follow_up", {}).get("query") if "follow_up" in record else None,
            clear_query=record.get("query"),
            follow_up_reference_sql=record.get("follow_up", {}).get("sol_sql") if "follow_up" in record else None
        )

        self._reset_query_context(record)

        system_prompt = self.template.get_init_msg()

        if ppo_selected_memories is not None:
            if isinstance(ppo_selected_memories, str):
                demos = ppo_selected_memories
            else:
                demos_list = ppo_selected_memories
                if self.memory_system is None:
                    demos = ""
                elif hasattr(self.memory_system, "format_memories_for_prompt_demo_style"):
                    demos = self.memory_system.format_memories_for_prompt_demo_style(demos_list)
                else:
                    demos = self.memory_system.format_memories_for_prompt(demos_list)
        else:
            demos = self.template.get_demos()

        query_msg = self.template.get_query_msg(self.user_env.ambiguous_query)
        budget_info = self.budget_tracker.get_budget_info()
        budget_prompt = (
            f"\n\n  [SYSTEM NOTE: You have a total action budget of {budget_info['total_budget']} units:\n"
            "Each action you take will consume budget. Once your budget is depleted, you must submit your final SQL solution.\n]"
        )

        prompt = system_prompt + demos + query_msg + budget_prompt

        if self.args.verbose:
            print(f"Initial observation: {observation}")
            print("-" * 50)

        interaction_history: List[Dict[str, Any]] = []
        step_records: List[Dict[str, Any]] = []
        pending_step_record: Optional[Dict[str, Any]] = None

        consecutive_errors = 0
        max_consecutive_errors = 5
        consecutive_no_tool_calls = 0
        max_consecutive_no_tool_calls = 3

        for round_num in range(max_rounds):
            judged_reward = None
            assistant_text = None
            _step_mem_suffix = ""
            try:
                if self.args.human_mode:
                    response_text = self.agent.get_response("Please provide your action")
                    print(f"Human response: {response_text}")
                    break

                # ------------------------------------------------------------------
                # STEP-WISE MEMORY SELECTION
                # ------------------------------------------------------------------
                if self.args.use_memory and (self.step_memory is not None):
                    try:
                        prev_turn = interaction_history[-1] if interaction_history else None
                        state_blob = {
                            "initial_query": record.get("amb_user_query", ""),
                            "current_query_context": self._current_query_context(record) if hasattr(self, "_current_query_context") else (record.get("amb_user_query", "") or ""),
                            "prev_action": prev_turn.get("action", "START") if prev_turn else "START",
                            "prev_obs": prev_turn.get("observation", "START") if prev_turn else "START",
                        }

                        injected_text = ""
                        selected_ids_int: List[int] = []

                        _step_k = getattr(self.args, "step_k_select", 5)

                        if step_selector_fn is not None:
                            prompt_text, cand_map = self.step_memory.format_candidates_for_step_selector_prompt(
                                state=state_blob,
                                top_k=max(10, _step_k * 2),
                                min_sim=0.30,
                                positive_only=getattr(self.args, "positive_only", False),
                            )
                            if prompt_text and cand_map:
                                result = step_selector_fn(prompt_text, cand_map, state_blob)
                                if isinstance(result, tuple) and len(result) == 2:
                                    selected_ids_int, judged_reward = result
                                else:
                                    selected_ids_int = result or []
                                    judged_reward = None

                                selected_ids_str = [str(i) for i in selected_ids_int if i in cand_map]
                                id2mem = {str(i): cand_map[i] for i in cand_map.keys()}

                                if selected_ids_str:
                                    injected_text = self.step_memory.format_selected_for_agent(selected_ids_str, id2mem)

                                    if judged_reward is None and getattr(self.step_memory, "use_llm_judge", False):
                                        try:
                                            scores = []
                                            for sid in selected_ids_str:
                                                mem = id2mem.get(sid)
                                                if mem is None:
                                                    continue
                                                j_score, _j_meta = self.step_memory.judge_memory_candidate(
                                                    current_state=state_blob,
                                                    candidate_memory=mem,
                                                )
                                                scores.append(j_score)
                                            if scores:
                                                judged_reward = float(sum(scores) / max(1, len(scores)))
                                        except Exception as _e:
                                            if self.args.verbose or self.args.debug_mode:
                                                print(f"[Step-Memory] judge_memory_candidate failed: {_e}")

                                    pending_step_record = {
                                        "turn": int(round_num),
                                        "selected_ids": [int(x) for x in selected_ids_str],
                                        "immediate_reward": None,
                                        "judged_reward": judged_reward,
                                    }
                        else:
                            sel_ids, id2mem = self.step_memory.select_ids(
                                state=state_blob,
                                remaining_budget=self.budget_tracker.remaining_budget,
                                total_budget=self.budget_tracker.total_budget,
                                top_k=_step_k,
                                positive_only=getattr(self.args, "positive_only", False),
                                select_m=1,
                                min_sim=0.80,
                            )
                            if sel_ids:
                                injected_text = self.step_memory.format_selected_for_agent(sel_ids, id2mem)

                        if injected_text:
                            injection = (
                                "\n\n[SYSTEM NOTE: Retrieved similar step outcomes for reference. "
                                "Use them if helpful—do not blindly copy SQL.]\n" + injected_text
                            )
                            if ephemeral_step_memory:
                                _step_mem_suffix = injection
                            else:
                                prompt += injection

                    except Exception as _e:
                        if self.args.verbose:
                            print(f"[StepMemory] retrieval/rendering failed: {_e}")

                if (self.rate_limiter_handle is None) and self.rate_limit_callback:
                    self.rate_limit_callback()

                llm_prompt = prompt + _step_mem_suffix if _step_mem_suffix else prompt

                @retry_api_call(max_retries=10)
                def get_llm_response():
                    _re = getattr(self.args, 'reasoning_effort', None)
                    _msgs = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": llm_prompt},
                    ]
                    return self.agent.llm_provider.chat_completion(
                        messages=_msgs, max_tokens=16384,
                        reasoning_effort=_re if _re else None,
                    )

                completion = get_llm_response()
                consecutive_errors = 0

                if hasattr(completion, 'content'):
                    response_text = (completion.content or "").strip()
                else:
                    response_text = str(completion).strip()

                if not response_text:
                    print(f"WARNING: Empty response from API at turn {round_num + 1}")
                    prompt += """

Observation: Your previous response was empty. Please respond with the correct format:
<thought>your reasoning</thought>
<interaction_object>Environment or User</interaction_object>
<action>your_action(...)</action>

"""
                    continue

                assistant_text = response_text

                token_counter.add_system_input(llm_prompt)
                token_counter.add_system_output(assistant_text or "")

                # --- Parse XML tags ---
                thought, interaction_object, action = self.parse_agent_response(response_text)

                function_name, function_args, is_valid = self._parse_action_to_function_call(action)

                if is_valid and function_name and function_name in self.tool_callables:
                    consecutive_no_tool_calls = 0

                    if self.args.verbose:
                        print(f"Turn {round_num + 1}:")
                        print(f"Thought: {assistant_text or f'I will use {function_name}'}")
                        print(f"Interaction: {'User' if function_name in ['ask', 'submit'] else 'Environment'}")
                        print(f"Action: {function_name}({function_args})")

                    interaction_type = "User" if function_name in ['ask', 'submit'] else "Environment"

                    remaining_budget = self.budget_tracker.update_budget(function_name)
                    if self.args.verbose:
                        print(f"Budget updated. Remaining: {remaining_budget}")

                    try:
                        function_response = self.tool_callables[function_name](**function_args)
                        observation = str(function_response["observation"])
                        reward = function_response["reward"]
                        valid_action = function_response["valid_action"]
                        done = function_response["done"]
                    except Exception as e:
                        observation = f"[Error] Exception during `{function_name}` execution: {e}"
                        reward = 0
                        valid_action = False
                        done = False

                    immediate_reward = 0 if ("Error" in observation or (not valid_action)) else 1

                    action_str = f"{function_name}({', '.join([f'{k}={repr(v)}' for k, v in function_args.items()])})"
                    token_counter.add_system_input(action_str)
                    token_counter.add_system_output(observation)

                    clean_observation = observation.split("\n\n[SYSTEM NOTE")[0] if "\n\n[SYSTEM NOTE" in observation else observation
                    budget_info = self.budget_tracker.get_budget_info()

                    if self.budget_tracker.is_depleted() and not self.budget_tracker.force_submit:
                        if function_name != "submit":
                            self.budget_tracker.force_submit = True
                            observation = (
                                f"{clean_observation}\n\n"
                                f"[SYSTEM NOTE: Your action budget is depleted "
                                f"({budget_info['remaining_budget']}/{budget_info['total_budget']}). "
                                f"You must use the submit(sql) function in the next turn.]"
                            )
                        else:
                            observation = f"{clean_observation}\n\n[SYSTEM NOTE: The agent has already submitted the final SQL query. The task is done.]"
                            done = True
                    elif self.budget_tracker.force_submit:
                        if function_name != "submit":
                            observation = f"{clean_observation}\n\n[SYSTEM NOTE: Your action budget is depleted. You MUST use the submit(sql) function now.]"
                        else:
                            observation = f"{clean_observation}\n\n[SYSTEM NOTE: Forced submission has been submitted. The task is done.]"
                            done = True
                    else:
                        observation = f"{clean_observation}\n\n[SYSTEM NOTE: Remaining action budget: {budget_info['remaining_budget']}/{budget_info['total_budget']}]"

                    if self.args.verbose:
                        print(f"Observation: {str(observation)[:200]}")
                        print(f"Reward: {reward}")
                        print(f"Valid action: {valid_action}")
                        print("-" * 50)

                    _action_cost = self.budget_tracker.action_costs.get(function_name, 0)
                    interaction_record = {
                        "turn": round_num + 1,
                        "thought": assistant_text if assistant_text else f"I'll use {function_name}",
                        "interaction_object": interaction_type,
                        "action": f"{function_name}({', '.join([f'{k}={repr(v)}' for k, v in function_args.items()])})",
                        "function_name": function_name,
                        "function_args": function_args,
                        "observation": str(observation),
                        "reward": reward,
                        "valid_action": valid_action,
                        "interaction_type": interaction_type,
                        "budget": self.budget_tracker.get_budget_info(),
                        "model": getattr(self.args, "agent_model", "unknown"),
                        "user_simulator": getattr(self.args, "user_model", "unknown"),
                        "prompt": llm_prompt,
                        "response": assistant_text or "",
                        "remaining_budget": budget_info["remaining_budget"],
                        "action_input_tokens": token_counter.count_tokens(action_str),
                        "action_output_tokens": token_counter.count_tokens(str(observation)),
                        "action_cost": _action_cost,
                    }
                    if hasattr(self, 'current_encode_decode_info') and self.current_encode_decode_info:
                        interaction_record["encode_decode_info"] = self.current_encode_decode_info
                        self.current_encode_decode_info = {}
                    interaction_history.append(interaction_record)

                    # ------------------------------------------------------------------
                    # STEP-WISE WRITE
                    # ------------------------------------------------------------------
                    if self.args.use_memory and (self.step_memory is not None):
                        prev_turn = interaction_history[-2] if len(interaction_history) >= 2 else None
                        trigger_state_blob = {
                            "initial_query": record.get("amb_user_query", ""),
                            "current_query_context": self._current_query_context(record) if hasattr(self, "_current_query_context") else (record.get("amb_user_query", "") or ""),
                            "prev_action": prev_turn.get("action", "START") if prev_turn else "START",
                            "prev_obs": prev_turn.get("observation", "START") if prev_turn else "START",
                        }

                        outcome_label = "NEGATIVE" if (
                            ("Error" in str(observation)) or
                            ("Default test case failed" in str(observation)) or
                            (not valid_action) or
                            (immediate_reward < 0)
                        ) else "POSITIVE"

                        action_blob = {
                            "func_name": function_name,
                            "func_args": function_args,
                            "observation": str(observation)
                        }

                        self.step_memory.add_step_memory(
                            state=trigger_state_blob,
                            action=action_blob,
                            outcome=outcome_label,
                            note="Auto-saved step memory."
                        )
                        if self.args.verbose:
                            print(f"[Step-Memory p{getattr(self.step_memory,'process_rank',0)}] Saved {outcome_label} for {function_name}")

                    if pending_step_record is not None:
                        pending_step_record["immediate_reward"] = float(immediate_reward)
                        if pending_step_record.get("judged_reward") is None:
                            pending_step_record["judged_reward"] = float(immediate_reward)
                        step_records.append(pending_step_record)

                        if step_post_update_fn is not None:
                            try:
                                step_post_update_fn(step_records[-1])
                            except Exception as _e:
                                if self.args.verbose:
                                    print(f"[Step RL] step_post_update_fn failed: {_e}")

                        pending_step_record = None

                    turn_info = f"""<thought>{thought}</thought>
<interaction_object>{interaction_object}</interaction_object>
<action>{action}</action>

Observation: {observation}

"""
                    prompt += turn_info

                    if done:
                        if self.args.verbose:
                            print("Episode completed")
                        res = self._finalize_episode_results(idx, interaction_history, record)
                        res["step_records"] = step_records
                        return res

                else:
                    consecutive_no_tool_calls += 1
                    if self.args.verbose:
                        print(f"No valid tool call detected in LLM response (consecutive: {consecutive_no_tool_calls})")

                    if pending_step_record is not None:
                        pending_step_record["immediate_reward"] = float(-0.5)
                        pending_step_record["judged_reward"] = float(0.0)
                        step_records.append(pending_step_record)

                        if step_post_update_fn is not None:
                            try:
                                step_post_update_fn(step_records[-1])
                            except Exception as _e:
                                if self.args.verbose:
                                    print(f"[Step RL] step_post_update_fn failed: {_e}")

                        pending_step_record = None

                    should_emergency_submit = (
                        self.budget_tracker.force_submit
                        or self.budget_tracker.get_budget_info()["remaining_budget"] <= 0
                        or consecutive_no_tool_calls >= max_consecutive_no_tool_calls
                    )

                    if should_emergency_submit:
                        reason = "budget depleted" if self.budget_tracker.is_depleted() else f"{consecutive_no_tool_calls} consecutive no-tool-call turns"
                        if self.args.verbose:
                            print(f"EMERGENCY: Forcing submission ({reason})")
                        res = self._try_emergency_submit(
                            round_num, assistant_text, interaction_history,
                            idx, record, step_records,
                            thought=f"Emergency submission - LLM breakdown ({reason})",
                        )
                        if res is not None:
                            return res

                    interaction_history.append({
                        "turn": round_num + 1,
                        "thought": assistant_text if assistant_text else "No response",
                        "interaction_object": "System",
                        "action": "no_action",
                        "function_name": "none",
                        "function_args": {},
                        "observation": "Error: No valid function call detected in response",
                        "reward": 0,
                        "valid_action": False,
                        "interaction_type": "System",
                        "budget": self.budget_tracker.get_budget_info(),
                        "model": getattr(self.args, "agent_model", "unknown"),
                        "user_simulator": getattr(self.args, "user_model", "unknown"),
                        "prompt": llm_prompt,
                        "response": assistant_text or "",
                        "remaining_budget": self.budget_tracker.get_budget_info()["remaining_budget"],
                        "action_input_tokens": 0,
                        "action_output_tokens": 0,
                        "action_cost": 0,
                    })

                    if self.budget_tracker.get_budget_info()["remaining_budget"] <= 3:
                        self.budget_tracker.force_submit = True

                    error_turn_info = f"""<thought>{thought}</thought>
<interaction_object>{interaction_object}</interaction_object>
<action>{action}</action>

Observation: Error: No valid function call detected in response. You must call exactly one function. Use submit(sql) if you are ready, or another function to continue investigating.

"""
                    prompt += error_turn_info

            except Exception as e:
                consecutive_errors += 1
                consecutive_no_tool_calls = 0
                error_msg = f"Error in round {round_num + 1}: {str(e)}"
                print(error_msg)

                if pending_step_record is not None:
                    pending_step_record["immediate_reward"] = float(-0.5)
                    pending_step_record["judged_reward"] = float(0.0)
                    step_records.append(pending_step_record)

                    if step_post_update_fn is not None:
                        try:
                            step_post_update_fn(step_records[-1])
                        except Exception as _e:
                            if self.args.verbose:
                                print(f"[Step RL] step_post_update_fn failed: {_e}")

                    pending_step_record = None

                is_reasoning_error = (
                    "reasoning" in str(e).lower()
                    or "required 'reasoning' item" in str(e)
                    or "summary" in str(e).lower()
                )

                if is_reasoning_error:
                    print(f"Reasoning/summary context error detected. Consecutive errors: {consecutive_errors}")
                else:
                    print(f"Generic error detected. Consecutive errors: {consecutive_errors}")

                if consecutive_errors >= max_consecutive_errors:
                    thought = "Emergency submission due to API errors" if is_reasoning_error else "Emergency submission due to repeated errors"
                    print(f"Too many consecutive errors ({consecutive_errors}). Forcing emergency submission.")
                    res = self._try_emergency_submit(
                        round_num, assistant_text, interaction_history,
                        idx, record, step_records,
                        thought=thought, error_msg=error_msg,
                        update_budget=False,
                    )
                    if res is not None:
                        return res

                if is_reasoning_error:
                    prompt = system_prompt + demos + query_msg + budget_prompt + "\n\n[SYSTEM: Previous attempt failed due to reasoning context error. Please continue with your task.]"
                else:
                    interaction_history.append({
                        "turn": round_num + 1,
                        "thought": "Error occurred",
                        "interaction_object": "System",
                        "action": "error",
                        "function_name": "error",
                        "function_args": {},
                        "observation": error_msg,
                        "reward": 0,
                        "valid_action": False,
                        "interaction_type": "System",
                        "budget": self.budget_tracker.get_budget_info(),
                        "error": error_msg,
                        "model": getattr(self.args, "agent_model", "unknown"),
                        "user_simulator": getattr(self.args, "user_model", "unknown"),
                        "prompt": "",
                        "response": "",
                        "remaining_budget": self.budget_tracker.get_budget_info()["remaining_budget"],
                        "action_input_tokens": 0,
                        "action_output_tokens": 0,
                        "action_cost": 0,
                    })

                    prompt = system_prompt + demos + query_msg + budget_prompt + "\n\n[SYSTEM: Previous attempt failed. Please continue with your task.]"

        if self.args.verbose:
            print("Done: True (max rounds)")
            print(f"Token usage: {token_counter.summary()}")
            print("=" * 50)

        res = self._finalize_episode_results(idx, interaction_history, record)
        res["step_records"] = step_records
        return res

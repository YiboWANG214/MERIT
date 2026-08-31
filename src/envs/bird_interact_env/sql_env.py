# sql_env.py
import psycopg2
import json
import os
import numpy as np
import re
import ast
import time  # Added for backoff
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP

from typing import Dict, List, Tuple

from src.envs.ic_env import (
    BaseEnv,
    AGENT_OBS, ACTION_EXEC, REWARD
)
from src.envs.bird_interact_env.test_case_utils.db_utils import execute_queries, reset_and_restore_database
from src.envs.bird_interact_env.test_case_utils.test_utils import test_case_default
from src.config.db_config import get_db_config

# Set up logger
from rich.logging import RichHandler
import logging
handler = RichHandler(show_time=False)
handler.setLevel(logging.CRITICAL)
logger = logging.getLogger(__name__)
logger.setLevel(logging.CRITICAL)
logger.addHandler(handler)

KNOWLEDGE_VISIBLE_FIELDS = ["id", "knowledge", "description", "definition"]

MAX_RESULT_LENGTH = 1000

query_name = "amb_user_query"

from typing import Callable, Optional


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



class BirdInteractSqlEnv(BaseEnv):
    """Gym environment for SQL with bird-interact specific functionality"""
    name = "bird_interact_sql"

    def __init__(self, db_name_mapper=None, db_host=None, db_port=None, **kwargs):
        """
        Args:
            db_name_mapper: optional callable mapping base DB name -> runtime DB name
            db_host: optional database host to connect to (overrides global/default if provided)
            db_port: optional database port to connect to (overrides global/default if provided)
            **kwargs: forwarded to BaseEnv (e.g., data_path, kb_path, etc.)
        """
        super(BirdInteractSqlEnv, self).__init__(**kwargs)
        self.logger = logger
        self.column_meanings = {}
        self.external_knowledge = {}
        self.agent_external_knowledge = {}
        self.schema = None
        self.phase = 1

        # Use get_db_config with per-env overrides; falls back to GLOBAL_CONFIG when None
        self.sql_config = get_db_config(host=db_host, port=db_port)
        self.db_host = self.sql_config["host"]
        self.db_port = self.sql_config["port"]

        self.original_connection = None
        self.test_connection = None

        self.db_name_mapper = db_name_mapper or (lambda base: base)
        self.base_db_name = None
        self.runtime_db_name = None

    # def set_db_name_mapper(self, fn: Callable[[str], str]):
    #     self.db_name_mapper = fn
    def set_db_name_mapper(self, fn: Optional[Callable[[str], str]]):
        # None => identity mapping
        self.db_name_mapper = fn or (lambda base: base)


    def _load_schema(self, schema_path: str) -> None:
        self.logger.info(f"Loading schema from {schema_path}")
        try:
            with open(schema_path, "r") as f:
                self.schema = f.read()
            self.logger.info(f"Loaded schema")
        except Exception as e:
            self.logger.error(f"Failed to load schema: {e}")
            self.schema = "Schema not available"

    def _load_column_meanings(self, column_meaning_path: str) -> None:
        self.logger.info(f"Loading column meanings from {column_meaning_path}")
        try:
            with open(column_meaning_path, "r") as f:
                self.column_meanings = json.load(f)
            self.column_meanings = {k.lower(): v for k, v in self.column_meanings.items()}
            self.logger.info(f"Loaded column meanings")
        except Exception as e:
            self.logger.error(f"Failed to load column meanings: {e}")
            self.column_meanings = {}

    def _load_external_knowledge(self, kb_path: str) -> None:
        self.logger.info(f"Loading external knowledge from {kb_path}")
        try:
            self.external_knowledge = {}
            with open(kb_path, "r") as f:
                for line in f:
                    knowledge = json.loads(line.strip())
                    self.external_knowledge[knowledge["knowledge"]] = knowledge
            self.logger.info(f"Loaded external knowledge")
        except Exception as e:
            self.logger.error(f"Failed to load external knowledge: {e}")
            self.external_knowledge = {}

    def _filter_knowledge_for_agent(self) -> None:
        self.agent_external_knowledge = self.external_knowledge.copy()
        
        if "knowledge_ambiguity" in self.record:
            deleted_knowledge_ids = []
            for ambiguity in self.record["knowledge_ambiguity"]:
                if "deleted_knowledge" in ambiguity and ambiguity["deleted_knowledge"] is not None:
                    deleted_knowledge_ids.append(ambiguity["deleted_knowledge"])
            
            self.logger.info(f"Filtering out knowledge IDs: {deleted_knowledge_ids}")
            
            if deleted_knowledge_ids:
                to_remove = []
                for k_name, k_info in self.agent_external_knowledge.items():
                    if k_info.get("id") in deleted_knowledge_ids:
                        to_remove.append(k_name)
                
                for k_name in to_remove:
                    self.logger.info(f"Removing knowledge: {k_name}")
                    del self.agent_external_knowledge[k_name]
        
        self.logger.info(f"Agent knowledge has {len(self.agent_external_knowledge)} entries vs {len(self.external_knowledge)} total entries")

    def _close_existing_connections(self):
        """Safely close existing database connections"""
        try:
            if hasattr(self, 'cur') and self.cur:
                self.cur.close()
                self.cur = None
        except Exception as e:
            self.logger.warning(f"Error closing cursor: {e}")
        
        try:
            if hasattr(self, 'cnx') and self.cnx:
                if not self.cnx.closed:
                    self.cnx.close()
                self.cnx = None
        except Exception as e:
            self.logger.warning(f"Error closing connection: {e}")

    def _is_connection_healthy(self):
        """Check if the database connection is healthy"""
        try:
            if not hasattr(self, 'cnx') or not self.cnx or self.cnx.closed:
                return False
            if not hasattr(self, 'cur') or not self.cur:
                return False
            self.cur.execute("SELECT 1")
            return True
        except Exception:
            return False

    def reset_db(self, runtime_db: str, template_db: str):
        """
        Reset database connection with proper cleanup and RETRY logic.
        Fixes 'could not translate host name' and 'failed to terminate connections'
        errors common in high-concurrency RL training.
        """
        # Close existing connections first
        self._close_existing_connections()
        
        max_retries = 5
        base_wait = 2

        for attempt in range(max_retries):
            try:
                # # 1. Try to reset the physical database
                # # This script calls psql/dropdb which can fail if DNS is flaky or DB is locked
                # reset_and_restore_database(self.record['selected_database'], self.sql_config['password'])
                
                # # 2. Try to establish new connection
                # self.cnx = psycopg2.connect(
                #     host=self.sql_config['host'],
                #     port=self.sql_config['port'],
                #     user=self.sql_config['user'],
                #     password=self.sql_config['password'],
                #     database=self.record['selected_database']
                # )
                # self.cur = self.cnx.cursor()
                # self.logger.info(f"Database connection reset for {self.record['selected_database']}")
                # return # Success, exit function
                reset_and_restore_database(
                    db_name=runtime_db,
                    pg_password=self.sql_config["password"],
                    template_db_name=template_db,
                    host=self.db_host,
                    port=self.db_port,
                    logger=self.logger,
                )
                self.cnx = psycopg2.connect(
                    host=self.db_host,
                    port=self.db_port,
                    user=self.sql_config["user"],
                    password=self.sql_config["password"],
                    database=runtime_db,
                )
                self.cur = self.cnx.cursor()
                self.logger.info(f"DB reset OK runtime={runtime_db} template={template_db}")
                # Verify we connected to the intended runtime DB
                try:
                    with self.cnx.cursor() as _c:
                        _c.execute("SELECT current_database();")
                        actual = _c.fetchone()[0]
                    if actual != runtime_db:
                        raise RuntimeError(f"[DB SAFETY] Connected to {actual}, expected runtime_db={runtime_db}")
                except Exception:
                    self._close_existing_connections()
                    raise

                return

            except Exception as e:
                err_str = str(e).lower()
                is_transient = "translate host name" in err_str or "terminate connections" in err_str or "connection" in err_str
                
                if attempt < max_retries - 1 and is_transient:
                    wait_time = base_wait * (2 ** attempt) # Exponential backoff
                    self.logger.warning(f"DB Reset failed (attempt {attempt+1}/{max_retries}). Retrying in {wait_time}s. Error: {e}")
                    time.sleep(wait_time)
                    
                    # Ensure cleanup before retry
                    self._close_existing_connections()
                else:
                    self.logger.error(f"Failed to reset database connection after {max_retries} attempts: {e}")
                    raise e

    def reset_db_extra_info(self):
        """
        Reset extra information for the environment, e.g. the schema, column meaning, and kb for current db.
        """
        try:
            db_path = os.path.join(os.path.dirname(self.data_loader.data_path), self.record['selected_database'])
            
            schema_path = os.path.join(db_path, f"{self.record['selected_database']}_schema.txt")
            self._load_schema(schema_path)
            
            column_meaning_path = os.path.join(db_path, f"{self.record['selected_database']}_column_meaning_base.json")
            self._load_column_meanings(column_meaning_path)
            
            kb_path = os.path.join(db_path, f"{self.record['selected_database']}_kb.jsonl")
            self._load_external_knowledge(kb_path)
            
            self._filter_knowledge_for_agent()
        except Exception as e:
            self.logger.error(f"Error loading database extra info: {e}")

    def _ensure_connection(self):
        """Ensure database connection is healthy, recreate if needed, with retry logic."""
        if hasattr(self, "cnx") and self.cnx and not self.cnx.closed:
            if hasattr(self, "cur") and self.cur:
                self.cur.execute("SELECT 1")
                return  # healthy

        self.logger.warning("Database connection unhealthy, recreating WITHOUT reset_db...")
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                self._close_existing_connections()
                db = self.runtime_db_name or self.record['selected_database']
                self.cnx = psycopg2.connect(
                    host=self.db_host,
                    port=self.db_port,
                    user=self.sql_config['user'],
                    password=self.sql_config['password'],
                    # database=self.record['selected_database'],
                    database=db,
                )
                self.cur = self.cnx.cursor()
                return # Success
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(1)
                else:
                    self.logger.error(f"Failed to recreate connection: {e}")
                    raise e

    def execute_preprocess_sql(self):
        """Execute preprocessing SQL commands with connection validation"""
        if "preprocess_sql" in self.record and self.record["preprocess_sql"]:
            self.logger.info("Executing preprocess SQL commands")
            preprocess_cmds = self.record["preprocess_sql"]
            if isinstance(preprocess_cmds, str):
                preprocess_cmds = [preprocess_cmds]
            
            for cmd in preprocess_cmds:
                try:
                    self._ensure_connection() 
                    self.cur.execute(cmd)
                    self.cnx.commit()
                    self.logger.info(f"Executed preprocess command: {cmd}")
                except Exception as e:
                    self.logger.error(f"Error executing preprocess command: {e}")
                    self.cnx.rollback()
                    try:
                        self._ensure_connection()
                    except:
                        self.logger.error("Could not recover connection, stopping preprocess execution")
                        break

    def execute_cleanup_sql(self):
        """Execute cleanup SQL commands with connection validation"""
        if "clean_up_sqls" in self.record and self.record["clean_up_sqls"]:
            self.logger.info("Executing cleanup SQL commands")
            cleanup_cmds = self.record["clean_up_sqls"]
            if isinstance(cleanup_cmds, str):
                cleanup_cmds = [cleanup_cmds]
            
            for cmd in cleanup_cmds:
                try:
                    self._ensure_connection() 
                    self.cur.execute(cmd)
                    self.cnx.commit()
                    self.logger.info(f"Executed cleanup command: {cmd}")
                except Exception as e:
                    self.logger.error(f"Error executing cleanup command: {e}")
                    self.cnx.rollback() 
                    try:
                        self._ensure_connection()
                    except:
                        self.logger.error("Could not recover connection, stopping cleanup execution")
                        break

    def start_phase_2(self):
        """Prepare environment for phase 2"""
        self.execute_cleanup_sql()
        self.phase = 2
        if "follow_up" in self.record and "sol_sql" in self.record["follow_up"]:
            self.gold = self.record["follow_up"]["sol_sql"]
            if isinstance(self.gold, list):
                self.gold = '\n'.join(self.gold)
        self.logger.info(f"Started phase 2 with gold SQL: {self.gold}")

    def reset(self, index: int = None) -> Tuple[str, Dict]:
        """Create new session and reset environment variables"""
        self.info = {}
        self.trajectory = []
        self.observation = None
        self.phase = 1

        self.logger.info("-------------\nNew task episode initialized")
        self.query_idx = np.random.randint(0, len(self.data_loader)) if index is None else index
        self.record = self.data_loader.get(self.query_idx)

        # base name from dataset
        self.base_db_name = self.record["selected_database"]
        # runtime name (unique if mapper configured)
        self.runtime_db_name = self.db_name_mapper(self.base_db_name)
        self.logger.info(f"Resetting DB base={self.base_db_name} runtime={self.runtime_db_name}")


        # ------------------------------------------------------------------
        # DB SAFETY: If runtime == base, reset_db() will drop/create the base DB
        # name (destructive) and will race in parallel rollouts.
        #
        # In parallel/Ray contexts, refuse unless explicitly overridden.
        # Override only if you *truly* want to reset the shared DB:
        #   export T2SQL_ALLOW_RESET_BASE_DB=1
        # ------------------------------------------------------------------
        if self.runtime_db_name == self.base_db_name:
            allow = os.getenv("T2SQL_ALLOW_RESET_BASE_DB", "0") == "1"
            enforce = os.getenv("T2SQL_ENFORCE_RUNTIME_DB_ISOLATION", "0") == "1"
            world_size = int(os.getenv("WORLD_SIZE", "1") or "1")
            ray_ctx = bool(os.getenv("RAY_WORKER_ID") or os.getenv("RAY_ADDRESS") or os.getenv("RAYLET_PID"))
            if (not allow) and (enforce or world_size > 1 or ray_ctx):
                raise RuntimeError(
                    f"[DB SAFETY] Refusing to reset base DB directly (runtime==base=='{self.base_db_name}'). "
                    "Set env.set_db_name_mapper(...) to isolate runtime DBs (recommended), or set "
                    "T2SQL_ALLOW_RESET_BASE_DB=1 if you intentionally want to reset the shared DB."
                )

        self.query = self.record["amb_user_query"]
        self.gold = self.record["sol_sql"] if "sol_sql" in self.record else "N/A"
        if isinstance(self.gold, list):
            self.gold = '\n'.join(self.gold)
        self.logger.info(f"Query: {self.query}")
        self.logger.info(f"Gold PSQL: {self.gold}")
        self.observation = self.query
        self.reward = None

        self.logger.info(f"Resetting the database for {self.record['selected_database']}")
        # self.reset_db()
        # self.reset_db_extra_info()
        # self.execute_preprocess_sql()

        # IMPORTANT: reset/connect uses runtime name, extra-info uses base name
        self.reset_db(runtime_db=self.runtime_db_name, template_db=f"{self.base_db_name}_template")
        self.reset_db_extra_info()  # keep using base paths that depend on selected_database
        self.execute_preprocess_sql()
        
        return self.observation, self.info

    def step(self, action: str) -> Tuple[str, float, bool, dict]:
        """
        Process an action from the agent and return the observation.
        Enhanced with connection validation.
        """
        reward = 0.0
        done = False
        info = {}
        
        if action.startswith("execute("):
            sql = parse_action_arg(action, "execute")
            
            try:
                self._ensure_connection()
                
                # result, error, timeout = execute_queries(sql, self.record['selected_database'], self.cnx)
                db = self.runtime_db_name or self.record['selected_database']
                result, error, timeout = execute_queries(sql, db, self.cnx)

                if error:
                    observation = f"SQL execution error: {error}"
                    self.info[ACTION_EXEC] = False
                elif timeout:
                    observation = "SQL execution timed out"
                    self.info[ACTION_EXEC] = False
                else:
                    if result:
                        formatted = []
                        if self.cur.description:
                            cols = [desc[0] for desc in self.cur.description]
                            formatted.append(" | ".join(cols))
                            formatted.append("-" * sum(len(c) + 3 for c in cols))
                            
                            for row in result:
                                formatted.append(" | ".join(str(cell) for cell in row))
                            
                            observation = "\n".join(formatted)
                        else:
                            observation = str(result)
                        words_count = len(observation.split())
                        if words_count > MAX_RESULT_LENGTH:
                            observation = " ".join(observation.split()[:MAX_RESULT_LENGTH]) + "..."
                    else:
                        observation = "Query executed successfully. No results to display."
                    self.info[ACTION_EXEC] = True
                    
            except Exception as e:
                observation = f"Connection error during SQL execution: {e}"
                self.info[ACTION_EXEC] = False
                
        elif action.startswith("get_schema()"):
            try:
                self._ensure_connection()
                observation = self.get_schema()
                self.info[ACTION_EXEC] = True
            except Exception as e:
                observation = f"Error getting schema: {e}"
                self.info[ACTION_EXEC] = False
                
        elif action.startswith("get_all_column_meanings()"):
            observation = self.get_all_column_meanings()
            self.info[ACTION_EXEC] = True
            
        elif action.startswith("get_column_meaning("):
            try:
                match = re.search(r"get_column_meaning\((.*)\)", action, re.DOTALL)
                params_str = match.group(1).strip() if match else action[19:-1].strip()
                try:
                    parsed = ast.literal_eval(params_str)
                    if isinstance(parsed, tuple):
                        parts = list(parsed)
                    else:
                        parts = [str(parsed)]
                except Exception:
                    parts = [strip_outer_quotes(p.strip()) for p in params_str.split(",")]
                if len(parts) != 2:
                    observation = "Error: get_column_meaning requires two arguments: table_name, column_name"
                    self.info[ACTION_EXEC] = False
                else:
                    table_name, column_name = parts
                    observation = self.get_column_meaning(table_name, column_name)
                    self.info[ACTION_EXEC] = True
            except Exception as e:
                observation = f"Error parsing arguments for get_column_meaning: {e}"
                self.info[ACTION_EXEC] = False
                
        elif action.startswith("get_all_external_knowledge_names()"):
            observation = str(self.get_all_external_knowledge_names())
            self.info[ACTION_EXEC] = True
            
        elif action.startswith("get_knowledge_definition("):
            try:
                knowledge_name = parse_action_arg(action, "get_knowledge_definition")
                observation = self.get_knowledge_definition(knowledge_name)
                self.info[ACTION_EXEC] = True
            except Exception as e:
                observation = f"Error: {str(e)}"
                self.info[ACTION_EXEC] = False
                
        elif action.startswith("get_all_knowledge_definitions()"):
            observation = self.get_all_knowledge_definitions()
            self.info[ACTION_EXEC] = True
            
        else:
            observation = f"Unknown action: {action}"
            self.info[ACTION_EXEC] = False
        
        if not isinstance(observation, str):
            observation = json.dumps(observation, indent=2) if isinstance(observation, (dict, list)) else str(observation)
        self.observation = observation
        self.trajectory.append((action, self.observation))
        self.logger.info(f"Action: {action}")
        self.logger.info(f"Observation: {self.observation}")
        
        return self.observation, reward, done, self.info
    
    def _format_query_results(self, results, column_names):
        """Format query results as a readable table"""
        if not results:
            return "No results returned."
        
        header = " | ".join(column_names)
        separator = "-" * len(header)
        
        formatted_rows = []
        for row in results:
            formatted_row = " | ".join([str(val) if val is not None else "NULL" for val in row])
            formatted_rows.append(formatted_row)
        
        if len(formatted_rows) > 10:
            formatted_rows = formatted_rows[:10]
            formatted_rows.append("... (showing first 10 rows)")
        
        return "\n".join([header, separator] + formatted_rows)
    
    def close_test_connection(self):
        """Clean up test connection"""
        if self.test_connection:
            self.test_connection.close()
            self.test_connection = None

    def exec_action(self, action: str) -> str:
        pass

    def execute_sql(self, sql: str) -> str:
        """Execute SQL and return the result"""
        try:
            self.cur.execute(sql)
            if self.cur.description is not None:
                rows = self.cur.fetchall()
                cols = [desc[0] for desc in self.cur.description]
                
                result = []
                result.append(" | ".join(cols))
                result.append("-" * sum(len(c) + 3 for c in cols))
                
                for row in rows:
                    result.append(" | ".join(str(cell) for cell in row))
                
                return "\n".join(result)
            else:
                row_count = self.cur.rowcount
                return f"Query executed successfully. {row_count} rows affected."
        except Exception as e:
            return f"SQL execution error: {e}"
    
    # Test case evaluation methods
    def preprocess_results(self, results):
        processed = []
        for row in results:
            new_row = []
            for item in row:
                if isinstance(item, (date, datetime)):
                    new_row.append(item.strftime('%Y-%m-%d'))
                else:
                    new_row.append(item)
            processed.append(tuple(new_row))
        return processed
    
    def remove_comments(self, sql_list):
        if isinstance(sql_list, str):
            sql_list = [sql_list]
            
        cleaned = []
        for sql in sql_list:
            no_block = re.sub(r'/\*.*?\*/', '', sql, flags=re.DOTALL)
            no_line  = re.sub(r'--.*?(\r\n|\r|\n)', r'\1', no_block)
            no_blank = re.sub(r'\n\s*\n+', '\n', no_line)
            cleaned.append(no_blank.strip())
        return cleaned
    
    def remove_distinct(self, sql_list):
        if isinstance(sql_list, str):
            sql_list = [sql_list]
            
        cleaned = []
        for q in sql_list:
            tokens = q.split()
            tokens = [t for t in tokens if t.lower() != 'distinct']
            cleaned.append(' '.join(tokens))
        return cleaned
    
    def remove_order_by(self, sql_list):
        if isinstance(sql_list, str):
            sql_list = [sql_list]
            
        pattern = re.compile(
            r'\bORDER\s+BY\b'
            r'.*?'
            r'(?=(?:\bLIMIT\b|\bFETCH\b|\bOFFSET\b|\)|;|$))',
            flags=re.IGNORECASE | re.DOTALL
        )
        cleaned = []
        for sql in sql_list:
            no_ob = pattern.sub('', sql)
            no_ob = re.sub(r'\s+', ' ', no_ob).strip()
            cleaned.append(no_ob)
        return cleaned
    
    def process_decimals(self, results, decimal_places):
        quantizer = Decimal(1).scaleb(-decimal_places)
        rounded = []
        for row in results:
            new_row = []
            for item in row:
                if isinstance(item, Decimal):
                    new_row.append(item.quantize(quantizer, rounding=ROUND_HALF_UP))
                elif isinstance(item, float):
                    new_row.append(round(item, decimal_places))
                else:
                    new_row.append(item)
            rounded.append(tuple(new_row))
        return rounded
    
    def ex_base(self, pred_sqls, sol_sqls, decimal_places=2):
        if not pred_sqls or not sol_sqls:
            return False, "Empty SQL query"

        try:
            self.cur.execute(pred_sqls[0])
            predicted_res = self.cur.fetchall() if self.cur.description is not None else []
        except Exception as err:
            return False, f"Error executing predicted SQL: {err}"
        
        try:
            self.cur.execute(sol_sqls[0])
            ground_res = self.cur.fetchall() if self.cur.description is not None else []
        except Exception as err:
            return False, f"Error executing solution SQL: {err}"

        predicted_res = self.preprocess_results(predicted_res)
        ground_res = self.preprocess_results(ground_res)
        
        if not predicted_res and not ground_res:
            return True, "Both queries return empty results"
        
        if not predicted_res:
            return False, "Predicted SQL returns empty results but solution SQL doesn't"
        
        if not ground_res:
            return False, "Solution SQL returns empty results but predicted SQL doesn't"

        if decimal_places is not None:
            predicted_res = self.process_decimals(predicted_res, decimal_places)
            ground_res = self.process_decimals(ground_res, decimal_places)

        if set(predicted_res) == set(ground_res):
            return True, "SQL passed the test case"
        else:
            return False, "Results don't match"
    
    def run_test_case(self, sql: str) -> Tuple[bool, str]:
        test_cases = []
        if self.phase == 2 and "follow_up" in self.record and "test_cases" in self.record["follow_up"]:
            test_cases = self.record["follow_up"]["test_cases"]
        elif "test_cases" in self.record:
            test_cases = self.record["test_cases"]
        
        try:
            # pred_query_result, pred_err, pred_to = execute_queries(sql, self.record['selected_database'], self.cnx)
            db = self.runtime_db_name or self.record["selected_database"]
            pred_query_result, pred_err, pred_to = execute_queries(sql, db, self.cnx)

            if pred_err:
                return False, f"Error executing SQL: {pred_err}"
            if pred_to:
                return False, "SQL execution timed out"
        except Exception as err:
            return False, f"Error executing SQL: {err}"
        
        if self.phase == 2 and "follow_up" in self.record:
            sol_sqls = self.record["follow_up"]["sol_sql"]
            conditions = self.record["follow_up"].get("conditions", {})
        else:
            sol_sqls = self.record.get("sol_sql", "")
            conditions = self.record.get("conditions", {})
        
        if not isinstance(sol_sqls, list):
            sol_sqls = [sol_sqls]
        
        globals()['pred_query_result'] = pred_query_result
        
        if not test_cases:
            try:
                # test_case_default([sql], sol_sqls, self.record['selected_database'], self.cnx, conditions)
                test_case_default([sql], sol_sqls, db, self.cnx, conditions)
                return True, "SQL passed default test case"
            except AssertionError as e:
                return False, f"Default test case failed: {str(e)}"
            except Exception as e:
                self.logger.error(f"Error running default test case: {e}")
                return False, f"Error in default test case: {str(e)}"
        
        try:
            for test_case_code in test_cases:
                if not isinstance(test_case_code, str):
                    continue
                    
                local_ns = {}
                
                try:
                    exec(test_case_code, globals(), local_ns)
                    test_case_func = local_ns.get('test_case')
                    
                    if test_case_func and callable(test_case_func):
                        # test_case_func([sql], sol_sqls, self.record['selected_database'], self.cnx)
                        test_case_func([sql], sol_sqls, db, self.cnx)
                except AssertionError as e:
                    return False, f"Test case assertion failed: {str(e)}"
                except Exception as e:
                    self.logger.error(f"Error running custom test case: {e}")
                    return False, f"Error in test case execution: {str(e)}"
            
            return True, "SQL passed all custom test cases"
        except Exception as e:
            self.logger.error(f"Error running test cases: {e}")
            return False, f"Error in test case execution: {str(e)}"
    
    def get_schema(self) -> str:
        return self.schema or "Schema not available"
    
    def get_all_column_meanings(self) -> str:
        return json.dumps(self.column_meanings, indent=2)
    
    def get_column_meaning(self, table_name: str, column_name: str) -> str:
        key = f"{self.record['selected_database']}|{table_name.lower()}|{column_name.lower()}"
        value = self.column_meanings.get(key, "Column meaning not found")
        if isinstance(value, (dict, list)):
            return json.dumps(value, indent=2)
        return str(value)
    
    def get_all_external_knowledge_names(self) -> List[str]:
        return list(self.agent_external_knowledge.keys())
    
    def get_knowledge_definition(self, knowledge_name: str) -> str:
        if knowledge_name in self.agent_external_knowledge:
            knowledge = self.agent_external_knowledge[knowledge_name]
            knowledge = {k: knowledge[k] for k in KNOWLEDGE_VISIBLE_FIELDS}
            return json.dumps(knowledge, indent=2)
        return "Knowledge not found"
    
    def get_all_knowledge_definitions(self) -> str:
        return json.dumps([{k: v[k] for k in KNOWLEDGE_VISIBLE_FIELDS} for v in self.agent_external_knowledge.values()], indent=2)

    def get_reward(self) -> Tuple[float, Dict]:
        self.info = {}
        self.info[AGENT_OBS] = self.observation
        self.info[REWARD] = 0.0
        self.reward = self.info[REWARD]
        return self.reward, self.info

    # def close(self):
    #     """Enhanced cleanup method"""
    #     self.logger.info("Beginning environment shutdown...")
        
    #     self._close_existing_connections()
        
    #     try:
    #         if hasattr(self, 'record') and self.record:
    #             reset_and_restore_database(self.record['selected_database'], self.sql_config['password'])
    #     except Exception as e:
    #         self.logger.error(f"Error during database reset in cleanup: {e}")
        
    #     self.logger.info("Agent, evaluation env stopped")
    def close(self):
        self._close_existing_connections()

    ############################
    ### MARK: Helper methods ###
    ############################
    def get_intersect_items(self, my_list: List, my_dict: Dict) -> List:
        result = []
        for item in my_list:
            if item in my_dict:
                my_dict[item] -= 1
                if my_dict[item] == 0:
                    del my_dict[item]
                result.append(item)
        return result
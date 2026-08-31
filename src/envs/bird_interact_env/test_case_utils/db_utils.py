# db_utils.py
import os
import subprocess
import psycopg2
import hashlib
import struct
from psycopg2 import OperationalError
from psycopg2.pool import SimpleConnectionPool
from src.config.db_config import get_db_config
from src.envs.bird_interact_env.test_case_utils.logger import (
    log_section_header,
    log_section_footer,
    NullLogger
)
import sys

import time

import uuid
from typing import Any, Optional, Tuple

_postgresql_pools = {}

# Use centralized database configuration
def _advisory_lock_key(text: str) -> int:
    """
    Stable 64-bit signed key for pg_advisory_lock, derived from a string.
    """
    h = hashlib.sha1(text.encode("utf-8")).digest()[:8]
    return struct.unpack(">q", h)[0]


def _get_or_init_pool(db_name):
    """
    Returns a connection pool for the given database name, creating one if it does not exist.
    """
    if db_name not in _postgresql_pools:
        config = get_db_config().copy()
        config.update({"dbname": db_name})
        _postgresql_pools[db_name] = SimpleConnectionPool(
            config["minconn"],
            config["maxconn"],
            dbname=config["dbname"],
            user=config["user"],
            password=config["password"],
            host=config["host"],
            port=config["port"],
        )
    return _postgresql_pools[db_name]

# def perform_query_on_postgresql_databases(query, db_name, conn=None):
#     """
#     Executes the given query on the specified database, returns (result, conn).
#     Automatically commits if the query is recognized as a write operation.
#     """
#     MAX_ROWS = 10000
#     pool = _get_or_init_pool(db_name)
#     need_to_put_back = False

#     if conn is None:
#         conn = pool.getconn()
#         need_to_put_back = True

#     cursor = conn.cursor()
#     cursor.execute("SET statement_timeout = '60s';")  # 60s query timeout

#     try:
#         cursor.execute(query)
#         lower_q = query.strip().lower()
#         conn.commit()

#         if lower_q.startswith("select") or lower_q.startswith("with"):
#             # Fetch up to MAX_ROWS + 1 to see if there's an overflow
#             rows = cursor.fetchmany(MAX_ROWS + 1)
#             if len(rows) > MAX_ROWS:
#                 rows = rows[:MAX_ROWS]
#             result = rows
#         else:
#             try:
#                 result = cursor.fetchall()
#             except psycopg2.ProgrammingError:
#                 result = None

#         return (result, conn)

#     except Exception as e:
#         conn.rollback()
#         raise e
#     finally:
#         cursor.close()
#         if need_to_put_back:
#             # If you only need a single query, you could return it right away:
#             # But usually, we keep the same conn for subsequent queries, so do nothing.
#             # If you truly do not want to reuse it, uncomment below:
#             # pool.putconn(conn)
#             pass
# def perform_query_on_postgresql_databases(query, db_name, conn=None):
#     """
#     Executes the given query on the specified database, returns (result, conn).
#     If conn is provided, uses it directly. Otherwise uses connection pool.
#     """
#     db_name = _resolve_db_name(db_name)
#     MAX_ROWS = 10000
    
#     if conn is not None:
#         # Use the provided connection directly
#         cursor = conn.cursor()
#         cursor.execute("SET statement_timeout = '60s';")
        
#         try:
#             cursor.execute(query)
#             lower_q = query.strip().lower()
#             conn.commit()

#             if lower_q.startswith("select") or lower_q.startswith("with"):
#                 rows = cursor.fetchmany(MAX_ROWS + 1)
#                 if len(rows) > MAX_ROWS:
#                     rows = rows[:MAX_ROWS]
#                 result = rows
#             else:
#                 try:
#                     result = cursor.fetchall()
#                 except psycopg2.ProgrammingError:
#                     result = None

#             return (result, conn)

#         except Exception as e:
#             conn.rollback()
#             raise e
#         finally:
#             cursor.close()
    
#     else:
#         # Fall back to connection pool logic (existing code)
#         pool = _get_or_init_pool(db_name)
#         conn = pool.getconn()
#         cursor = conn.cursor()
#         cursor.execute("SET statement_timeout = '60s';")

#         try:
#             cursor.execute(query)
#             lower_q = query.strip().lower()
#             conn.commit()

#             if lower_q.startswith("select") or lower_q.startswith("with"):
#                 rows = cursor.fetchmany(MAX_ROWS + 1)
#                 if len(rows) > MAX_ROWS:
#                     rows = rows[:MAX_ROWS]
#                 result = rows
#             else:
#                 try:
#                     result = cursor.fetchall()
#                 except psycopg2.ProgrammingError:
#                     result = None

#             return (result, conn)

#         except Exception as e:
#             conn.rollback()
#             raise e
#         finally:
#             cursor.close()
#             # Note: Don't put connection back to pool here since caller might reuse it
def perform_query_on_postgresql_databases(
    query: str,
    db_name: str,
    conn=None,
    *,
    commit: Optional[bool] = None,
    use_savepoint: bool = True,
    statement_timeout_s: int = 60,
    max_rows: int = 10000,
) -> Tuple[Any, Any]:
    """
    Executes query and returns (result, conn).

    Safety:
      - If conn is provided, we DO NOT commit by default.
      - If conn is None (we borrow from pool), we DO commit by default.

    Works with outer BEGIN/ROLLBACK and SAVEPOINT-based sandboxing.
    """
    db_name = _resolve_db_name(db_name)

    borrowed = False
    if conn is None:
        pool = _get_or_init_pool(db_name)
        conn = pool.getconn()
        borrowed = True

    if commit is None:
        commit = borrowed  # borrowed => commit; provided conn => no commit

    cursor = conn.cursor()
    sp_name = None
    try:
        # statement timeout
        timeout_val = f"{int(statement_timeout_s)}s"
        try:
            cursor.execute("SET LOCAL statement_timeout = %s;", (timeout_val,))
        except Exception:
            cursor.execute("SET statement_timeout = %s;", (timeout_val,))

        # savepoint protects outer transaction from abort on statement error
        if (not commit) and use_savepoint:
            sp_name = "sp_" + uuid.uuid4().hex
            cursor.execute(f"SAVEPOINT {sp_name};")

        cursor.execute(query)

        # fetch results if any
        if cursor.description is not None:
            rows = cursor.fetchmany(max_rows + 1)
            if len(rows) > max_rows:
                rows = rows[:max_rows]
            result = rows
        else:
            result = None

        if sp_name is not None:
            cursor.execute(f"RELEASE SAVEPOINT {sp_name};")
            sp_name = None

        if commit:
            conn.commit()

        return result, conn

    except Exception:
        # rollback safely
        if sp_name is not None:
            cursor.execute(f"ROLLBACK TO SAVEPOINT {sp_name};")
            cursor.execute(f"RELEASE SAVEPOINT {sp_name};")
        else:
            conn.rollback()
        raise

    finally:
        cursor.close()
        # Keep existing behavior: caller controls returning the conn to pool





def close_postgresql_connection(db_name, conn):
    """
    Release a connection back to the pool when you are done with it.
    """
    if db_name in _postgresql_pools:
        pool = _postgresql_pools[db_name]
        pool.putconn(conn)

def close_all_postgresql_pools():
    """
    Closes all connections in all pools (e.g., at application shutdown).
    """
    for pool in _postgresql_pools.values():
        pool.closeall()
    _postgresql_pools.clear()

def close_postgresql_pool(db_name):
    """
    Close the pool for a specific db_name and remove its reference.
    """
    if db_name in _postgresql_pools:
        pool = _postgresql_pools.pop(db_name)
        pool.closeall()

# def get_connection_for_phase(db_name, logger):
#     """
#     Acquire a new connection (borrowed from the connection pool) for a specific phase.
#     """
#     logger.info(f"Acquiring dedicated connection for phase on db: {db_name}")
#     db_name = _resolve_db_name(db_name)
#     result, conn = perform_query_on_postgresql_databases("SELECT 1", db_name, conn=None)
#     return conn
    

# def reset_and_restore_database(db_name, pg_password, template_db_name=None, logger=None):
def reset_and_restore_database(db_name, pg_password, template_db_name=None, logger=None, host=None, port=None):
    """
    Resets the specified database by creating it from the corresponding template database.
    Robust version: Retries on connection failure and raises Exceptions instead of sys.exit.
    """
    if logger is None:
        # Simple dummy logger if none provided
        class NullLogger:
            def info(self, msg): pass
            def error(self, msg): print(f"[DB Error] {msg}", file=sys.stderr)
        logger = NullLogger()
    lock_conn = None
    lock_cur = None
    lock_key = None
    try:
        cfg = get_db_config(host=host, port=port)
        pg_host = cfg["host"]
        pg_port = cfg["port"]
        pg_user = cfg["user"]

        env_vars = os.environ.copy()
        env_vars["PGPASSWORD"] = pg_password

        # IMPORTANT:
        if template_db_name is None:
            template_db_name = f"{db_name}_template"  # fallback only

        # template_db_name = _resolve_db_name(template_db_name)
        # template_db_name = f"{db_name}_template"
        db_name = _resolve_db_name(db_name)

        # --- STEP 0: Serialize resets per runtime DB across processes ---
        lock_key = _advisory_lock_key(f"t2sql_reset:{db_name}")
        lock_conn = psycopg2.connect(
            dbname="postgres",
            host=pg_host,
            port=pg_port,
            user=pg_user,
            password=pg_password,
            connect_timeout=10,
            application_name="t2sql_reset_lock",
        )
        lock_conn.autocommit = True
        lock_cur = lock_conn.cursor()
        lock_cur.execute("SELECT pg_advisory_lock(%s);", (lock_key,))
        logger.info(f"Acquired advisory lock for reset of {db_name} (key={lock_key})")


        logger.info(f"Resetting database {db_name} using template {template_db_name}")
        logger.info(f"Closing connection pool for database {db_name} before resetting.")
        
        # Ensure pool is closed before attempting reset
        try:
            close_postgresql_pool(db_name)
        except Exception as e:
            logger.error(f"Warning: Failed to close connection pool: {e}")

        # --- STEP 1: Terminate Connections (With Retry) ---
        terminate_command = [
            "psql",
            "-h", pg_host,
            "-p", str(pg_port),
            "-U", pg_user,
            "-d", "postgres",
            "-c",
            f"""
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname = '{db_name}' AND pid <> pg_backend_pid();
            """
        ]

        max_retries = 5
        for attempt in range(max_retries):
            try:
                subprocess.run(
                    terminate_command,
                    check=True,
                    env=env_vars,
                    timeout=60,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE # Capture stderr for debugging
                )
                logger.info(f"All connections to database {db_name} have been terminated.")
                break # Success, exit retry loop
            except subprocess.CalledProcessError as e:
                if attempt < max_retries - 1:
                    wait_time = 2 * (2 ** attempt) # Exponential backoff: 2s, 4s, 8s...
                    logger.info(f"Terminate connections failed (Exit {e.returncode}). Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    # On final failure, raise exception with detailed stderr
                    err_msg = e.stderr.decode().strip() if e.stderr else "No stderr captured"
                    raise RuntimeError(f"Failed to terminate connections after {max_retries} retries. Postgres Error: {err_msg}")

        # --- STEP 2: Drop Database ---
        drop_command = [
            "dropdb",
            "--if-exists",
            "-h", pg_host,
            "-p", str(pg_port),
            "-U", pg_user,
            db_name,
        ]
        try:
            subprocess.run(
                drop_command,
                check=True,
                env=env_vars,
                timeout=60,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE
            )
        except subprocess.CalledProcessError as e:
            err_msg = e.stderr.decode().strip() if e.stderr else "No stderr captured"
            raise RuntimeError(f"Failed to drop database {db_name}. Postgres Error: {err_msg}")

        logger.info(f"Database {db_name} dropped if it existed.")

        # --- STEP 3: Create Database from Template ---
        # create_command = [
        #     "createdb",
        #     "-h", pg_host,
        #     "-p", str(pg_port),
        #     "-U", pg_user,
        #     db_name,
        #     "--template", template_db_name
        # ]
        create_command = [
            "createdb",
            "-h", pg_host,
            "-p", str(pg_port),
            "-U", pg_user,
            db_name,
            "--template", template_db_name
        ]
        try:
            subprocess.run(
                create_command,
                check=True,
                env=env_vars,
                timeout=120, # Allow slightly longer for creation
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE
            )
        except subprocess.CalledProcessError as e:
            err_msg = e.stderr.decode().strip() if e.stderr else "No stderr captured"
            raise RuntimeError(f"Failed to create database {db_name}. Postgres Error: {err_msg}")

        logger.info(f"Database {db_name} created from template {template_db_name} successfully.")

    # --- Exception Handling: Raise instead of sys.exit ---
    except subprocess.TimeoutExpired as e:
        logger.error(f"Timeout expired while resetting {db_name} from template: {e}")
        # Raise standard exception so PPO trainer catches it, skips episode, and continues
        raise RuntimeError(f"Timeout resetting DB {db_name}") from e
        
    except Exception as e:
        # Catch RuntimeError (from above) or other unexpected errors
        logger.error(f"Unexpected error resetting {db_name} from template: {e}")
        # Re-raise so parent process handles the failure (e.g., assigns negative reward)
        raise
    finally:
        # Always release advisory lock
        try:
            if lock_cur is not None and lock_key is not None:
                lock_cur.execute("SELECT pg_advisory_unlock(%s);", (lock_key,))
        finally:
            if lock_cur is not None:
                lock_cur.close()
            if lock_conn is not None:
                lock_conn.close()

# def create_ephemeral_db_copies(base_db_names, num_copies, pg_password, logger):
#     """
#     For each base database in base_db_names, create `num_copies` ephemeral DB copies 
#     from base_db_template. Return a dict: {base_db: [ephemeral1, ephemeral2, ...], ...}
#     """
#     pg_host = get_db_config()['host']
#     pg_port = get_db_config()['port']
#     pg_user = get_db_config()['user']
#     env_vars = os.environ.copy()
#     env_vars["PGPASSWORD"] = pg_password

#     ephemeral_db_pool = {}

#     for base_db in base_db_names:
#         base_template = f"{base_db}_template"
#         ephemeral_db_pool[base_db] = []

#         for i in range(1, num_copies+1):
#             ephemeral_name = f"{base_db}_process_{i}"
#             # If it already exists, drop it first
#             drop_cmd = [
#                 "dropdb", "--if-exists",
#                 "-h", pg_host,
#                 "-p", str(pg_port),
#                 "-U", pg_user,
#                 ephemeral_name
#             ]
#             subprocess.run(drop_cmd, check=False, env=env_vars,
#                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

#             # createdb
#             create_cmd = [
#                 "createdb",
#                 "-h", pg_host,
#                 "-p", str(pg_port),
#                 "-U", pg_user,
#                 ephemeral_name,
#                 "--template", base_template
#             ]
#             logger.info(f"Creating ephemeral db {ephemeral_name} from {base_template}...")
#             subprocess.run(create_cmd, check=True, env=env_vars,
#                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

#             ephemeral_db_pool[base_db].append(ephemeral_name)

#         logger.info(f"For base_db={base_db}, ephemeral db list = {ephemeral_db_pool[base_db]}")

#     return ephemeral_db_pool

# def drop_ephemeral_dbs(ephemeral_db_pool_dict, pg_password, logger):
#     """
#     Delete all ephemeral databases created during the script execution.
#     """
#     pg_host = get_db_config()['host']
#     pg_port = get_db_config()['port']
#     pg_user = get_db_config()['user']
#     env_vars = os.environ.copy()
#     env_vars["PGPASSWORD"] = pg_password

#     logger.info("=== Cleaning up ephemeral databases ===")
#     for base_db, ephemeral_list in ephemeral_db_pool_dict.items():
#         for ephemeral_db in ephemeral_list:
#             logger.info(f"Dropping ephemeral db: {ephemeral_db}")
#             drop_cmd = [
#                 "dropdb",
#                 "--if-exists",
#                 "-h", pg_host,
#                 "-p", str(pg_port),
#                 "-U", pg_user,
#                 ephemeral_db
#             ]
#             try:
#                 subprocess.run(drop_cmd, check=True, env=env_vars,
#                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
#             except subprocess.CalledProcessError as e:
#                 logger.error(f"Failed to drop ephemeral db {ephemeral_db}: {e}")

# def clean_sql(sql: str) -> str:
#     """
#     Remove SQL comments and extra whitespace from SQL queries.
    
#     Args:
#         sql: Raw SQL query potentially containing comments
        
#     Returns:
#         Cleaned SQL query without comments
#     """
#     if not sql:
#         return sql
    
#     lines = sql.split('\n')
#     cleaned_lines = []
    
#     for line in lines:
#         # Remove lines that are purely comments (start with --)
#         stripped = line.strip()
#         if stripped.startswith('--'):
#             continue
        
#         # Remove inline comments (anything after -- on a line with code)
#         if '--' in line:
#             # Keep the part before the comment
#             code_part = line.split('--')[0].rstrip()
#             if code_part:  # Only add if there's actual code
#                 cleaned_lines.append(code_part)
#         else:
#             # No comment, keep the line as-is
#             cleaned_lines.append(line)
    
#     # Join lines and clean up excessive whitespace
#     cleaned_sql = '\n'.join(cleaned_lines)
    
#     # Remove multiple consecutive blank lines
#     import re
#     cleaned_sql = re.sub(r'\n\s*\n\s*\n+', '\n\n', cleaned_sql)
    
#     return cleaned_sql.strip()

def execute_queries(queries, db_name, conn=None, logger=None, section_title="", is_solution=True, commit=True):
    """
    Executes a list of queries using the same connection (conn).
    Inputs:
        queries: List[str] or str
        db_name: str
        conn: psycopg2.extensions.connection or None
        logger: Logger or None
        section_title: str
        is_solution: bool
        commit: bool, whether to commit after each query
    Returns:
        Tuple[List[Any], bool, bool]:
            - query_result: List of query results
            - execution_error: True if there was an error executing the query
            - timeout_error: True if the query timed out
    """
    if logger is None:
        logger = NullLogger()

    log_section_header(section_title, logger)
    query_result = None
    execution_error = False
    timeout_error = False
    
    if isinstance(queries, str):
        queries = [queries]

    for i, query in enumerate(queries):
        try:
            logger.info(f"Executing query {i+1}/{len(queries)}: {query}")
            query_result, conn = perform_query_on_postgresql_databases(
                query, db_name, conn=conn, commit=commit, use_savepoint=False
            )
            logger.info(f"Query result: {query_result}")
        except psycopg2.errors.QueryCanceled as e:
            logger.error(f"Timeout error executing query {i}: {e}")
            if is_solution:
                timeout_error = True
        except OperationalError as e:
            logger.error(f"OperationalError executing query {i}: {e}")
            if is_solution:
                execution_error = str(e)
        except psycopg2.Error as e:
            logger.error(f"psycopg2 Error executing query {i}: {e}")
            if is_solution:
                execution_error = str(e)
        except subprocess.TimeoutExpired as e:
            logger.error(f"Subprocess timeout executing query {i}: {e}")
            if is_solution:
                timeout_error = True
        except Exception as e:
            logger.error(f"Generic error executing query {i}: {e}")
            if is_solution:
                execution_error = str(e)
        finally:
            logger.info(f"[{section_title}] DB: {db_name}, conn info: {conn}")

    log_section_footer(logger)
    return query_result, execution_error, timeout_error




# ========= for multi-processes =============

import os, re, time

def _resolve_db_name(db_name: str) -> str:
    """
    Optionally suffix the DB name per process (e.g., credit -> credit_p0)
    if T2SQL_DB_SUFFIX is set. This does NOT change the template name.
    """
    suffix = os.getenv("T2SQL_DB_SUFFIX", "").strip()
    if suffix:
        return f"{db_name}_{suffix}"
    return db_name

def _base_name_from_resolved(resolved: str) -> str:
    """
    Removes a trailing _p<digits> or _proc_<digits> suffix when we need the template base.
    e.g., credit_p0 -> credit; credit_proc_3 -> credit
    """
    m = re.match(r"^(.*)_(?:p|proc)_(\d+)$", resolved)
    return m.group(1) if m else resolved
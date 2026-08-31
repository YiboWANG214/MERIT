#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import psycopg2
import sqlparse
from sqlparse import tokens as T
from psycopg2 import sql as psql


# -----------------------------
# DB resolution (dbname vs schema)
# -----------------------------

@dataclass(frozen=True)
class DBTarget:
    mode: str          # "database" | "schema"
    dbname: str
    schema_name: str


class DBResolver:
    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        root_dbname: str = "postgres",
        resolution_mode: str = "auto",  # auto|database|schema
        connect_timeout: int = 5,
    ) -> None:
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.root_dbname = root_dbname
        self.resolution_mode = resolution_mode
        self.connect_timeout = connect_timeout
        self._cache: Dict[str, DBTarget] = {}

    def _try_connect_db(self, dbname: str) -> bool:
        try:
            conn = psycopg2.connect(
                host=self.host, port=self.port, user=self.user, password=self.password,
                dbname=dbname, connect_timeout=self.connect_timeout
            )
            conn.close()
            return True
        except Exception:
            return False

    def _schema_exists(self, schema: str) -> bool:
        try:
            conn = psycopg2.connect(
                host=self.host, port=self.port, user=self.user, password=self.password,
                dbname=self.root_dbname, connect_timeout=self.connect_timeout
            )
            conn.autocommit = True
            cur = conn.cursor()
            cur.execute("SELECT 1 FROM information_schema.schemata WHERE schema_name=%s;", (schema,))
            ok = cur.fetchone() is not None
            cur.close()
            conn.close()
            return ok
        except Exception:
            return False

    def resolve(self, selected_database: str) -> DBTarget:
        if selected_database in self._cache:
            return self._cache[selected_database]

        mode = self.resolution_mode.lower()
        if mode == "database":
            if not self._try_connect_db(selected_database):
                raise RuntimeError(f"Cannot connect to dbname={selected_database} (resolution_mode=database)")
            t = DBTarget("database", selected_database, "public")
            self._cache[selected_database] = t
            return t

        if mode == "schema":
            if not self._schema_exists(selected_database):
                raise RuntimeError(f"Schema '{selected_database}' not found in root db '{self.root_dbname}'")
            t = DBTarget("schema", self.root_dbname, selected_database)
            self._cache[selected_database] = t
            return t

        # auto
        if self._try_connect_db(selected_database):
            t = DBTarget("database", selected_database, "public")
            self._cache[selected_database] = t
            return t
        if self._schema_exists(selected_database):
            t = DBTarget("schema", self.root_dbname, selected_database)
            self._cache[selected_database] = t
            return t

        raise RuntimeError(
            f"Could not resolve selected_database='{selected_database}' as database or schema in '{self.root_dbname}'."
        )


# -----------------------------
# SQL program validator (Robust & Safe)
# -----------------------------

_COMMIT_RE = re.compile(r"^\s*(COMMIT|ROLLBACK)\s*;?\s*$", re.IGNORECASE)

class ProgramValidator:
    def __init__(self, resolver: DBResolver, statement_timeout_ms: int = 8000, strict_select: bool = False) -> None:
        self.resolver = resolver
        self.statement_timeout_ms = statement_timeout_ms
        self.strict_select = strict_select

    def _is_executable(self, stmt: str) -> bool:
        """
        Determines if a string contains actual executable SQL tokens.
        Filters out strings that are just comments or whitespace to prevent 'empty query' errors.
        """
        if not stmt or not stmt.strip():
            return False
        
        parsed = sqlparse.parse(stmt)
        if not parsed:
            return False
        
        # Check if the statement contains any Keyword, DDL, DML, or Identifiers
        for token in parsed[0].flatten():
            if token.ttype in (T.Keyword, T.Keyword.DML, T.Keyword.DDL):
                return True
            if token.ttype is None and not token.is_whitespace:
                # This usually catches identifiers or function calls
                return True
        
        return False

    def validate_snippets(self, selected_database: str, snippets: List[str]) -> Tuple[bool, str]:
        """
        Validate a list of SQL snippets (each may contain multiple statements).
        Runs inside a SINGLE transaction that is ALWAYS rolled back to ensure safety.
        """
        target = self.resolver.resolve(selected_database)
        conn = None
        try:
            conn = psycopg2.connect(
                host=self.resolver.host,
                port=self.resolver.port,
                user=self.resolver.user,
                password=self.resolver.password,
                dbname=target.dbname,
            )
            
            # 1. Start a transaction block. Nothing is saved unless commit() is called.
            conn.autocommit = False 
            cur = conn.cursor()

            cur.execute("SET LOCAL statement_timeout = %s;", (self.statement_timeout_ms,))
            if target.mode == "schema":
                cur.execute(psql.SQL("SET LOCAL search_path TO {}, public;").format(psql.Identifier(target.schema_name)))

            # Execute statements in order
            for snippet in snippets:
                if not snippet or not snippet.strip():
                    continue
                
                # Safety check for explicit commit/rollback
                if _COMMIT_RE.search(snippet):
                    return False, "Error: Solution contains prohibited COMMIT/ROLLBACK."

                for stmt in sqlparse.split(snippet):
                    stmt_clean = stmt.strip()
                    
                    # Skip if it's just comments or whitespace
                    if not self._is_executable(stmt_clean):
                        continue

                    # Prepare for analysis: strip comments/semicolons
                    stmt_core = sqlparse.format(stmt_clean, strip_comments=True).strip().rstrip(';')
                    upper_sql = stmt_core.upper()
                    
                    # Heuristic: Check if the statement modifies data (even inside a CTE)
                    # If it does, we CANNOT wrap it in a SELECT wrapper.
                    is_data_modifying = any(kw in upper_sql for kw in [
                        'INSERT ', 'UPDATE ', 'DELETE ', 'CREATE ', 'DROP ', 
                        'ALTER ', 'TRUNCATE ', 'CALL ', 'DO '
                    ])

                    # Heuristic: Is it a SELECT-like query that is safe to wrap?
                    is_select_start = upper_sql.startswith("SELECT") or upper_sql.startswith("WITH")

                    if is_select_start and not is_data_modifying:
                        # Safe to wrap to verify execution without fetching massive data
                        if self.strict_select:
                            # Strict: Ensure count works (heavier)
                            wrapper = f"SELECT COUNT(*) FROM ({stmt_core}) AS subq;"
                        else:
                            # Fast: Just check if it runs (LIMIT 1)
                            wrapper = f"SELECT * FROM ({stmt_core}) AS subq LIMIT 1;"
                        
                        try:
                            cur.execute(wrapper)
                            # Fetch to ensure execution completes
                            _ = cur.fetchone()
                        except psycopg2.ProgrammingError as e:
                            # Fallback: Sometimes valid CTEs fail inside a wrapper due to complex nesting
                            # If wrapper fails, try executing the raw statement
                            conn.rollback() # Reset the sub-transaction state
                            cur.execute("SET LOCAL statement_timeout = %s;", (self.statement_timeout_ms,)) # Restore timeout
                            cur.execute(stmt_clean)
                    else:
                        # Execute raw (DDL, DML, or complex/mixed CTEs)
                        cur.execute(stmt_clean)

            # 2. CRITICAL SAFETY: Always Rollback.
            # This undoes all CREATE/UPDATE/INSERT statements from this run.
            conn.rollback()
            cur.close()
            conn.close()
            return True, ""
            
        except Exception as e:
            if conn is not None:
                conn.rollback()
                conn.close()
            return False, str(e)


# -----------------------------
# JSONL helpers
# -----------------------------

def read_jsonl(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def as_list(x: Union[str, List[str], None]) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        return [str(s) for s in x if str(s).strip()]
    return [str(x)]


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to JSONL dataset to verify.")
    ap.add_argument("--limit", type=int, default=None, help="Verify only first N examples (optional).")

    ap.add_argument("--db_host", required=True)
    ap.add_argument("--db_port", type=int, required=True)
    ap.add_argument("--db_user", default="postgres")
    ap.add_argument("--db_password", default="123123")
    ap.add_argument("--root_db", default="postgres")
    ap.add_argument("--resolution_mode", choices=["auto", "schema", "database"], default="auto")

    ap.add_argument("--statement_timeout_ms", type=int, default=8000)
    ap.add_argument("--strict_select", action="store_true", help="Use COUNT(*) wrapper for SELECT (stricter).")

    ap.add_argument("--failures_out", default="exec_failures.jsonl", help="Where to write failure report JSONL.")
    args = ap.parse_args()

    rows = read_jsonl(args.input, limit=args.limit)
    print(f"Loaded {len(rows)} examples from {args.input}")

    resolver = DBResolver(
        host=args.db_host, port=args.db_port,
        user=args.db_user, password=args.db_password,
        root_dbname=args.root_db, resolution_mode=args.resolution_mode,
    )
    validator = ProgramValidator(
        resolver=resolver,
        statement_timeout_ms=args.statement_timeout_ms,
        strict_select=args.strict_select,
    )

    total = 0
    base_ok = 0
    follow_ok = 0
    failures: List[Dict[str, Any]] = []

    for ex in rows:
        total += 1
        instance_id = ex.get("instance_id", "")
        selected_db = ex.get("selected_database", "")
        category = ex.get("category", "")

        preprocess = as_list(ex.get("preprocess_sql"))
        cleanup = as_list(ex.get("clean_up_sqls"))

        # --- Base Solution Validation
        sol_list = ex.get("sol_sql")
        base_solutions = as_list(sol_list[0] if isinstance(sol_list, list) and sol_list else sol_list)

        # 1. Validate Base
        # We include cleanup in the execution chain just in case the logic relies on it,
        # but the transaction rollback ensures no persistence regardless.
        ok1, err1 = validator.validate_snippets(selected_db, preprocess + base_solutions + cleanup)
        
        if ok1:
            base_ok += 1
        else:
            failures.append({
                "instance_id": instance_id,
                "selected_database": selected_db,
                "part": "base",
                "category": category,
                "error": err1,
            })

        # --- Follow-up Validation (if exists)
        fu = ex.get("follow_up", None)
        if fu and isinstance(fu, dict) and fu.get("sol_sql") is not None:
            fu_sql = as_list(fu.get("sol_sql"))
            
            # 2. Validate Follow-up
            # CHAINING: We re-run [Preprocess] + [Base] so [Follow-up] runs on the correct state,
            # since the previous transaction was rolled back.
            combined_chain = preprocess + base_solutions + fu_sql + cleanup
            
            ok2, err2 = validator.validate_snippets(selected_db, combined_chain)
            
            if ok2:
                follow_ok += 1
            else:
                failures.append({
                    "instance_id": instance_id,
                    "selected_database": selected_db,
                    "part": "follow_up",
                    "category": category,
                    "error": err2,
                })
        else:
            # if no follow-up, count it as N/A (not a failure)
            follow_ok += 0

        if total % 200 == 0:
            print(f"Checked {total}... (base_ok={base_ok}, follow_ok={follow_ok}, failures={len(failures)})")

    print("========================================")
    print(f"Total examples checked: {total}")
    print(f"Base SQL passed:        {base_ok}/{total}")
    print(f"Follow-up SQL failures: {sum(1 for f in failures if f['part']=='follow_up')}")
    print(f"Total failures:         {len(failures)}")
    print("========================================")

    # write failure report
    with open(args.failures_out, "w", encoding="utf-8") as f:
        for item in failures:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote failures to: {args.failures_out}")


if __name__ == "__main__":
    main()
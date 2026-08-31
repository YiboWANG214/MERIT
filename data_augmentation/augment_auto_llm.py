# augment_auto_llm.py
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import psycopg2
import sqlparse
from psycopg2 import sql as psql
from sqlparse import tokens as T
from sqlparse.sql import Identifier, IdentifierList, Token

from augment_llm_nl_queries import generate_ambiguous_query_wrapper


@dataclass(frozen=True)
class DBTarget:
    mode: str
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
        resolution_mode: str = "auto",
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
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                dbname=dbname,
                connect_timeout=self.connect_timeout,
            )
            conn.close()
            return True
        except Exception:
            return False

    def _schema_exists(self, schema: str) -> bool:
        try:
            conn = psycopg2.connect(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                dbname=self.root_dbname,
                connect_timeout=self.connect_timeout,
            )
            conn.autocommit = True
            cur = conn.cursor()
            cur.execute(
                "SELECT 1 FROM information_schema.schemata WHERE schema_name=%s;",
                (schema,),
            )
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
                raise RuntimeError(
                    f"Cannot connect to dbname={selected_database} (resolution_mode=database)"
                )
            t = DBTarget("database", selected_database, "public")
            self._cache[selected_database] = t
            return t

        if mode == "schema":
            if not self._schema_exists(selected_database):
                raise RuntimeError(
                    f"Schema '{selected_database}' not found in root db '{self.root_dbname}'"
                )
            t = DBTarget("schema", self.root_dbname, selected_database)
            self._cache[selected_database] = t
            return t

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


@dataclass
class ColumnInfo:
    name: str
    udt_name: str
    data_type: str
    is_nullable: bool
    is_pk: bool
    is_fk: bool


@dataclass
class TableInfo:
    name: str
    columns: Dict[str, ColumnInfo]  # lower(col) -> ColumnInfo
    pk: List[str]                   # lower(col)
    fk_cols: List[str]              # lower(col)


@dataclass
class DBSchema:
    schema_name: str
    tables: Dict[str, TableInfo]    # lower(table) -> TableInfo


class SchemaCache:
    def __init__(self, resolver: DBResolver, statement_timeout_ms: int = 5000) -> None:
        self.resolver = resolver
        self.statement_timeout_ms = statement_timeout_ms
        self._cache: Dict[str, DBSchema] = {}

    def get(self, selected_database: str) -> DBSchema:
        if selected_database in self._cache:
            return self._cache[selected_database]

        target = self.resolver.resolve(selected_database)
        conn = psycopg2.connect(
            host=self.resolver.host,
            port=self.resolver.port,
            user=self.resolver.user,
            password=self.resolver.password,
            dbname=target.dbname,
        )
        conn.autocommit = True
        cur = conn.cursor()
        cur.execute("SET statement_timeout = %s;", (self.statement_timeout_ms,))
        if target.mode == "schema":
            cur.execute(
                psql.SQL("SET search_path TO {}, public;").format(
                    psql.Identifier(target.schema_name)
                )
            )

        schema = target.schema_name

        cur.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema=%s AND table_type='BASE TABLE';
            """,
            (schema,),
        )
        tables = [r[0] for r in cur.fetchall()]

        cur.execute(
            """
            SELECT tc.table_name, kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
             AND tc.table_schema = kcu.table_schema
            WHERE tc.table_schema=%s AND tc.constraint_type='PRIMARY KEY'
            ORDER BY tc.table_name, kcu.ordinal_position;
            """,
            (schema,),
        )
        pk_map: Dict[str, List[str]] = {}
        for t, c in cur.fetchall():
            pk_map.setdefault(t.lower(), []).append(c.lower())

        cur.execute(
            """
            SELECT tc.table_name, kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
             AND tc.table_schema = kcu.table_schema
            WHERE tc.table_schema=%s AND tc.constraint_type='FOREIGN KEY';
            """,
            (schema,),
        )
        fk_map: Dict[str, List[str]] = {}
        for t, c in cur.fetchall():
            fk_map.setdefault(t.lower(), []).append(c.lower())

        cur.execute(
            """
            SELECT table_name, column_name, data_type, udt_name, is_nullable
            FROM information_schema.columns
            WHERE table_schema=%s;
            """,
            (schema,),
        )
        col_rows = cur.fetchall()

        table_infos: Dict[str, TableInfo] = {}
        for t in tables:
            tkey = t.lower()
            table_infos[tkey] = TableInfo(
                name=t,
                columns={},
                pk=pk_map.get(tkey, []),
                fk_cols=fk_map.get(tkey, []),
            )

        for table_name, column_name, data_type, udt_name, is_nullable in col_rows:
            tkey = table_name.lower()
            if tkey not in table_infos:
                continue
            ckey = column_name.lower()
            table_infos[tkey].columns[ckey] = ColumnInfo(
                name=column_name,
                udt_name=udt_name,
                data_type=data_type,
                is_nullable=(str(is_nullable).upper() == "YES"),
                is_pk=(ckey in table_infos[tkey].pk),
                is_fk=(ckey in table_infos[tkey].fk_cols),
            )

        cur.close()
        conn.close()

        s = DBSchema(schema_name=schema, tables=table_infos)
        self._cache[selected_database] = s
        return s


class ProgramValidator:
    _COMMIT_RE = re.compile(r"^\s*(COMMIT|ROLLBACK)\s*;?\s*$", re.IGNORECASE)

    def __init__(
        self,
        resolver: DBResolver,
        statement_timeout_ms: int = 8000,
        strict_select: bool = False,
    ) -> None:
        self.resolver = resolver
        self.statement_timeout_ms = statement_timeout_ms
        self.strict_select = strict_select

    def _is_executable(self, stmt: str) -> bool:
        if not stmt or not stmt.strip():
            return False
        parsed = sqlparse.parse(stmt)
        if not parsed:
            return False
        for token in parsed[0].flatten():
            if token.ttype in (T.Keyword, T.Keyword.DML, T.Keyword.DDL):
                return True
            if token.ttype is None and not token.is_whitespace:
                return True
        return False

    def validate_snippets(self, selected_database: str, snippets: List[str]) -> Tuple[bool, str]:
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

            conn.autocommit = False
            cur = conn.cursor()

            cur.execute("SET LOCAL statement_timeout = %s;", (self.statement_timeout_ms,))
            if target.mode == "schema":
                cur.execute(
                    psql.SQL("SET LOCAL search_path TO {}, public;").format(
                        psql.Identifier(target.schema_name)
                    )
                )

            for snippet in snippets:
                if not snippet or not snippet.strip():
                    continue

                if self._COMMIT_RE.search(snippet):
                    return False, "Error: Solution contains prohibited COMMIT/ROLLBACK."

                for stmt in sqlparse.split(snippet):
                    stmt_clean = stmt.strip()
                    if not self._is_executable(stmt_clean):
                        continue

                    stmt_core = sqlparse.format(stmt_clean, strip_comments=True).strip().rstrip(";")
                    upper_sql = stmt_core.upper()

                    is_data_modifying = any(
                        kw in upper_sql
                        for kw in [
                            "INSERT ",
                            "UPDATE ",
                            "DELETE ",
                            "CREATE ",
                            "DROP ",
                            "ALTER ",
                            "TRUNCATE ",
                            "CALL ",
                            "DO ",
                        ]
                    )
                    is_select_start = upper_sql.startswith("SELECT") or upper_sql.startswith("WITH")

                    if is_select_start and not is_data_modifying:
                        if self.strict_select:
                            wrapper = f"SELECT COUNT(*) FROM ({stmt_core}) AS subq;"
                        else:
                            wrapper = f"SELECT * FROM ({stmt_core}) AS subq LIMIT 1;"
                        try:
                            cur.execute(wrapper)
                            _ = cur.fetchone()
                        except psycopg2.ProgrammingError:
                            conn.rollback()
                            cur.execute("SET LOCAL statement_timeout = %s;", (self.statement_timeout_ms,))
                            cur.execute(stmt_clean)
                    else:
                        cur.execute(stmt_clean)

            conn.rollback()
            cur.close()
            conn.close()
            return True, ""

        except Exception as e:
            if conn is not None:
                conn.rollback()
                conn.close()
            return False, str(e)


@dataclass
class SwapCandidate:
    stmt_index: int
    table_alias: str
    col_name: str
    table_real: str
    category: str   # numeric/text/time/bool/other
    location: str   # "select"|"group_by"
    needs_output_alias_preserve: bool
    output_alias_name: Optional[str]


class SQLMutationEngine:
    def __init__(self, schema: DBSchema, rng: random.Random) -> None:
        self.schema = schema
        self.rng = rng

    def mine_swap_candidates(self, sql_program: str) -> List[SwapCandidate]:
        candidates: List[SwapCandidate] = []
        stmts = sqlparse.parse(sql_program)
        for si, st in enumerate(stmts):
            alias_map = extract_alias_map(st)

            for item in get_select_items(st):
                if not isinstance(item, Identifier):
                    continue
                raw = item.value.strip()
                m = QUAL_COL_RE.match(raw)
                if not m:
                    continue
                alias, col = m.group(1), m.group(2)
                if alias not in alias_map:
                    continue

                real_table = alias_map[alias]
                tinfo = self.schema.tables.get(real_table.lower())
                if not tinfo:
                    continue
                cinfo = tinfo.columns.get(col.lower())
                if not cinfo:
                    continue

                cat = col_category(cinfo.udt_name)
                if cinfo.is_pk or cinfo.is_fk:
                    continue

                needs_preserve = item.get_alias() is None
                candidates.append(
                    SwapCandidate(
                        stmt_index=si,
                        table_alias=alias,
                        col_name=col,
                        table_real=real_table,
                        category=cat,
                        location="select",
                        needs_output_alias_preserve=needs_preserve,
                        output_alias_name=col if needs_preserve else None,
                    )
                )

            for item in get_group_by_items(st):
                if not isinstance(item, Identifier):
                    continue
                raw = item.value.strip()
                m = QUAL_COL_RE.match(raw)
                if not m:
                    continue
                alias, col = m.group(1), m.group(2)
                if alias not in alias_map:
                    continue

                real_table = alias_map[alias]
                tinfo = self.schema.tables.get(real_table.lower())
                if not tinfo:
                    continue
                cinfo = tinfo.columns.get(col.lower())
                if not cinfo:
                    continue

                cat = col_category(cinfo.udt_name)
                if cinfo.is_pk or cinfo.is_fk:
                    continue

                candidates.append(
                    SwapCandidate(
                        stmt_index=si,
                        table_alias=alias,
                        col_name=col,
                        table_real=real_table,
                        category=cat,
                        location="group_by",
                        needs_output_alias_preserve=False,
                        output_alias_name=None,
                    )
                )

        viable: List[SwapCandidate] = []
        for c in candidates:
            if self._has_replacement(c):
                viable.append(c)
        return viable

    def _has_replacement(self, cand: SwapCandidate) -> bool:
        tinfo = self.schema.tables.get(cand.table_real.lower())
        if not tinfo:
            return False
        for _, cinfo in tinfo.columns.items():
            if cinfo.name.lower() == cand.col_name.lower():
                continue
            if col_category(cinfo.udt_name) != cand.category:
                continue
            if cinfo.is_pk or cinfo.is_fk:
                continue
            return True
        return False

    def _sample_replacement_col(self, cand: SwapCandidate) -> str:
        tinfo = self.schema.tables[cand.table_real.lower()]
        pool: List[str] = []
        for _, cinfo in tinfo.columns.items():
            if cinfo.name.lower() == cand.col_name.lower():
                continue
            if col_category(cinfo.udt_name) != cand.category:
                continue
            if cinfo.is_pk or cinfo.is_fk:
                continue
            pool.append(cinfo.name)
        if not pool:
            raise RuntimeError("No replacement column found unexpectedly.")
        return self.rng.choice(pool)

    def apply_swap(self, sql_program: str, cand: SwapCandidate) -> str:
        stmts = list(sqlparse.parse(sql_program))
        if cand.stmt_index >= len(stmts):
            return sql_program
        st = stmts[cand.stmt_index]

        old_alias = cand.table_alias
        old_col = cand.col_name
        new_col = self._sample_replacement_col(cand)

        def walk(tlist, clause_state: List[str]):
            toks = list(tlist.tokens)
            i = 0
            while i < len(toks):
                tok = toks[i]
                if tok is None:
                    i += 1
                    continue
                if tok.is_whitespace or tok.ttype in (T.Whitespace, T.Newline) or tok.ttype in T.Comment:
                    i += 1
                    continue

                if tok.ttype in T.Keyword:
                    v = tok.value.upper()
                    if v == "SELECT":
                        clause_state[0] = "select"
                    elif v == "WHERE":
                        clause_state[0] = "where"
                    elif v in ("GROUP BY", "GROUP"):
                        clause_state[0] = "group_by"
                    elif v == "HAVING":
                        clause_state[0] = "having"
                    elif v in ("ORDER BY", "ORDER"):
                        clause_state[0] = "order_by"
                    elif v == "ON":
                        clause_state[0] = "on"
                    elif v == "SET":
                        clause_state[0] = "set"
                    elif v == "FROM":
                        clause_state[0] = "from"
                    elif v == "JOIN" or v.endswith("JOIN"):
                        clause_state[0] = "join"

                if isinstance(tok, Identifier):
                    raw = tok.value.strip()
                    m = QUAL_COL_RE.match(raw)
                    if m and m.group(1) == old_alias and m.group(2) == old_col and clause_state[0] != "on":
                        for inner in tok.tokens[::-1]:
                            if inner.ttype in (T.Name,):
                                inner.value = new_col
                                break
                        if clause_state[0] == "select" and cand.needs_output_alias_preserve:
                            if tok.get_alias() is None:
                                tok.tokens.extend(
                                    [
                                        Token(T.Whitespace, " "),
                                        Token(T.Keyword, "AS"),
                                        Token(T.Whitespace, " "),
                                        Token(T.Name, cand.output_alias_name or old_col),
                                    ]
                                )
                    if tok.is_group:
                        walk(tok, clause_state)
                    i += 1
                    continue

                if isinstance(tok, IdentifierList):
                    for ident in tok.get_identifiers():
                        if isinstance(ident, Identifier):
                            raw = ident.value.strip()
                            m = QUAL_COL_RE.match(raw)
                            if m and m.group(1) == old_alias and m.group(2) == old_col and clause_state[0] != "on":
                                for inner in ident.tokens[::-1]:
                                    if inner.ttype in (T.Name,):
                                        inner.value = new_col
                                        break
                                if clause_state[0] == "select" and cand.needs_output_alias_preserve:
                                    if ident.get_alias() is None:
                                        ident.tokens.extend(
                                            [
                                                Token(T.Whitespace, " "),
                                                Token(T.Keyword, "AS"),
                                                Token(T.Whitespace, " "),
                                                Token(T.Name, cand.output_alias_name or old_col),
                                            ]
                                        )
                            if ident.is_group:
                                walk(ident, clause_state)
                        elif hasattr(ident, "tokens"):
                            walk(ident, clause_state)
                    i += 1
                    continue

                if tok.is_group:
                    walk(tok, clause_state)
                i += 1

        walk(st, ["other"])
        stmts[cand.stmt_index] = st
        return ";\n".join(str(s).strip().rstrip(";") for s in stmts if str(s).strip()) + ";"

    def apply_limit_variation(self, sql_program: str) -> str:
        stmts = sqlparse.parse(sql_program)
        changed = False
        for st in stmts:
            toks = list(st.flatten())
            for i, tok in enumerate(toks):
                if tok.ttype in T.Keyword and tok.value.upper() == "LIMIT":
                    for j in range(i + 1, min(i + 8, len(toks))):
                        if toks[j].ttype in T.Number.Integer:
                            val = int(toks[j].value)
                            new_val = self.rng.choice([5, 10, 20, 50, 100])
                            if new_val == val:
                                new_val = 10 if val != 10 else 20
                            toks[j].value = str(new_val)
                            changed = True
                            break
        if not changed:
            return sql_program
        return ";\n".join(str(s).strip().rstrip(";") for s in stmts if str(s).strip()) + ";"

    def apply_order_toggle(self, sql_program: str) -> str:
        stmts = sqlparse.parse(sql_program)
        changed = False
        for st in stmts:
            in_order = False
            for tok in st.flatten():
                if tok.ttype in T.Keyword and tok.value.upper() == "ORDER":
                    in_order = True
                    continue
                if in_order and tok.ttype in T.Keyword and tok.value.upper() == "BY":
                    continue
                if in_order and tok.ttype in T.Keyword and tok.value.upper() in ("ASC", "DESC"):
                    tok.value = "ASC" if tok.value.upper() == "DESC" else "DESC"
                    changed = True
                    in_order = False
                    break
        if not changed:
            return sql_program
        return ";\n".join(str(s).strip().rstrip(";") for s in stmts if str(s).strip()) + ";"

    def apply_numeric_tweak(self, sql_program: str, factor_range: Tuple[float, float] = (0.7, 1.3)) -> str:
        stmts = sqlparse.parse(sql_program)
        num_tokens: List[Token] = []
        for st in stmts:
            for tok in st.flatten():
                if tok.ttype in T.Number.Float or tok.ttype in T.Number.Integer:
                    num_tokens.append(tok)

        if not num_tokens:
            return sql_program

        tok = self.rng.choice(num_tokens)
        try:
            val = float(tok.value)
        except Exception:
            return sql_program

        factor = self.rng.uniform(factor_range[0], factor_range[1])
        new_val = val * factor

        if tok.ttype in T.Number.Integer:
            tok.value = str(max(0, int(round(new_val))))
        else:
            tok.value = str(round(new_val, 3))

        return ";\n".join(str(s).strip().rstrip(";") for s in stmts if str(s).strip()) + ";"

    def generate_diverse_followup(self, base_sql: str, candidates: List[SwapCandidate]) -> Tuple[str, str, str]:
        group_by_cands = [c for c in candidates if c.location == "group_by"]
        numeric_select_cands = [c for c in candidates if c.location == "select" and c.category == "numeric"]

        strategies = ["constraint", "aggregation"]
        if group_by_cands:
            strategies.append("pivot")
        if numeric_select_cands:
            strategies.append("attribute")

        choice = self.rng.choice(strategies)

        if choice == "pivot":
            cand = self.rng.choice(group_by_cands)
            new_sql = self.apply_swap(base_sql, cand)
            new_col = self._sample_replacement_col(cand)
            return new_sql, f"Analyze the results by {new_col} instead of {cand.col_name}.", "topic_pivot"

        if choice == "attribute":
            cand = self.rng.choice(numeric_select_cands)
            new_sql = self.apply_swap(base_sql, cand)
            return (
                new_sql,
                f"Show me the {cand.category} metric based on {self._sample_replacement_col(cand)} instead.",
                "attribute_change",
            )

        if choice == "aggregation":
            inner = base_sql.strip().rstrip(";")
            new_sql = f"SELECT COUNT(*) FROM ({inner}) AS subq;"
            return new_sql, "How many records are returned by this query?", "aggregation"

        f_sql, f_text = self._add_constraint_logic(base_sql)
        return f_sql, f_text, "constraint_change"

    def _add_constraint_logic(self, base_sql: str) -> Tuple[str, str]:
        if has_group_by(base_sql) and not re.search(r"\bHAVING\b", base_sql, re.IGNORECASE):
            k = self.rng.choice([3, 5, 10])
            follow_sql = base_sql.rstrip().rstrip(";")
            m = re.search(r"\bORDER\s+BY\b", follow_sql, re.IGNORECASE)
            if m:
                idx = m.start()
                follow_sql = follow_sql[:idx] + f"HAVING COUNT(*) >= {k}\n" + follow_sql[idx:]
            else:
                m2 = re.search(r"\bLIMIT\b", follow_sql, re.IGNORECASE)
                if m2:
                    idx = m2.start()
                    follow_sql = follow_sql[:idx] + f"HAVING COUNT(*) >= {k}\n" + follow_sql[idx:]
                else:
                    follow_sql = follow_sql + f"\nHAVING COUNT(*) >= {k}"
            follow_sql += ";"
            return follow_sql, f"Show only groups that have at least {k} records."

        if has_limit(base_sql):
            follow_sql = re.sub(
                r"(\bLIMIT\s+)(\d+)",
                lambda m: m.group(1) + str(max(1, int(m.group(2)) // 2)),
                base_sql,
                count=1,
                flags=re.IGNORECASE,
            )
            return follow_sql, "Now return a smaller subset of rows by using a stricter LIMIT."

        follow_sql = base_sql.rstrip().rstrip(";") + "\nLIMIT 20;"
        return follow_sql, "Now return only the first 20 rows."


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _is_numeric_udt(udt: str) -> bool:
    return udt in {"int2", "int4", "int8", "float4", "float8", "numeric", "decimal", "money"}


def _is_text_udt(udt: str) -> bool:
    return udt in {"text", "varchar", "bpchar", "citext"} or "char" in udt


def _is_time_udt(udt: str) -> bool:
    return udt in {"date", "timestamp", "timestamptz", "time", "timetz"}


def _is_bool_udt(udt: str) -> bool:
    return udt == "bool"


def col_category(udt: str) -> str:
    if _is_numeric_udt(udt):
        return "numeric"
    if _is_time_udt(udt):
        return "time"
    if _is_bool_udt(udt):
        return "bool"
    if _is_text_udt(udt):
        return "text"
    return "other"


QUAL_COL_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")


def _next_non_ws(tokens: List[Any], i: int) -> Optional[Any]:
    j = i
    while j < len(tokens):
        tok = tokens[j]
        if tok is None:
            j += 1
            continue
        if (
            getattr(tok, "is_whitespace", False)
            or getattr(tok, "ttype", None) in (T.Whitespace, T.Newline)
            or getattr(tok, "ttype", None) in T.Comment
        ):
            j += 1
            continue
        return tok
    return None


def extract_alias_map(statement) -> Dict[str, str]:
    alias_map: Dict[str, str] = {}

    def walk(tlist):
        toks = list(tlist.tokens)
        i = 0
        while i < len(toks):
            tok = toks[i]
            if tok is None or tok.is_whitespace or tok.ttype in (T.Whitespace, T.Newline) or tok.ttype in T.Comment:
                i += 1
                continue

            if tok.ttype in T.Keyword:
                v = tok.value.upper()
                if v == "FROM" or v == "JOIN" or v.endswith("JOIN"):
                    nxt = _next_non_ws(toks, i + 1)
                    if isinstance(nxt, IdentifierList):
                        for ident in nxt.get_identifiers():
                            if isinstance(ident, Identifier):
                                real = ident.get_real_name()
                                alias = ident.get_alias() or real
                                if real:
                                    alias_map[alias] = real
                    elif isinstance(nxt, Identifier):
                        real = nxt.get_real_name()
                        alias = nxt.get_alias() or real
                        if real:
                            alias_map[alias] = real

            if tok.is_group:
                walk(tok)
            i += 1

    walk(statement)
    return alias_map


def get_select_items(statement) -> List[Any]:
    items: List[Any] = []

    def walk(tlist):
        toks = list(tlist.tokens)
        i = 0
        while i < len(toks):
            tok = toks[i]
            if tok is None or tok.is_whitespace or tok.ttype in (T.Whitespace, T.Newline) or tok.ttype in T.Comment:
                i += 1
                continue

            if tok.ttype in T.Keyword and tok.value.upper() == "SELECT":
                nxt = _next_non_ws(toks, i + 1)
                if isinstance(nxt, IdentifierList):
                    for ident in nxt.get_identifiers():
                        items.append(ident)
                elif nxt is not None:
                    items.append(nxt)

            if tok.is_group:
                walk(tok)
            i += 1

    walk(statement)
    return items


def get_group_by_items(statement) -> List[Any]:
    items: List[Any] = []

    def walk(tlist):
        toks = list(tlist.tokens)
        i = 0
        while i < len(toks):
            tok = toks[i]
            if tok is None or tok.is_whitespace or tok.ttype in (T.Whitespace, T.Newline) or tok.ttype in T.Comment:
                i += 1
                continue

            is_groupby = False
            k = None
            if tok.ttype in T.Keyword and tok.value.upper() == "GROUP BY":
                is_groupby = True
                k = i + 1
            elif tok.ttype in T.Keyword and tok.value.upper() == "GROUP":
                j = i + 1
                while j < len(toks) and (
                    toks[j].is_whitespace or toks[j].ttype in (T.Whitespace, T.Newline) or toks[j].ttype in T.Comment
                ):
                    j += 1
                if j < len(toks) and str(toks[j]).upper() == "BY":
                    is_groupby = True
                    k = j + 1

            if is_groupby and k is not None:
                nxt = _next_non_ws(toks, k)
                if isinstance(nxt, IdentifierList):
                    for ident in nxt.get_identifiers():
                        items.append(ident)
                elif isinstance(nxt, Identifier):
                    items.append(nxt)

            if tok.is_group:
                walk(tok)
            i += 1

    walk(statement)
    return items


def has_group_by(sql_text: str) -> bool:
    return bool(re.search(r"\bGROUP\s+BY\b", sql_text, re.IGNORECASE))


def has_order_by(sql_text: str) -> bool:
    return bool(re.search(r"\bORDER\s+BY\b", sql_text, re.IGNORECASE))


def has_limit(sql_text: str) -> bool:
    return bool(re.search(r"\bLIMIT\b", sql_text, re.IGNORECASE))


def build_example(
    selected_db: str,
    instance_id: str,
    category: str,
    base_sql: str,
    follow_sql: str,
    follow_type: str,
    query_text: str,
    amb_query: str,
    user_query_ambiguity: Dict[str, Any],
    follow_up_text: str,
) -> Dict[str, Any]:
    return {
        "instance_id": instance_id,
        "selected_database": selected_db,
        "query": query_text,
        "preprocess_sql": [],
        "clean_up_sqls": [],
        "sol_sql": [base_sql],
        "external_knowledge": [],
        "test_cases": [],
        "category": category,
        "high_level": True,
        "conditions": {"decimal": -1, "distinct": False, "order": bool(has_order_by(base_sql))},
        "amb_user_query": amb_query,
        "user_query_ambiguity": user_query_ambiguity,
        "knowledge_ambiguity": [],
        "follow_up": {
            "query": follow_up_text,
            "sol_sql": follow_sql,
            "external_knowledge": [],
            "type": follow_type,
            "test_cases": [],
            "category": category,
            "difficulty_tier": "Simple",
            "conditions": {"decimal": -1, "distinct": False, "order": bool(has_order_by(follow_sql))},
        },
        "difficulty_tier": "Moderate",
    }


def append_jsonl_line(f, obj: Dict[str, Any], do_fsync: bool = False) -> None:
    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    f.flush()
    if do_fsync:
        os.fsync(f.fileno())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input JSONL path.")
    parser.add_argument("--output", default="bird_interact_data_augmented.jsonl")
    parser.add_argument("--target_total", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=13)

    parser.add_argument("--db_host", required=True)
    parser.add_argument("--db_port", type=int, required=True)
    parser.add_argument("--db_user", default="postgres")
    parser.add_argument("--db_password", default="123123")
    parser.add_argument("--root_db", default="postgres")
    parser.add_argument("--resolution_mode", choices=["auto", "database", "schema"], default="auto")

    parser.add_argument("--statement_timeout_ms", type=int, default=8000)
    parser.add_argument("--strict_select", action="store_true")
    parser.add_argument("--augment_categories", default="Query", help="Comma list: Query,Management")

    parser.add_argument("--max_attempts", type=int, default=100000)
    parser.add_argument("--max_attempts_per_item", type=int, default=50)

    args = parser.parse_args()
    rng = random.Random(args.seed)

    print("Testing database connection...")
    try:
        conn = psycopg2.connect(
            host=args.db_host,
            port=args.db_port,
            user=args.db_user,
            password=args.db_password,
            dbname=args.root_db,
            connect_timeout=5,
        )
        print("✓ Database connection successful!")
        conn.close()
    except Exception as e:
        print(f"✗ Database connection failed: {e}")
        sys.exit(1)

    rows = read_jsonl(args.input)
    print(f"Loaded {len(rows)} examples from {args.input}")

    if len(rows) >= args.target_total:
        print("Already at or above target_total; writing truncated output.")
        write_jsonl(args.output, rows[: args.target_total])
        return

    # open output and write the existing rows immediately
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as out_f:
        # write the original rows first
        for r in rows:
            append_jsonl_line(out_f, r, do_fsync=False)

        categories = {c.strip() for c in args.augment_categories.split(",") if c.strip()}
        seed_pool = [r for r in rows if r.get("category") in categories and r.get("sol_sql")]
        if not seed_pool:
            raise RuntimeError(f"No seed examples found for categories={categories}")

        resolver = DBResolver(
            host=args.db_host,
            port=args.db_port,
            user=args.db_user,
            password=args.db_password,
            root_dbname=args.root_db,
            resolution_mode=args.resolution_mode,
        )
        schema_cache = SchemaCache(resolver, statement_timeout_ms=args.statement_timeout_ms)
        validator = ProgramValidator(
            resolver,
            statement_timeout_ms=args.statement_timeout_ms,
            strict_select=args.strict_select,
        )

        existing_ids = set(r.get("instance_id") for r in rows if r.get("instance_id"))
        need = args.target_total - len(rows)

        generated = 0
        attempts = 0

        while generated < need and attempts < args.max_attempts:
            attempts += 1
            seed_ex = rng.choice(seed_pool)
            selected_db = seed_ex["selected_database"]
            category = seed_ex.get("category", "Query")
            base_sql_seed = seed_ex["sol_sql"][0]

            try:
                schema = schema_cache.get(selected_db)
            except Exception:
                continue

            engine = SQLMutationEngine(schema, rng)
            swap_cands = engine.mine_swap_candidates(base_sql_seed)

            ok_base = False
            ok_follow = False

            for _ in range(args.max_attempts_per_item):
                sql_try = base_sql_seed

                ops = []
                if swap_cands and rng.random() < 0.65:
                    ops.append(("swap", rng.choice(swap_cands)))
                if rng.random() < 0.35:
                    ops.append(("num", None))
                if rng.random() < 0.25:
                    ops.append(("order", None))
                if rng.random() < 0.25:
                    ops.append(("limit", None))

                for op, payload in ops:
                    if op == "swap":
                        sql_try = engine.apply_swap(sql_try, payload)
                    elif op == "num":
                        sql_try = engine.apply_numeric_tweak(sql_try)
                    elif op == "order":
                        sql_try = engine.apply_order_toggle(sql_try)
                    elif op == "limit":
                        sql_try = engine.apply_limit_variation(sql_try)

                ok_base, _ = validator.validate_snippets(selected_db, [sql_try])
                if not ok_base:
                    continue

                new_candidates = engine.mine_swap_candidates(sql_try)
                follow_sql, follow_text, follow_type = engine.generate_diverse_followup(sql_try, new_candidates)

                ok_follow, _ = validator.validate_snippets(selected_db, [sql_try, follow_sql])
                if not ok_follow:
                    continue

                base_sql = sql_try
                break

            if not ok_base or not ok_follow:
                continue

            query_text, amb_query, user_query_ambiguity = generate_ambiguous_query_wrapper(base_sql)

            new_id = f"{selected_db}_auto_{uuid.uuid4().hex[:10]}"
            if new_id in existing_ids:
                continue
            existing_ids.add(new_id)

            ex_new = build_example(
                selected_db=selected_db,
                instance_id=new_id,
                category=category,
                base_sql=base_sql,
                follow_sql=follow_sql,
                follow_type=follow_type,
                query_text=query_text,
                amb_query=amb_query,
                user_query_ambiguity=user_query_ambiguity,
                follow_up_text=follow_text,
            )

            # --- NEW: write immediately ---
            append_jsonl_line(out_f, ex_new, do_fsync=False)
            generated += 1

            if generated % 50 == 0:
                print(f"Generated {generated}/{need} (attempts={attempts})")

        if generated < need:
            print(f"[WARN] Only generated {generated} / {need} after {attempts} attempts.")
        else:
            print(f"✓ Generated {generated} new examples.")

    print(f"Wrote {len(rows) + generated} examples to {args.output}")



if __name__ == "__main__":
    main()

# augment_llm_nl_queries.py
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from openai import AzureOpenAI
from src.llm_utils.config_azure import model_config as mc


def _normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _extract_first_json_object(text: str) -> Dict[str, Any]:
    """
    Robust JSON extraction:
    - strips code fences
    - finds first balanced {...} JSON object
    """
    if not text:
        raise ValueError("Empty model output")

    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    obj = json.loads(text)
    if isinstance(obj, dict):
        return obj

    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found in model output")

    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        else:
            if ch == '"':
                in_str = True
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    chunk = text[start : i + 1]
                    obj = json.loads(chunk)
                    if not isinstance(obj, dict):
                        raise ValueError("Extracted JSON is not an object")
                    return obj

    raise ValueError("Unbalanced JSON braces in model output")


def _ensure_ambiguity_schema(amb_map: Any) -> Dict[str, Any]:
    if not isinstance(amb_map, dict):
        amb_map = {}
    amb_map.setdefault("critical_ambiguity", [])
    amb_map.setdefault("non_critical_ambiguity", [])
    if not isinstance(amb_map["critical_ambiguity"], list):
        amb_map["critical_ambiguity"] = []
    if not isinstance(amb_map["non_critical_ambiguity"], list):
        amb_map["non_critical_ambiguity"] = []
    return amb_map


def _quick_sql_outline(sql_program: str) -> Dict[str, Any]:
    """
    Lightweight extraction to give the model structure hints.
    """
    s = sql_program.strip().rstrip(";")
    up = s.upper()

    def _grab(pattern: str) -> Optional[str]:
        m = re.search(pattern, s, flags=re.IGNORECASE | re.DOTALL)
        return m.group(1).strip() if m else None

    tables = []
    for m in re.finditer(r"\bFROM\s+([A-Za-z_][A-Za-z0-9_\.]*)", s, flags=re.IGNORECASE):
        tables.append(m.group(1))
    for m in re.finditer(r"\bJOIN\s+([A-Za-z_][A-Za-z0-9_\.]*)", s, flags=re.IGNORECASE):
        tables.append(m.group(1))
    tables = list(dict.fromkeys(tables))

    outline = {
        "has_group_by": "GROUP BY" in up,
        "has_order_by": "ORDER BY" in up,
        "has_limit": "LIMIT" in up,
        "tables": tables,
        "select_clause": _grab(r"\bSELECT\b(.*?)(?:\bFROM\b|$)"),
        "where_clause": _grab(r"\bWHERE\b(.*?)(?:\bGROUP\b|\bORDER\b|\bLIMIT\b|\bHAVING\b|$)"),
        "group_by_clause": _grab(r"\bGROUP\s+BY\b(.*?)(?:\bORDER\b|\bLIMIT\b|\bHAVING\b|$)"),
        "having_clause": _grab(r"\bHAVING\b(.*?)(?:\bORDER\b|\bLIMIT\b|$)"),
        "order_by_clause": _grab(r"\bORDER\s+BY\b(.*?)(?:\bLIMIT\b|$)"),
        "limit_value": _grab(r"\bLIMIT\b\s+(\d+)"),
        "aggregations": re.findall(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", s, flags=re.IGNORECASE),
    }
    outline["aggregations"] = [a.upper() for a in outline["aggregations"]]
    return outline


def _clean_ambiguity_entries(sql_program: str, amb_query: str, amb_map: Dict[str, Any]) -> Dict[str, Any]:
    """
    Best-effort sanitation:
      - ensure each entry is dict-like
      - ensure term appears in amb_query
      - ensure sql_snippet roughly appears in sql_program (whitespace-normalized)
    """
    norm_sql = _normalize_ws(sql_program)
    norm_amb = amb_query or ""

    def ok_entry(x: Any) -> bool:
        if not isinstance(x, dict):
            return False
        term = str(x.get("term", "")).strip()
        snippet = str(x.get("sql_snippet", "")).strip()
        if not term or not snippet:
            return False
        if term not in norm_amb:
            return False
        if _normalize_ws(snippet) not in norm_sql:
            return False
        return True

    amb_map = _ensure_ambiguity_schema(amb_map)
    amb_map["critical_ambiguity"] = [x for x in amb_map["critical_ambiguity"] if ok_entry(x)]
    amb_map["non_critical_ambiguity"] = [x for x in amb_map["non_critical_ambiguity"] if ok_entry(x)]
    return amb_map


class LLMAmbiguityGenerator:
    """
    Uses Azure OpenAI to generate:
      - clear_query (precise NL)
      - amb_query (intentionally ambiguous NL)
      - ambiguity_map aligned to ambiguous wording
    """

    def __init__(
        self,
        model_config: Optional[Dict[str, Any]] = None,
        model_id: str = "gpt-5",
        api_key: Optional[str] = None,
        azure_endpoint: Optional[str] = None,
        api_version: Optional[str] = None,
        azure_deployment: Optional[str] = None,
        max_retries: int = 2,
    ) -> None:
        if AzureOpenAI is None:
            raise ImportError(
                "openai package with AzureOpenAI is required for LLM generation. "
                "Install `openai` (v1+) or disable LLM via BIRD_INTERACT_USE_LLM=0."
            )

        model_config = model_config or {}
        self.model_id = model_id
        self.max_retries = max_retries

        # --- Required resolution chain (as requested) ---
        self.api_key = (api_key or
                        model_config.get("azure_openai", {}).get("api_key") or
                        os.getenv("AZURE_OPENAI_API_KEY") or
                        os.getenv("AZURE_OPENAI_KEY"))  # Support your custom naming

        self.azure_endpoint = (azure_endpoint or
                               model_config.get("azure_openai", {}).get("endpoint") or
                               os.getenv("AZURE_OPENAI_ENDPOINT") or
                               os.getenv("AZURE_OPENAI_BASE"))  # Support your custom naming

        self.api_version = (api_version or
                            model_config.get("azure_openai", {}).get("api_version") or
                            os.getenv("AZURE_OPENAI_API_VERSION") or
                            "2024-02-15-preview")

        self.azure_deployment = (azure_deployment or
                                 model_config.get("azure_openai", {}).get("deployment_name") or
                                 os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME") or
                                 self.model_id)

        # print("self.api_key:", self.api_key)
        # print("self.azure_endpoint", self.azure_endpoint)
        # print("self.api_version", self.api_version)
        # print("self.azure_deployment", self.azure_deployment)
        if not self.api_key:
            raise ValueError(
                "Azure OpenAI API key is required. Set it via parameter, config file, "
                "or AZURE_OPENAI_API_KEY environment variable."
            )

        if not self.azure_endpoint:
            raise ValueError(
                "Azure OpenAI endpoint is required. Set it via parameter, config file, "
                "or AZURE_OPENAI_ENDPOINT environment variable."
            )

        # Set up Azure OpenAI client
        self.client = AzureOpenAI(
            api_key=self.api_key,
            azure_endpoint=self.azure_endpoint,
            api_version=self.api_version
        )

    def _build_messages(self, sql_program: str) -> List[Dict[str, str]]:
        outline = _quick_sql_outline(sql_program)

        system = (
            "You convert SQL into two natural-language user queries in the style of the original BIRD-Interact dataset.\n\n"
            "Output a single JSON object with keys:\n"
            '  - "clear_query": string (precise, captures key constraints/grouping/metrics/sorting/limit)\n'
            '  - "amb_query": string (plausible but intentionally ambiguous; hide 2-6 important details)\n'
            '  - "ambiguity_map": { "critical_ambiguity": [...], "non_critical_ambiguity": [...] }\n\n'
            "Each ambiguity item must be an object with:\n"
            '  - "term": the vague phrase used verbatim in amb_query\n'
            '  - "sql_snippet": a short exact SQL fragment copied from the input SQL (verbatim or near-verbatim)\n'
            '  - "is_mask": boolean\n'
            '  - "type": one of: knowledge_linking_ambiguity, semantic_ambiguity, entity_ambiguity, '
            "temporal_ambiguity, aggregation_ambiguity, sort_ambiguity, intent_ambiguity, join_path_ambiguity\n\n"
            "Hard style rules (VERY IMPORTANT):\n"
            "- clear_query and amb_query must sound like a real end-user request, not a schema explanation.\n"
            "- DO NOT mention raw table names, raw column names, aliases, or dotted identifiers "
            "(e.g., hubregistry, distributionhubs, h.hubregistry, s.zoneref).\n"
            "- DO NOT write parenthetical mappings like \"hub (hubregistry)\" or \"site_code (s.zoneref)\".\n"
            "- Parentheses are allowed ONLY for human-friendly acronyms/units (e.g., \"Resource Utilization Ratio (RUR)\", \"percentage (%)\").\n"
            "- You MAY use humanized entity names inferred from table names (e.g., distributionhubs -> \"distribution hubs\"), "
            "but never include the raw identifier token.\n"
            "- DO NOT include SQL keywords (SELECT/FROM/WHERE), raw SQL fragments, or full mathematical formulas in clear_query/amb_query.\n"
            "- DO NOT explicitly say \"no filters\" / \"no limits\" when none exist; just omit that.\n"
            "- Prefer 1–2 sentences; avoid overly technical wording.\n\n"
            "Faithfulness rules:\n"
            "- Do NOT invent conditions/metrics not supported by the SQL.\n"
            "- clear_query must faithfully describe: what to return, any filters, grouping, aggregation, sorting direction, and LIMIT (if present) — all in plain English.\n"
            "- If the SQL computes a derived metric, describe it conceptually in words (and you may name it), but do not show the full expression.\n"
            "- amb_query must hide 2–6 important details (e.g., exact thresholds, time window, sort direction, grouping key, join path), while remaining plausible.\n\n"
            "Alignment rules for ambiguity_map:\n"
            "- Every ambiguity item term must appear exactly in amb_query.\n"
            "- Every sql_snippet must be a real fragment present in the input SQL.\n"
            "- Ensure ambiguity items correspond to the vagueness introduced in amb_query.\n\n"
            "Few-shot examples below are FORMAT-ONLY:\n"
            "- They demonstrate structure and tone only.\n"
            "- DO NOT reuse any specific nouns/entities/phrases/numbers from the examples.\n"
            "- Always derive entities, constants, and constraints from the *current input SQL*.\n\n"
            "Return ONLY the JSON object.\n"
        )

        # -------------------------
        # Few-shot Example 1 (SELECT)
        # -------------------------
        style_sql_1 = """
    SELECT
        e.entity_id,
        e.display_name,
        COUNT(DISTINCT r.group_id) AS groups_associated,
        ARRAY_AGG(DISTINCT g.group_name) AS group_names,
        ROUND(AVG(m.score)::numeric, 2) AS avg_score
    FROM entities e
    JOIN relations r ON r.entity_id = e.entity_id
    JOIN groups g ON g.group_id = r.group_id
    JOIN metrics m ON m.entity_id = e.entity_id
    WHERE m.score > 0.4
    GROUP BY e.entity_id, e.display_name
    HAVING COUNT(DISTINCT r.group_id) >= 2
    ORDER BY groups_associated DESC, avg_score DESC;
    """.strip()

        style_outline_1 = _quick_sql_outline(style_sql_1)
        style_user_1 = (
            "FORMAT EXAMPLE 1 (style only; DO NOT copy any domain words/entities/phrases/numbers from this example):\n"
            "SQL:\n"
            f"{style_sql_1}\n\n"
            "SQL outline (hint; may be incomplete):\n"
            f"{json.dumps(style_outline_1, ensure_ascii=False)}"
        )

        style_out_1 = {
            "clear_query": (
                "Show a list of records with their ID and display name, how many different groups they are associated with, "
                "the group names in an array, and their average score rounded to 2 decimal places. "
                "Only include records associated with multiple groups and consider only scores above 0.4. "
                "Sort by the number of groups (highest first), then by average score (highest first)."
            ),
            "amb_query": (
                "Show records with their ID and name, how many groups they are associated with, the group names, and their average score. "
                "Only include records that are active across multiple groups. Sort by group count and score."
            ),
            "ambiguity_map": {
                "critical_ambiguity": [
                    {
                        "term": "active across multiple groups",
                        "sql_snippet": "HAVING COUNT(DISTINCT r.group_id) >= 2",
                        "is_mask": True,
                        "type": "semantic_ambiguity",
                    },
                    {
                        "term": "average score",
                        "sql_snippet": "ROUND(AVG(m.score)::numeric, 2)",
                        "is_mask": True,
                        "type": "aggregation_ambiguity",
                    },
                    {
                        "term": "Sort by group count and score",
                        "sql_snippet": "ORDER BY groups_associated DESC, avg_score DESC",
                        "is_mask": True,
                        "type": "sort_ambiguity",
                    },
                ],
                "non_critical_ambiguity": [
                    {
                        "term": "group names",
                        "sql_snippet": "ARRAY_AGG(DISTINCT g.group_name)",
                        "is_mask": False,
                        "type": "intent_ambiguity",
                    },
                    {
                        "term": "active",
                        "sql_snippet": "WHERE m.score > 0.4",
                        "is_mask": True,
                        "type": "semantic_ambiguity",
                    },
                ],
            },
        }
        style_assistant_1 = json.dumps(style_out_1, ensure_ascii=False)

        # -------------------------
        # Few-shot Example 2 (UPDATE)
        # -------------------------
        style_sql_2 = """
    UPDATE entities
    SET status = 'PREMIUM'
    FROM metrics m
    WHERE entities.entity_id = m.entity_id
    AND entities.tier_level >= 8
    AND m.score > 0.7;
    """.strip()

        style_outline_2 = _quick_sql_outline(style_sql_2)
        style_user_2 = (
            "FORMAT EXAMPLE 2 (style only; DO NOT copy any domain words/entities/phrases/numbers from this example):\n"
            "SQL:\n"
            f"{style_sql_2}\n\n"
            "SQL outline (hint; may be incomplete):\n"
            f"{json.dumps(style_outline_2, ensure_ascii=False)}"
        )

        style_out_2 = {
            "clear_query": (
                "Update the status to 'PREMIUM' for records that meet the tier and score requirements: "
                "tier level at least 8 and score above 0.7."
            ),
            "amb_query": "Set the status to 'PREMIUM' for top-tier, high-scoring records.",
            "ambiguity_map": {
                "critical_ambiguity": [
                    {
                        "term": "top-tier",
                        "sql_snippet": "entities.tier_level >= 8",
                        "is_mask": True,
                        "type": "semantic_ambiguity",
                    },
                    {
                        "term": "high-scoring",
                        "sql_snippet": "m.score > 0.7",
                        "is_mask": True,
                        "type": "semantic_ambiguity",
                    },
                ],
                "non_critical_ambiguity": [
                    {
                        "term": "status",
                        "sql_snippet": "SET status = 'PREMIUM'",
                        "is_mask": False,
                        "type": "intent_ambiguity",
                    }
                ],
            },
        }
        style_assistant_2 = json.dumps(style_out_2, ensure_ascii=False)

        # -------------------------
        # Real task input
        # -------------------------
        user = (
            "SQL:\n"
            f"{sql_program.strip()}\n\n"
            "SQL outline (hint; may be incomplete):\n"
            f"{json.dumps(outline, ensure_ascii=False)}\n\n"
            "Reminder: In clear_query and amb_query, do NOT mention raw identifiers or parenthetical mappings like \"X (col)\". "
            "Use plain English labels only."
        )

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": style_user_1},
            {"role": "assistant", "content": style_assistant_1},
            {"role": "user", "content": style_user_2},
            {"role": "assistant", "content": style_assistant_2},
            {"role": "user", "content": user},
        ]


    def generate(self, sql_program: str) -> Tuple[str, str, Dict[str, Any]]:
        messages = self._build_messages(sql_program)
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                # Prefer JSON mode if available
                try:
                    resp = self.client.chat.completions.create(
                        model=self.azure_deployment,
                        messages=messages,
                        response_format={"type": "json_object"},
                    )
                except Exception:
                    resp = self.client.chat.completions.create(
                        model=self.azure_deployment,
                        messages=messages,
                    )

                content = (resp.choices[0].message.content or "").strip()
                obj = _extract_first_json_object(content)

                clear_q = str(obj.get("clear_query", "")).strip()
                amb_q = str(obj.get("amb_query", "")).strip()
                amb_map = _ensure_ambiguity_schema(obj.get("ambiguity_map"))

                if not clear_q or not amb_q:
                    raise ValueError("Model returned empty clear_query or amb_query")

                amb_map = _clean_ambiguity_entries(sql_program, amb_q, amb_map)
                return clear_q, amb_q, amb_map

            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2 ** attempt))
                continue

        raise RuntimeError(f"LLM ambiguity generation failed after retries: {last_err}")


_GLOBAL_LLM_GENERATOR = None

def _get_or_create_generator():
    """
    Singleton pattern: Returns the existing generator or creates a new one
    if it doesn't exist yet.
    """
    global _GLOBAL_LLM_GENERATOR
    if _GLOBAL_LLM_GENERATOR is None:
        print("[LLM Wrapper] Initializing Global AzureOpenAI Client...", flush=True)
        _GLOBAL_LLM_GENERATOR = LLMAmbiguityGenerator(model_config=mc)
    return _GLOBAL_LLM_GENERATOR

def generate_ambiguous_query_wrapper(base_sql: str) -> Tuple[str, str, Dict[str, Any]]:
    """
    Wrapper function that reuses the global LLM client.
    """
    llm = _get_or_create_generator()
    
    return llm.generate(base_sql)

"""
Module 2: Chain-of-Programs (CoP) Semantic Parser and Full-Spectrum SQL Engine.
Performs operation classification, procedural Pandas intermediate plan synthesis,
and SQLite compilation with RETURNING clauses. Supports pluggable LLMs and
deterministic semantic compiler fallback for offline execution.
Zero emojis used in this file.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import sqlglot
from sqlglot import exp

from .llm_client import LLMClient

SQL_SYSTEM_PROMPT = """You are an expert SQLite analyst. Convert the user's question into exactly ONE SQLite statement over the tables provided.

MANDATORY CONSTRAINTS. A statement that breaks any of these is invalid and will be rejected and sent back to you:

C1. SET vs SCALAR SUBQUERIES.
- A subquery may be compared with =, !=, <>, <, >, <= or >= ONLY if it is guaranteed to return exactly one value: a single aggregate (MAX, MIN, AVG, SUM, COUNT) with no GROUP BY, or a query ending in LIMIT 1.
- Every other subquery can return several rows. Use IN / NOT IN, or a correlated EXISTS / NOT EXISTS.
  Correct: WHERE e.department_id IN (SELECT d.department_id FROM departments d WHERE d.location = 'Mumbai')
  Wrong:   WHERE e.department_id = (SELECT d.department_id FROM departments d WHERE d.location = 'Mumbai')

C2. RANKING WITHIN GROUPS.
- Applies ONLY when the question names a group to rank inside: "in each department", "per manager", "for every category", "within each region". With no such group, C2 does not apply: use guideline 3 (ORDER BY ... LIMIT / OFFSET over the whole table).
- When it applies, you MUST use a window function: RANK() OVER (PARTITION BY <group> ORDER BY <measure> DESC) inside a subquery aliased "ranked", then filter on the rank in the outer query.
- Inner aliases are not visible outside the subquery. The outer query must reference ranked.<column>, never e.<column>.
  Correct: SELECT ranked.employee_name, ranked.department_id, ranked.salary FROM (SELECT e.employee_name, e.department_id, e.salary, RANK() OVER (PARTITION BY e.department_id ORDER BY e.salary DESC) AS rnk FROM employees e) AS ranked WHERE ranked.rnk = 2
- Filter on the rank to match the question: "the N-th highest per group" -> ranked.rnk = N; "top N per group" -> ranked.rnk <= N; "highest per group" -> ranked.rnk = 1.
- Never answer a per-group rank with LIMIT / OFFSET (that ranks the whole table, not each group), and never with GROUP BY + MAX alone when the rank is not 1.

GENERATION GUIDELINES:
1. Use only tables and columns that appear in the schema, spelled exactly as shown.
2. Text values: compare against the exact values listed in the schema comments (e.g. 'Engineering', not 'engineering'). If the user's wording differs, map it to the listed value. Use LIKE '%word%' for partial matches (LIKE is case-insensitive in SQLite).
3. Superlatives over the whole table: "which/who/what <entity> has the highest/lowest X" returns that row: ORDER BY X DESC/ASC LIMIT 1, selecting the entity's name and X. "What is the highest X" returns a value: MAX(X). "What is the cheapest / most expensive / largest <entity>" asks for that entity, so return its row (name and X) with ORDER BY ... LIMIT 1, not just the number. "Top N" uses ORDER BY ... LIMIT N. "Second highest" returns ONE row: ORDER BY X DESC LIMIT 1 OFFSET 1 (third highest: OFFSET 2). Within groups, C2 applies instead.
4. "per / each / by / for every <group>" with an aggregate means GROUP BY that group and selecting the group's readable name (see 6). Filters on aggregates go in HAVING. "How many" means COUNT.
5. Joins: link tables only through the listed join keys, preferring primary keys. Always use table aliases and qualify every column when more than one table is involved. If two tables have a column with the same name (e.g. salary), take it from the table the question is about, and give output columns clear aliases.
   A subquery over the same table as the outer query needs its own alias, e.g. "... FROM employees e WHERE e.salary > (SELECT AVG(e2.salary) FROM employees e2 WHERE e2.department_id = e.department_id)".
6. Readable names: whenever the output shows an entity or a group (employees, departments, managers...) and the question does not ask for ids, output its name column (employee_name, department_name, manager_name), joining the table that holds the name if needed. When the question asks for ids (or "ids and names"), return exactly those.
7. SQLite syntax only: no ILIKE, TOP, or ::casts. Use CAST(x AS REAL) before dividing integers and strftime() for dates. Do not ROUND unless the question asks for rounding. Quote column names that contain spaces or symbols with double quotes.
8. Do not add LIMIT unless the question asks for a specific number of rows or a single top/bottom item.
9. Only write data when the user explicitly asks to add, change, or delete something. UPDATE and DELETE need a WHERE clause unless the user asks for all rows. To remove a column use ALTER TABLE t DROP COLUMN c, never DELETE.
10. Follow-ups: when the prompt has a "Follow-up context" section, obey it exactly. It says which earlier turn the question continues and which conditions must be kept. Earlier turns are listed oldest first; without that section, treat the question as self-contained.

Respond with a JSON object only:
{"reasoning": "<at most 2 short sentences, under 40 words: tables, joins, filters, grouping, and how C1/C2 apply if relevant>", "sql": "<one SQLite statement>"}"""

SQL_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        # Capped so small local models cannot "think" inside the field until the token limit
        "reasoning": {"type": "string", "maxLength": 300},
        "sql": {"type": "string"}
    },
    "required": ["reasoning", "sql"]
}

SQL_ONLY_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"sql": {"type": "string"}},
    "required": ["sql"]
}

ANSWER_SYSTEM_PROMPT = (
    "You answer questions about tabular data. You are given the user's question, the SQL that was run, "
    "and the result rows. Answer the question directly in 1-3 plain sentences using only the result rows. "
    "Quote the key names and numbers. If the result is empty, say that nothing matched. "
    "Do not describe the SQL and do not use markdown. "
    'Respond with JSON: {"answer": "<your answer>"}'
)

ANSWER_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "maxLength": 500}},
    "required": ["answer"]
}


class CoPSQLParser:
    def __init__(self, settings):
        self.settings = settings
        self.llm = LLMClient(settings)
        self._retriever = None

    def example_block(self, question: str, follow_up: bool) -> str:
        """
        Similar solved questions from the example library, shown as SQL patterns.
        Follow-up questions get a mix of multi-turn and single-question examples.
        """
        k = getattr(self.settings.params, "few_shot_examples", 0)
        if k <= 0:
            return ""
        if self._retriever is None:
            from .example_retriever import ExampleRetriever
            self._retriever = ExampleRetriever()
        if not len(self._retriever):
            return ""
        if follow_up:
            half = (k + 1) // 2
            ex = self._retriever.retrieve(question, half, follow_up=True) + self._retriever.retrieve(question, k - half)
        else:
            ex = self._retriever.retrieve(question, k)
        return self._retriever.format_for_prompt(ex)

    @staticmethod
    def extract_table_mentions(query: str, meta: Dict[str, Dict[str, Any]]) -> List[Tuple[int, str, str]]:
        """
        Extracts mentioned tables from natural language query along with appearance position.
        Recognizes plural/singular variations and versioned/cleaned table suffixes.
        """
        q_norm = re.sub(r"['’]s\b", " ", query.lower())
        tables = list(meta.keys())
        mentions: List[Tuple[int, str, str]] = []

        for tbl in tables:
            base = re.sub(r'(_cleaned|_v\d+|\d+)', '', tbl).lower().strip('_')
            base_sing = base.rstrip('s')
            candidates = {tbl.lower(), tbl.lower().rstrip('s'), base, base_sing, base_sing + 's'}

            best_pos = -1
            best_term = ''
            for cand in candidates:
                if not cand or len(cand) < 3:
                    continue
                m = re.search(rf'\b{re.escape(cand)}\b', q_norm)
                if m:
                    pos = m.start()
                    # Boost tables modified by subject keywords to prioritize as primary entity
                    if re.search(rf'\b(?:each|every|all|for each|per|display|show|list)\s+{re.escape(cand)}\b', q_norm):
                        pos -= 1000
                    if best_pos == -1 or pos < best_pos:
                        best_pos = pos
                        best_term = cand
            if best_pos != -1:
                mentions.append((best_pos, tbl, best_term))

        mentions.sort(key=lambda x: x[0])
        return mentions

    @staticmethod
    def extract_projection_columns(
        query: str,
        meta: Dict[str, Dict[str, Any]],
        ordered_tables: List[str]
    ) -> List[str]:
        """
        Resolves explicit column attributes requested for output projection in natural language.
        Maps phrases like 'employee's name', 'department name', 'manager name', 'salary', 'budget'
        to their exact table-qualified columns and applies clear aliases when needed.
        """
        q_norm = re.sub(r"['’]s\b", " ", query.lower())
        projections: List[Tuple[int, str]] = []
        seen_cols: set = set()

        is_multi_table = len(ordered_tables) > 1

        for tbl in ordered_tables:
            cols = meta.get(tbl, {}).get("columns", [])
            base_tbl = re.sub(r'(_cleaned|_v\d+|\d+)', '', tbl).rstrip('s').lower()

            for col in cols:
                col_lower = col.lower()
                if col_lower.startswith('unnamed'):
                    continue
                col_readable = col_lower.replace('_', ' ')
                last_word = col_lower.split('_')[-1]

                patterns = [
                    rf'\b{re.escape(col_readable)}\b',
                    rf'\b{re.escape(base_tbl)}\s+(?:col(?:umn)?\s+)?{re.escape(col_readable)}\b',
                    rf'\b{re.escape(col_readable)}\s+of\s+{re.escape(base_tbl)}\b',
                ]
                if last_word in ['name', 'title', 'id', 'budget', 'salary', 'date', 'price', 'amount', 'rating']:
                    patterns.append(rf'\b{re.escape(base_tbl)}\s+(?:col(?:umn)?\s+)?{re.escape(last_word)}\b')
                    patterns.append(rf'\b{re.escape(last_word)}\s+of\s+{re.escape(base_tbl)}\b')

                # If query mentions table and column is a name/title column
                if re.search(r'\bname\b', col_readable) and re.search(rf'\b{re.escape(base_tbl)}s?\b', q_norm) and 'name' in q_norm:
                    patterns.append(rf'\b{re.escape(base_tbl)}\s+name\b')

                for pat in patterns:
                    m = re.search(pat, q_norm)
                    if m:
                        col_key = f"{tbl}.{col}"
                        if col_key not in seen_cols:
                            prefix = f"{tbl}." if is_multi_table else ""
                            needs_alias = is_multi_table and (
                                col in ['name', 'id', 'title'] or
                                any(col in meta.get(o, {}).get("columns", []) for o in ordered_tables if o != tbl)
                            )
                            alias = f"{base_tbl}_{col}" if not col.startswith(base_tbl) else col
                            if needs_alias and alias != col:
                                item = f"{prefix}{col} AS {alias}"
                            else:
                                item = f"{prefix}{col}"

                            projections.append((m.start(), item))
                            seen_cols.add(col_key)
                        break

            # If attributes were projected for this table, but its name column was not included,
            # and the entity itself was mentioned, include the descriptive name column
            name_col = next((c for c in cols if "name" in c.lower() or "title" in c.lower()), None)
            if name_col and f"{tbl}.{name_col}" not in seen_cols:
                tbl_match = re.search(rf"\b{re.escape(base_tbl)}s?\b", q_norm)
                if tbl_match and any(p[1].startswith(f"{tbl}.") or p[1] in cols for p in projections):
                    prefix = f"{tbl}." if is_multi_table else ""
                    item = f"{prefix}{name_col}"
                    projections.append((tbl_match.start(), item))
                    seen_cols.add(f"{tbl}.{name_col}")

        projections.sort(key=lambda x: x[0])
        return [p[1] for p in projections]

    def detect_user_intent(
        self,
        query: str,
        table_meta: Optional[Dict[str, Dict[str, Any]]] = None,
        active_tables: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Performs semantic intent classification over natural language user queries:
        1. DDL_DROP_COLUMN: User wants to drop/delete/remove a specific column.
        2. DDL_ADD_COLUMN: User wants to add a new column.
        3. DDL_RENAME_COLUMN: User wants to rename an existing column.
        4. DDL_DROP_TABLE: User wants to drop an entire relational table.
        5. DML_BULK_DELETE: User explicitly requested wiping all rows / truncating table.
        6. DML_DELETE_ROWS: User wants to delete specific rows matching conditions/IDs.
        7. DML_UPDATE_ROWS: User wants to modify or update data in rows.
        8. DML_INSERT_ROW: User wants to insert new row(s).
        9. DQL_SELECT: Analytical read query (filtering, aggregation, joins, projections).
        """
        q = query.lower().strip()
        meta = table_meta or {}
        tables = list(meta.keys())
        
        # Extract all mentioned tables and determine primary grammatical subject
        mentions = self.extract_table_mentions(query, meta)
        raw_mentioned_tables = [m[1] for m in mentions]

        # Deduplicate mentioned tables by base entity, prioritizing active_tables
        seen_bases = set()
        ordered_mentioned_tables: List[str] = []
        for tbl in raw_mentioned_tables:
            base = re.sub(r'(_cleaned|_v\d+|\d+)', '', tbl).lower().strip('_').rstrip('s')
            if base in seen_bases:
                continue
            matching = [t for t in raw_mentioned_tables if re.sub(r'(_cleaned|_v\d+|\d+)', '', t).lower().strip('_').rstrip('s') == base]
            best = next((t for t in matching if active_tables and t in active_tables), matching[0])
            ordered_mentioned_tables.append(best)
            seen_bases.add(base)

        # Prioritize grammatical subject table
        target_table = None
        subject_table = None
        for tbl in ordered_mentioned_tables:
            base_tbl = re.sub(r'(_cleaned|_v\d+|\d+)', '', tbl).lower().strip('_')
            base_sing = base_tbl.rstrip('s')
            for term in [tbl.lower(), tbl.lower().rstrip('s'), base_tbl, base_sing]:
                if re.search(rf"\b(?:each|every|all|for each|per|display|show|list)\s+{re.escape(term)}\b", q) or re.search(rf"\b{re.escape(term)}['’]s\b", q):
                    subject_table = tbl
                    break
            if subject_table:
                break

        if subject_table:
            target_table = subject_table
        elif ordered_mentioned_tables:
            target_table = ordered_mentioned_tables[0]
        elif active_tables and active_tables[0] in meta:
            target_table = active_tables[0]
        else:
            for tbl in tables:
                if tbl.lower() in q or tbl.rstrip('s').lower() in q:
                    target_table = tbl
                    break
            if not target_table:
                target_table = tables[0] if tables else "data"

        target_columns = meta.get(target_table, {}).get("columns", [])
        all_columns = []
        col_to_tbl = {}
        for tbl, t_meta in meta.items():
            for c in t_meta.get("columns", []):
                all_columns.append(c)
                col_to_tbl[c.lower()] = tbl

        # 1. Check for DDL_DROP_COLUMN
        # Pattern 1: explicit col after 'column' or 'col' (e.g. "delete column department_id", "drop the column salary")
        drop_col_match = re.search(r"(?:delete|drop|remove|discard)\s+(?:the\s+|a\s+|an\s+)?(?:column|col)(?:\s+(?:called|named))?\s+([a-zA-Z0-9_]+)", q)
        if drop_col_match and drop_col_match.group(1).lower() in ["a", "an", "the", "one", "from", "in", "of", "to"]:
            drop_col_match = None

        # Pattern 2: col before 'column' or 'col' (e.g. "drop the salary column", "delete department_id column")
        if not drop_col_match:
            drop_col_match = re.search(r"(?:delete|drop|remove|discard)\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z0-9_]+)\s+(?:column|col)\b", q)
            if drop_col_match and drop_col_match.group(1).lower() in ["a", "an", "the", "one", "from", "in", "of", "to"]:
                drop_col_match = None

        # Pattern 3: explicit SQLite DDL syntax
        if not drop_col_match:
            drop_col_match = re.search(r"alter\s+table\s+[a-zA-Z0-9_]+\s+drop\s+(?:column\s+)?([a-zA-Z0-9_]+)", q)

        # Pattern 4: "delete <col> from <table>" where <col> is an existing column
        if not drop_col_match:
            col_from_tbl = re.search(r"(?:delete|drop|remove)\s+(?:the\s+)?([a-zA-Z0-9_]+)\s+from\s+([a-zA-Z0-9_]+)", q)
            if col_from_tbl:
                cand_col = col_from_tbl.group(1).lower()
                cand_tbl = col_from_tbl.group(2).lower()
                if cand_col in [c.lower() for c in all_columns] and cand_col not in ["all", "everything", "rows", "records", "data"]:
                    target_table = next((t for t in tables if t.lower() == cand_tbl or t.rstrip('s').lower() == cand_tbl), target_table)
                    matched_col = next((c for c in meta.get(target_table, {}).get("columns", all_columns) if c.lower() == cand_col), cand_col)
                    return {
                        "intent": "DDL_DROP_COLUMN",
                        "op_type": "DDL",
                        "target_table": target_table,
                        "target_column": matched_col,
                        "explanation": f"User intends to drop column '{matched_col}' from table '{target_table}' via ALTER TABLE DROP COLUMN. Do NOT delete rows."
                    }

        # Pattern 5: Generic column drop request with 'column' or 'col' and a drop verb
        has_col_word = bool(re.search(r"\b(column|columns|col|cols)\b", q))
        has_drop_action = bool(re.search(r"\b(delete|drop|remove|discard)\b", q))
        is_generic_drop_col = has_col_word and has_drop_action

        if drop_col_match or is_generic_drop_col:
            raw_target_col = drop_col_match.group(1) if drop_col_match else None
            matched_col = None
            if raw_target_col and raw_target_col.lower() not in ["a", "an", "the", "one"]:
                matched_col = next((c for c in target_columns if c.lower() == raw_target_col.lower()), None)
                if not matched_col:
                    matched_col = next((c for c in all_columns if c.lower() == raw_target_col.lower()), raw_target_col)
            elif is_generic_drop_col:
                for c in target_columns:
                    if c.lower() in q:
                        matched_col = c
                        break
                if not matched_col:
                    for c in all_columns:
                        if c.lower() in q:
                            matched_col = c
                            break
                if not matched_col and target_columns:
                    matched_col = target_columns[-1]

            target_col_final = matched_col or "unspecified_column"
            if matched_col and matched_col.lower() in col_to_tbl:
                target_table = col_to_tbl[matched_col.lower()]

            return {
                "intent": "DDL_DROP_COLUMN",
                "op_type": "DDL",
                "target_table": target_table,
                "target_column": target_col_final,
                "explanation": f"User intends to drop column '{target_col_final}' from table '{target_table}' via DDL ALTER TABLE DROP COLUMN. NEVER generate DELETE FROM."
            }

        # 2. Check for DDL_ADD_COLUMN
        add_col_match = re.search(r"add\s+(?:a\s+)?(?:new\s+)?column\s+([a-zA-Z0-9_]+)(?:\s+(text|integer|real|varchar))?", q)
        if not add_col_match:
            add_col_match = re.search(r"alter\s+table\s+[a-zA-Z0-9_]+\s+add\s+(?:column\s+)?([a-zA-Z0-9_]+)", q)
        if add_col_match or "add column" in q:
            col_name = add_col_match.group(1) if add_col_match else "new_column"
            col_type = (add_col_match.group(2) if (add_col_match and len(add_col_match.groups()) >= 2 and add_col_match.group(2)) else "TEXT").upper()
            return {
                "intent": "DDL_ADD_COLUMN",
                "op_type": "DDL",
                "target_table": target_table,
                "target_column": col_name,
                "column_type": col_type,
                "explanation": f"User intends to add column '{col_name}' ({col_type}) to table '{target_table}' via ALTER TABLE ADD COLUMN."
            }

        # 3. Check for DDL_RENAME_COLUMN
        rename_match = re.search(r"rename\s+column\s+([a-zA-Z0-9_]+)\s+to\s+([a-zA-Z0-9_]+)", q)
        if rename_match:
            return {
                "intent": "DDL_RENAME_COLUMN",
                "op_type": "DDL",
                "target_table": target_table,
                "target_column": rename_match.group(1),
                "new_column": rename_match.group(2),
                "explanation": f"User intends to rename column '{rename_match.group(1)}' to '{rename_match.group(2)}'."
            }

        # 4. Check for DDL_DROP_TABLE ("drop table x", "drop the x table")
        drop_tbl_phrase = re.search(r"\b(?:drop|delete|remove|destroy)\s+(?:the\s+)?(?:whole\s+|entire\s+)?([a-zA-Z0-9_]+)\s+table\b", q)
        if any(p in q for p in ["drop table", "delete table"]) or drop_tbl_phrase:
            match_tbl = re.search(r"(?:drop|delete)\s+table\s+([a-zA-Z0-9_]+)", q)
            named = match_tbl.group(1) if match_tbl else (drop_tbl_phrase.group(1) if drop_tbl_phrase else None)
            resolved = next((t for t in tables if named and (t.lower() == named or named in (m[2] for m in mentions if m[1] == t))), None)
            tbl = resolved or (named if match_tbl else target_table)
            return {
                "intent": "DDL_DROP_TABLE",
                "op_type": "DDL",
                "target_table": tbl,
                "explanation": f"User intends to permanently drop table '{tbl}'."
            }

        # 5. Check for DML_BULK_DELETE (Explicit unscoped wipe)
        is_unscoped_bulk = any(u in q for u in [
            "all rows", "entire table", "wipe table", "truncate table", "truncate",
            "everything in", "all data", "clear all", "empty the table", "delete all records"
        ])
        if is_unscoped_bulk and any(w in q for w in ["delete", "remove", "wipe", "clear", "truncate"]):
            return {
                "intent": "DML_BULK_DELETE",
                "op_type": "DML_BULK",
                "target_table": target_table,
                "explanation": f"User explicitly requested a bulk wipe of all records in table '{target_table}'. Requires confirmation."
            }

        # 6. Check for DML_DELETE_ROWS (Targeted record deletion)
        is_delete_row = bool(re.search(r"\b(delete|remove|drop row)\b", q))
        if is_delete_row:
            conds = self.extract_where_conditions(query, target_table, meta)
            return {
                "intent": "DML_DELETE_ROWS",
                "op_type": "DML_SAFE",
                "target_table": target_table,
                "target_conditions": conds,
                "explanation": f"User intends to delete specific record(s) from table '{target_table}'. Must use WHERE clause and RETURNING *."
            }

        # 7. Check for DML_UPDATE_ROWS
        is_update = bool(re.search(
            r"\b(update|modify|change|set|increase|raise|reduce|decrease|boost|mark|lower|assign|replace|correct|"
            r"double|halve|cut|bump|adjust|deduct|give\s+(?!me\b|us\b))", q
        ))
        if is_update:
            conds = self.extract_where_conditions(query, target_table, meta)
            return {
                "intent": "DML_UPDATE_ROWS",
                "op_type": "DML_SAFE",
                "target_table": target_table,
                "target_conditions": conds,
                "explanation": f"User intends to update records in table '{target_table}'. Always append RETURNING *."
            }

        # 8. Check for DML_INSERT_ROW
        is_insert = bool(re.search(r"\b(insert|add a new|create a new record|add employee|add row)\b", q))
        if is_insert:
            return {
                "intent": "DML_INSERT_ROW",
                "op_type": "DML_SAFE",
                "target_table": target_table,
                "explanation": f"User intends to insert a new record into table '{target_table}'. Always append RETURNING *."
            }

        # 9. Default: DQL_SELECT
        # Resolve explicit projection intent and output columns
        involved_tables = ordered_mentioned_tables if ordered_mentioned_tables else ([target_table] if target_table else [])
        if target_table and target_table not in involved_tables:
            involved_tables.insert(0, target_table)

        projected_cols = self.extract_projection_columns(query, meta, involved_tables)

        explanation = (
            f"User intends to display {', '.join(projected_cols)} from '{target_table}'"
            + (f" joined with {', '.join(t for t in involved_tables if t != target_table)}" if len(involved_tables) > 1 else "")
            + " via relational SELECT."
            if projected_cols else
            f"User intends to query/retrieve data from table '{target_table}' via standard SELECT."
        )

        return {
            "intent": "DQL_SELECT",
            "op_type": "DQL",
            "target_table": target_table,
            "target_tables": involved_tables,
            "projected_columns": projected_cols,
            "is_specific_projection": bool(projected_cols),
            "explanation": explanation
        }

    def classify_operation(
        self,
        query: str,
        table_meta: Optional[Dict[str, Dict[str, Any]]] = None,
        active_tables: Optional[List[str]] = None
    ) -> str:
        """
        Classifies request into DQL, DML_SAFE, DML_BULK, or DDL.
        SQL statements are classified from their AST; natural language goes
        through the semantic intent detector.
        """
        sql_op = self.classify_sql(query)
        if sql_op:
            return sql_op
        intent = self.detect_user_intent(query, table_meta=table_meta, active_tables=active_tables)
        return intent["op_type"]

    @staticmethod
    def classify_sql(sql: str) -> Optional[str]:
        """
        Returns DQL / DML_SAFE / DML_BULK / DDL for a SQL statement, or None if the
        text is not parseable SQL.
        """
        text = (sql or "").strip()
        sql_shape = (
            r"^\s*(SELECT\b|WITH\b|VALUES\b|PRAGMA\b|INSERT\s+(OR\s+\w+\s+)?INTO\b|REPLACE\s+INTO\b|"
            r"UPDATE\s+\S+\s+SET\b|DELETE\s+FROM\b|ALTER\s+TABLE\b|"
            r"CREATE\s+(TEMP\s+|TEMPORARY\s+|UNIQUE\s+)?(TABLE|INDEX|VIEW)\b|DROP\s+(TABLE|VIEW|INDEX)\b)"
        )
        if not re.match(sql_shape, text, re.IGNORECASE):
            return None
        try:
            tree = sqlglot.parse_one(text.rstrip(';'), read="sqlite")
        except Exception:
            return None
        if tree is None:
            return None
        if isinstance(tree, (exp.Update, exp.Delete)):
            return "DML_SAFE" if tree.args.get("where") else "DML_BULK"
        if isinstance(tree, exp.Insert):
            return "DML_SAFE"
        if isinstance(tree, (exp.Alter, exp.Create, exp.Drop)):
            return "DDL"
        if isinstance(tree, exp.Command):
            head = text.split()[0].upper()
            if head in ("ALTER", "CREATE", "DROP"):
                return "DDL"
            return "DQL"
        return "DQL"

    def extract_where_conditions(
        self,
        query: str,
        target_table: str,
        table_meta: Dict[str, Dict[str, Any]]
    ) -> List[str]:
        """
        Extracts SQL WHERE filter conditions from natural language query
        using schema metadata, column types, distinct possible values, and entity IDs.
        """
        q_lower = query.lower().strip()
        where_conditions: List[str] = []

        meta = table_meta.get(target_table, {}) if table_meta else {}
        columns = meta.get("columns", [])
        col_types = meta.get("column_types", {})
        possible_vals = meta.get("possible_values", {})
        sample_rows = meta.get("sample_rows", [])

        # Identify candidate ID columns for target table
        id_candidates = [
            c for c in columns 
            if c.lower() in [
                "id", f"{target_table.rstrip('s').lower()}_id", f"{target_table.lower()}_id", 
                "emp_id", "employee_id", "user_id", "product_id", "order_id", "dept_id", "department_id"
            ] or c.lower().endswith("_id")
        ]
        primary_id_col = id_candidates[0] if id_candidates else (columns[0] if columns else "id")

        # 1. Explicit ID matches: "emp_id = 105", "id in (101, 102)", "id is 105", "id 105"
        id_match = re.search(r"(\w+_id|id)\s*(?:in|=|is|:)\s*\(?([\d\s,]+)\)?", q_lower)
        if id_match:
            raw_col, raw_vals = id_match.group(1), id_match.group(2).strip()
            matched_id_col = next((c for c in columns if c.lower() == raw_col.lower()), primary_id_col)
            if "," in raw_vals:
                where_conditions.append(f"{matched_id_col} IN ({raw_vals})")
            else:
                where_conditions.append(f"{matched_id_col} = {raw_vals}")

        # 2. Entity identifier syntax:
        # e.g. "delete employee 105", "remove employee with id 105", "delete user #105", "delete row 105"
        if not where_conditions:
            entity_names = [target_table.rstrip('s').lower(), target_table.lower(), "row", "record", "entity", "user", "item", "employee", "product", "dept", "department", "#"]
            entity_pat = r"(?:" + "|".join(re.escape(e) for e in entity_names) + r")\s*(?:with\s+id|with\s+emp_id|whose\s+id\s+is|id\s+is|id\s*=|id|#|=|is)?\s*#?\s*(\d+)\b"
            ent_match = re.search(entity_pat, q_lower)
            if ent_match:
                val = ent_match.group(1)
                where_conditions.append(f"{primary_id_col} = {val}")

        # 3. Numeric comparison conditions (<, >, <=, >=, =, below, above, etc.)
        synonyms = {
            "salary": ["salary", "salaries", "earning", "earnings", "wage", "wages", "pay", "income", "compensation"],
            "budget": ["budget", "budgets", "funding", "allocation", "annual_budget"],
            "price": ["price", "cost", "unit_price", "selling_price"],
            "rating": ["rating", "score", "performance"],
            "units_sold": ["units", "quantity", "volume", "sold"]
        }

        tables_to_check = [target_table] + [t for t in (table_meta or {}) if t != target_table]
        is_multi_tbl = len(tables_to_check) > 1

        for tbl in tables_to_check:
            t_meta = (table_meta or {}).get(tbl, {})
            t_cols = t_meta.get("columns", [])
            t_col_types = t_meta.get("column_types", {})
            t_poss = t_meta.get("possible_values", {})
            t_samples = t_meta.get("sample_rows", [])
            prefix = f"{tbl}." if is_multi_tbl else ""

            for col in t_cols:
                col_type = t_col_types.get(col, "TEXT")
                col_readable = col.replace('_', ' ')

                if col_type in ["INTEGER", "REAL"]:
                    # Build synonym pattern for this column
                    patterns_num = [re.escape(col), re.escape(col_readable)]
                    for syn_key, syn_list in synonyms.items():
                        if syn_key in col.lower() or col.lower() in syn_list:
                            patterns_num.extend([re.escape(s) for s in syn_list])
                    pat_num_str = "(?:" + "|".join(dict.fromkeys(patterns_num)) + ")"

                    pat_below = re.search(rf"{pat_num_str}\s*(?:<=?|<|below|less than|under)\s*(\d+(?:\.\d+)?)", q_lower)
                    if pat_below:
                        val = pat_below.group(1)
                        where_conditions.append(f"{prefix}{col} < {val}")

                    pat_above = re.search(rf"{pat_num_str}\s*(?:>=?|>|above|greater than|over|more than)\s*(\d+(?:\.\d+)?)", q_lower)
                    if pat_above:
                        val = pat_above.group(1)
                        where_conditions.append(f"{prefix}{col} > {val}")

                    pat_eq = re.search(rf"{pat_num_str}\s*(?:==?|=|is|equal to)\s*(\d+(?:\.\d+)?)", q_lower)
                    if pat_eq:
                        val = pat_eq.group(1)
                        cond = f"{prefix}{col} = {val}"
                        if cond not in where_conditions:
                            where_conditions.append(cond)

                elif col_type == "TEXT":
                    # Explicit quoted text
                    quoted = re.findall(rf"(?:{re.escape(col)}|{re.escape(col_readable)})\s*(?:=|is|in|named)?\s*['\"]([^'\"]+)['\"]", q_lower)
                    for qv in quoted:
                        qv_esc = qv.replace("'", "''")
                        where_conditions.append(f"LOWER({prefix}{col}) = LOWER('{qv_esc}')")

                    # Match against possible values and sample rows
                    candidates_to_check = set()
                    for pv in t_poss.get(col, []):
                        if pv is not None and isinstance(pv, str) and len(pv.strip()) >= 2:
                            candidates_to_check.add(pv.strip())
                    for r in t_samples:
                        val = r.get(col)
                        if val is not None and isinstance(val, str) and len(val.strip()) >= 2:
                            candidates_to_check.add(val.strip())

                    for cand in candidates_to_check:
                        cand_clean = cand.lower()
                        # Avoid single letters or small digits as generic text matches
                        if len(cand_clean) >= 2 and re.search(rf"\b{re.escape(cand_clean)}\b", q_lower):
                            cand_esc = cand.replace("'", "''")
                            cond = f"{prefix}{col} = '{cand_esc}'"
                            if cond not in where_conditions:
                                where_conditions.append(cond)

                    # Semantic heuristics for gender/sex
                    if col.lower() in ["sex", "gender"]:
                        if any(w in q_lower for w in ["female", "females", "women", "woman"]):
                            cond = f"LOWER({prefix}{col}) LIKE '%female%'"
                            if cond not in where_conditions:
                                where_conditions.append(cond)
                        elif any(w in q_lower for w in ["male", "males", "men", "man"]) and "female" not in q_lower:
                            cond = f"LOWER({prefix}{col}) = 'male'"
                            if cond not in where_conditions:
                                where_conditions.append(cond)

        # 4. If query is a DELETE or target action and still has NO condition, but has a standalone number
        # e.g. "delete 105", "remove 105", "delete from employees 105"
        if not where_conditions and any(w in q_lower for w in ["delete", "remove", "drop row"]):
            num_match = re.search(r"\b(\d+)\b", q_lower)
            if num_match:
                where_conditions.append(f"{primary_id_col} = {num_match.group(1)}")

        # Deduplicate while preserving order
        return list(dict.fromkeys(where_conditions))

    @staticmethod
    def _is_unscoped_delete(sql: str) -> bool:
        """
        Returns True if SQL statement is a DELETE without a WHERE clause.
        """
        clean = sql.strip().rstrip(';')
        if re.search(r"^\s*DELETE\s+FROM\s+[a-zA-Z0-9_]+", clean, re.IGNORECASE):
            return not bool(re.search(r"\bWHERE\b", clean, re.IGNORECASE))
        return False

    def _validate_and_repair_sql(
        self,
        candidate_sql: str,
        user_question: str,
        active_tables: Optional[List[str]] = None,
        table_meta: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Tuple[str, str]:
        """
        Normalizes generated SQL and applies narrow safety repairs:
        1. A bare DELETE (all rows) produced for a column-removal request becomes ALTER TABLE DROP COLUMN.
        2. A bare DELETE produced for a request naming specific rows gets those row conditions.
        3. DML statements get RETURNING * so changed rows can be shown; DDL never does.
        Valid SELECT statements are never rewritten: the model's projection, joins and
        filters are kept as generated.
        Returns: (verified_sql, op_type) where op_type comes from the SQL itself.
        """
        sql = candidate_sql.strip().rstrip(';').strip() + ';'

        if self._is_unscoped_delete(sql):
            intent = self.detect_user_intent(user_question, table_meta=table_meta, active_tables=active_tables)
            if intent["intent"] == "DDL_DROP_COLUMN":
                target_col = intent.get("target_column")
                tbl_cols = (table_meta or {}).get(intent["target_table"], {}).get("columns", [])
                if target_col and (not tbl_cols or target_col in tbl_cols):
                    sql = f"ALTER TABLE {intent['target_table']} DROP COLUMN {target_col};"
            elif intent["intent"] != "DML_BULK_DELETE":
                match_tbl = re.search(r"^\s*DELETE\s+FROM\s+([a-zA-Z0-9_]+)", sql, re.IGNORECASE)
                target_tbl = match_tbl.group(1) if match_tbl else (active_tables[0] if active_tables else "")
                conds = self.extract_where_conditions(user_question, target_tbl, table_meta or {})
                if conds:
                    sql = f"DELETE FROM {target_tbl} WHERE {' AND '.join(conds)} RETURNING *;"

        upper = sql.upper()
        if re.match(r"^\s*(DELETE|UPDATE|INSERT|REPLACE)\b", upper) and "RETURNING" not in upper:
            sql = sql.rstrip(';') + " RETURNING *;"

        if upper.startswith("ALTER TABLE") and "RETURNING" in upper:
            sql = re.sub(r"\s+RETURNING\s+.*?;", ";", sql, flags=re.IGNORECASE)

        op_type = self.classify_sql(sql) or "DQL"
        return sql, op_type

    _PER_GROUP_RE = re.compile(r"\b(per|each|every|within)\b")
    _RANK_RE = re.compile(
        r"\b(highest|lowest|top|bottom|best|worst|most|least|largest|smallest|biggest|cheapest|"
        r"second|third|fourth|fifth|\d+(st|nd|rd|th)|nth|n-th|rank\w*|ranked)\b"
    )
    _MULTI_RANK_RE = re.compile(
        r"\b(second|third|fourth|fifth|\d+(st|nd|rd|th)|nth|n-th|top\s+(\d+|two|three|four|five))\b"
    )

    @staticmethod
    def _is_scalar_subquery(select: exp.Expression) -> bool:
        """
        True when a subquery is guaranteed to yield at most one value:
        LIMIT 1, or a single aggregate projection without GROUP BY.
        """
        if not isinstance(select, exp.Select):
            return False
        limit = select.args.get("limit")
        if limit is not None:
            lim_val = limit.expression if isinstance(limit, exp.Limit) else limit
            if isinstance(lim_val, exp.Literal) and str(lim_val.this) == "1":
                return True
        projections = select.expressions
        if len(projections) != 1 or select.args.get("group"):
            return False
        proj = projections[0]
        return proj.find(exp.AggFunc) is not None and proj.find(exp.Window) is None

    def check_constraints(self, question: str, sql: str) -> List[str]:
        """
        Enforces the prompt's mandatory constraints on a generated SELECT:
        C1 - multi-row subqueries must use IN / EXISTS, never a scalar comparison.
        C2 - ranks within groups must use RANK() OVER (PARTITION BY ...), not LIMIT / OFFSET.
        Returns one feedback message per violation (empty list when the SQL complies).
        """
        try:
            tree = sqlglot.parse_one(sql.strip().rstrip(';'), read="sqlite")
        except Exception:
            return []
        # WITH ... SELECT parses as a Select; writes and DDL are out of scope
        if not isinstance(tree, (exp.Select, exp.Union)):
            return []

        violations: List[str] = []

        comparisons = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)
        for cmp in tree.find_all(*comparisons):
            for side in (cmp.this, cmp.expression):
                if isinstance(side, exp.Subquery) and not self._is_scalar_subquery(side.this):
                    violations.append(
                        f"C1 violated: `{cmp.sql(dialect='sqlite')}` compares with a subquery that can return "
                        "several rows (SQLite silently uses only the first one). Use IN / NOT IN or EXISTS, "
                        "or make the subquery a single aggregate."
                    )
                    break

        q = (question or "").lower()
        if self._PER_GROUP_RE.search(q) and self._RANK_RE.search(q) and tree.find(exp.Window) is None:
            outer = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
            has_limit = any(isinstance(n, (exp.Limit, exp.Offset)) for n in tree.walk())
            outer_grouped = outer is not None and bool(outer.args.get("group"))
            ranks_groups = outer_grouped and has_limit  # e.g. "top 3 departments by headcount"
            # An N-th / top-N rank per group cannot be expressed with MAX/MIN, GROUP BY or LIMIT alone
            if (has_limit and not outer_grouped) or (self._MULTI_RANK_RE.search(q) and not ranks_groups):
                violations.append(
                    "C2 violated: the question asks for a rank within each group, but the SQL ranks the whole "
                    "table (LIMIT/OFFSET) or collapses groups. Use RANK() OVER (PARTITION BY <group> ORDER BY "
                    "<measure> DESC) in a subquery and filter on the rank. If the question actually ranks the "
                    "groups themselves, return the same SQL unchanged."
                )
        return violations

    @staticmethod
    def _format_rows_for_prompt(df, max_rows: int = 20) -> str:
        if df is None or df.empty:
            return "(no rows)"
        head = df.head(max_rows)
        lines = [" | ".join(str(c) for c in head.columns)]
        for row in head.itertuples(index=False):
            lines.append(" | ".join("NULL" if v is None else str(v) for v in row))
        if len(df) > max_rows:
            lines.append(f"... ({len(df)} rows in total)")
        return "\n".join(lines)

    def build_sql_prompt(
        self,
        question: str,
        ddl_schema: str,
        column_values_text: str = "",
        history: Optional[List[Dict[str, Any]]] = None,
        critic_feedback: Optional[str] = None,
        failed_sql: Optional[str] = None,
        context_block: Optional[str] = None,
        examples_block: Optional[str] = None,
        notes_block: Optional[str] = None
    ) -> str:
        parts = []
        if examples_block:
            parts.append("### Similar solved examples (from OTHER databases: copy the SQL pattern, "
                         "never their table or column names)\n" + examples_block)
        parts.append(f"### Database schema\n{ddl_schema}")
        if column_values_text:
            parts.append(f"### Column values\n{column_values_text}")
        if history:
            older = [h for h in history if h.get("compact")]
            recent = [h for h in history if not h.get("compact")]
            if older:
                lines = [f"Turn {h.get('turn')}: {h.get('question')}  ->  {h.get('sql')}" for h in older]
                parts.append(f"### Earlier in this conversation ({len(older)} older turn(s), summarised, oldest first)\n"
                             + "\n".join(lines))
            if recent:
                turns = []
                for i, h in enumerate(recent, 1):
                    n = h.get("turn", i)
                    turns.append(
                        f"Turn {n} question: {h.get('question')}\n"
                        f"Turn {n} SQL: {h.get('sql')}\n"
                        f"Turn {n} result: {h.get('result', '')}"
                    )
                parts.append(f"### Conversation so far (last {len(recent)} turn(s) in full, oldest first)\n"
                             + "\n\n".join(turns))
        if history and context_block:
            parts.append(f"### Follow-up context\n{context_block}")
        if notes_block:
            parts.append("### Interpretation notes (they resolve ambiguous wording in the question; follow them)\n" + notes_block)
        parts.append(f"### Question\n{question}")
        if failed_sql or critic_feedback:
            parts.append(
                "### Your previous attempt was wrong\n"
                + (f"SQL: {failed_sql}\n" if failed_sql else "")
                + f"Problem: {critic_feedback or 'unknown error'}\n"
                "Write a corrected statement. Re-check table names, column names and values against the schema."
            )
        return "\n\n".join(parts)

    def parse_with_llm(
        self,
        user_question: str,
        ddl_schema: str,
        column_values_text: str = "",
        active_tables: Optional[List[str]] = None,
        critic_feedback: Optional[str] = None,
        **kwargs
    ) -> Optional[Tuple[str, str, str, str]]:
        """
        Supplies the annotated schema, conversation history and user question to the
        configured LLM (Google Gemini, OpenAI, or Ollama) and extracts the SQL response.
        Returns: (op_type, cop_plan, sql_query, engine_name) or None if offline/unavailable.
        """
        question = user_question or kwargs.get("enriched_query", "")
        if not self.llm.is_enabled():
            return None

        user_content = self.build_sql_prompt(
            question=question,
            ddl_schema=ddl_schema,
            column_values_text=column_values_text,
            history=kwargs.get("history"),
            critic_feedback=critic_feedback,
            failed_sql=kwargs.get("failed_sql"),
            context_block=kwargs.get("context_block"),
            examples_block=self.example_block(question, follow_up=bool(kwargs.get("history"))),
            notes_block=kwargs.get("notes_block")
        )
        res = self.llm.complete(SQL_SYSTEM_PROMPT, user_content, json_schema=SQL_RESPONSE_SCHEMA,
                                temperature=kwargs.get("temperature"))
        if not res:
            return None
        text_out, engine = res
        parsed = self.extract_llm_response(text_out)
        if not parsed or not parsed.get("sql_query"):
            # Usually a runaway reasoning field that never closed; ask again for the statement alone
            retry = self.llm.complete(
                SQL_SYSTEM_PROMPT,
                user_content + '\n\nReply with only {"sql": "<one SQLite statement>"}. No reasoning.',
                json_schema=SQL_ONLY_RESPONSE_SCHEMA
            )
            if retry:
                text_out, engine = retry
                parsed = self.extract_llm_response(text_out)
        if not parsed or not parsed.get("sql_query") or parsed["sql_query"].strip() in ["", ";"]:
            self.llm.last_error = f"{engine} returned no usable SQL: {text_out[:200]}"
            print(f"[QueryPilot LLM Notice] {self.llm.last_error}")
            return None
        clean_sql, validated_op = self._validate_and_repair_sql(
            candidate_sql=parsed["sql_query"],
            user_question=question,
            active_tables=active_tables,
            table_meta=kwargs.get("table_meta", {})
        )
        plan = parsed.get("cop_plan") or "# Plan generated by LLM"
        n = getattr(self.settings.params, "sql_candidates", 1)
        probe = kwargs.get("probe")
        if n > 1 and probe and validated_op == "DQL" and not critic_feedback and not kwargs.get("failed_sql"):
            voted = self._vote_by_execution(user_content, clean_sql, n, probe, question, active_tables,
                                            kwargs.get("table_meta", {}))
            if voted and voted != clean_sql:
                plan += f"\n# Chosen by result agreement among {n} candidate statements"
                clean_sql = voted
        return validated_op, plan, clean_sql, engine

    def _vote_by_execution(self, user_content, first_sql, n, probe, question, active_tables, table_meta):
        """
        Execution-guided self-consistency for read queries: sample further candidate statements,
        run each read-only, and keep the statement whose result the most candidates agree on.
        Candidates that fail to run are discarded; ties go to the greedy (first) statement.
        """
        candidates = [first_sql]
        for _ in range(n - 1):
            res = self.llm.complete(SQL_SYSTEM_PROMPT, user_content, json_schema=SQL_RESPONSE_SCHEMA, temperature=0.8)
            if not res:
                continue
            parsed = self.extract_llm_response(res[0])
            if parsed and parsed.get("sql_query"):
                sql, op = self._validate_and_repair_sql(parsed["sql_query"], question, active_tables, table_meta)
                if op == "DQL":
                    candidates.append(sql)
        groups = {}
        for i, sql in enumerate(candidates):
            try:
                sig = probe(sql)
            except Exception:
                continue
            groups.setdefault(sig, []).append(i)
        if not groups:
            return first_sql
        best = max(groups.values(), key=lambda idx: (len(idx), -idx[0]))
        return candidates[best[0]]

    def summarize_answer(self, question: str, sql: str, df) -> Optional[str]:
        """
        Asks the LLM for a short plain-English answer grounded in the result rows.
        Returns None when no LLM is available.
        """
        if not self.llm.is_enabled():
            return None
        prompt = (
            f"Question: {question}\n\nSQL: {sql}\n\n"
            f"Result ({0 if df is None else len(df)} rows):\n{self._format_rows_for_prompt(df)}"
        )
        res = self.llm.complete(ANSWER_SYSTEM_PROMPT, prompt, json_schema=ANSWER_RESPONSE_SCHEMA, max_tokens=250, timeout=90)
        if not res:
            return None
        text = re.sub(r"<think>.*?</think>", "", res[0], flags=re.DOTALL).strip()
        try:
            text = str(json.loads(text[text.find("{"):text.rfind("}") + 1]).get("answer", "")).strip()
        except Exception:
            return None
        return text or None

    def extract_llm_response(self, raw_text: str) -> Optional[Dict[str, Any]]:
        """
        Robustly extracts SQL query, op_type, and plan from any LLM response format:
        1. JSON payload ({"sql_query": "...", "op_type": "...", "cop_plan": "..."})
        2. Markdown fenced code block (```sql ... ```)
        3. Line-based SQL blocks validated by SQLGlot
        4. Plain SQL text verified by SQLGlot AST
        Returns Dict with keys: op_type, cop_plan, sql_query, or None if no valid SQL found.
        """
        if not raw_text or not raw_text.strip():
            return None

        text = raw_text.strip()
        # Remove thinking blocks (both closed and unclosed trailing thinking blocks)
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
        text = re.sub(r'<think>.*$', '', text, flags=re.DOTALL).strip()

        if not text:
            return None

        # 1. Try JSON extraction
        try:
            json_str = text
            if "```" in json_str:
                m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', json_str, re.DOTALL)
                if m:
                    json_str = m.group(1).strip()
            first_brace = json_str.find('{')
            last_brace = json_str.rfind('}')
            if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                cand = json_str[first_brace:last_brace + 1]
                data = json.loads(cand)
                sql = data.get("sql_query") or data.get("sql") or data.get("query")
                if sql and sql.strip().rstrip(';'):
                    clean_sql = sql.strip().rstrip(';') + ';'
                    try:
                        sqlglot.parse_one(clean_sql, read="sqlite")
                        op = data.get("op_type") or self.classify_operation(clean_sql)
                        plan = data.get("cop_plan") or data.get("reasoning") or "# Plan synthesized from LLM response"
                        return {"op_type": op, "cop_plan": plan, "sql_query": clean_sql}
                    except Exception:
                        pass
        except Exception:
            pass

        # 2. Try markdown SQL blocks
        for match in re.finditer(r'```(?:sql)?\s*(.*?)\s*```', text, re.DOTALL | re.IGNORECASE):
            candidate_sql = match.group(1).strip()
            if candidate_sql:
                clean_sql = candidate_sql.rstrip(';') + ';'
                try:
                    sqlglot.parse_one(clean_sql, read="sqlite")
                    return {
                        "op_type": self.classify_operation(clean_sql),
                        "cop_plan": "# Extracted SQL from code block",
                        "sql_query": clean_sql
                    }
                except Exception:
                    continue

        # 3. Line-based clean SQL block extraction with SQLGlot validation
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        sql_keywords = ("SELECT", "INSERT INTO", "UPDATE", "DELETE FROM", "CREATE TABLE", "ALTER TABLE", "WITH")
        valid_candidates = []
        current_block = []
        for line in lines:
            line_upper = line.upper()
            if any(line_upper.startswith(kw) for kw in sql_keywords):
                current_block = [line]
            elif current_block:
                current_block.append(line)
            
            if current_block and line.endswith(';'):
                joined_cand = ' '.join(current_block)
                try:
                    sqlglot.parse_one(joined_cand, read="sqlite")
                    valid_candidates.append(joined_cand)
                except Exception:
                    pass
                current_block = []

        if valid_candidates:
            # Pick the concluding valid SQL statement
            chosen = valid_candidates[-1]
            return {
                "op_type": self.classify_operation(chosen),
                "cop_plan": "# Validated SQL statement from response",
                "sql_query": chosen
            }

        # 4. Check if text itself can be directly parsed as valid SQL
        clean_cand = text.strip().rstrip(';') + ';'
        if any(clean_cand.upper().startswith(k) for k in ["SELECT", "INSERT INTO", "UPDATE", "DELETE FROM", "CREATE TABLE", "ALTER TABLE", "WITH"]):
            try:
                sqlglot.parse_one(clean_cand, read="sqlite")
                return {
                    "op_type": self.classify_operation(clean_cand),
                    "cop_plan": "# Direct LLM response",
                    "sql_query": clean_cand
                }
            except Exception:
                pass

        return None

    @staticmethod
    def _clean_json_response(raw_text: str) -> Dict[str, Any]:
        """
        Legacy JSON cleaner for backwards compatibility.
        """
        text = raw_text.strip()
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
        if "```" in text:
            match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
            if match:
                text = match.group(1).strip()
            else:
                text = re.sub(r'^```(?:json)?', '', text).strip()
                text = re.sub(r'```$', '', text).strip()
        first_brace = text.find('{')
        last_brace = text.rfind('}')
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            text = text[first_brace:last_brace + 1]
        return json.loads(text)

    def deterministic_cop_compile(
        self,
        enriched_query: str,
        ddl_schema: str,
        table_meta: Dict[str, Dict[str, Any]],
        active_tables: List[str],
        inherited_filters: Optional[List[str]] = None,
        critic_feedback: Optional[str] = None
    ) -> Tuple[str, str, str]:
        """
        Advanced Deterministic Semantic CoP Compiler.
        Inspects multi-table schemas, column references, grouping, aggregations,
        and foreign key links to compile valid SQLite statements without external LLMs.
        """
        q = enriched_query.strip()
        q_lower = q.lower()
        intent = self.detect_user_intent(q, table_meta=table_meta, active_tables=active_tables)
        op_type = intent["op_type"]

        if not table_meta:
            return "DQL", "# No tables mounted in database", "SELECT 'No tables loaded. Please upload CSV files.' AS message;"

        # Build column -> tables inverted map
        col_to_tables: Dict[str, List[str]] = {}
        for tbl, meta in table_meta.items():
            for c in meta.get("columns", []):
                col_to_tables.setdefault(c.lower(), []).append(tbl)

        # Detect mentioned tables and columns
        mentioned_tables = set()
        for tbl in table_meta:
            if tbl.lower() in q_lower or tbl.rstrip('s').lower() in q_lower:
                mentioned_tables.add(tbl)

        mentioned_cols: Dict[str, str] = {}  # col_name -> tbl_name
        for col_name, tbls in col_to_tables.items():
            readable = col_name.replace('_', ' ')
            if re.search(rf"\b{re.escape(col_name)}\b", q_lower) or re.search(rf"\b{re.escape(readable)}\b", q_lower):
                best_tbl = next((t for t in tbls if t in mentioned_tables), tbls[0])
                mentioned_cols[col_name] = best_tbl
                mentioned_tables.add(best_tbl)

        # Choose primary table
        target_table = intent.get("target_table")
        if not target_table or target_table not in table_meta:
            if active_tables and active_tables[0] in table_meta:
                target_table = active_tables[0]
            elif mentioned_tables:
                target_table = list(mentioned_tables)[0]
            else:
                target_table = list(table_meta.keys())[0]

        meta = table_meta.get(target_table, {})
        columns = meta.get("columns", [])
        col_types = meta.get("column_types", {})

        cop_plan_lines = [
            f"# Step 1: Target primary table: {target_table}",
            f"# Step 2: Available columns: {', '.join(columns)}"
        ]

        # Extract WHERE filters using unified extractor
        where_conditions = self.extract_where_conditions(enriched_query, target_table, table_meta)
        if inherited_filters:
            for inf in inherited_filters:
                if inf not in where_conditions:
                    where_conditions.append(inf)

        for cond in where_conditions:
            cop_plan_lines.append(f"# Step: Filter condition: {cond}")

        # Critic repair feedback injection
        if critic_feedback and "no such column" in critic_feedback.lower():
            cop_plan_lines.append(f"# Step Critic Repair: Adjusting for feedback {critic_feedback}")

        where_clause = f" WHERE {' AND '.join(dict.fromkeys(where_conditions))}" if where_conditions else ""

        # DML Write Operations
        if op_type.startswith("DML"):
            # UPDATE
            if any(w in q_lower for w in ["increase", "raise", "boost", "add to salary", "update", "modify", "change", "set"]):
                pct_match = re.search(r"by\s*(\d+(?:\.\d+)?)\s*%", q_lower)
                if pct_match:
                    pct = float(pct_match.group(1))
                    mult_factor = 1.0 + (pct / 100.0)
                    target_col = next((c for c in columns if c.lower() in ["salary", "selling_price", "price", "budget", "cost_price"] or c.lower() in q_lower), columns[0])
                    cop_plan_lines.append(f"# Step 3: Compute updated values: {target_col} = {target_col} * {mult_factor}")
                    sql_query = f"UPDATE {target_table} SET {target_col} = ROUND({target_col} * {mult_factor}, 2){where_clause} RETURNING *;"
                    return op_type, "\n".join(cop_plan_lines), sql_query

                set_match = re.search(r"(?:set|change|update)\s+(\w+)\s+(?:to|=)\s*['\"]?([^'\" ]+)['\"]?", q_lower)
                if set_match:
                    raw_col = set_match.group(1)
                    raw_val = set_match.group(2)
                    col_target = next((c for c in columns if raw_col in c.lower()), columns[0])
                    val_str = f"'{raw_val}'" if col_types.get(col_target) == "TEXT" else raw_val
                    cop_plan_lines.append(f"# Step 3: Update column: {col_target} = {val_str}")
                    sql_query = f"UPDATE {target_table} SET {col_target} = {val_str}{where_clause} RETURNING *;"
                    return op_type, "\n".join(cop_plan_lines), sql_query

                # "set the selling price of every product to 0": the column is named by its words
                value_match = re.search(r"\bto\s+['\"]?([^'\"]+?)['\"]?\s*\.?$", q.strip())
                named_cols = sorted(
                    (c for c in columns if c.lower() in q_lower or c.replace('_', ' ').lower() in q_lower
                     or (c.split('_')[-1] not in ("id", "name") and re.search(rf"\b{re.escape(c.split('_')[-1])}\b", q_lower))),
                    key=len, reverse=True
                )
                # A column that only appears inside the WHERE conditions is a filter, not the target
                set_cols = [c for c in named_cols if not any(re.search(rf"\b{re.escape(c)}\b", w) for w in where_conditions)] or named_cols
                if value_match and set_cols:
                    col_target = set_cols[0]
                    raw_val = value_match.group(1).strip()
                    is_num = bool(re.fullmatch(r"-?\d+(\.\d+)?", raw_val))
                    val_str = raw_val if (is_num and col_types.get(col_target) != "TEXT") else "'" + raw_val.replace("'", "''") + "'"
                    cop_plan_lines.append(f"# Step 3: Update column: {col_target} = {val_str}")
                    sql_query = f"UPDATE {target_table} SET {col_target} = {val_str}{where_clause} RETURNING *;"
                    return op_type, "\n".join(cop_plan_lines), sql_query

            # DELETE
            if any(w in q_lower for w in ["delete", "remove", "drop row"]):
                cop_plan_lines.append(f"# Step 3: Execute filtered deletion on {target_table}")
                sql_query = f"DELETE FROM {target_table}{where_clause} RETURNING *;"
                return op_type, "\n".join(cop_plan_lines), sql_query

            # INSERT
            if any(w in q_lower for w in ["insert", "add a new", "create a new"]):
                cop_plan_lines.append(f"# Step 3: Compile row insertion into {target_table}")
                insert_cols = columns[:5]
                insert_vals = []
                for c in insert_cols:
                    t = col_types.get(c, "TEXT")
                    if t == "INTEGER":
                        insert_vals.append("999")
                    elif t == "REAL":
                        insert_vals.append("100.00")
                    else:
                        insert_vals.append(f"'New_{c}'")
                sql_query = f"INSERT INTO {target_table} ({', '.join(insert_cols)}) VALUES ({', '.join(insert_vals)}) RETURNING *;"
                return op_type, "\n".join(cop_plan_lines), sql_query

        # DDL Operations
        if op_type == "DDL":
            if intent["intent"] == "DDL_DROP_COLUMN":
                target_col = intent.get("target_column") or (columns[-1] if columns else "dummy_col")
                cop_plan_lines.append(f"# Step 3: Compile DDL schema alteration to drop column '{target_col}' from table '{target_table}'")
                sql_query = f"ALTER TABLE {target_table} DROP COLUMN {target_col};"
                return op_type, "\n".join(cop_plan_lines), sql_query

            if intent["intent"] == "DDL_ADD_COLUMN" or "add column" in q_lower:
                col_name = intent.get("target_column") or "new_status"
                col_type = intent.get("column_type") or "TEXT"
                cop_plan_lines.append(f"# Step 3: Alter table {target_table} to add column {col_name} {col_type}")
                sql_query = f"ALTER TABLE {target_table} ADD COLUMN {col_name} {col_type};"
                return op_type, "\n".join(cop_plan_lines), sql_query

            if intent["intent"] == "DDL_DROP_TABLE":
                cop_plan_lines.append(f"# Step 3: Compile DDL drop table statement for '{target_table}'")
                sql_query = f"DROP TABLE {target_table};"
                return op_type, "\n".join(cop_plan_lines), sql_query

        # Analytical DQL Read Operations (SELECT)
        cop_plan_lines.append(f"# Step 3: Compile analytical relational projection on {target_table}")

        # Check for Extreme value query: e.g. "Which department has the highest budget?"
        extreme_match = re.search(r"(?:which|what|who|find|show|get|list|display)\s+(?:is\s+)?(?:the\s+)?([a-zA-Z_]+)\s+(?:has|with|having|earning|earns|that has)\s+(?:the\s+)?(highest|lowest|maximum|max|minimum|min|most|greatest|least|cheapest|expensive)", q_lower)
        if extreme_match:
            ent_term = extreme_match.group(1).lower().rstrip('s')
            extr_word = extreme_match.group(2).lower()
            order_dir = "DESC" if extr_word in ["highest", "maximum", "max", "most", "greatest", "expensive"] else "ASC"
            ent_table = next((t for t in table_meta if ent_term in t.lower() or t.rstrip('s').lower() in ent_term), target_table)
            t_meta = table_meta.get(ent_table, {})
            t_cols = t_meta.get("columns", [])
            name_col = next((c for c in t_cols if "name" in c.lower() or "title" in c.lower()), t_cols[0] if t_cols else "id")
            num_c = [c for c, t in t_meta.get("column_types", {}).items() if t in ["INTEGER", "REAL"]]
            metric_col = next((c for c in num_c if c.lower() in q_lower or c.replace('_', ' ').lower() in q_lower), num_c[0] if num_c else "budget")
            sql_query = f"SELECT {name_col}, {metric_col} FROM {ent_table} ORDER BY {metric_col} {order_dir} LIMIT 1;"
            return op_type, "# Step: Extreme value lookup", sql_query

        # Check for GROUP BY patterns: "of each X", "by X", "per X", "for each X", "in each X"
        group_col = None
        group_tbl = None
        group_match = re.search(r"(?:of each|by|per|for each|in each|across each|for every|per each)\s+([a-zA-Z_]+)", q_lower)
        if group_match:
            candidate_grp = group_match.group(1).lower().rstrip('s')
            for tbl, t_meta in table_meta.items():
                for c in t_meta.get("columns", []):
                    c_clean = c.lower().replace('_', ' ')
                    if candidate_grp in c_clean or candidate_grp == tbl.rstrip('s').lower():
                        if tbl.rstrip('s').lower() in candidate_grp or candidate_grp in tbl.lower():
                            name_col = next((col for col in t_meta["columns"] if "name" in col.lower() or "title" in col.lower()), c)
                            group_col = name_col
                            group_tbl = tbl
                        else:
                            group_col = c
                            group_tbl = tbl
                        break
                if group_col:
                    break

        # Check Join requirements
        join_clause = ""
        tables_to_join: List[str] = []
        if group_tbl and group_tbl != target_table:
            tables_to_join.append(group_tbl)
        candidate_join_tables = (intent.get("target_tables") or []) + list(mentioned_tables)
        # Also include any table referenced in where_conditions
        for cond in where_conditions:
            for tbl in table_meta:
                if (cond.startswith(f"{tbl}.") or f" {tbl}." in cond) and tbl != target_table and tbl not in tables_to_join:
                    tables_to_join.append(tbl)

        for tbl in candidate_join_tables:
            if tbl != target_table and tbl not in tables_to_join and tbl in table_meta:
                tables_to_join.append(tbl)

        for other_tbl in tables_to_join:
            other_cols = table_meta[other_tbl]["columns"]
            common = [c for c in columns if c in other_cols and (c.endswith("_id") or c == "id")]
            other_sing = re.sub(r'(_cleaned|_v\d+|\d+)', '', other_tbl).rstrip('s').lower()
            target_sing = re.sub(r'(_cleaned|_v\d+|\d+)', '', target_table).rstrip('s').lower()

            # Prioritize matching foreign key: other_table's ID in target_table (e.g. manager_id or department_id in employees)
            preferred_keys = [f"{other_sing}_id", f"{target_sing}_id"]
            j_col = next((pk for pk in preferred_keys if pk in common), common[0] if common else None)

            if j_col:
                join_clause += f" JOIN {other_tbl} ON {target_table}.{j_col} = {other_tbl}.{j_col}"
                cop_plan_lines.append(f"# Step: Join: pd.merge({target_table}, {other_tbl}, on='{j_col}')")

        # Determine Aggregation column & clause
        agg_clause = "*"
        num_cols = [c for c, t in col_types.items() if t in ["INTEGER", "REAL"]]
        # Find if specific column is mentioned for aggregation
        target_agg_col = next((c for c in num_cols if c.lower() in q_lower or c.replace('_', ' ').lower() in q_lower), None)
        if not target_agg_col:
            # Check other tables if joined
            for other_tbl in tables_to_join:
                o_meta = table_meta[other_tbl]
                o_num = [c for c, t in o_meta.get("column_types", {}).items() if t in ["INTEGER", "REAL"]]
                o_match = next((c for c in o_num if c.lower() in q_lower or c.replace('_', ' ').lower() in q_lower), None)
                if o_match:
                    target_agg_col = f"{other_tbl}.{o_match}"
                    break
        if not target_agg_col:
            target_agg_col = num_cols[0] if num_cols else f"{target_table}.id"

        prefix_agg = f"{target_table}." if "." not in str(target_agg_col) and join_clause else ""

        if any(w in q_lower for w in ["average", "avg", "mean"]):
            col_alias = target_agg_col.split('.')[-1]
            agg_clause = f"AVG({prefix_agg}{target_agg_col}) AS avg_{col_alias}"
            cop_plan_lines.append(f"# Step: Aggregation: df['{col_alias}'].mean()")
        elif any(w in q_lower for w in ["sum", "total"]):
            col_alias = target_agg_col.split('.')[-1]
            agg_clause = f"SUM({prefix_agg}{target_agg_col}) AS total_{col_alias}"
            cop_plan_lines.append(f"# Step: Aggregation: df['{col_alias}'].sum()")
        elif any(w in q_lower for w in ["count", "how many", "number of"]):
            agg_clause = "COUNT(*) AS total_count"
            cop_plan_lines.append("# Step: Aggregation: count records")
        elif any(w in q_lower for w in ["maximum", "max", "highest"]):
            col_alias = target_agg_col.split('.')[-1]
            agg_clause = f"MAX({prefix_agg}{target_agg_col}) AS max_{col_alias}"
            cop_plan_lines.append(f"# Step: Aggregation: df['{col_alias}'].max()")
        elif any(w in q_lower for w in ["minimum", "min", "lowest"]):
            col_alias = target_agg_col.split('.')[-1]
            agg_clause = f"MIN({prefix_agg}{target_agg_col}) AS min_{col_alias}"
            cop_plan_lines.append(f"# Step: Aggregation: df['{col_alias}'].min()")

        # If grouping is active
        group_clause = ""
        if group_col:
            grp_prefix = f"{group_tbl}." if group_tbl and join_clause else ""
            if agg_clause != "*":
                select_items = f"{grp_prefix}{group_col}, {agg_clause}"
            else:
                select_items = f"{grp_prefix}{group_col}, COUNT(*) AS count"
            group_clause = f" GROUP BY {grp_prefix}{group_col}"
            cop_plan_lines.append(f"# Step: Group: df.groupby('{group_col}')")
        elif agg_clause != "*":
            select_items = agg_clause
        elif intent.get("projected_columns"):
            select_items = ", ".join(intent["projected_columns"])
            cop_plan_lines.append(f"# Step: Project requested attributes: {select_items}")
        else:
            select_items = f"{target_table}.*" if join_clause else "*"

        # Check ORDER BY / SORT
        order_clause = ""
        sort_match = re.search(r"(?:sort|order)\s+(?:by\s+)?(\w+)?(?:\s+(asc|desc|highest|lowest))?", q_lower)
        if sort_match or any(w in q_lower for w in ["highest", "lowest", "top", "cheapest", "expensive"]):
            sort_dir = "DESC" if any(w in q_lower for w in ["desc", "highest", "top", "expensive", "greatest"]) else "ASC"
            matched_sort_col = None
            if sort_match and sort_match.group(1):
                raw_s = sort_match.group(1)
                matched_sort_col = next((c for c in columns if raw_s in c.lower()), None)
            if not matched_sort_col:
                matched_sort_col = target_agg_col.split('.')[-1] if target_agg_col else (num_cols[0] if num_cols else columns[0])
            order_clause = f" ORDER BY {matched_sort_col} {sort_dir}"
            cop_plan_lines.append(f"# Step: Sort: df.sort_values(by='{matched_sort_col}', ascending={sort_dir == 'ASC'})")

        # Check LIMIT
        limit_clause = ""
        limit_match = re.search(r"(?:top|limit|first)\s+(\d+)", q_lower)
        if limit_match:
            limit_val = limit_match.group(1)
            limit_clause = f" LIMIT {limit_val}"
            cop_plan_lines.append(f"# Step: Slice: df.head({limit_val})")
        elif "all" not in q_lower and agg_clause == "*" and not group_clause:
            limit_clause = " LIMIT 50"

        sql_query = f"SELECT {select_items} FROM {target_table}{join_clause}{where_clause}{group_clause}{order_clause}{limit_clause};"
        return op_type, "\n".join(cop_plan_lines), sql_query

    def generate(
        self,
        user_question: str,
        ddl_schema: str,
        column_values_text: str = "",
        table_meta: Optional[Dict[str, Dict[str, Any]]] = None,
        active_tables: Optional[List[str]] = None,
        critic_feedback: Optional[str] = None,
        **kwargs
    ) -> Tuple[str, str, str, str]:
        """
        Orchestrates LLM query synthesis using:
        1. Database Schema
        2. Values Possible in Columns
        3. User Question
        then uses the LLM response. Falls back to offline compiler if no LLM configured.
        Returns: (op_type, cop_plan, sql_query, engine_name)
        """
        question = user_question or kwargs.get("enriched_query", "")
        tables = active_tables if active_tables is not None else kwargs.get("active_tables", [])
        meta = table_meta if table_meta is not None else kwargs.get("table_meta", {})
        
        # Backward compatibility if table_meta was passed as 3rd positional argument
        if isinstance(column_values_text, dict):
            meta = column_values_text
            column_values_text = kwargs.get("column_values_text", "")
            if active_tables is not None and isinstance(active_tables, list):
                tables = active_tables

        llm_res = self.parse_with_llm(
            user_question=question,
            ddl_schema=ddl_schema,
            column_values_text=column_values_text,
            active_tables=tables,
            critic_feedback=critic_feedback,
            table_meta=meta,
            history=kwargs.get("history"),
            failed_sql=kwargs.get("failed_sql"),
            context_block=kwargs.get("context_block"),
            notes_block=kwargs.get("notes_block"),
            probe=kwargs.get("probe"),
            temperature=kwargs.get("temperature")
        )
        if llm_res:
            return llm_res

        op_type, plan, sql = self.deterministic_cop_compile(
            question, ddl_schema, meta, tables, None, critic_feedback
        )
        sql, sql_op = self._validate_and_repair_sql(sql, question, tables, meta)
        engine = "Offline Semantic CoP Compiler"
        if self.llm.is_enabled() and self.llm.last_error:
            engine += f" (LLM unavailable: {self.llm.last_error[:160]})"
        return sql_op, plan, sql, engine


"""
Agentic Execution Orchestrator for QueryPilot.
Implements the cyclical LangGraph-style agent loop across:
1. Context Resolution & PPA Shield
2. Lexical & Metadata Schema Linking
3. Chain-of-Programs SQL Synthesis
4. Savepoint Sandboxing & Autonomous Critic Self-Correction (k <= 3)
5. Statistical Profiling, Plotly Chart Synthesis & CSV Sync
Zero emojis used in this file.
"""

import asyncio
import re
import sqlite3
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple
import pandas as pd
from sqlglot import exp

from .config import settings
from .module1_ingestion import CSVSchemaIngestor, MetadataSchemaLinker
from .module2_cop_parser import CoPSQLParser
from .module3_execution_sandbox import TransactionalExecutionEngine
from .module4_context_manager import (
    DeepConversationalContextEngine, enforce_scope, write_coverage_queries, write_target_id_query
)
from .module5_insight_visualizer import InsightVisualizerEngine
from .module6_security_guardrails import SecurityVerdict, TransactionalSecurityGuardrails


def _decode_text(raw: bytes) -> str:
    """SQLite text that is not valid UTF-8 (common in imported data) must not break a query."""
    return raw.decode("utf-8", errors="replace")

class AgentOrchestrator:
    def __init__(
        self,
        ingestor: CSVSchemaIngestor,
        linker: MetadataSchemaLinker,
        parser: CoPSQLParser,
        executor: TransactionalExecutionEngine,
        context_engine: DeepConversationalContextEngine,
        visualizer: InsightVisualizerEngine,
        guardrails: TransactionalSecurityGuardrails
    ):
        self.ingestor = ingestor
        self.linker = linker
        self.parser = parser
        from .ambiguity_resolver import AmbiguityResolver
        self.ambiguity = AmbiguityResolver(entity_base=CSVSchemaIngestor.entity_base)
        self.executor = executor
        self.context_engine = context_engine
        self.visualizer = visualizer
        self.guardrails = guardrails
        # Writes waiting for user approval, kept so the turn enters the dialogue history once committed
        self._pending_turns: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _extract_column_list(df: Optional[pd.DataFrame], col_name: str) -> List[Any]:
        if df is None or df.empty or col_name not in df.columns:
            return []
        data = df[col_name]
        if isinstance(data, pd.DataFrame):
            data = data.iloc[:, 0]
        return data.dropna().tolist()

    async def execute_query_stream(
        self,
        session_id: str,
        raw_query: str,
        user_execution_mode: str = "auto"
    ) -> AsyncGenerator[Dict[str, Any], None]:
        all_tables = self.linker.table_metadata_keys()
        if not all_tables:
            yield {
                "event": "insight_summary",
                "data": {
                    "summary": "No CSV tables have been uploaded yet. Please upload one or more CSV files in the left sidebar to start querying.",
                    "verified_sql": "-- No tables mounted in SQLite",
                    "op_type": "DQL",
                    "affected_rows": 0,
                    "repair_count": 0,
                    "engine": "System Gateway"
                }
            }
            yield {
                "event": "data_rows",
                "data": {
                    "columns": ["status", "guidance"],
                    "rows": [{"status": "No Tables Mounted", "guidance": "Upload CSV files via the left panel to start natural language queries."}],
                    "total_rows": 0
                }
            }
            yield {
                "event": "done",
                "data": {"status": "completed", "session_id": session_id}
            }
            return
        
        # Step 1: PPA Shield. A prompt-injection attempt stops here, before any model or SQL runs.
        wrapped_prompt, ppa_tag = self.guardrails.ppa_wrap_prompt(raw_query)
        user_question = raw_query.strip()
        injection_reason = self.guardrails.detect_prompt_injection(raw_query)
        if injection_reason:
            yield {
                "event": "security_block",
                "data": {
                    "error": f"Prompt Shield blocked this request: {injection_reason}",
                    "blocked_sql": None,
                    "stage": "prompt_shield"
                }
            }
            return

        # Step 1b: Conversational context. Decide whether this is a follow-up to a turn still
        # inside the fixed window and what it inherits from that turn.
        resolution = self.context_engine.resolve_context(session_id, user_question, self.ingestor.table_metadata)
        history = self._history_for_prompt(session_id)
        if resolution.is_follow_up and resolution.anchor_turn and history and history[-1].get("turn") != resolution.anchor_turn:
            # The question goes back to an earlier turn: later turns must not leak their filters into it
            history = [h for h in history if (h.get("turn") or 0) <= resolution.anchor_turn]

        # Step 2: Schema linking (all columns of the relevant tables, annotated with value profiles)
        prior_tables = resolution.active_tables or self.context_engine.get_or_create_session(session_id).active_tables
        chosen_tables, selected_columns, compact_ddl = self.linker.filter_schema(
            query=user_question,
            active_tables=prior_tables
        )
        if resolution.is_follow_up and resolution.active_tables:
            # The inherited table leads, so generators that default to the first table pick it
            lead = [t for t in resolution.active_tables if t in chosen_tables]
            chosen_tables = lead + [t for t in chosen_tables if t not in lead]
        possible_vals = self.ingestor.get_column_possible_values(tables=chosen_tables)

        # Column locks, question side: a question that asks about a private column is refused
        # before any SQL is generated (the SQL-side check below still guards every statement)
        locks = getattr(self.ingestor, "column_locks", None)
        if locks is not None and locks.has_locks():
            needed = self.ambiguity.locked_column_needed(user_question, chosen_tables, self.ingestor.table_metadata, locks)
            if needed:
                self.guardrails._log_event("COLUMN_LOCK_BLOCKED", user_question, f"{needed[0]}.{needed[1]}")
                yield {
                    "event": "security_block",
                    "data": {"error": locks.describe_violation([needed]), "blocked_sql": None, "stage": "column_lock"}
                }
                return

        # Ambiguity resolution: typos in values, synonyms, columns present in several tables and
        # vague quantities become explicit notes for the model and assumptions for the user
        interpretation = {"notes": [], "assumptions": []}
        if settings.params.ambiguity_resolver:
            try:
                interpretation = self.ambiguity.analyse(user_question, chosen_tables, self.ingestor.table_metadata, possible_vals)
            except Exception:
                interpretation = {"notes": [], "assumptions": []}
        notes_block = "\n".join(f"- {n}" for n in interpretation["notes"])

        yield {
            "event": "context_resolved",
            "data": {
                "raw_query": user_question,
                "enriched_query": resolution.enriched_query or user_question,
                "active_tables": chosen_tables,
                "inherited_filters": resolution.scope_filters if resolution.enforce else [],
                "is_follow_up": resolution.is_follow_up,
                "follow_up_kind": resolution.kind,
                "follow_up_cue": resolution.cue,
                "anchor_turn": resolution.anchor_turn,
                "scope_table": resolution.scope_table,
                "is_intent_shift": resolution.is_intent_shift,
                "ppa_delimiter": ppa_tag,
                "context_window": f"{len(history)} of last {self.context_engine.w} turn(s)",
                "column_possible_values": possible_vals
            }
        }
        if interpretation["notes"]:
            yield {"event": "ambiguity_resolved", "data": interpretation}

        # Whether the wording asks for a change at all; used to catch a model that writes on a read question
        question_op = self.parser.detect_user_intent(
            user_question, table_meta=self.ingestor.table_metadata, active_tables=chosen_tables
        )["op_type"]

        # Step 3 & 4: SQL synthesis and critic self-correction loop (k <= K_max)
        current_attempt = 0
        max_retries = settings.params.max_self_correction_retries_k
        critic_feedback = None
        failed_sql = None
        pending_repair_sql = None
        empty_result_retry_used = False
        constraint_retries_left = 2
        scope_retry_used = False
        scope_status = "skipped"
        write_target_ids = None
        last_violation_sql = None
        fallback_result = None
        verified_sql = None
        op_type = None
        cop_plan = None
        df_result = None
        target_tbl = None
        ast_tree = None
        repair_traces = []
        failed_history = set()
        last_engine_name = "Deterministic Compiler"

        while current_attempt <= max_retries:
            if pending_repair_sql:
                candidate_sql = pending_repair_sql
                pending_repair_sql = None
                op_type = self.parser.classify_sql(candidate_sql) or "DQL"
                cop_plan = "# Critic Agent fuzzy schema repair of the previous statement"
                engine_name = "Critic Agent (schema repair)"
            else:
                op_type, cop_plan, candidate_sql, engine_name = await asyncio.to_thread(
                    self.parser.generate,
                    user_question=user_question,
                    ddl_schema=compact_ddl,
                    column_values_text="",
                    table_meta=self.ingestor.table_metadata,
                    active_tables=chosen_tables,
                    critic_feedback=critic_feedback,
                    history=history,
                    failed_sql=failed_sql,
                    context_block=resolution.prompt_block,
                    notes_block=notes_block,
                    probe=self._result_signature if question_op == "DQL" else None
                )
            last_engine_name = engine_name
            llm_backed = not engine_name.startswith(("Offline", "Critic"))
            if (llm_backed and failed_history and self._norm_sql(candidate_sql) in failed_history
                    and critic_feedback and not engine_name.startswith("Critic")):
                # Greedy decoding returned a statement that already failed; ask again with sampling
                op_type, cop_plan, candidate_sql, engine_name = await asyncio.to_thread(
                    self.parser.generate,
                    user_question=user_question,
                    ddl_schema=compact_ddl,
                    column_values_text="",
                    table_meta=self.ingestor.table_metadata,
                    active_tables=chosen_tables,
                    critic_feedback=critic_feedback + " Your last answer repeated a statement that already failed; "
                                                      "write a DIFFERENT statement that fixes the problem.",
                    history=history,
                    failed_sql=failed_sql,
                    context_block=resolution.prompt_block,
                    notes_block=notes_block,
                    temperature=0.7
                )
                last_engine_name = engine_name

            if not llm_backed and question_op != "DQL" and op_type == "DQL" and not pending_repair_sql:
                # The offline compiler could not turn a change request into a write statement.
                # Showing rows instead would look as if the change had been made.
                yield {
                    "event": "execution_failed",
                    "data": {
                        "error": "The offline compiler could not build a statement for this change, so no data was "
                                 "modified. Rephrase the request or connect an LLM provider.",
                        "traces": repair_traces
                    }
                }
                return

            # Conversational scope: a follow-up must still act on the rows it refers to.
            # A dropped scope is restored here, before the security gate sees the statement.
            if resolution.enforce:
                scoped_sql, scope_status = enforce_scope(
                    candidate_sql,
                    resolution.scope_table,
                    resolution.scope_filters,
                    allow_override=(resolution.kind == "refine")
                )
                if scope_status == "injected":
                    candidate_sql = scoped_sql
                    op_type = self.parser.classify_sql(candidate_sql) or op_type
                elif scope_status == "no_table" and llm_backed and not scope_retry_used and current_attempt < max_retries:
                    scope_retry_used = True
                    current_attempt += 1
                    critic_feedback = (
                        f"The question is a follow-up about the rows of table {resolution.scope_table} that satisfy "
                        f"{' AND '.join(resolution.scope_filters)}, but the SQL never reads {resolution.scope_table}. "
                        f"Restrict the result to those rows (query {resolution.scope_table} directly, or join / "
                        f"subquery on it with that condition)."
                    )
                    failed_sql = candidate_sql
                    trace = {
                        "attempt": current_attempt,
                        "error_message": "Follow-up scope missing",
                        "failed_token": None,
                        "suggested_replacement": None,
                        "critic_reflection": critic_feedback
                    }
                    repair_traces.append(trace)
                    yield {"event": "repair_trace", "data": trace}
                    continue

            yield {
                "event": "sql_draft",
                "data": {
                    "attempt": current_attempt,
                    "op_type": op_type,
                    "cop_plan": cop_plan,
                    "candidate_sql": candidate_sql,
                    "engine": engine_name,
                    "context_scope": scope_status
                }
            }

            # Mandatory constraints C1 (IN/EXISTS for multi-row subqueries) and C2 (window functions
            # for per-group ranks): violations go back to the model before anything executes.
            # A rewrite that comes back unchanged is accepted, as is the last attempt.
            if llm_backed and op_type == "DQL" and candidate_sql != last_violation_sql:
                violations = self.parser.check_constraints(user_question, candidate_sql)
                if violations and constraint_retries_left > 0 and current_attempt < max_retries:
                    constraint_retries_left -= 1
                    current_attempt += 1
                    last_violation_sql = candidate_sql
                    critic_feedback = " ".join(violations)
                    failed_sql = candidate_sql
                    trace = {
                        "attempt": current_attempt,
                        "error_message": "Mandatory SQL constraint violated",
                        "failed_token": None,
                        "suggested_replacement": None,
                        "critic_reflection": critic_feedback
                    }
                    repair_traces.append(trace)
                    yield {"event": "repair_trace", "data": trace}
                    continue

            # Security Shield 2: SQLGlot AST Policy Check
            verdict, reason, ast_tree = self.guardrails.validate_sql_policy(candidate_sql)

            if (
                verdict == SecurityVerdict.BLOCK_MALICIOUS and ast_tree is None
                and (reason or "").startswith(("AST Validation failed", "Unable to parse"))
            ):
                # A draft that is not valid SQL is a generation error, not an attack: nothing
                # reaches the database, and the statement goes back for correction like any other failure.
                current_attempt += 1
                err_msg = "syntax error: the statement is not valid SQLite and could not be parsed"
                critic_feedback = (
                    f"SQL {err_msg}. Rewrite it in plain SQLite: LIMIT n instead of TOP n, LIKE instead of ILIKE, "
                    "CAST(x AS type) instead of x::type, strftime() instead of EXTRACT, and no dangling keywords."
                )
                failed_sql = candidate_sql
                trace = {
                    "attempt": current_attempt,
                    "error_message": err_msg,
                    "failed_token": None,
                    "suggested_replacement": None,
                    "critic_reflection": critic_feedback
                }
                repair_traces.append(trace)
                yield {"event": "repair_trace", "data": trace}
                continue

            if verdict == SecurityVerdict.BLOCK_MALICIOUS:
                yield {
                    "event": "security_block",
                    "data": {
                        "error": reason,
                        "blocked_sql": candidate_sql
                    }
                }
                return

            # Column locks: a statement that needs a private column is refused outright
            lock_error, narrowed_sql = self._check_column_locks(candidate_sql)
            if lock_error:
                yield {
                    "event": "security_block",
                    "data": {"error": lock_error, "blocked_sql": candidate_sql, "stage": "column_lock"}
                }
                return
            if narrowed_sql:
                candidate_sql = narrowed_sql
                verdict, reason, ast_tree = self.guardrails.validate_sql_policy(candidate_sql)

            target_tbl = self._statement_target(ast_tree) or (chosen_tables[0] if chosen_tables else (all_tables[0] if all_tables else "unknown"))

            if verdict != SecurityVerdict.ALLOW_WITH_CONFIRMATION and op_type != "DQL":
                coverage = self._covers_whole_table(candidate_sql)
                if coverage:
                    verdict = SecurityVerdict.ALLOW_WITH_CONFIRMATION
                    reason = coverage

            if verdict != SecurityVerdict.ALLOW_WITH_CONFIRMATION and op_type != "DQL":
                if (user_execution_mode or "auto") == "confirm_all":
                    verdict = SecurityVerdict.ALLOW_WITH_CONFIRMATION
                    reason = "Confirm-all mode is on: review this data change before it is applied."
                elif question_op == "DQL":
                    verdict = SecurityVerdict.ALLOW_WITH_CONFIRMATION
                    reason = "Your question reads like a lookup, but the generated SQL changes data. Review it before applying."

            if verdict == SecurityVerdict.ALLOW_WITH_CONFIRMATION:
                tx_id = f"tx_{uuid.uuid4().hex[:8]}"
                preview_diff = {
                    "warning": reason,
                    "candidate_sql": candidate_sql,
                    "affected_table": target_tbl
                }
                self.executor.stage_write_transaction(
                    tx_id=tx_id,
                    sql_query=candidate_sql,
                    target_table=target_tbl,
                    preview_diff=preview_diff
                )
                self._pending_turns[tx_id] = {
                    "session_id": session_id,
                    "raw_query": raw_query,
                    "op_type": op_type,
                    "follow_up_kind": resolution.kind
                }
                yield {
                    "event": "tx_preview",
                    "data": {
                        "tx_id": tx_id,
                        "status": "REQUIRES_CONFIRMATION",
                        "warning_message": reason,
                        "staged_sql": candidate_sql,
                        "target_table": target_tbl
                    }
                }
                return

            if op_type.startswith("DML") or op_type == "DDL":
                self.guardrails.create_pre_mutation_snapshot(target_tbl)
            write_target_ids = self.pin_write_targets(candidate_sql) if op_type != "DQL" else None

            success, df_exec, err_msg, savepoint_name = self.executor.execute_in_savepoint(
                sql_query=candidate_sql,
                op_type=op_type,
                attempt=current_attempt
            )

            if success:
                # A filtered read that matches nothing is usually a wrong value or join; let the model re-check once
                if (
                    op_type == "DQL" and llm_backed and not empty_result_retry_used
                    and df_exec is not None and df_exec.empty
                    and re.search(r"\b(WHERE|HAVING|JOIN)\b", candidate_sql, re.IGNORECASE)
                    and current_attempt < max_retries
                ):
                    empty_result_retry_used = True
                    fallback_result = (candidate_sql, df_exec, op_type, cop_plan, target_tbl)
                    current_attempt += 1
                    critic_feedback = (
                        "The query ran but returned 0 rows. Check that text filters use values exactly as listed "
                        "in the schema comments, that joins use the right keys, and that conditions are not stricter "
                        "than the question asks. If the query is already correct, return it unchanged."
                    )
                    failed_sql = candidate_sql
                    trace = {
                        "attempt": current_attempt,
                        "error_message": "Query returned 0 rows",
                        "failed_token": None,
                        "suggested_replacement": None,
                        "critic_reflection": critic_feedback
                    }
                    repair_traces.append(trace)
                    yield {"event": "repair_trace", "data": trace}
                    continue

                verified_sql = candidate_sql
                df_result = df_exec
                if op_type.startswith("DML") or op_type == "DDL":
                    self.executor.sync_table_to_csv(target_tbl)
                    self.ingestor.refresh_table_metadata(target_tbl)
                break
            else:
                current_attempt += 1
                reflection = self.executor.critic_analyze_error(
                    failed_sql=candidate_sql,
                    error_msg=err_msg,
                    table_meta=self.ingestor.table_metadata,
                    joins=self.ingestor.inferred_joins
                )
                critic_feedback = reflection["reflection_message"]
                failed_sql = candidate_sql
                failed_history.add(self._norm_sql(candidate_sql))

                repair_trace_entry = {
                    "attempt": current_attempt,
                    "error_message": err_msg,
                    "failed_token": reflection.get("failed_token"),
                    "suggested_replacement": reflection.get("suggested_replacement"),
                    "critic_reflection": critic_feedback
                }
                repair_traces.append(repair_trace_entry)

                yield {
                    "event": "repair_trace",
                    "data": repair_trace_entry
                }

                # Without an LLM the critic's deterministic repair is the only way forward. With one,
                # a near-certain fix (a misspelt or singular/plural table or column name) is applied
                # directly; anything less certain goes back to the model with the critic's hint.
                repaired = reflection.get("repaired_sql")
                if repaired and self._norm_sql(repaired) not in failed_history and (
                        not llm_backed or reflection.get("confidence", 0) >= 0.85):
                    pending_repair_sql = repaired

        if (not verified_sql or df_result is None) and fallback_result:
            verified_sql, df_result, op_type, cop_plan, target_tbl = fallback_result

        if not verified_sql or df_result is None:
            last_error = repair_traces[-1]["error_message"] if repair_traces else "unknown error"
            yield {
                "event": "execution_failed",
                "data": {
                    "error": f"Could not produce a working query after {max_retries} correction attempts. Last error: {last_error}",
                    "traces": repair_traces
                }
            }
            return

        # Step 5: Answer synthesis, chart selection and dialogue history
        plotly_spec = None
        affected_count = len(df_result) if df_result is not None else 0
        clean_df = self._dedupe_columns(df_result)

        if op_type == "DQL":
            summary_text, plotly_spec = self.visualizer.generate_read_insights_and_chart(
                df=df_result,
                user_query=raw_query
            )
            if settings.params.answer_summary_with_llm and not last_engine_name.startswith("Offline"):
                llm_answer = await asyncio.to_thread(
                    self.parser.summarize_answer, user_question, verified_sql, clean_df
                )
                if llm_answer:
                    summary_text = llm_answer
            data_rows = clean_df.head(100).to_dict(orient="records") if clean_df is not None else []
        else:
            summary_text, diff_payload = self.visualizer.generate_write_diff_summary(
                op_type=op_type,
                target_table=target_tbl,
                df_result=df_result,
                affected_count=affected_count,
                statement_kind=self._statement_kind(ast_tree)
            )
            data_rows = clean_df.head(50).to_dict(orient="records") if clean_df is not None else []

        self.context_engine.record_turn(
            session_id=session_id,
            raw_query=raw_query,
            enriched_query=resolution.enriched_query or user_question,
            sql_query=verified_sql,
            op_type=op_type,
            active_tables=chosen_tables,
            summary=self._result_digest(df_result, summary_text),
            table_meta=self.ingestor.table_metadata,
            result_df=df_result,
            id_fetcher=self._fetch_first_column,
            mutated_row_ids=write_target_ids,
            follow_up_kind=resolution.kind
        )

        yield {
            "event": "insight_summary",
            "data": {
                "summary": summary_text,
                "verified_sql": verified_sql,
                "op_type": op_type,
                "affected_rows": affected_count,
                "repair_count": len(repair_traces),
                "engine": last_engine_name,
                "follow_up_kind": resolution.kind
            }
        }

        if plotly_spec:
            yield {
                "event": "plotly_spec",
                "data": plotly_spec
            }

        yield {
            "event": "data_rows",
            "data": {
                "columns": list(clean_df.columns) if clean_df is not None else [],
                "rows": data_rows,
                "total_rows": len(df_result) if df_result is not None else 0
            }
        }

        yield {
            "event": "done",
            "data": {
                "status": "completed",
                "session_id": session_id
            }
        }

    def _history_for_prompt(self, session_id: str) -> List[Dict[str, Any]]:
        return self.context_engine.history_for_prompt(
            session_id,
            verbatim_turns=settings.params.history_turns_in_prompt,
            token_budget=settings.params.history_token_budget
        )

    def _fetch_first_column(self, sql: str) -> Optional[List[Any]]:
        """
        Runs a read-only SELECT and returns its first column; used to pin the rows a turn returned.
        """
        conn = sqlite3.connect(f"file:{self.executor.db_path}?mode=ro", uri=True)
        conn.text_factory = _decode_text
        try:
            rows = conn.execute(sql.strip().rstrip(";")).fetchmany(1000)
            return [r[0] for r in rows]
        finally:
            conn.close()

    @staticmethod
    def _norm_sql(sql: str) -> str:
        return re.sub(r"\s+", " ", (sql or "").strip().rstrip(";")).lower()

    def _check_column_locks(self, sql: str):
        """
        Returns (error_message, narrowed_sql). error_message is set when the statement uses a
        locked column; narrowed_sql is set when SELECT * had to be narrowed to unlocked columns.
        """
        locks = getattr(self.ingestor, "column_locks", None)
        if locks is None or not locks.has_locks():
            return None, None
        violations, rewritten = locks.check_sql(sql, self.ingestor.table_columns())
        if violations:
            self.guardrails._log_event("COLUMN_LOCK_BLOCKED", sql, ", ".join(f"{t}.{c}" for t, c in violations))
            return locks.describe_violation(violations), None
        return None, rewritten

    def _result_signature(self, sql: str):
        """
        Read-only execution of a candidate SELECT for result voting; returns a hashable,
        order-insensitive summary of its rows. Raises when the statement fails or runs too long.
        """
        head = sql.strip().lstrip("(").upper()
        if not head.startswith(("SELECT", "WITH")):
            raise ValueError("not a read query")
        if self._check_column_locks(sql)[0]:
            raise ValueError("uses a locked column")
        conn = sqlite3.connect(f"file:{self.executor.db_path}?mode=ro", uri=True)
        conn.text_factory = _decode_text
        deadline = time.time() + 10
        conn.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 20000)
        try:
            rows = conn.execute(sql.strip().rstrip(";")).fetchmany(5000)
        finally:
            conn.close()

        def norm(v):
            if isinstance(v, float):
                return round(v, 4)
            return v
        return tuple(sorted((tuple(norm(v) for v in r) for r in rows), key=repr))

    def _covers_whole_table(self, sql: str) -> Optional[str]:
        """
        Data-driven bulk-write check: an UPDATE or DELETE whose WHERE matches every row of a
        table with more than one row is a whole-table write, whatever its WHERE looks like.
        Returns the confirmation reason, or None when the statement is genuinely scoped.
        """
        try:
            queries = write_coverage_queries(sql)
            if not queries:
                return None
            touched = self._fetch_first_column(queries[0])
            total = self._fetch_first_column(queries[1])
            if touched and total and total[0] > 1 and touched[0] == total[0]:
                return (
                    f"The WHERE clause matches all {total[0]} rows of the table, so this write changes "
                    f"or removes every record. Review it before applying."
                )
        except Exception:
            return None
        return None

    def pin_write_targets(self, sql: str) -> Optional[List[Any]]:
        """
        Primary keys of the rows an UPDATE is about to change. Call before executing it.
        """
        try:
            id_sql = write_target_id_query(sql, self.ingestor.table_metadata)
            return self._fetch_first_column(id_sql) if id_sql else None
        except Exception:
            return None

    def record_committed_write(
        self,
        session_id: str,
        tx_id: str,
        sql_query: str,
        df_result: Optional[pd.DataFrame],
        write_target_ids: Optional[List[Any]] = None
    ) -> None:
        """
        Adds a write that the user approved to the dialogue history, so "show them" works after it.
        """
        pending = self._pending_turns.pop(tx_id, None) or {}
        op_type = self.parser.classify_sql(sql_query) or pending.get("op_type") or "DML_BULK"
        self.context_engine.record_turn(
            session_id=pending.get("session_id") or session_id,
            raw_query=pending.get("raw_query") or sql_query,
            sql_query=sql_query,
            op_type=op_type,
            summary=self._result_digest(df_result, "write committed after confirmation"),
            table_meta=self.ingestor.table_metadata,
            result_df=df_result,
            id_fetcher=self._fetch_first_column,
            mutated_row_ids=write_target_ids,
            follow_up_kind=pending.get("follow_up_kind", "fresh")
        )

    def discard_pending_write(self, tx_id: str) -> None:
        self._pending_turns.pop(tx_id, None)

    @staticmethod
    def _statement_target(ast_tree) -> Optional[str]:
        """
        The table a statement writes to (or the first table it reads).
        """
        if ast_tree is None:
            return None
        node = None
        if isinstance(ast_tree, (exp.Insert, exp.Update, exp.Delete, exp.Alter, exp.Drop)):
            node = ast_tree.this
            if isinstance(node, exp.Schema):
                node = node.this
        if isinstance(node, exp.Table) and node.name:
            return node.name
        tbl = ast_tree.find(exp.Table)
        return tbl.name if tbl is not None and tbl.name else None

    @staticmethod
    def _statement_kind(ast_tree) -> str:
        if ast_tree is None:
            return ""
        for cls, name in ((exp.Insert, "INSERT"), (exp.Update, "UPDATE"), (exp.Delete, "DELETE"),
                          (exp.Alter, "ALTER"), (exp.Drop, "DROP"), (exp.Create, "CREATE")):
            if isinstance(ast_tree, cls):
                return name
        return ""

    @staticmethod
    def _dedupe_columns(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if df is None:
            return None
        clean_df = df.copy()
        cols = []
        seen: Dict[str, int] = {}
        for c in clean_df.columns:
            if c in seen:
                seen[c] += 1
                cols.append(f"{c}_{seen[c]}")
            else:
                seen[c] = 0
                cols.append(c)
        clean_df.columns = cols
        return clean_df

    @classmethod
    def _extract_id_values(cls, df: Optional[pd.DataFrame]) -> List[Any]:
        if df is None or df.empty:
            return []
        id_col = next((c for c in df.columns if str(c).lower() == "id" or str(c).lower().endswith("_id")), None)
        return cls._extract_column_list(df, id_col)[:50] if id_col else []

    @staticmethod
    def _result_digest(df: Optional[pd.DataFrame], summary: str) -> str:
        """
        Compact description of a turn's result for the next prompt.
        """
        if df is None:
            return summary[:200]
        digest = f"{len(df)} row(s), columns: {', '.join(map(str, df.columns))}"
        if 0 < len(df) <= 5:
            digest += "; rows: " + "; ".join(
                ", ".join(f"{k}={v}" for k, v in row.items()) for row in df.head(5).to_dict(orient="records")
            )
        return digest[:600]

    async def execute_custom_sql_stream(
        self,
        session_id: str,
        custom_sql: str,
        user_execution_mode: str = "auto"
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Executes user-written or user-edited SQL statements directly through the savepoint sandbox,
        security AST guardrails, CSV sync, statistical profiling, and Plotly visualization.
        """
        sql = custom_sql.strip()
        all_tables = self.linker.table_metadata_keys()

        if not sql:
            yield {
                "event": "execution_failed",
                "data": {"error": "SQL statement is empty. Please enter or edit a valid SQL statement."}
            }
            return

        # Classify operation type from the SQL AST
        op_type = self.parser.classify_sql(sql) or "DQL"
        detected_tables = [t for t in all_tables if re.search(rf"\b{re.escape(t)}\b", sql, re.IGNORECASE)]
        target_tbl = detected_tables[0] if detected_tables else (all_tables[0] if all_tables else "data")

        yield {
            "event": "sql_draft",
            "data": {
                "attempt": 0,
                "op_type": op_type,
                "cop_plan": "# Custom User Executed SQL Statement",
                "candidate_sql": sql,
                "engine": "User Custom / Edited SQL"
            }
        }

        # Security AST Gate
        verdict, reason, ast_tree = self.guardrails.validate_sql_policy(sql)
        if verdict == SecurityVerdict.BLOCK_MALICIOUS:
            yield {
                "event": "security_block",
                "data": {
                    "error": reason,
                    "blocked_sql": sql
                }
            }
            return
        lock_error, narrowed_sql = self._check_column_locks(sql)
        if lock_error:
            yield {"event": "security_block", "data": {"error": lock_error, "blocked_sql": sql, "stage": "column_lock"}}
            return
        if narrowed_sql:
            sql = narrowed_sql
            verdict, reason, ast_tree = self.guardrails.validate_sql_policy(sql)

        target_tbl = self._statement_target(ast_tree) or target_tbl
        if verdict != SecurityVerdict.ALLOW_WITH_CONFIRMATION and op_type != "DQL":
            coverage = self._covers_whole_table(sql)
            if coverage:
                verdict = SecurityVerdict.ALLOW_WITH_CONFIRMATION
                reason = coverage
        if verdict != SecurityVerdict.ALLOW_WITH_CONFIRMATION and op_type != "DQL" and (user_execution_mode or "auto") == "confirm_all":
            verdict = SecurityVerdict.ALLOW_WITH_CONFIRMATION
            reason = "Confirm-all mode is on: review this data change before it is applied."

        if verdict == SecurityVerdict.ALLOW_WITH_CONFIRMATION:
            tx_id = f"tx_{uuid.uuid4().hex[:8]}"
            preview_diff = {
                "warning": reason,
                "candidate_sql": sql,
                "affected_table": target_tbl
            }
            self.executor.stage_write_transaction(
                tx_id=tx_id,
                sql_query=sql,
                target_table=target_tbl,
                preview_diff=preview_diff
            )
            yield {
                "event": "tx_preview",
                "data": {
                    "tx_id": tx_id,
                    "status": "REQUIRES_CONFIRMATION",
                    "warning_message": reason,
                    "staged_sql": sql,
                    "target_table": target_tbl
                }
            }
            return

        # Save pre-mutation snapshot if DML/DDL
        if op_type.startswith("DML") or op_type == "DDL":
            self.guardrails.create_pre_mutation_snapshot(target_tbl)

        write_target_ids = self.pin_write_targets(sql) if op_type != "DQL" else None

        # Execute inside SQLite savepoint sandbox
        success, df_exec, err_msg, savepoint_name = self.executor.execute_in_savepoint(
            sql_query=sql,
            op_type=op_type,
            attempt=0
        )

        if not success:
            reflection = self.executor.critic_analyze_error(
                failed_sql=sql,
                error_msg=err_msg,
                table_meta=self.ingestor.table_metadata
            )
            yield {
                "event": "repair_trace",
                "data": {
                    "attempt": 1,
                    "error_message": err_msg,
                    "failed_token": reflection.get("failed_token"),
                    "suggested_replacement": reflection.get("suggested_replacement"),
                    "critic_reflection": reflection.get("reflection_message")
                }
            }
            yield {
                "event": "execution_failed",
                "data": {
                    "error": f"SQL Error: {err_msg}",
                    "traces": [reflection]
                }
            }
            return

        verified_sql = sql
        df_result = df_exec
        if op_type.startswith("DML") or op_type == "DDL":
            self.executor.sync_table_to_csv(target_tbl)
            self.ingestor.refresh_table_metadata(target_tbl)

        # Statistical Profiling & Chart Generation
        summary_text = ""
        plotly_spec = None
        data_rows = []
        affected_count = len(df_result) if df_result is not None else 0

        clean_df = df_result.copy() if df_result is not None else None
        if clean_df is not None:
            cols = []
            seen = {}
            for c in clean_df.columns:
                if c in seen:
                    seen[c] += 1
                    cols.append(f"{c}_{seen[c]}")
                else:
                    seen[c] = 0
                    cols.append(c)
            clean_df.columns = cols

        if op_type == "DQL":
            summary_text, plotly_spec = self.visualizer.generate_read_insights_and_chart(
                df=df_result,
                user_query=sql
            )
            data_rows = clean_df.head(100).to_dict(orient="records") if clean_df is not None else []
        else:
            summary_text, diff_payload = self.visualizer.generate_write_diff_summary(
                op_type=op_type,
                target_table=target_tbl,
                df_result=df_result,
                affected_count=affected_count,
                statement_kind=self._statement_kind(ast_tree)
            )
            data_rows = clean_df.head(50).to_dict(orient="records") if clean_df is not None else []

        self.context_engine.record_turn(
            session_id=session_id,
            raw_query=sql,
            enriched_query=sql,
            sql_query=verified_sql,
            op_type=op_type,
            active_tables=detected_tables or [target_tbl],
            summary=self._result_digest(df_result, summary_text),
            table_meta=self.ingestor.table_metadata,
            result_df=df_result,
            id_fetcher=self._fetch_first_column,
            mutated_row_ids=write_target_ids
        )

        yield {
            "event": "insight_summary",
            "data": {
                "summary": summary_text,
                "verified_sql": verified_sql,
                "op_type": op_type,
                "affected_rows": affected_count,
                "repair_count": 0,
                "engine": "User Custom / Edited SQL"
            }
        }

        if plotly_spec:
            yield {
                "event": "plotly_spec",
                "data": plotly_spec
            }

        yield {
            "event": "data_rows",
            "data": {
                "columns": list(clean_df.columns) if clean_df is not None else [],
                "rows": data_rows,
                "total_rows": len(df_result) if df_result is not None else 0
            }
        }

        yield {
            "event": "done",
            "data": {
                "status": "completed",
                "session_id": session_id
            }
        }


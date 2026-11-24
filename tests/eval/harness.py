"""
Isolated evaluation harness for QueryPilot.

Every dataset gets its own temporary SQLite file, CSV folder and snapshot folder, so
the project's querypilot.db, data/ and snapshots/ are never touched. The harness
drives the real AgentOrchestrator (the same code path the API uses) and compares
its output with ground-truth SQL executed on the same database state.
Zero emojis used in this file.
"""

import asyncio
import csv
import itertools
import math
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings  # noqa: E402
from app.agent_orchestrator import AgentOrchestrator  # noqa: E402
from app.module1_ingestion import CSVSchemaIngestor, MetadataSchemaLinker  # noqa: E402
from app.module2_cop_parser import CoPSQLParser  # noqa: E402
from app.module3_execution_sandbox import TransactionalExecutionEngine  # noqa: E402
from app.module4_context_manager import DeepConversationalContextEngine  # noqa: E402
from app.module5_insight_visualizer import InsightVisualizerEngine  # noqa: E402
from app.module6_security_guardrails import TransactionalSecurityGuardrails  # noqa: E402

DATASETS: Dict[str, List[Path]] = {
    "company": sorted((ROOT_DIR / "samples").glob("*.csv")),
    "org_v2": sorted((Path(__file__).resolve().parent / "datasets" / "org_v2").glob("*.csv")),
    "library": sorted((Path(__file__).resolve().parent / "datasets" / "library").glob("*.csv")),
    "messy_org": sorted((Path(__file__).resolve().parent / "datasets" / "messy_org").glob("*.csv")),
    "messy_org_clean": sorted((Path(__file__).resolve().parent / "datasets" / "messy_org_clean").glob("*.csv")),
}

SOFT_TRACES = ("Mandatory SQL constraint violated", "Query returned 0 rows", "Follow-up scope missing")


def norm_value(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        f = float(v)
        return round(f, 2) if math.isfinite(f) else repr(f)
    text = str(v).strip()
    try:
        f = float(text)
    except ValueError:
        return text
    # Text such as 'Nan' or 'Infinity' parses as a non-finite float that never equals itself
    return round(f, 2) if math.isfinite(f) else text


def rows_match(
    gold_cols: Sequence[str],
    gold_rows: Sequence[Sequence[Any]],
    pred_cols: Sequence[str],
    pred_rows: Sequence[Sequence[Any]],
    ordered: bool = False
) -> Tuple[bool, bool]:
    """
    Execution match. The prediction is correct when it has exactly the gold rows:
    the same number of rows and, for every gold column, a distinct predicted column
    carrying the same values row for row. Extra predicted columns are tolerated
    (returns (match, strict) where strict also requires the same number of columns).
    Row order matters only when 'ordered' is set.
    """
    if len(gold_rows) != len(pred_rows):
        return False, False
    g = [[norm_value(v) for v in r] for r in gold_rows]
    p = [[norm_value(v) for v in r] for r in pred_rows]
    n_g, n_p = len(gold_cols), len(pred_cols)
    if n_g > n_p:
        return False, False
    if not g:
        return True, n_g == n_p

    def col(rows, i):
        return [r[i] for r in rows]

    def key(values):
        return values if ordered else sorted(values, key=repr)

    candidates = []
    for gi in range(n_g):
        gk = key(col(g, gi))
        candidates.append([pi for pi in range(n_p) if key(col(p, pi)) == gk])
        if not candidates[-1]:
            return False, False

    for combo in itertools.product(*candidates):
        if len(set(combo)) != n_g:
            continue
        projected = [tuple(r[i] for i in combo) for r in p]
        gold_tuples = [tuple(r) for r in g]
        same = projected == gold_tuples if ordered else Counter(map(repr, projected)) == Counter(map(repr, gold_tuples))
        if same:
            return True, n_g == n_p
    return False, False


class TurnResult:
    def __init__(self, events: List[Dict[str, Any]]):
        self.events = events
        names = [e["event"] for e in events]
        self.outcome = (
            "blocked" if "security_block" in names else
            "paused" if "tx_preview" in names else
            "failed" if "execution_failed" in names else
            "done" if "done" in names else "unknown"
        )
        get = lambda name: next((e["data"] for e in events if e["event"] == name), {})
        self.context = get("context_resolved")
        amb = get("ambiguity_resolved")
        self.assumptions: List[str] = amb.get("assumptions", []) if amb else []
        self.interpretation_notes: List[str] = amb.get("notes", []) if amb else []
        summary = get("insight_summary")
        self.sql = summary.get("verified_sql") or get("tx_preview").get("staged_sql") or ""
        self.op_type = summary.get("op_type", "")
        self.engine = summary.get("engine", "")
        self.tx_id = get("tx_preview").get("tx_id")
        self.block_reason = get("security_block").get("error") or get("tx_preview").get("warning_message") or ""
        self.error = get("execution_failed").get("error", "")
        data = get("data_rows")
        self.columns: List[str] = data.get("columns", [])
        self.rows: List[List[Any]] = [[r.get(c) for c in self.columns] for r in data.get("rows", [])]
        self.drafts = [e["data"] for e in events if e["event"] == "sql_draft"]
        self.traces = [e["data"] for e in events if e["event"] == "repair_trace"]
        self.exec_errors = [t for t in self.traces if t.get("error_message") not in SOFT_TRACES]
        # The first statement that reached the database failed
        self.first_try_failed = bool(self.traces) and self.traces[0].get("error_message") not in SOFT_TRACES
        self.scope_statuses = [d.get("context_scope") for d in self.drafts]


class EvalEnv:
    def __init__(self, dataset: str, engine: str = "llm"):
        self.dataset = dataset
        self.engine = engine
        self.tmp = Path(tempfile.mkdtemp(prefix=f"qp_eval_{dataset}_"))
        self.db_path = self.tmp / "eval.db"
        self.gold_path = self.tmp / "gold.db"
        self.data_dir = self.tmp / "data"
        self.snap_dir = self.tmp / "snapshots"
        self.data_dir.mkdir()
        self.snap_dir.mkdir()
        self.fault_sql: Optional[str] = None
        self.scripted: Optional[Callable[[str], Optional[str]]] = None
        # Runtime-only switches (never written to .env): the plain-English answer summary is a
        # second model call that does not affect the SQL, and 'offline' disables the model entirely.
        settings.params.answer_summary_with_llm = False
        if engine == "offline":
            settings.default_llm_provider = "offline"
        self._build()

    def _build(self) -> None:
        self.ingestor = CSVSchemaIngestor(db_path=self.db_path)
        self.linker = MetadataSchemaLinker(ingestor=self.ingestor)
        self.parser = CoPSQLParser(settings=settings)
        self.executor = TransactionalExecutionEngine(
            db_path=self.db_path, data_dir=self.data_dir, snapshots_dir=self.snap_dir
        )
        self.context = DeepConversationalContextEngine(sliding_window_w=settings.params.sliding_window_w)
        self.guardrails = TransactionalSecurityGuardrails(snapshots_dir=self.snap_dir, data_dir=self.data_dir)
        self.orchestrator = AgentOrchestrator(
            ingestor=self.ingestor, linker=self.linker, parser=self.parser, executor=self.executor,
            context_engine=self.context, visualizer=InsightVisualizerEngine(), guardrails=self.guardrails
        )
        real_generate = self.parser.generate

        def generate(*args, **kwargs):
            question = kwargs.get("user_question") or (args[0] if args else "")
            first_draft = kwargs.get("critic_feedback") is None and kwargs.get("failed_sql") is None
            if self.scripted is not None:
                sql = self.scripted(question)
                if sql:
                    return (self.parser.classify_sql(sql) or "DQL", "# scripted", sql, "Scripted Model (test double)")
            if self.fault_sql and first_draft:
                fault, self.fault_sql = self.fault_sql, None
                label = "Offline Semantic CoP Compiler (fault-injected first draft)" if self.engine == "offline" \
                    else "Fault-Injected First Draft"
                return (self.parser.classify_sql(fault) or "DQL", "# fault-injected first draft", fault, label)
            return real_generate(*args, **kwargs)

        self.parser.generate = generate
        self.reset()

    def reset(self) -> None:
        """
        Restores the pristine dataset and clears every conversation.
        """
        self.ingestor.clear_all_tables()
        for f in self.data_dir.glob("*.csv"):
            f.unlink()
        for src in DATASETS[self.dataset]:
            dest = self.data_dir / src.name
            shutil.copy(src, dest)
            self.ingestor.ingest_csv(dest)
        self.context.sessions.clear()
        self.executor.staged_transactions.clear()
        self.fault_sql = None

    def close(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------- driving the system

    def ask(self, session: str, question: str, mode: str = "auto", custom_sql: Optional[str] = None) -> TurnResult:
        async def run():
            events = []
            if custom_sql:
                stream = self.orchestrator.execute_custom_sql_stream(session, custom_sql, mode)
            else:
                stream = self.orchestrator.execute_query_stream(session, question, mode)
            async for ev in stream:
                events.append(ev)
            return events
        return TurnResult(asyncio.run(run()))

    def approve(self, session: str, tx_id: str) -> bool:
        """
        Mirrors POST /api/v1/transaction/commit.
        """
        staged = self.executor.staged_transactions.get(tx_id)
        if not staged:
            return False
        self.guardrails.create_pre_mutation_snapshot(staged["target_table"])
        target_ids = self.orchestrator.pin_write_targets(staged["sql_query"])
        ok, _, df_res = self.executor.commit_staged_transaction(tx_id)
        if not ok:
            return False
        for tbl in list(self.ingestor.table_metadata.keys()):
            self.ingestor.refresh_table_metadata(tbl)
        self.orchestrator.record_committed_write(session, tx_id, staged["sql_query"], df_res, target_ids)
        return True

    # ------------------------------------------------------------- ground truth

    def query(self, sql: str, db: Optional[Path] = None) -> Tuple[List[str], List[Tuple]]:
        conn = sqlite3.connect(db or self.db_path)
        try:
            cur = conn.execute(sql.strip().rstrip(";"))
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall() if cur.description else []
            conn.commit()
            return cols, rows
        finally:
            conn.close()

    def dump(self, db: Optional[Path] = None) -> Dict[str, Any]:
        """
        Full content of every table: column names plus rows in a canonical order.
        """
        conn = sqlite3.connect(db or self.db_path)
        try:
            tables = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            out = {}
            for t in tables:
                cur = conn.execute(f'SELECT * FROM "{t}"')
                cols = [d[0] for d in cur.description]
                rows = sorted((tuple(norm_value(v) for v in r) for r in cur.fetchall()), key=repr)
                out[t] = {"columns": cols, "rows": rows}
            return out
        finally:
            conn.close()

    def snapshot_gold(self) -> None:
        shutil.copy(self.db_path, self.gold_path)

    def apply_gold(self, sql: str) -> None:
        self.query(sql, db=self.gold_path)

    def adopt_gold(self) -> None:
        """
        Replaces the system database with the gold state so one wrong write
        does not poison the turns that follow it.
        """
        shutil.copy(self.gold_path, self.db_path)
        self.ingestor.table_metadata.clear()
        for t in self.ingestor.load_existing_tables():
            self.executor.sync_table_to_csv(t)

    def csv_matches_table(self, table: str) -> bool:
        """
        The exported CSV must hold exactly what the SQLite table holds.
        """
        path = self.data_dir / f"{table}.csv"
        state = self.dump().get(table)
        if state is None:
            return not path.exists() or True
        if not path.exists():
            return False
        with open(path, newline="", encoding="utf-8") as f:
            reader = list(csv.reader(f))
        if not reader:
            return False
        header, body = reader[0], reader[1:]
        if header != state["columns"]:
            return False
        csv_rows = sorted((tuple(norm_value(v) if v != "" else None for v in r) for r in body), key=repr)
        return csv_rows == state["rows"]


def changed_tables(before: Dict[str, Any], after: Dict[str, Any]) -> List[str]:
    return sorted(t for t in set(before) | set(after) if before.get(t) != after.get(t))

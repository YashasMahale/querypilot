"""
FastAPI REST & SSE Gateway for QueryPilot.
Implements the complete API specification formalized in Table 1:
- POST /api/v1/csv/upload
- POST /api/v1/query (SSE Streaming)
- POST /api/v1/transaction/commit
- POST /api/v1/transaction/rollback
- GET  /api/v1/session/{id}/context
- GET  /api/v1/csv/export/{table}
- GET  /api/v1/tables
Zero emojis used throughout this file.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .config import settings
from .module1_ingestion import CSVSchemaIngestor, MetadataSchemaLinker
from .module2_cop_parser import CoPSQLParser
from .module3_execution_sandbox import TransactionalExecutionEngine
from .module4_context_manager import DeepConversationalContextEngine
from .module5_insight_visualizer import InsightVisualizerEngine
from .module6_security_guardrails import TransactionalSecurityGuardrails
from .agent_orchestrator import AgentOrchestrator


def _decode_text(raw: bytes) -> str:
    """SQLite text that is not valid UTF-8 (common in imported data) must not break a query."""
    return raw.decode("utf-8", errors="replace")

# Initialize Core Services
ingestor = CSVSchemaIngestor(db_path=settings.sqlite_db_path)
linker = MetadataSchemaLinker(
    ingestor=ingestor,
    gamma=settings.params.conversational_boost_gamma,
    top_k=settings.params.top_k_candidate_tables
)
cop_parser = CoPSQLParser(settings=settings)
executor = TransactionalExecutionEngine(
    db_path=settings.sqlite_db_path,
    data_dir=settings.data_dir,
    snapshots_dir=settings.snapshots_dir,
    max_retries=settings.params.max_self_correction_retries_k
)
context_engine = DeepConversationalContextEngine(sliding_window_w=settings.params.sliding_window_w)
visualizer = InsightVisualizerEngine()
guardrails = TransactionalSecurityGuardrails(
    snapshots_dir=settings.snapshots_dir,
    data_dir=settings.data_dir
)

orchestrator = AgentOrchestrator(
    ingestor=ingestor,
    linker=linker,
    parser=cop_parser,
    executor=executor,
    context_engine=context_engine,
    visualizer=visualizer,
    guardrails=guardrails
)

# Re-mount tables that already live in the SQLite file so a restart does not hide them
_restored = ingestor.load_existing_tables()
if _restored:
    print(f"[QueryPilot] Restored {len(_restored)} table(s) from {settings.sqlite_db_path.name}: {', '.join(_restored)}")

app = FastAPI(
    title="QueryPilot Backend API",
    description="Agentic Natural Language-to-SQL System for CSV Relational Querying, Self-Correction, and Insight Visualisation",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request / Response Schemas
class QueryRequest(BaseModel):
    session_id: str = Field(..., description="Unique dialogue session identifier")
    db_id: Optional[str] = Field(default="default", description="Database identifier")
    nl_query: str = Field(..., description="Natural language user request")
    execution_mode: Optional[str] = Field(default="auto", description="'auto' or 'confirm_all'")
    custom_sql: Optional[str] = Field(default=None, description="Optional user-edited SQL")

class CommitRequest(BaseModel):
    session_id: str
    tx_id: str
    user_approved: bool = True

class RollbackRequest(BaseModel):
    session_id: str
    tx_id: str

@app.post("/api/v1/csv/upload")
async def upload_csv_files(
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = Query(default="default_session")
):
    """
    Ingests uploaded CSV files via Pandas, infers schema & data types,
    and mounts tables in Read-Write SQLite.
    """
    ingested_tables = []
    for upload in files:
        # Keep only the base name so a crafted filename cannot write outside data/
        safe_name = Path(upload.filename or "upload.csv").name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in (".csv", ".json", ".jsonl", ".ndjson"):
            raise HTTPException(status_code=400, detail=f"'{safe_name}' is not a CSV, JSON or JSON Lines file.")
        file_path = settings.data_dir / safe_name
        content = await upload.read()
        with open(file_path, "wb") as f:
            f.write(content)

        if suffix == ".csv":
            ingested_tables.append(ingestor.ingest_csv(file_path))
        else:
            # One JSON file can produce several linked tables (nested lists become child tables)
            try:
                ingested_tables.extend(ingestor.ingest_json(file_path))
            except ValueError as e:
                raise HTTPException(status_code=400, detail=f"'{safe_name}': {e}")

    return {
        "status": "success",
        "session_id": session_id,
        "db_id": "sqlite_main",
        "tables": ingested_tables,
        "detected_joins": ingestor.inferred_joins
    }

@app.post("/api/v1/query")
async def execute_query(req: QueryRequest):
    """
    Primary conversational endpoint for both Read (SELECT) and Write
    (INSERT/UPDATE/DELETE/DDL) operations. Returns an SSE stream.
    """
    async def sse_event_generator():
        if req.custom_sql and req.custom_sql.strip():
            async for step in orchestrator.execute_custom_sql_stream(
                session_id=req.session_id,
                custom_sql=req.custom_sql,
                user_execution_mode=req.execution_mode or "auto"
            ):
                event_name = step["event"]
                data_json = json.dumps(step["data"])
                yield f"event: {event_name}\ndata: {data_json}\n\n"
        else:
            async for step in orchestrator.execute_query_stream(
                session_id=req.session_id,
                raw_query=req.nl_query,
                user_execution_mode=req.execution_mode or "auto"
            ):
                event_name = step["event"]
                data_json = json.dumps(step["data"])
                yield f"event: {event_name}\ndata: {data_json}\n\n"

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

class CustomSQLRequest(BaseModel):
    session_id: Optional[str] = Field(default="default_session", description="Dialogue session identifier")
    sql: str = Field(..., description="User-written or edited SQL statement")
    execution_mode: Optional[str] = Field(default="auto", description="'auto' or 'confirm_all'")

@app.post("/api/v1/sql/execute")
async def execute_custom_sql(req: CustomSQLRequest):
    """
    Executes a user-written or modified SQL query directly through the transactional
    savepoint sandbox, security AST gates, CSV sync, and visualization engine.
    Returns an SSE stream.
    """
    async def sse_event_generator():
        async for step in orchestrator.execute_custom_sql_stream(
            session_id=req.session_id or "default_session",
            custom_sql=req.sql,
            user_execution_mode=req.execution_mode or "auto"
        ):
            event_name = step["event"]
            data_json = json.dumps(step["data"])
            yield f"event: {event_name}\ndata: {data_json}\n\n"

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

@app.post("/api/v1/transaction/commit")
async def commit_transaction(req: CommitRequest):
    """
    Commits a staged write transaction in SQLite and synchronizes
    the modified table back to its underlying CSV file.
    """
    staged = executor.staged_transactions.get(req.tx_id)
    write_target_ids = None
    if staged:
        guardrails.create_pre_mutation_snapshot(staged["target_table"])
        write_target_ids = orchestrator.pin_write_targets(staged["sql_query"])
    success, msg, df_res = executor.commit_staged_transaction(req.tx_id)
    if not success:
        raise HTTPException(status_code=400, detail=msg)

    # Refresh metadata for mounted tables
    for tbl in list(ingestor.table_metadata.keys()):
        ingestor.refresh_table_metadata(tbl)

    # An approved write is part of the conversation: later turns can refer to the rows it changed
    if staged:
        orchestrator.record_committed_write(req.session_id, req.tx_id, staged["sql_query"], df_res, write_target_ids)

    affected = len(df_res) if df_res is not None else 0
    return {
        "status": "committed",
        "tx_id": req.tx_id,
        "message": msg,
        "affected_rows": affected,
        "csv_synced": True,
        "updated_rows_preview": df_res.to_dict(orient="records") if df_res is not None else []
    }

@app.post("/api/v1/transaction/rollback")
async def rollback_transaction(req: RollbackRequest):
    """
    Rolls back a staged or recently executed write operation.
    """
    success, msg = executor.rollback_staged_transaction(req.tx_id)
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    orchestrator.discard_pending_write(req.tx_id)

    return {
        "status": "rolled_back",
        "tx_id": req.tx_id,
        "message": msg,
        "restored_savepoint": True
    }

@app.get("/api/v1/session/{session_id}/context")
async def get_session_context(session_id: str):
    """
    Returns the dialogue history the LLM sees for follow-up questions in this session.
    """
    summary = context_engine.get_session_summary(session_id)
    summary["context_window"] = f"last {context_engine.w} turns"
    summary["mode"] = "conversational_schema_linked"
    if not summary.get("active_tables"):
        summary["active_tables"] = list(ingestor.table_metadata.keys())
    return summary

@app.get("/api/v1/csv/export/{table_name}")
async def export_csv(table_name: str, session_id: Optional[str] = Query(default=None)):
    """
    Exports the live, post-mutation SQLite table back to the user as a clean CSV file.
    """
    locked = ingestor.column_locks.locked_columns(table_name)
    if locked and table_name in ingestor.table_metadata:
        # Private columns never leave the system: export only the unlocked ones
        import sqlite3
        import pandas as pd
        keep = [c for c in ingestor.table_metadata[table_name]["columns"] if not ingestor.column_locks.is_locked(table_name, c)]
        cols = ", ".join('"' + c.replace('"', '""') + '"' for c in keep)
        with sqlite3.connect(settings.sqlite_db_path) as conn:
            conn.text_factory = _decode_text
            df = pd.read_sql_query(f'SELECT {cols} FROM "{table_name}"', conn)
        return Response(
            content=df.to_csv(index=False),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{table_name}_exported.csv"',
                     "X-Locked-Columns-Omitted": ",".join(locked)}
        )

    csv_path = settings.data_dir / f"{table_name}.csv"
    if not csv_path.exists():
        # Export from SQLite if file does not exist directly
        exported = executor.sync_table_to_csv(table_name)
        if not exported or not exported.exists():
            raise HTTPException(status_code=404, detail=f"Table or CSV file '{table_name}' not found.")
        csv_path = exported

    return FileResponse(
        path=csv_path,
        media_type="text/csv",
        filename=f"{table_name}_exported.csv"
    )

@app.get("/api/v1/tables")
async def get_all_tables():
    """
    Lists all active relational tables, column definitions, and inferred foreign keys.
    """
    return {
        "tables": ingestor.get_all_tables(),
        "inferred_joins": ingestor.inferred_joins,
        "audit_trail": guardrails.get_audit_trail()[-20:]
    }

class LLMUpdateRequest(BaseModel):
    provider: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_model: Optional[str] = None
    groq_api_key: Optional[str] = None
    groq_model: Optional[str] = None
    ollama_base_url: Optional[str] = None
    ollama_model: Optional[str] = None

class LLMTestRequest(BaseModel):
    provider: str
    api_key: Optional[str] = None
    model: Optional[str] = None
    ollama_url: Optional[str] = None

@app.get("/api/v1/settings/llm")
async def get_llm_settings():
    """
    Retrieves current active LLM configuration and connection readiness.
    """
    has_gemini = bool(settings.gemini_api_key)
    has_openai = bool(settings.openai_api_key)
    
    # Check if local ollama is reachable
    ollama_available = False
    try:
        import urllib.request
        req = urllib.request.Request(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
        with urllib.request.urlopen(req, timeout=2) as r:
            if r.status == 200:
                ollama_available = True
    except Exception:
        pass

    return {
        "provider": settings.default_llm_provider,
        "has_gemini_key": has_gemini,
        "gemini_model": settings.gemini_model,
        "has_openai_key": has_openai,
        "openai_model": settings.openai_model,
        "has_groq_key": bool(settings.groq_api_key),
        "groq_model": settings.groq_model,
        "ollama_base_url": settings.ollama_base_url,
        "ollama_model": settings.ollama_model,
        "ollama_available": ollama_available
    }

@app.post("/api/v1/settings/llm")
async def update_llm_settings(req: LLMUpdateRequest):
    """
    Updates active LLM provider and API credentials, persisting them into .env.
    """
    updates = req.model_dump(exclude_unset=True)
    settings.update_llm_settings(updates, persist=True)
    return {
        "status": "success",
        "message": "LLM configuration updated successfully",
        "provider": settings.default_llm_provider
    }

@app.post("/api/v1/settings/llm/test")
async def test_llm_connection(req: LLMTestRequest):
    """
    Tests live connection to the specified LLM provider.
    """
    import time
    start_t = time.time()
    prov = req.provider.lower()

    if prov == "gemini":
        key = req.api_key or settings.gemini_api_key
        if not key:
            raise HTTPException(status_code=400, detail="Gemini API Key is missing. Please provide a key.")
        model = req.model or settings.gemini_model or "gemini-2.0-flash"
        try:
            import urllib.request
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            payload = {
                "contents": [{"parts": [{"text": "Reply with pure JSON: {\"status\": \"ok\"}"}]}],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"}
            }
            req_obj = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": key})
            with urllib.request.urlopen(req_obj, timeout=10) as resp:
                elapsed = round((time.time() - start_t) * 1000)
                return {"status": "ok", "provider": "gemini", "model": model, "latency_ms": elapsed, "message": f"Successfully connected to Google Gemini ({model}) in {elapsed}ms!"}
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Gemini connection failed: {str(e)}")

    elif prov == "openai":
        key = req.api_key or settings.openai_api_key
        if not key:
            raise HTTPException(status_code=400, detail="OpenAI API Key is missing. Please provide a key.")
        model = req.model or settings.openai_model or "gpt-4o-mini"
        try:
            import urllib.request
            url = "https://api.openai.com/v1/chat/completions"
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with pure JSON: {\"status\": \"ok\"}"}],
                "temperature": 0.0,
                "response_format": {"type": "json_object"}
            }
            req_obj = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req_obj, timeout=10) as resp:
                elapsed = round((time.time() - start_t) * 1000)
                return {"status": "ok", "provider": "openai", "model": model, "latency_ms": elapsed, "message": f"Successfully connected to OpenAI ({model}) in {elapsed}ms!"}
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"OpenAI connection failed: {str(e)}")

    elif prov == "ollama":
        base_url = (req.ollama_url or settings.ollama_base_url).rstrip("/")
        model = req.model or settings.ollama_model or "qwen3:4b"
        try:
            import urllib.request
            req_obj = urllib.request.Request(f"{base_url}/api/tags")
            with urllib.request.urlopen(req_obj, timeout=4) as resp:
                data = json.loads(resp.read().decode())
                models = [m["name"] for m in data.get("models", [])]
                elapsed = round((time.time() - start_t) * 1000)
                if model not in models and f"{model}:latest" not in models:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Ollama is running but model '{model}' is not installed. Run: ollama pull {model}. Installed: {', '.join(models) or 'none'}"
                    )
                return {
                    "status": "ok",
                    "provider": "ollama",
                    "available_models": models,
                    "target_model": model,
                    "latency_ms": elapsed,
                    "message": f"Connected to Ollama! Available models: {', '.join(models) if models else 'None'}"
                }
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Ollama connection failed: {str(e)}")

    else:
        return {"status": "ok", "provider": "deterministic", "message": "Offline Semantic CoP Engine is active and ready."}

class ColumnLockRequest(BaseModel):
    table: str = Field(..., description="Mounted table name")
    column: str = Field(..., description="Column to lock or unlock")
    locked: bool = Field(..., description="True locks the column, False unlocks it")

@app.get("/api/v1/columns/locks")
async def get_column_locks():
    """
    Lists every locked (private) column per table.
    """
    return {"locks": ingestor.column_locks.all_locks()}

@app.post("/api/v1/columns/lock")
async def set_column_lock(req: ColumnLockRequest):
    """
    Locks or unlocks one column. A locked column's values are hidden from the model and any
    question or SQL statement that needs it is refused with an error.
    """
    meta = ingestor.table_metadata.get(req.table)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Table '{req.table}' is not mounted.")
    if req.column not in meta.get("columns", []):
        raise HTTPException(status_code=404, detail=f"Column '{req.column}' does not exist in '{req.table}'.")
    ingestor.column_locks.set_lock(req.table, req.column, req.locked)
    guardrails._log_event("COLUMN_LOCK_CHANGED", f"{req.table}.{req.column}", "LOCKED" if req.locked else "UNLOCKED")
    return {"status": "success", "table": req.table, "column": req.column, "locked": req.locked,
            "locks": ingestor.column_locks.all_locks()}

@app.post("/api/v1/tables/clear")
async def clear_tables():
    """
    Clears all mounted tables and resets database to 0 tables.
    """
    ingestor.clear_all_tables()
    # Delete uploaded CSV files in data/
    for pattern in ("*.csv", "*.json", "*.jsonl", "*.ndjson"):
        for data_file in settings.data_dir.glob(pattern):
            try:
                data_file.unlink()
            except Exception:
                pass
    return {"status": "success", "message": "All database tables cleared. Database is empty."}

@app.post("/api/v1/samples/load")
async def load_sample_datasets():
    """
    Loads standard enterprise demo datasets from samples/ on user request.
    """
    loaded = []
    if settings.samples_dir.exists():
        for sample_csv in sorted(settings.samples_dir.glob("*.csv")):
            try:
                dest = settings.data_dir / sample_csv.name
                dest.write_bytes(sample_csv.read_bytes())
                meta = ingestor.ingest_csv(dest)
                loaded.append(meta["table_name"])
            except Exception as e:
                pass
        for sample_json in sorted(settings.samples_dir.glob("*.json")):
            try:
                dest = settings.data_dir / sample_json.name
                dest.write_bytes(sample_json.read_bytes())
                loaded.extend(m["table_name"] for m in ingestor.ingest_json(dest))
            except Exception:
                pass
    return {"status": "success", "loaded_tables": loaded}

@app.get("/api/v1/tables/preview")
async def get_tables_preview(limit: int = 15):
    """
    Returns all mounted tables along with their top rows directly from SQLite.
    """
    import sqlite3
    previews = []
    if settings.sqlite_db_path.exists():
        with sqlite3.connect(settings.sqlite_db_path) as conn:
            conn.text_factory = _decode_text
            cursor = conn.cursor()
            for tbl, meta in ingestor.table_metadata.items():
                try:
                    cursor.execute(f'SELECT * FROM "{tbl}" LIMIT {limit};')
                    col_names = [desc[0] for desc in cursor.description] if cursor.description else []
                    rows = cursor.fetchall()
                    locked = [c for c in col_names if ingestor.column_locks.is_locked(tbl, c)]
                    dict_rows = [
                        {c: ("[locked]" if c in locked else v) for c, v in zip(col_names, row)}
                        for row in rows
                    ]
                    previews.append({
                        "locked_columns": locked,
                        "source_format": meta.get("source_format") or (
                            "JSON" if str(meta.get("original_file", "")).lower().endswith((".json", ".jsonl", ".ndjson")) else "CSV"),
                        "foreign_keys": meta.get("foreign_keys", []),
                        "table_name": tbl,
                        "row_count": meta.get("row_count", len(dict_rows)),
                        "columns": meta.get("columns", col_names),
                        "column_types": meta.get("column_types", {}),
                        "top_rows": dict_rows
                    })
                except Exception:
                    pass
    return {"status": "success", "tables": previews}

# Single-Page Application Client Webpage
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = Path(__file__).resolve().parent.parent.parent / "frontend" / "index.html"
    if index_file.exists():
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>QueryPilot API Running</h1><p>Frontend file not found.</p>")

@app.get("/tables", response_class=HTMLResponse)
async def serve_tables_view():
    """
    Dedicated page showing exclusively mounted tables and top sample rows.
    """
    tables_file = Path(__file__).resolve().parent.parent.parent / "frontend" / "tables_view.html"
    if tables_file.exists():
        with open(tables_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Tables View</h1><p>frontend/tables_view.html not found.</p>")

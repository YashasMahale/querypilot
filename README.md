# QueryPilot

QueryPilot is an Agentic Generative AI System for Conversational Natural Language-to-SQL Generation, Autonomous Self-Correction, and Insight Visualisation over CSV tabular datasets.

Based on Phase 3: Design, Methodology & Implementation.

## Key Features

1. Direct CSV-to-SQLite Mounting (Zero RAG):
   Pandas parses, normalizes snake_case headers, infers SQL types, and mounts tables directly into SQLite 3. Writes (INSERT, UPDATE, DELETE) automatically synchronize back to the underlying CSV file on disk.

2. Chain-of-Programs (CoP) Semantic Parser:
   Classifies queries into DQL, DML_SAFE, DML_BULK, and DDL. Formulates an inspectable procedural Pandas plan before compiling exact SQLite statements with RETURNING * clauses.

3. Transactional Execution Engine & ACID Sandbox:
   All queries execute within SQLite savepoints (SAVEPOINT sp_querypilot_k). If errors occur, the transaction rolls back cleanly, and an autonomous Critic Agent repairs syntax and schema typos up to 3 retries.

4. Deep Multi-Turn Conversational Memory:
   The last 3 turns of each session (question, SQL and a result digest) are passed to the LLM, so follow-ups like 'now only those in Finance' build on the previous query.

5. Automated Insight Synthesis & Plotly Visualizations:
   Automatically detects result shapes and renders optimal Plotly.js charts (Bar, Line, Scatter, Donut/Pie, Box, KPI card) alongside plain-English summaries.

6. 3-Layer Transactional Security Guardrails:
   - Shield 1: Polymorphic Prompt Assembling (PPA) with randomized boundary tags.
   - Shield 2: SQLGlot AST Scope Gatekeeper (blocks multi-statement queries and unscoped mass deletions).
   - Shield 3: SQLite savepoints and pre-mutation CSV backup snapshots.

## Quick Start

### 1. Prerequisites
- Python 3.11+
- Virtual environment (optional but recommended)

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch QueryPilot
Run either:
```bash
python main.py
```
or
```bash
./run.sh
```

Open your browser at:
- Web Dashboard: http://localhost:8000
- OpenAPI Docs:  http://localhost:8000/docs

### 4. Configure the LLM
Copy `.env.example` to `.env` and pick a provider (`gemini`, `openai`, `ollama`, or `auto`).
Real environment variables take precedence over `.env`.

For local Ollama:
- `OLLAMA_THINK=false` (default). Thinking mode on qwen3 takes minutes per query on laptop hardware and used to time out, which silently dropped every query to the offline regex compiler.
- `OLLAMA_NUM_CTX=8192` keeps the full schema prompt inside the model's context window.
- `LLM_TIMEOUT_SEC=180` is the per-call timeout.

The engine badge on each answer shows which engine produced the SQL. If it says
"Offline Semantic CoP Compiler (LLM unavailable: ...)", the LLM call failed and the reason is shown.

### 5. Run Test Suite
```bash
python tests/test_all.py
python -m unittest tests.test_context   # conversational context engine (no LLM needed)
```

### 6. Run Quantitative Benchmark Suite
Ground-truth evaluation of the four metrics over three datasets, on temporary copies of the data:
```bash
python tests/eval/run_eval.py --engine llm       # configured LLM
python tests/eval/run_eval.py --engine offline   # deterministic compiler, no model
```
Results are written to `tests/eval/results/`.

Conversation memory is a long window: each session keeps the last `CONTEXT_WINDOW_TURNS` turns (default 100), and any of them can be referred back to. The newest `HISTORY_VERBATIM_TURNS` (default 6) are given to the model in full; older turns are given as compact question + SQL summaries, trimmed oldest-first to `HISTORY_TOKEN_BUDGET` tokens (default 8000). The model context (`OLLAMA_NUM_CTX`) is 32,768 tokens.

## Directory Structure

```
querypilot/
├── backend/
│   ├── app/
│   │   ├── config.py                  # Hyperparameters and settings
│   │   ├── module1_ingestion.py        # CSV Ingestion & Schema Linker
│   │   ├── module2_cop_parser.py       # CoP Parser & SQL Compiler
│   │   ├── module3_execution_sandbox.py# ACID Savepoint & Critic Repair
│   │   ├── module4_context_manager.py  # Deep Conversational Context (DST)
│   │   ├── module5_insight_visualizer.py# Plotly Charts & Insights
│   │   ├── module6_security_guardrails.py# PPA Shield & AST Gatekeeper
│   │   ├── llm_client.py               # Gemini / OpenAI / Ollama client
│   │   ├── agent_orchestrator.py       # LangGraph-style agent loop
│   │   ├── api.py                      # FastAPI REST & SSE endpoints
│   │   └── benchmark_runner.py         # Evaluation testbed runner
│   └── main.py                         # Backend runner
├── data/                               # Sample enterprise CSV files
│   ├── employees.csv
│   ├── departments.csv
│   ├── products.csv
│   └── sales.csv
├── frontend/
│   └── index.html                      # 3-Panel Single-Page Web Dashboard
├── snapshots/                          # Pre-mutation CSV snapshots
├── tests/
│   └── test_all.py                     # Integration & Unit test suite
├── SYSTEM_DESIGN.md                    # Full Publication-Grade System Design Specification
├── requirements.txt                    # Project dependencies
├── run.sh                              # Execution shell script
└── main.py                             # Root system launcher
```

## Author
- Yashas Dinesh Mahale (1MS23CI136)
Department of Computer Science and Engineering (AI & ML)
M. S. Ramaiah Institute of Technology, Bengaluru

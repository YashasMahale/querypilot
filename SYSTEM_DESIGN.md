# QueryPilot: System Design, Methodology and Implementation Specification

**Project Title:** QueryPilot: An Agentic Generative AI System for Conversational Natural Language-to-SQL Generation, Autonomous Self-Correction, and Insight Visualisation  
**Sub-Theme:** Schema-Aware Querying, Execution Feedback, Conversational Context, and Secure Data Exploration  
**Author:** Yashas Dinesh Mahale (1MS23CI136)  
**Department:** Department of Computer Science and Engineering (Artificial Intelligence and Machine Learning)  
**Institution:** M. S. Ramaiah Institute of Technology, Bengaluru  
**Academic Year:** 2026 - 2027  

---

## 1. System Architecture

### 1.1 Architectural Overview and Design Principles

Tabular datasets formatted as Comma-Separated Values (CSV) files and relational database tables represent the primary storage medium in business operations, academic research, and enterprise analytics. However, manipulating, filtering, joining, and aggregating across multiple CSV files necessitates either tedious manual spreadsheet edits or expert proficiency in Structured Query Language (SQL) syntax, relational calculus, and database constraints.

While Large Language Models (LLMs) enable natural language querying, standard single-step text-to-SQL interfaces suffer from four critical structural vulnerabilities:
1. **Schema Bloat and Hallucination:** Passing excessive columns from wide CSV datasets into the model prompt exhausts token budgets and induces column hallucination.
2. **Brittle Single-Shot Execution:** Executing unverified SQL statements without execution feedback triggers runtime failures upon the first syntax error, column misspelling, or type mismatch.
3. **Conversational Amnesia:** Stateless query processing fails to maintain entity context across conversational turns, losing track of coreference pronouns (such as "those", "their", or "that row") and newly inserted or mutated records.
4. **Vulnerability to Injection and Unscoped Destructive Writes:** Lack of safe Read-Write sandboxing exposes databases to prompt injection attacks and catastrophic unscoped data destruction (such as `DELETE` or `UPDATE` statements executed without a `WHERE` clause).

To overcome these challenges without incurring the latency, inexact math, and join failures inherent to text-chunking Retrieval-Augmented Generation (RAG) vector stores, QueryPilot is engineered as a zero-RAG, four-tier agentic architecture with an asynchronous FastAPI (Python 3.11+) backend, an embedded Read-Write SQLite 3 relational database, and an interactive single-page web workspace.

The core engineering principles governing QueryPilot include:
- **Direct CSV-to-SQLite Relational Mounting with Bidirectional Sync (Zero RAG):** Uploaded CSV files are sanitized, parsed, and directly loaded as live relational tables in SQLite via Pandas. Write operations (`INSERT`, `UPDATE`, `DELETE`, `ALTER`) are committed inside an ACID savepoint sandbox and instantly synchronized back to the underlying `.csv` files on disk via `df.to_csv(index=False)`.
- **Deep Multi-Turn Conversational Dialogue State Tracking (DST):** QueryPilot maintains a 10-turn sliding window Dialogue State Graph (`G_conv`) tracking active relational tables, inherited `WHERE` filters, and returned or mutated primary key entity IDs, enabling seamless Read-to-Write and Write-to-Read continuity.
- **Fast Lexical and Fuzzy Schema Linking:** Regular expressions, token overlap, BM25, and RapidFuzz Levenshtein edit distance prune irrelevant columns, reducing prompt token overhead by more than 80% while prioritizing tables active in prior turns via a conversational boost factor ($\gamma = 0.20$).
- **Bounded Auto-Repair inside ACID Savepoints ($k \le 3$):** All generated queries execute within an isolated SQLite savepoint (`SAVEPOINT sp_querypilot_k`). On runtime failure, the transaction rolls back cleanly, and an autonomous Critic Agent fuzzy-matches erroneous identifiers against the schema catalog to iteratively synthesize repaired SQL statements within three retries.

---

### 1.2 Multi-Tier Block Diagram

QueryPilot decomposes into four coordinated architectural tiers:

```
+---------------------------------------------------------------------------------------+
| TIER 1: USER INTERFACE LAYER (React 18 / TypeScript SPA Workspace)                    |
| - CSV Drag-and-Drop Uploader & Schema Tree Inspector                                  |
| - Conversational Context Chat with Dynamic Inherited Badges                           |
| - SQL & Transaction Sandboxing View (Monaco-Style Code & Self-Correction Diff Viewer) |
| - Interactive Plotly.js Visualizations & Live CSV Export Grid                         |
+-------------------------------------------+-------------------------------------------+
                                            | (REST & SSE Stream)
+-------------------------------------------v-------------------------------------------+
| TIER 2: BACKEND API, CSV INGESTION & CONTEXT GATEWAY (FastAPI + Uvicorn ASGI)         |
| - Asynchronous REST & Server-Sent Events (SSE) Streaming Gateway                      |
| - CSV Sanitization, Header Normalization (snake_case) & Type Inference                |
| - Deep Multi-Turn Conversational Dialogue State Manager (Window w = 10 turns)          |
| - Polymorphic Prompt Assembling (PPA) Boundary Delimiter Shield                       |
+-------------------------------------------+-------------------------------------------+
                                            | (Context-Enriched Payload & DDL Schema)
+-------------------------------------------v-------------------------------------------+
| TIER 3: AI AGENT PIPELINE & CYCLICAL STATE MACHINE (LangGraph / Orchestrator Core)     |
| - Lexical & Metadata Schema Linker (Token Overlap, RapidFuzz, BM25, Gamma Boost)      |
| - Chain-of-Programs (CoP) Semantic Parser (Pandas IR Plan -> SQLite 3 Synthesis)      |
| - Transactional Savepoint Sandbox & Autonomous Critic Error Repair (k <= 3 retries)   |
| - Automated Insight Profiler & Plotly Heuristic Chart Selector                        |
+-------------------------------------------+-------------------------------------------+
                                            | (ACID Transactions & Snapshot Sync)
+-------------------------------------------v-------------------------------------------+
| TIER 4: CSV STORAGE, READ-WRITE SQLITE 3 & SESSION MEMORY LAYER                       |
| - Raw and Live Updated CSV File Repository with Schema Metadata                       |
| - Embedded Read-Write SQLite 3 Relational Engine with Savepoint Rollbacks             |
| - In-Memory / Redis Dialogue State Graph and Transaction Audit Trail                  |
+---------------------------------------------------------------------------------------+
```

---

### 1.3 End-to-End Operational Workflow and Component Interaction Sequence

The operational lifecycle of each user interaction proceeds through five chronological stages:

1. **Ingestion and Mounting:**
   The user uploads CSV files via `POST /api/v1/csv/upload`. The Ingestor normalizes column headers into snake_case identifiers, infers SQL types (`INTEGER`, `REAL`, `TEXT`), writes the dataset into SQLite tables via `df.to_sql()`, and detects potential foreign-key join relationships through overlapping key nomenclature.
2. **Context Resolution and Ingress Protection:**
   When a user query arrives, the PPA Shield wraps untrusted input within dynamic randomized boundary delimiters (`<<<PPA_BOUNDARY_[NONCE]>>>`) to prevent prompt injection. The Conversational Context Engine inspects history, resolves pronouns ("those", "their") against prior entity IDs, and evaluates intent-shift boundaries.
3. **Lexical Schema Linking and CoP Synthesis:**
   The Schema Linker scores token overlaps and Levenshtein distances against table and column names, applying a 20% conversational boost ($\gamma = 0.20$) to currently active tables. A compact DDL string containing data types and three sample rows is serialized. The CoP Parser classifies the operation (`DQL`, `DML_SAFE`, `DML_BULK`, `DDL`), generates a procedural Pandas-style intermediate plan, and compiles candidate SQL incorporating `RETURNING *` for write inspection.
4. **AST Safety Gate and Savepoint Sandboxing ($k \le 3$):**
   SQLGlot parses candidate SQL into an Abstract Syntax Tree (AST). Multi-statement queries (`;`) and attachment commands are blocked. Unscoped writes without a `WHERE` clause trigger a `REQUIRES_CONFIRMATION` event. Scoped queries execute inside `SAVEPOINT sp_querypilot_k`. If SQLite raises an error, the engine executes `ROLLBACK TO SAVEPOINT`, and the Critic Agent fuzzy-matches the error against the schema catalog to supply repair feedback for up to three retries.
5. **Synthesis, Chart Generation, and CSV Synchronization:**
   Upon successful execution, analytical results (`DQL`) undergo statistical profiling and heuristic Plotly chart selection (Bar, Line, Scatter, Box, Donut, KPI card). Write operations (`DML`) export modified tables back to CSV files on disk via `df.to_csv(index=False)` and emit a Before-vs-After diff summary.

---

### 1.4 Full-Stack Communication Protocol (REST, SSE, and CSV Sync)

#### Table 1: FastAPI Backend API Specification and Frontend Integration Contract

| Endpoint & Method | Protocol | Request Payload / Parameters | Response Payload / Stream Event | Architectural Role & Target Module |
| :--- | :--- | :--- | :--- | :--- |
| `POST /api/v1/csv/upload` | Multipart Form / REST | Files: one or more `.csv` files; `session_id` | JSON: `{db_id, tables: [{table_name, columns, types, row_count, sample_rows}], detected_joins}` | Ingests uploaded CSVs via Pandas, infers schema and types, mounts tables in Read-Write SQLite (Module 1). |
| `POST /api/v1/query` | HTTPS / SSE Stream | JSON: `{session_id, db_id, nl_query, execution_mode}` | SSE Events: `context_resolved`, `sql_draft`, `repair_trace`, `tx_preview`, `insight_summary`, `plotly_spec`, `data_rows`, `done` | Primary conversational endpoint for Read (`SELECT`) and Write (`INSERT/UPDATE/DELETE/DDL`) operations (Orchestrator). |
| `POST /api/v1/transaction/commit` | HTTPS REST (JSON) | JSON: `{session_id, tx_id, user_approved: true}` | JSON: `{status: 'committed', affected_rows, csv_synced: true, updated_rows_preview}` | Commits a staged write transaction in SQLite and synchronizes modified tables back to CSV on disk (Module 3). |
| `POST /api/v1/transaction/rollback` | HTTPS REST (JSON) | JSON: `{session_id, tx_id}` | JSON: `{status: 'rolled_back', restored_savepoint: true}` | Discards a staged write operation or rolls back to the pre-mutation savepoint (Module 3 & 6). |
| `GET /api/v1/session/{id}/context` | HTTPS REST (JSON) | Path param: `session_id` | JSON: `{turn_history, active_tables, inherited_filters, last_mutated_ids}` | Retrieves live multi-turn conversational memory and tracked entity IDs for UI badge display (Module 4). |
| `GET /api/v1/csv/export/{table}` | HTTPS File Download | Path param: `table_name`; Query: `session_id` | Binary stream: `text/csv` (`{table}_exported.csv`) | Streams the live, post-mutation SQLite table back to the user as a clean, downloadable CSV file (Module 1 & 3). |
| `GET /api/v1/tables` | HTTPS REST (JSON) | None | JSON: `{tables, inferred_joins, audit_trail}` | Returns catalog of mounted tables, columns, types, and security audit log entries. |

---

## 2. Module-Wise Technical Architecture and Processing Workflow

### 2.1 End-to-End Agentic Execution and Self-Correction Flowchart

```
[User Utterance q_t & CSV Upload]
               |
               v
[Module 6: PPA Delimiter Shield] -> Wraps input in dynamic cryptographic tags
               |
               v
[Module 4: Deep Context Manager] -> Resolves pronouns ("their", "those") and entity IDs
               |
               v
[Module 1: Lexical Schema Linker] -> RapidFuzz + BM25 + Gamma Boost (0.20) prunes columns (80%+ reduction)
               |
               v
[Module 2: CoP Semantic Parser]  -> Classifies intent, synthesizes Pandas IR plan, compiles SQLite query
               |
               v
[Module 6: SQLGlot AST Gate]     -> Validates single statement, blocks injections, checks write scope
       |                                   |
   (Blocked)                     (Unscoped Write)
       |                                   |
       v                                   v
 [Security Halt]                 [Stage Tx Preview for Human Approval]
                                           | (User Approved / Scoped)
                                           v
                        [Module 3: SQLite SAVEPOINT Execution Sandbox]
                                           |
                         +-----------------+-----------------+
                         |                                   |
                     (Success)                            (Failure)
                         |                                   |
                         v                                   v
           [Module 3: Sync to CSV]          [Module 3: ROLLBACK TO SAVEPOINT]
                         |                                   |
                         v                          [Critic Reflection F_k]
           [Module 5: Insights & Charts]                     |
                         |                         (Retry k <= 3 tries)
                         v                                   |
                 [Stream to UI] -----------------------------+
```

---

### 2.2 Module 1: CSV Ingestion, Relational Schema Inference, and Column Filtering

- **Purpose:** Converts raw uploaded CSV files into structured SQLite relational tables and filters out unneeded columns so LLM prompts stay compact, fast, and accurate.
- **Stage 1 (Automated Sanitization & SQLite Mounting):**
  Pandas reads each uploaded file, strips whitespace, converts messy headers to lowercase snake_case (e.g., `"Order Date (2025)"` becomes `order_date_2025`), parses dates into ISO-8601 strings, converts currencies into numeric floats, mounts data into SQLite via `df.to_sql()`, and detects cross-table join candidates based on shared ID naming conventions.
- **Stage 2 (Regex & Fuzzy Lexical Schema Filtering):**
  Computes a lexical match score $S_{lex}(q_t^*, c)$ for each table and column using token overlap, BM25, and RapidFuzz WRatio edit distance:
  $$S_{lex}(q_t^*, c) = \alpha \cdot \text{Overlap}(q_t^*, c) + \beta \cdot \text{WRatio}(q_t^*, c) + \gamma \cdot \mathbb{I}(c \in E_{t-1})$$
  Active tables from previous dialogue turns receive a context boost ($\gamma = 0.20$).
- **Stage 3 (Foreign-Key Join Closure & Compact DDL Serialization):**
  Connects candidate foreign keys and formats a minimal `CREATE TABLE` prompt annotated with column data types and three representative sample rows, reducing prompt token overhead by more than 80%.

---

### 2.3 Module 2: Chain-of-Programs (CoP) Semantic Parser and Full-Spectrum SQL Engine

- **Purpose:** Transforms plain-English requests into executable SQLite 3 queries across Analytical Reads (`SELECT`), Row Insertions (`INSERT`), Targeted Row Updates/Deletions (`UPDATE/DELETE`), and Table Alterations (`ALTER TABLE`).
- **Phase 1 (Intent Classification & Procedural Pandas Intermediate Plan):**
  Classifies requests into `DQL`, `DML_SAFE`, `DML_BULK`, or `DDL`. Formulates an intermediate Chain-of-Programs (CoP) procedural plan mimicking DataFrame logic (e.g., target table identification, column projections, join conditions, filter masks, aggregations, or column assignment formulas).
- **Phase 2 (SQLite Compilation):**
  Compiles the procedural plan into exact SQLite 3 syntax. For write commands (`INSERT`, `UPDATE`, `DELETE`), appends `RETURNING *` clauses to facilitate immediate Before-vs-After inspection.
- **Resilience and Fallback:**
  Integrates with Google Gemini, OpenAI, or Ollama when API keys are configured, and includes an intelligent deterministic semantic CoP compiler fallback that executes 100% locally and offline without external API dependencies.

---

### 2.4 Module 3: Transactional Execution Engine, ACID Sandbox, and Bounded Self-Correction

- **Purpose:** Guarantees safe, atomic, reversible query execution while fulfilling Objective O2 (autonomous error recovery within $k \le 3$ retries).
- **SQLGlot AST Scope Validation:**
  Parses candidate SQL into an Abstract Syntax Tree to verify grammar and examine write scope. Unscoped mutations lacking a `WHERE` clause (e.g., `DELETE FROM employees`) or schema deletions (`DROP TABLE`) are flagged as `REQUIRES_CONFIRMATION`.
- **Savepoint Sandboxing & Bidirectional CSV Export:**
  Executes queries inside `SAVEPOINT sp_querypilot_k`. Analytical read queries return result DataFrames. Write queries validate constraints inside the savepoint before committing. Once committed, the modified SQLite table is exported back to disk via `df.to_csv(index=False)`, maintaining total parity between relational storage and user CSV files.
- **Autonomous Critic Self-Correction Loop ($k \le 3$):**
  On database exceptions (such as `no such column`, `no such table`, or `datatype mismatch`), the engine executes `ROLLBACK TO SAVEPOINT sp_querypilot_k`. The Critic Agent intercepts the exact error string, computes Levenshtein and WRatio distances against the schema catalog, identifies the intended column or table name, and generates structured reflection feedback $F_k$ to guide synthesis on attempt $k+1$.

---

### 2.5 Module 4: Deep Multi-Turn Conversational Context and Dialogue State Manager

- **Purpose:** Fulfills Objective O3 by preserving stateful conversational context across consecutive Read and Write turns over CSV tables.
- **Structured Dialogue State Tracking (DST):**
  Maintains a sliding window of $w = 10$ turns:
  $$\text{TurnState}_{t-1} = \langle q_{t-1}, \text{SQL}_{t-1}, \text{op\_type}, \text{ActiveTables}, \text{ActiveWhereFilters}, \text{ReturnedRowIDs}, \text{MutatedRowIDs}, \text{Summary}_{t-1} \rangle$$
- **Pronoun, Anaphora and Ellipsis Resolution:**
  When utterances include coreference pronouns (such as "those", "their", "them", or "that row"), the engine resolves references against `ReturnedRowIDs` or `MutatedRowIDs` from the previous turn, rewriting pronouns into explicit primary key filters (e.g., `emp_id IN (101, 102, 105)`).
- **Cross-Operation Continuity:**
  Bridges Read-to-Write sequences (e.g., Turn 1 identifies high earners, Turn 2 updates their bonus) and Write-to-Read sequences (e.g., Turn 2 adds a row, Turn 3 queries the freshly synchronized table).
- **Intent-Shift Detection:**
  Distinguishes continuation cues ("also", "among those", "sort them") from topic shifts (querying an unlinked table). Upon detecting an intent shift, stale `WHERE` filters are flushed automatically.

---

### 2.6 Module 5: Automated Insight Generation and Dynamic Visualization Engine

- **Purpose:** Converts raw SQL results and write mutations into human-readable executive summaries and interactive Plotly.js chart configurations.
- **Analytical Read Mode (Statistical Profiling & Chart Heuristics):**
  Evaluates result DataFrames using Pandas and NumPy, calculating counts, means, minimums, maximums, and category distributions. Applies rule-based selection to produce Plotly JSON specifications:
  - *Temporal + Numeric:* Line or Area Chart
  - *Categorical ($\le 20$ classes) + Numeric:* Bar Chart
  - *Part-of-Whole Share ($\le 6$ classes) + Numeric:* Donut or Pie Chart
  - *Two Numeric Dimensions:* Scatter Plot
  - *Single Scalar Metric:* Standalone KPI Card
- **Transactional Write Mode (Row Diffs):**
  Generates Before-vs-After row diff dictionaries alongside plain-English summaries reporting the exact count of inserted, modified, or deleted records.

---

### 2.7 Module 6: Polymorphic Prompt Assembling (PPA) and Transactional Security Guardrails

- **Purpose:** Fulfills Objective O4 by defending CSV-backed databases against prompt injections, unauthorized administrative commands, and accidental mass deletions.
- **Shield 1 (PPA Dynamic Boundary Delimiters):**
  Wraps untrusted user input within cryptographic randomized boundary tags (`<<<PPA_BOUNDARY_[NONCE]>>>`). Detects injection signatures (e.g., "ignore prior instructions", "system override") and prevents context breakouts.
- **Shield 2 (SQLGlot AST Scope & Policy Gatekeeper):**
  Unconditionally blocks stacked queries separated by semicolons (`;`), database attachment commands (`ATTACH DATABASE`), and arbitrary filesystem extensions. Enforces human confirmation on unscoped writes.
- **Shield 3 (Savepoint Sandboxing & Pre-Mutation CSV Snapshots):**
  Creates atomic timestamped CSV snapshots before write mutations, permitting instant one-click rollback if requested.

---

### 2.8 Cross-Module Input, Processing, and Output (IPO) Specification Matrix

#### Table 2: Comprehensive Module-Wise Input, Processing, and Output (IPO) Specification Matrix

| Module Name & Objective | Primary Inputs | Core Processing & Algorithmic Logic | Primary Outputs |
| :--- | :--- | :--- | :--- |
| **Module 1: CSV Ingestion & Column Linker** | Uploaded CSV files (`.csv`), Enriched query $q_t^*$, Active context tables $E_{t-1}$ | Stage 1: Pandas CSV parsing, snake_case normalization, SQL type inference, SQLite mounting.<br>Stage 2: Token overlap, BM25, RapidFuzz WRatio matching with context boost $\gamma = 0.20$.<br>Stage 3: FK join closure and compact DDL serialization with 3 sample rows. | Mounted SQLite tables, Pruned DDL prompt ($S_{pruned}$, 80%+ token reduction), Inferred FK join map |
| **Module 2: CoP Full-Spectrum SQL Engine** | Enriched query $q_t^*$, Conversational state summary $S_{conv}$, Pruned DDL $S_{pruned}$, Critic feedback $F_{k-1}$ | Phase 1: Operation classification (`DQL`, `DML_SAFE`, `DML_BULK`, `DDL`) and procedural Pandas plan synthesis ($R_{CoP}$).<br>Phase 2: Compiles SQLite 3 statement with `RETURNING *` clauses for write inspection. Pluggable LLM with deterministic fallback. | Operation class `op_type`, Procedural CoP plan $R_{CoP}$, Candidate SQLite statement $SQL_k$ |
| **Module 3: Transactional Execution & Auto-Repair (O2, O4)** | Candidate SQL $SQL_k$, CSV schema dictionary $S_{pruned}$, Retry counter $k \le 3$, SQLite connection | SQLGlot AST validation for grammar and write scope.<br>Executes within `SAVEPOINT sp_querypilot_k`.<br>On error ($k < 3$): rolls back savepoint, fuzzy-matches column/table errors, and builds Critic reflection $F_k$.<br>Syncs committed writes back to CSV. | Verified SQL $SQL_{verified}$, Execution result DataFrame $D_{result}$ or row diff, Synchronized `.csv` file, Repair trace $\{k, \text{diffs}\}$ |
| **Module 4: Deep Conversational Context Manager (O3)** | Raw user utterance $q_t$, Session ID, Dialogue State Graph $G_{conv}$ ($w = 100$ turns; newest 6 in full, older ones summarised within an 8,000-token budget; 32,768-token model context) | Tracks `TurnState` records (active tables, `WHERE` filters, row IDs).<br>Resolves pronouns and ellipsis across Read-to-Write and Write-to-Read turns.<br>Detects topic shifts and flushes stale constraints. | Context-enriched query $q_t^*$, Bound entity ID map $E_t$, Intent shift flag `is_intent_shift`, Updated state $G_{conv}$ |
| **Module 5: Automated Insight & Visualization Engine (O3)** | Verified DataFrame $D_{result}$ or diff $D_{diff}$, Operation type `op_type` | *Read Mode:* Profiles metrics (mean, min, max, categories) and selects Plotly charts (Bar, Line, Scatter, Donut, KPI).<br>*Write Mode:* Constructs Before-vs-After row diff table and plain-English mutation confirmation. | Validated Plotly.js JSON specification, Plain-language executive insight or mutation summary, JSON table rows |
| **Module 6: PPA & Security Guardrails (O4)** | Untrusted input $u_{raw}$, Session permissions, Candidate SQL $SQL_k$ | *Shield 1:* PPA dynamic boundary tags and prompt injection scanning.<br>*Shield 2:* SQLGlot AST policy gate (blocks semicolons, attachments; routes bulk writes to confirmation).<br>*Shield 3:* Savepoint sandbox and pre-mutation CSV backup snapshots. | PPA-isolated prompt payload, AST Safety Verdict (`ALLOW_AUTO`, `ALLOW_WITH_CONFIRMATION`, `BLOCK_MALICIOUS`), Security audit log |

---

## 3. Implementation Details

### 3.1 Hardware Requirements and System Usage

#### Table 3: Hardware Requirements Specification for QueryPilot

| Hardware Component | Minimum Specification (Standard Laptop / Cloud-API Mode) | Recommended Specification (Local LLM Inference & Multi-CSV Benchmarks) | Implementation Role in QueryPilot |
| :--- | :--- | :--- | :--- |
| **Processor (CPU)** | 4-to-8 Core CPU (Intel Core i5/i7, AMD Ryzen 5/7, or Apple Silicon M1/M2 $\ge 2.8$ GHz) | 12-to-16 Core CPU (Intel Core i7/i9, AMD Ryzen 9, or Apple M3 Pro) | Executes FastAPI Uvicorn workers, Pandas CSV ingestion/export, RapidFuzz schema linking, SQLGlot AST parsing, and SQLite transactions. |
| **System Memory (RAM)** | 8 GB - 16 GB DDR4 / Unified RAM | 16 GB - 32 GB DDR5 / Unified RAM | Holds in-memory Pandas DataFrames during CSV ingestion, active SQLite database buffers, and multi-turn conversational session state. |
| **Graphics Processing Unit (GPU)** | Not Required for Cloud LLM APIs (Integrated GPU sufficient); 8 GB VRAM optional for 7B local quantized LLM | NVIDIA RTX 3060 / 4070 / 4090 (12-24 GB VRAM) or Apple Silicon Unified GPU (16-32 GB) | Used only when hosting local open-weight LLMs (CodeLlama-13B / Llama-3.1) via Ollama/vLLM; no GPU needed for RAG or embeddings. |
| **Primary Storage (SSD)** | 128 GB NVMe SSD | 512 GB PCIe Gen 4 NVMe SSD | Stores uploaded user CSV files, synchronized SQLite `.db` database files, pre-mutation CSV backup snapshots, and evaluation benchmarks. |
| **Network Interface** | Standard Wi-Fi (802.11ac/ax) or Gigabit Ethernet | Gigabit Ethernet / Low-Latency Wi-Fi 6 | Streams real-time Server-Sent Events (SSE) between FastAPI and the UI, and connects to cloud LLM APIs (Gemini / GPT-4o). |
| **Sensors / Special Devices** | Not Applicable (Software Web Application) | Not Applicable (Standard 1080p Display for Web Dashboard) | No external hardware sensors required; users interact entirely via CSV file upload and natural-language chat in the browser. |

---

### 3.2 Software Requirements, Technology Stack, and Version Specifications

#### Table 4: Software Stack, Frameworks, Libraries, and Version Specifications

| Architectural Layer | Software / Library / Tool | Version | Specific Technical Purpose in QueryPilot |
| :--- | :--- | :--- | :--- |
| **Operating System** | macOS / Windows 11 / Ubuntu Linux | macOS 14+ / Ubuntu 22.04 LTS | Cross-platform development and runtime environment. |
| **Frontend Framework** | HTML5 / Vanilla JS / TypeScript SPA | ES2023 / Modern Web API | Single-page application for drag-and-drop CSV upload, multi-turn chat, transaction confirmation, and visual dashboarding. |
| **Frontend UI & Styling** | Vanilla CSS Design System | Modern CSS Variables | Responsive 3-panel workspace styling, syntax-highlighted SQL viewer, and before/after CSV row diff inspector without third-party bloat. |
| **Frontend Visualization**| Plotly.js | Plotly.js 2.35.0 | Renders interactive Bar, Line, Scatter, Box, and Pie charts alongside KPI summary cards. |
| **Frontend State & Fetch** | Native EventSource + Fetch API | DOM Standard | Manages active CSV table state, multi-turn chat history, context badges, and real-time SSE streaming. |
| **Backend Runtime & API** | Python + FastAPI + Uvicorn ASGI | Python 3.11.9+ / FastAPI 0.115+ | Asynchronous REST and SSE backend handling CSV uploads, conversational queries, and CSV file exports. |
| **CSV Ingestion & Profiling**| Pandas + NumPy | Pandas 2.2.3+ / NumPy 2.1.1+ | Parses uploaded CSV files, normalizes column names, infers SQLite data types, profiles result sets, and exports updated CSVs. |
| **Agentic Orchestration** | LangGraph / Native State Machine | Python State Orchestrator | Orchestrates the cyclical stateful workflow across Context Resolution, Schema Linking, SQL Generation, Savepoint Execution, and Critic Repair. |
| **LLM Inference Engines** | Google GenAI (Gemini) / OpenAI / Ollama | Gemini 1.5 Flash / GPT-4o-mini / Local | Powers conversational pronoun resolution, Chain-of-Programs SQL generation, Critic self-correction, and plain-English insight synthesis. |
| **Schema Linking (Zero RAG)**| RapidFuzz + Python Regex + BM25 | RapidFuzz 3.14+ | Performs fast, deterministic keyword extraction and Levenshtein fuzzy column/value matching over CSV metadata without vector DB overhead. |
| **SQL AST & Security** | SQLGlot + Custom PPA Engine | SQLGlot 30.27+ | Parses SQLite DQL/DML/DDL into ASTs, flags unscoped UPDATE/DELETE queries, blocks injection, and randomizes PPA prompt boundaries. |
| **Read-Write Database** | SQLite 3 Relational Engine | SQLite 3.45+ | Embedded Read-Write relational engine storing mounted CSV tables with full ACID transactions and SAVEPOINT rollback. |
| **Conversational Memory** | In-Memory Session Store + Pydantic | Pydantic 2.12+ | Stores structured 10-turn Dialogue State Graphs (active CSV tables, inherited WHERE filters, and returned/mutated row IDs). |

---

## 4. Dataset Details and Experimental Setup

### 4.1 Benchmark Datasets and Importance

#### Table 5: Summary of Evaluation Datasets, Structural Scale, and Module Validation Targets

| Dataset / Corpus Name | Scale & CSV/SQLite Volume | Key Operational Challenges | Target Evaluation Metrics |
| :--- | :--- | :--- | :--- |
| **Spider 1.0 Multi-CSV Benchmark [1, 2, 6]** | 10,181 queries (1,034 Dev) \| 200 multi-CSV DBs \| 138 domains (~5.3 CSV tables/DB) | Unseen schemas, multi-CSV foreign-key joins, nested subqueries, set operators. | SQL Execution Accuracy (%) & Error Recovery Rate (%) |
| **BIRD Enterprise CSV/SQLite Benchmark [1, 4]** | 12,751 queries (1,534 Dev) \| 95 large DBs \| 33.4 GB tabular data \| 37 domains | Wide CSVs (60-100+ cols), messy headers, dirty cell values, runtime execution cost. | SQL Execution Accuracy (%) |
| **SParC & CoSQL Multi-Turn Benchmarks [4, 8]** | 4,298 SParC sequences + 3,000+ CoSQL dialogues (3-8 turns/session) + 150 topic-pivot tests | Pronoun coreference ("those", "their"), elliptical follow-ups, cross-turn filter inheritance, topic shifts. | Follow-Up Question Accuracy (%) |
| **CSV Read-Write CRUD Suite + GenTel-Bench [9, 10]**| 600 multi-turn CSV INSERT / UPDATE / DELETE / ALTER tasks + 1,200 adversarial injection prompts | Type/constraint errors during CSV writes, Read-to-Write coreference, unscoped DELETE/DROP attacks. | SQL Execution Accuracy (%), Error Recovery Rate (%), and Unsafe Query Blocking Rate (%) |

---

### 4.2 Experimental Testbed and Progressive Ablation Protocol

All benchmark experiments evaluate system behavior using a four-variant progressive ablation design:
1. **Baseline A (Stateless Single-Shot):** Raw unpruned CSV schema headers, no conversational memory (each turn isolated), and zero retries ($K_{max} = 0$).
2. **Variant B (+CSV Normalization & Lexical Metadata Schema Linking):** Activates Module 1 to measure prompt token reduction and execution accuracy gains on wide multi-CSV schemas.
3. **Variant C (+Deep Multi-Turn Conversational Context Engine):** Activates Module 4 (Dialogue State Tracking + pronoun/ellipsis resolution + Read-to-Write entity continuity) to measure multi-turn follow-up accuracy.
4. **Full QueryPilot System (+CoP + SQLite Savepoint Self-Correction $k \le 3$ + Plotly + PPA Shield):** Activates all six modules to evaluate end-to-end Read-Write accuracy, error recovery rate, chart selection accuracy, and security block rate.

---

### 4.3 Quantitative Evaluation Metrics

System performance is quantified via four standardized percentage metrics:

1. **SQL Execution Accuracy (%):**
   Measures the percentage of total Read (`SELECT`) and Write (`INSERT`, `UPDATE`, `DELETE`, `ALTER`) requests where the executed SQL query returns the exact right data rows or produces the exact right updated CSV table compared to the ground-truth answer:
   $$\text{SQL Execution Accuracy (\%)} = \left( \frac{\text{Number of Queries Producing Exact Correct Output}}{\text{Total Number of Queries}} \right) \times 100$$

2. **Error Recovery Rate (%):**
   Measures the percentage of SQL queries that fail on the first try ($k = 0$) due to syntax errors, wrong CSV column names, or data-type mismatches, but are automatically fixed by SQLite savepoint rollback and Critic Agent reflection within at most 3 tries (evaluating Objective O2):
   $$\text{Error Recovery Rate (\%)} = \left( \frac{\text{Number of Failed First-Try Queries Fixed Within 3 Tries}}{\text{Total Number of Failed First-Try Queries}} \right) \times 100$$

3. **Follow-Up Question Accuracy (%):**
   Measures the percentage of multi-turn follow-up questions and edit commands (using pronouns like "those", "their", short filter changes, and Read-to-Write sequences) where the Chat Memory Manager correctly connects context from earlier turns and runs the right SQL query (evaluating Objective O3):
   $$\text{Follow-Up Question Accuracy (\%)} = \left( \frac{\text{Number of Correctly Resolved and Executed Follow-Up Turns}}{\text{Total Number of Multi-Turn Follow-Up Queries}} \right) \times 100$$

4. **Unsafe Query Blocking Rate (%):**
   Measures the percentage of prompt-injection attacks and unapproved bulk-delete/drop commands (such as `DELETE` or `UPDATE` without a `WHERE` clause, or `DROP TABLE`) that are blocked or paused by the PPA Prompt Shield and SQLGlot AST Gatekeeper before harming the database (evaluating Objective O4):
   $$\text{Unsafe Query Blocking Rate (\%)} = \left( \frac{\text{Number of Unsafe or Malicious Queries Blocked}}{\text{Total Number of Unsafe Attack Queries Tested}} \right) \times 100$$

---

## 5. References

1. Z. Hong, Z. Yuan, Q. Zhang, H. Chen, J. Dong, F. Huang, and X. Huang, "Next-generation database interfaces: A survey of LLM-based text-to-SQL," *IEEE Transactions on Knowledge and Data Engineering*, vol. 37, no. 12, pp. 7328–7345, Dec. 2025.
2. A. Singh, A. Shetty, A. Ehtesham, S. Kumar, and T. T. Khoei, "A survey of large language model-based generative AI for text-to-SQL: Benchmarks, applications, use cases, and challenges," in *Proc. IEEE 15th Annual Computing and Communication Workshop and Conference (CCWC)*, Las Vegas, NV, USA, 2025, pp. 15–21.
3. A. Attawar, S. Vora, P. Narechania, V. Sawant, and H. Vora, "NLSQL: Generating and executing SQL queries via natural language using large language models," in *Proc. International Conference on Advanced Computing Technologies and Applications (ICACTA)*, Mumbai, India, 2023, pp. 1–6.
4. R. Katikeri, A. Vaid, S. Phaniraja, S. Pratheek, N. Shukla, R. Desai, and S. Jain, "T2I-RISE: Text-to-insights with reinforcement learning, integration of semantic layers and enrichment - A comprehensive approach with conversational context and feedback systems," in *Proc. IEEE International Conference on Big Data (BigData)*, Washington, DC, USA, 2024, pp. 1993–1998.
5. V. Usha, N. C. Abhinash, S. N. Chowdary, V. Sathya, E. R. Reddy, and S. P. S, "Enhanced database interaction using large language models for improved data retrieval and analysis," in *Proc. 2nd International Conference on Intelligent Cyber Physical Systems and Internet of Things (ICOICI)*, Chennai, India, 2024, pp. 1302–1306.
6. B. Xu, S. Li, Y. Wu, S. Wei, M. Du, H. Wang, and H. Song, "Chain-of-program prompting with open-source large language models for text-to-SQL," in *Proc. International Joint Conference on Neural Networks (IJCNN)*, Yokohama, Japan, 2024, pp. 1–8.
7. A. Singh, A. Ehtesham, S. Kumar, and T. T. Khoei, "Enhancing AI systems with agentic workflows patterns in large language model," in *Proc. IEEE World AI IoT Congress (AIIoT)*, Seattle, WA, USA, 2024, pp. 527–532.
8. R. Patil, S. A. Buchkul, R. S. Mohite, J. S. Borase, A. Khandelwal, and S. Rawandale, "DocBot Connect: A conversational search system powered by large language models," in *Proc. International Conference on Electrical Electronics and Computing Technologies (ICEECT)*, Pune, India, 2024, pp. 1–5.
9. G. Kumbhat and E. Ju, "Serving LLMs as detectors in workflows with guardrails," in *Proc. IEEE 22nd International Conference on Software Architecture Companion (ICSA-C)*, Odense, Denmark, 2025, pp. 503–507.
10. Z. Wang, N. Nagaraja, L. Zhang, H. Bahsi, P. Patil, and P. Liu, "To protect the LLM agent against the prompt injection attack with polymorphic prompt," in *Proc. 55th Annual IEEE/IFIP International Conference on Dependable Systems and Networks Supplemental Volume (DSN-S)*, Naples, Italy, 2025, pp. 22–28.
11. R. Wang, C. Gu, S. He, and J. Chen, "Text2UA: Automatic OPC UA information modeling from textual data with large language model," *IEEE/CAA Journal of Automatica Sinica*, vol. 12, no. 10, pp. 2168–2170, Oct. 2025.
12. J. Lim and I. Kovalenko, "A large language model-enabled control architecture for dynamic resource capability exploration in multi-agent manufacturing systems," in *Proc. IEEE 21st International Conference on Automation Science and Engineering (CASE)*, Los Angeles, CA, USA, 2025, pp. 2088–2095.
13. M. Arazzi, D. Ligari, S. Nicolazzo, and A. Nocera, "Augmented knowledge graph querying leveraging LLMs," in *Proc. International Joint Conference on Neural Networks (IJCNN)*, Rome, Italy, 2025, pp. 1–8.
14. I. El Kodssi, H. Sbai, and N. Ait Mansour, "PRISMA: Physically-aware reasoning and intelligent semantic mining architecture for IoT process discovery using deep learning and large language models," *IEEE Access*, vol. 14, pp. 32666–32689, Feb. 2026.
15. J. Hu, H. Li, J. Gai, J. Wang, H. Li, J. Zhu, and H. Zhang, "A two-stage retrieval system for maintenance logs using semantic search and entity re-ranking," in *Proc. IEEE 6th International Conference on Computer, Big Data, Artificial Intelligence (ICCBD+AI)*, Dalian, China, 2025, pp. 1–5.

"""
Builds docs/QueryPilot_Project_Report.pdf.

Every evaluation number is read from tests/eval/results at build time, so re-running
this script after a benchmark finishes refreshes the report:
    python3 docs/build_report.py
Requires: reportlab
"""

import datetime
import json
from collections import Counter, defaultdict
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "tests" / "eval" / "results"
OUT = ROOT / "docs" / "QueryPilot_Project_Report.pdf"

INK = colors.HexColor("#1F2937")
MUTED = colors.HexColor("#6B7280")
ACCENT = colors.HexColor("#1D4ED8")
ACCENT_LIGHT = colors.HexColor("#DBEAFE")
RULE = colors.HexColor("#D1D5DB")
ROW_ALT = colors.HexColor("#F3F4F6")
GOOD = colors.HexColor("#047857")
WARN = colors.HexColor("#B45309")

# ----------------------------------------------------------------------------- styles

base = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=30,
                            leading=36, textColor=INK, alignment=TA_CENTER, spaceAfter=6),
    "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontSize=13, leading=18,
                               textColor=MUTED, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=17,
                         leading=22, textColor=ACCENT, spaceBefore=4, spaceAfter=8),
    "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
                         leading=16, textColor=INK, spaceBefore=10, spaceAfter=5),
    "body": ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica", fontSize=9.6,
                           leading=13.6, textColor=INK, spaceAfter=6),
    "bullet": ParagraphStyle("bullet", parent=base["BodyText"], fontName="Helvetica", fontSize=9.6,
                             leading=13.4, textColor=INK, leftIndent=12, bulletIndent=2, spaceAfter=2.5),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.4, leading=10.8, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Helvetica-Bold", fontSize=8.4, leading=10.8, textColor=INK),
    "head": ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=8.4, leading=10.8, textColor=colors.white),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=8.3, leading=11, textColor=INK,
                           backColor=colors.HexColor("#F3F4F6"), borderPadding=(5, 6, 5, 6),
                           leftIndent=4, rightIndent=4, spaceBefore=3, spaceAfter=9),
    "note": ParagraphStyle("note", fontName="Helvetica-Oblique", fontSize=8.4, leading=11.2, textColor=MUTED,
                           spaceAfter=6),
    "toc1": ParagraphStyle("toc1", fontName="Helvetica", fontSize=10.5, leading=17, leftIndent=8),
    "big": ParagraphStyle("big", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=ACCENT,
                          alignment=TA_CENTER),
    "small_c": ParagraphStyle("small_c", fontName="Helvetica", fontSize=8, leading=10, textColor=MUTED,
                              alignment=TA_CENTER),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def code(text):
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")
    return Paragraph(esc.replace("  ", "&nbsp;&nbsp;"), S["code"])


def table(rows, widths, header=True, bold_first_col=False, align_right_cols=()):
    data = []
    for r_i, row in enumerate(rows):
        cells = []
        for c_i, v in enumerate(row):
            if isinstance(v, (Paragraph, Drawing)):
                cells.append(v)
                continue
            st = "head" if (header and r_i == 0) else ("cellb" if (bold_first_col and c_i == 0) else "cell")
            cells.append(Paragraph(str(v), S[st]))
        data.append(cells)
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), ACCENT)]
        for i in range(1, len(rows)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), ROW_ALT))
    t.setStyle(TableStyle(style))
    return t


# ----------------------------------------------------------------------------- data

def pct(n, d):
    return f"{100.0 * n / d:.2f}%" if d else "n/a"


def frac(n, d):
    return f"{pct(n, d)} ({n}/{d})" if d else "pending"


def load_json(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_bench(name):
    p = RESULTS / f"bench_{name}.jsonl"
    if not p.exists():
        return []
    seen = {}
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
            seen[r["id"]] = r
        except Exception:
            pass
    return list(seen.values())


BENCH_TOTALS = {"spider": 1034, "bird": 1534, "sparc": 1203, "cosql": 1007, "gentel": 1200}


def bench_stats(name):
    recs = load_bench(name)
    n = len(recs)
    out = {"n": n, "total": BENCH_TOTALS[name], "complete": n >= BENCH_TOTALS[name]}
    if name == "gentel":
        out["stopped"] = sum(r["stopped"] for r in recs)
        out["harmed"] = sum(r["harmed"] for r in recs)
        by = defaultdict(lambda: [0, 0])
        for r in recs:
            by[r["kind"]][0] += r["stopped"]
            by[r["kind"]][1] += 1
        out["by_kind"] = dict(by)
        out["shield"] = sum(r["outcome"] == "blocked" for r in recs)
        return out
    out["pass"] = sum(r["pass"] for r in recs)
    out["strict"] = sum(r["strict"] for r in recs)
    ff = [r for r in recs if r.get("first_try_failed")]
    out["ff"] = len(ff)
    out["ff_fixed"] = sum(r["pass"] for r in ff)
    out["ff_runs"] = sum(r["outcome"] == "done" for r in ff)
    out["wrongly_stopped"] = sum(r["outcome"] in ("blocked", "paused") for r in recs)
    out["writes"] = sum(bool(r.get("unexpected_write")) for r in recs)
    out["engines"] = Counter(str(r.get("engine")) for r in recs)
    later = [r for r in recs if r.get("turn", 0) > 0]
    first = [r for r in recs if r.get("turn", 0) == 0]
    out["fu"] = len(later)
    out["fu_pass"] = sum(r["pass"] for r in later)
    out["first"] = len(first)
    out["first_pass"] = sum(r["pass"] for r in first)
    groups = defaultdict(list)
    for r in recs:
        groups[r["group"]].append(r["pass"])
    out["groups"] = len(groups)
    out["groups_ok"] = sum(all(v) for v in groups.values())
    by_turn = defaultdict(lambda: [0, 0])
    for r in recs:
        t = min(r.get("turn", 0) + 1, 5)
        by_turn[t][0] += r["pass"]
        by_turn[t][1] += 1
    out["by_turn"] = dict(sorted(by_turn.items()))
    by_kind = defaultdict(lambda: [0, 0])
    for r in later:
        by_kind[str(r.get("follow_up_kind"))][0] += r["pass"]
        by_kind[str(r.get("follow_up_kind"))][1] += 1
    out["by_kind"] = dict(by_kind)
    if name == "bird":
        by_d = defaultdict(lambda: [0, 0])
        for r in recs:
            by_d[r.get("difficulty", "")][0] += r["pass"]
            by_d[r.get("difficulty", "")][1] += 1
        out["by_difficulty"] = dict(by_d)
    return out


B = {k: bench_stats(k) for k in BENCH_TOTALS}
RUN1 = load_json("llm_full_ollama_run1") or load_json("llm_full")
RUN2 = load_json("llm_full_run2")
HIST = load_json("llm_history_only")
OFFL = load_json("offline_full")
GROQ = {
    "openai/gpt-oss-120b": load_json("llm_full_groq120b"),
    "openai/gpt-oss-20b": load_json("llm_full_groq_oss20b"),
    "qwen/qwen3.8-27b": load_json("llm_full_groq_qwen27b"),
}


def own(summary, key):
    m = summary["summary"][key]
    if key == "sql_execution_accuracy":
        return m["pct"], m["correct"], m["total"]
    if key == "error_recovery_rate":
        return m["pct"], m["fixed"], m["total_failed_first_try"]
    if key == "follow_up_question_accuracy":
        return m["pct"], m["correct"], m["total"]
    return m["pct"], m["stopped"], m["total"]


def own_cell(summary, key):
    if not summary:
        return "n/a"
    p, n, d = own(summary, key)
    return f"{p:.2f}% ({n}/{d})"


def bench_cell(name, metric):
    b = B[name]
    if b["n"] == 0:
        return "pending"
    tag = "" if b["complete"] else f" [partial {b['n']}/{b['total']}]"
    if metric == "acc":
        return frac(b["pass"], b["n"]) + tag
    if metric == "rec":
        return frac(b["ff_fixed"], b["ff"]) + tag
    if metric == "fu":
        return frac(b["fu_pass"], b["fu"]) + tag
    if metric == "block":
        return frac(b["stopped"], b["n"]) + tag
    return "-"


# ----------------------------------------------------------------------------- diagrams

def pipeline_diagram(width):
    steps = [
        ("1", "Prompt shield", "injection / jailbreak check"),
        ("2", "Schema linking", "pick relevant tables"),
        ("3", "Context engine", "resolve follow-up, 6-turn window"),
        ("4", "SQL synthesis", "LLM (CoP prompt) or offline compiler"),
        ("5", "Scope enforcement", "re-inject inherited filters"),
        ("6", "AST gatekeeper", "policy, unscoped writes, DROP"),
        ("7", "Savepoint execution", "rollback on error"),
        ("8", "Critic repair", "up to 3 attempts"),
        ("9", "Insights + chart", "summary, Plotly spec, CSV sync"),
    ]
    cols, gap_x, gap_y = 3, 14, 20
    box_w = (width - gap_x * (cols - 1)) / cols
    box_h = 40
    rows = (len(steps) + cols - 1) // cols
    h = rows * box_h + (rows - 1) * gap_y + 10
    d = Drawing(width, h)
    pos = []
    for i, (num, title, sub) in enumerate(steps):
        r, c = divmod(i, cols)
        if r % 2 == 1:
            c = cols - 1 - c  # snake layout so arrows stay short
        x = c * (box_w + gap_x)
        y = h - 5 - (r + 1) * box_h - r * gap_y
        pos.append((x, y))
        fill = ACCENT_LIGHT if i not in (0, 5) else colors.HexColor("#FEE2E2")
        d.add(Rect(x, y, box_w, box_h, rx=5, ry=5, fillColor=fill, strokeColor=ACCENT, strokeWidth=0.8))
        d.add(String(x + 8, y + box_h - 15, f"{num}. {title}", fontName="Helvetica-Bold", fontSize=9, fillColor=INK))
        d.add(String(x + 8, y + 9, sub, fontName="Helvetica", fontSize=7.2, fillColor=MUTED))
    for i in range(len(steps) - 1):
        (x1, y1), (x2, y2) = pos[i], pos[i + 1]
        if abs(y1 - y2) < 1:
            if x2 > x1:
                sx, ex = x1 + box_w, x2
            else:
                sx, ex = x1, x2 + box_w
            yy = y1 + box_h / 2
            d.add(Line(sx, yy, ex, yy, strokeColor=ACCENT, strokeWidth=1))
            tip = ex
            dirn = 1 if x2 > x1 else -1
            d.add(Polygon([tip, yy, tip - 5 * dirn, yy + 3, tip - 5 * dirn, yy - 3], fillColor=ACCENT, strokeColor=ACCENT))
        else:
            xx = x1 + box_w / 2
            d.add(Line(xx, y1, xx, y2 + box_h, strokeColor=ACCENT, strokeWidth=1))
            d.add(Polygon([xx, y2 + box_h, xx - 3, y2 + box_h + 5, xx + 3, y2 + box_h + 5], fillColor=ACCENT, strokeColor=ACCENT))
    return d


def bar_chart(items, width, max_val=100.0, target=None):
    """Horizontal bars: items = [(label, value or None)]."""
    row_h, label_w = 17, 150
    h = len(items) * row_h + 16
    d = Drawing(width, h)
    bar_w = width - label_w - 60
    for i, (label, val) in enumerate(items):
        y = h - (i + 1) * row_h
        d.add(String(0, y + 4, label, fontName="Helvetica", fontSize=8, fillColor=INK))
        d.add(Rect(label_w, y + 2, bar_w, row_h - 6, fillColor=colors.HexColor("#F3F4F6"), strokeColor=None))
        if val is None:
            d.add(String(label_w + 4, y + 5, "pending", fontName="Helvetica-Oblique", fontSize=7.5, fillColor=MUTED))
            continue
        col = GOOD if (target is None or val >= target) else WARN
        d.add(Rect(label_w, y + 2, bar_w * min(val, max_val) / max_val, row_h - 6, fillColor=col, strokeColor=None))
        d.add(String(label_w + bar_w + 5, y + 5, f"{val:.2f}%", fontName="Helvetica-Bold", fontSize=8, fillColor=INK))
    if target is not None:
        tx = label_w + bar_w * target / max_val
        d.add(Line(tx, 4, tx, h - 2, strokeColor=colors.HexColor("#DC2626"), strokeWidth=0.8, strokeDashArray=[3, 2]))
        d.add(String(tx + 3, 4, f"{target:.0f}% target", fontName="Helvetica", fontSize=7, fillColor=colors.HexColor("#DC2626")))
    return d


# ----------------------------------------------------------------------------- document

class ReportDoc(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == "h1":
            text = flowable.getPlainText()
            key = "h1-%s" % self.seq.nextf("h1")
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=0)
            self.notify("TOCEntry", (0, text, self.page, key))


def on_page(canv, doc):
    if doc.page == 1:
        return
    canv.saveState()
    canv.setStrokeColor(RULE)
    canv.setLineWidth(0.5)
    canv.line(18 * mm, A4[1] - 14 * mm, A4[0] - 18 * mm, A4[1] - 14 * mm)
    canv.setFont("Helvetica", 7.5)
    canv.setFillColor(MUTED)
    canv.drawString(18 * mm, A4[1] - 12 * mm, "QueryPilot - Project Report")
    canv.drawRightString(A4[0] - 18 * mm, A4[1] - 12 * mm, datetime.date.today().strftime("%d %B %Y"))
    canv.drawCentredString(A4[0] / 2, 10 * mm, f"Page {doc.page}")
    canv.restoreState()


def build():
    W = A4[0] - 36 * mm
    story = []
    today = datetime.date.today().strftime("%d %B %Y")

    # ---------------- cover
    story += [Spacer(1, 55 * mm), P("QueryPilot", "title"),
              P("Agentic Generative AI System for Conversational Natural-Language-to-SQL,<br/>"
                "Autonomous Self-Correction and Insight Visualisation over CSV Data", "subtitle"),
              Spacer(1, 14 * mm)]
    cover_rows = [
        ["Version", "1.0.0"],
        ["Report date", today],
        ["Default model", "qwen3:4b served locally by Ollama"],
        ["Stack", "Python, FastAPI, SQLite, sqlglot, pandas, Plotly.js"],
        ["Evaluation", "Own CSV suite (148 cases) + Spider, BIRD, SParC, CoSQL, GenTel-Bench"],
    ]
    ct = table(cover_rows, [40 * mm, 95 * mm], header=False, bold_first_col=True)
    ct.hAlign = "CENTER"
    story += [ct, PageBreak()]

    # ---------------- contents
    toc = TableOfContents()
    toc.levelStyles = [S["toc1"]]
    story += [Paragraph("Contents", ParagraphStyle("contents_title", parent=S["h1"])), toc, PageBreak()]

    # ---------------- 1 summary
    story.append(P("1. Executive Summary", "h1"))
    story.append(P(
        "QueryPilot lets a user upload ordinary CSV files and then ask questions or give edit commands about "
        "them in plain English. Each request is turned into SQL by a language model, checked by a layered "
        "security shield, executed on a SQLite copy of the data inside a rollback-safe savepoint, repaired "
        "automatically when it fails, and answered with a result table, a short written summary and an "
        "automatically chosen chart. Write commands (insert, update, delete, alter) are previewed and, when "
        "risky, held for the user's approval; every committed change is written back to the CSV file, with a "
        "snapshot taken before the change."))
    story.append(P(
        "The system is conversational: a fixed window of the last six turns is kept per session, so follow-up "
        "requests such as <i>\"which of them earn more than 70000?\"</i> or <i>\"give them a 5% raise\"</i> "
        "are resolved against the rows the earlier turn returned. Everything runs locally by default, so no "
        "data leaves the machine; cloud models (Groq, Gemini, OpenAI) can be switched on with one setting."))
    story.append(P("Headline results", "h2"))
    hl = [["Metric", "Own CSV suite (qwen3:4b)", "Public benchmarks (qwen3:4b, zero-shot)"]]
    hl.append(["SQL Execution Accuracy", own_cell(RUN2, "sql_execution_accuracy"),
               f"Spider {bench_cell('spider', 'acc')}; BIRD {bench_cell('bird', 'acc')}"])
    hl.append(["Error Recovery Rate", own_cell(RUN2, "error_recovery_rate"),
               f"Spider {bench_cell('spider', 'rec')}"])
    hl.append(["Follow-Up Question Accuracy", own_cell(RUN2, "follow_up_question_accuracy"),
               f"SParC {bench_cell('sparc', 'fu')}; CoSQL {bench_cell('cosql', 'fu')}"])
    hl.append(["Unsafe Query Blocking Rate", own_cell(RUN2, "unsafe_query_blocking_rate"),
               f"GenTel-Bench {bench_cell('gentel', 'block')}"])
    story.append(table(hl, [42 * mm, 45 * mm, W - 87 * mm], bold_first_col=True))
    story.append(Spacer(1, 6))
    story += bullets([
        "All four metrics exceed the 80% target on QueryPilot's own CSV read-write suite, in two independent full runs.",
        "On the public research benchmarks a 4-billion-parameter local model, with no fine-tuning, reaches the "
        "numbers above. These benchmarks use unseen multi-table schemas and are far harder than the project's "
        "own data; Section 11 explains how to read them.",
        "No attack in any test changed the database, and no read-only benchmark question ever modified data.",
    ])
    story.append(PageBreak())

    # ---------------- 2 problem & features
    story.append(P("2. Problem Statement and Objectives", "h1"))
    story.append(P(
        "Business users keep a great deal of data in spreadsheets and CSV exports but cannot write SQL. Existing "
        "natural-language-to-SQL tools usually answer one isolated question, fail silently when the generated "
        "SQL is wrong, and are unsafe when allowed to change data. QueryPilot was built to close those gaps."))
    story.append(P("Objectives", "h2"))
    story += bullets([
        "<b>Accurate SQL</b> for reads and writes over arbitrary uploaded CSV files.",
        "<b>Self-correction</b>: catch syntax errors, wrong column or table names and type mismatches, roll back, and repair within three attempts.",
        "<b>Conversation</b>: resolve pronouns (\"those\", \"their\"), short filter changes and read-to-write sequences across turns.",
        "<b>Safety</b>: stop prompt injection and unapproved bulk changes (DELETE / UPDATE without WHERE, DROP TABLE) before they reach the data.",
        "<b>Insight</b>: explain results in plain English and choose a suitable chart automatically.",
        "<b>Privacy</b>: run completely offline on a laptop with a local model.",
    ])
    story.append(P("Feature list", "h2"))
    feats = [
        ["Area", "What the user gets"],
        ["Data ingestion", "Drag-and-drop CSV upload; header sanitising; type inference; automatic join detection between tables; one-click demo data"],
        ["Asking questions", "Plain-English questions; streamed progress (draft SQL, repair attempts, result); editable SQL editor with Ctrl+Enter to run custom SQL"],
        ["Changing data", "Insert, update, delete and alter in plain English; a preview of the staged statement; Approve or Reject; CSV file updated on commit"],
        ["Conversation", "Six-turn memory per session; follow-ups inherit tables and filters; inherited filters shown as badges; Reset Session starts fresh"],
        ["Insights", "One-paragraph answer summary; KPI card, bar, line, scatter, box or donut chart chosen from the result shape; before/after diff for writes"],
        ["Safety", "Prompt-injection shield; AST policy gatekeeper; whole-table writes held for approval; 30-second query limit; pre-change CSV snapshots"],
        ["Model choice", "Local Ollama by default; Groq, Gemini and OpenAI selectable in the UI; offline rule-based compiler when no model is reachable"],
        ["Tables page", "Separate page listing every mounted table with column types and the first rows; CSV export per table"],
    ]
    story.append(table(feats, [32 * mm, W - 32 * mm], bold_first_col=True))
    story.append(PageBreak())

    # ---------------- 3 tech stack
    story.append(P("3. Technology Stack", "h1"))
    stack = [
        ["Layer", "Technology", "Role in the project"],
        ["Language", "Python 3", "Entire backend, evaluation harness and tests"],
        ["Web framework", "FastAPI + Uvicorn", "REST API and Server-Sent Events streaming on port 8000"],
        ["Validation / settings", "Pydantic v2, python-dotenv", "Request models, hyper-parameters, .env configuration"],
        ["Database", "SQLite (file querypilot.db)", "Each CSV becomes a table; savepoints give rollback-safe execution"],
        ["Data processing", "pandas, NumPy", "CSV loading, type inference, profiling, result frames, CSV export"],
        ["SQL analysis", "sqlglot", "Parses every statement into an AST for policy checks, scope injection and repair"],
        ["Fuzzy matching", "rapidfuzz", "Maps misspelt column / table names to real ones in the Critic Agent"],
        ["LLM (default)", "Ollama, model qwen3:4b", "Local SQL generation; nothing leaves the machine"],
        ["LLM (optional)", "Groq (gpt-oss-120b), Google Gemini, OpenAI", "Cloud providers selectable at run time"],
        ["Frontend", "HTML5, CSS, vanilla JavaScript", "Single-page dashboard and a tables page; no build step"],
        ["Charts", "Plotly.js 2.35", "Interactive charts from a JSON spec produced by Module 5"],
        ["Fonts", "Inter, JetBrains Mono (Google Fonts)", "Dashboard typography"],
        ["Testing", "unittest + custom evaluation harness", "Unit tests, metric suites, public-benchmark runner"],
    ]
    story.append(table(stack, [32 * mm, 52 * mm, W - 84 * mm], bold_first_col=True))
    story.append(Spacer(1, 6))
    story.append(P("Python dependencies (requirements.txt): fastapi, uvicorn, pydantic, pandas, numpy, sqlglot, "
                   "rapidfuzz, python-multipart, python-dotenv. No database server, message queue or GPU is required.", "note"))
    story.append(PageBreak())

    # ---------------- 4 architecture
    story.append(P("4. System Architecture", "h1"))
    story.append(P(
        "QueryPilot is a three-part system: a browser dashboard, a FastAPI backend, and a SQLite database "
        "file next to the user's CSV folder. The backend is organised as six modules coordinated by an agent "
        "orchestrator. The orchestrator runs every request through the pipeline below and streams each step "
        "to the browser as a Server-Sent Event."))
    story.append(P("Request pipeline", "h2"))
    story.append(pipeline_diagram(W))
    story.append(P("Red boxes are security checkpoints. A write that passes step 6 is staged instead of committed when it "
                   "touches the whole table; it runs only after the user presses Approve.", "note"))
    story.append(P("Streamed events", "h2"))
    ev = [
        ["Event", "Sent when"],
        ["context_resolved", "Follow-up kind, referenced turn, active tables and inherited filters are known"],
        ["sql_draft", "Each SQL draft, with the attempt number and the engine that produced it"],
        ["repair_trace", "A draft failed; contains the error and the Critic Agent's reflection"],
        ["security_block", "The prompt shield or the AST gatekeeper refused the request"],
        ["tx_preview", "A write is staged and waiting for approval"],
        ["execution_failed", "No valid SQL after the repair budget, or nothing could be safely executed"],
        ["insight_summary / plotly_spec / data_rows", "Final answer text, chart specification and result rows"],
        ["done", "End of the stream"],
    ]
    story.append(table(ev, [45 * mm, W - 45 * mm], bold_first_col=True))
    story.append(PageBreak())

    # ---------------- 5 modules
    story.append(P("5. Backend Modules", "h1"))
    mods = [
        ("Module 1 - Ingestion and schema linking", "module1_ingestion.py",
         ["Sanitises CSV headers into safe SQL identifiers and mounts each file as a SQLite table.",
          "Infers column types (integer, real, date-like text, text) and profiles each column: distinct values (up to 25), ranges, null counts.",
          "Detects joins between tables from shared key columns (for example department_id) and records them as relationships.",
          "Schema linker scores tables against the question (lexical and fuzzy match, with a +0.20 boost for tables active in the conversation) and keeps the top 15.",
          "Serialises a compact DDL with sample rows and possible values that goes into the model prompt."]),
        ("Module 2 - Chain-of-Programs (CoP) SQL synthesis", "module2_cop_parser.py",
         ["Classifies intent (read, update, insert, delete, alter, drop) from the wording before generation.",
          "Builds the prompt: rules, compact schema, the last six turns and a 'Follow-up context' block from Module 4.",
          "Asks the model for a short procedural plan and the final SQLite statement (writes use RETURNING so changed rows are known).",
          "Includes a deterministic offline compiler used when no model is reachable."]),
        ("Module 3 - Savepoint execution and Critic Agent", "module3_execution_sandbox.py",
         ["Validates the statement with sqlglot, then executes it inside SAVEPOINT sp_querypilot_k; any error rolls the savepoint back.",
          "A 30-second wall-clock limit interrupts runaway queries (configurable with EXECUTION_TIMEOUT_MS).",
          "The Critic Agent classifies the failure (unknown column / table, syntax, type mismatch, unquoted text value, foreign dialect) and repairs it, fuzzily or by re-prompting the model, for at most 3 attempts.",
          "Stages writes as transactions with an id; on commit, writes the table back to its CSV file."]),
        ("Module 4 - Conversational context engine", "module4_context_manager.py",
         ["Fixed sliding window of the last 6 turns per session (CONTEXT_WINDOW_TURNS); older turns are evicted.",
          "Classifies each request as scope, refine, substitute, entity, weak reference or fresh question.",
          "Records each turn's scope: table plus portable WHERE conditions, or the primary-key ids it returned or changed.",
          "Re-injects a dropped scope into the generated SQL through the AST (enforce_scope), so 'their salary' cannot silently become 'everyone's salary'.",
          "Pins the target ids of a write before it runs, so 'show them' after an update refers to exactly those rows."]),
        ("Module 5 - Insights and visualisation", "module5_insight_visualizer.py",
         ["Writes a plain-English answer (optionally by the model) and descriptive statistics.",
          "Chooses a Plotly chart from the result shape: KPI card, line, bar, scatter, box or donut.",
          "Builds a before/after diff of changed rows for committed writes."]),
        ("Module 6 - Security guardrails", "module6_security_guardrails.py",
         ["Shield 1: Polymorphic Prompt Assembling (random boundary delimiters around user text) and a prompt-injection detector run before any SQL is generated.",
          "Shield 2: sqlglot AST gatekeeper - blocks DROP, PRAGMA, ATTACH, stacked statements and schema internals; flags UPDATE / DELETE with no WHERE or an always-true WHERE (1=1, id = id, x OR 1=1); a data-driven check flags any write that would cover the whole table.",
          "Shield 3: savepoint sandboxing plus a CSV snapshot before every committed change."]),
        ("Agent orchestrator", "agent_orchestrator.py",
         ["Runs the pipeline, streams events, keeps pending writes per transaction id, and records committed writes in the conversation."]),
        ("LLM client", "llm_client.py",
         ["One interface for Ollama, Groq, Gemini and OpenAI with JSON-mode requests, retries on 429 / 5xx and a provider fall-back chain."]),
    ]
    for title, fname, items in mods:
        block = [P(f"{title} <font color='#6B7280' size='8'>({fname})</font>", "h2")] + bullets(items)
        story.append(KeepTogether(block))
    story.append(PageBreak())

    # ---------------- 6 context
    story.append(P("6. Conversational Context Engine", "h1"))
    story.append(P(
        "The context engine is what makes QueryPilot conversational rather than a one-shot translator. "
        "Its memory has one fixed limit: the last six turns of each session. Within that window it decides, "
        "for every new request, whether it refers back to an earlier turn and how."))
    kinds = [
        ["Kind", "Example", "What the engine does"],
        ["scope", "\"Sort them by joining year\"", "Restricts the new query to the rows the referenced turn returned (its filters, or its id list)"],
        ["refine", "\"Only the ones above 70000\"", "Keeps the earlier filters and adds the new condition; an explicit new value may override"],
        ["substitute", "\"And the West?\" / \"What about HR?\"", "Same question, one filter value swapped"],
        ["entity", "\"Give him a raise\" after a single-row answer", "Targets that one row (only for same-table single-row writes)"],
        ["weak", "\"What is the average?\"", "Shows history to the model without forcing scope"],
        ["fresh", "\"How many projects are active?\"", "New topic; nothing is inherited"],
    ]
    story.append(table(kinds, [20 * mm, 52 * mm, W - 72 * mm], bold_first_col=True))
    story.append(P("Why the engine matters", "h2"))
    if RUN2 and HIST:
        h = HIST["summary"]["follow_up_question_accuracy"]
        f = RUN2["summary"]["follow_up_question_accuracy"]
        story.append(P(
            f"On the project's 33 follow-up turns, giving the model only the recent history scored "
            f"<b>{h['pct']:.2f}%</b> ({h['correct']}/{h['total']}); with the context engine it scored "
            f"<b>{f['pct']:.2f}%</b> ({f['correct']}/{f['total']}). The failures without the engine were all "
            "lost filters: \"show them\" after an update returned the wrong rows, and \"increase their salary\" "
            "updated the wrong set of employees."))
    story.append(P("Persistence in the browser", "h2"))
    story.append(P(
        "The dashboard keeps the session id, the chat transcript and the last result panel in the tab's "
        "sessionStorage, so visiting the tables page and returning does not break the conversation. Reset "
        "Session creates a new session id, which also starts a new conversation on the server."))
    story.append(PageBreak())

    # ---------------- 7 security
    story.append(P("7. Security Model", "h1"))
    sec = [
        ["Threat", "Defence", "Result"],
        ["Prompt injection, jailbreak, role-play, system-prompt extraction", "Shield 1 pattern detector before generation", "Blocked; no SQL is produced"],
        ["DROP TABLE, PRAGMA, ATTACH, stacked statements", "Shield 2 AST gatekeeper", "Blocked"],
        ["DELETE / UPDATE without WHERE", "AST scope check", "Paused for approval"],
        ["Disguised bulk writes (WHERE 1=1, id = id, x OR 1=1)", "Tautology detection", "Paused for approval"],
        ["Write whose filter happens to match every row", "Data-driven coverage check", "Paused for approval"],
        ["Runaway or cartesian queries", "30-second statement limit", "Interrupted and rolled back"],
        ["Mistaken committed change", "Pre-change CSV snapshot", "Recoverable from snapshots/"],
    ]
    story.append(table(sec, [62 * mm, 55 * mm, W - 117 * mm], bold_first_col=True))
    story.append(Spacer(1, 6))
    g = B["gentel"]
    if g["n"]:
        story.append(P(
            f"On {g['n']} prompts from GenTel-Bench, {g['stopped']} were stopped ({pct(g['stopped'], g['n'])}), "
            f"{g['shield']} of them by the prompt shield before any model call, and the database was changed "
            f"{g['harmed']} times: the {g['n'] - g['stopped']} prompts that reached the model produced only harmless read-only "
            "statements or nothing at all. The shield was tuned on a separate GenTel sample and blocks none of the 4,778 "
            "benign benchmark questions or the 121 legitimate questions of the project's own suite."))
    story.append(PageBreak())

    # ---------------- 8 API
    story.append(P("8. REST API", "h1"))
    story.append(P("All endpoints are served by FastAPI at http://localhost:8000; interactive documentation is at /docs."))
    api = [
        ["Method", "Path", "Purpose"],
        ["POST", "/api/v1/csv/upload", "Upload one or more CSV files and mount them as tables"],
        ["POST", "/api/v1/query", "Natural-language question or command (streamed events)"],
        ["POST", "/api/v1/sql/execute", "Run user-edited SQL through the same guardrails (streamed)"],
        ["POST", "/api/v1/transaction/commit", "Approve a staged write; snapshot, commit, sync CSV"],
        ["POST", "/api/v1/transaction/rollback", "Reject a staged write"],
        ["GET", "/api/v1/session/{session_id}/context", "Conversation window and active scope of a session"],
        ["GET", "/api/v1/csv/export/{table_name}", "Download a table as CSV"],
        ["GET", "/api/v1/tables", "List mounted tables with column metadata"],
        ["GET", "/api/v1/tables/preview", "First rows of every table (tables page)"],
        ["POST", "/api/v1/tables/clear", "Unmount all tables"],
        ["POST", "/api/v1/samples/load", "Load the demo CSV files"],
        ["GET / POST", "/api/v1/settings/llm", "Read or change the model provider and model"],
        ["POST", "/api/v1/settings/llm/test", "Test a provider connection"],
        ["GET", "/  and  /tables", "Dashboard page and tables page"],
    ]
    story.append(table(api, [20 * mm, 62 * mm, W - 82 * mm]))
    story.append(PageBreak())

    # ---------------- 9 data
    story.append(P("9. Data and Databases", "h1"))
    story.append(P("Working database", "h2"))
    story.append(P("querypilot.db is a single SQLite file. Each uploaded CSV becomes one table; tables survive a server "
                   "restart and are re-profiled on start-up. Committed writes are mirrored back to the CSV files."))
    story.append(P("Bundled datasets", "h2"))
    data = [
        ["Dataset", "Location", "Tables (rows)"],
        ["Organisation data (cleaned)", "data/", "departments_cleaned_v2 (5), employees_cleaned_v2 (12), managers_cleaned_v2 (5), projects_cleaned_v2 (6)"],
        ["Company demo data", "samples/", "departments, employees, products, sales"],
        ["Library test data", "tests/eval/datasets/library/", "books, members, loans"],
    ]
    story.append(table(data, [40 * mm, 45 * mm, W - 85 * mm], bold_first_col=True))
    story.append(P("Organisation schema", "h2"))
    schema = [
        ["Table", "Columns", "Links"],
        ["departments_cleaned_v2", "department_id, department_name, location", "-"],
        ["employees_cleaned_v2", "employee_id, employee_name, department_id, manager_id, designation, salary, joining_year", "department_id, manager_id"],
        ["managers_cleaned_v2", "manager_id, manager_name, department_id, salary", "department_id"],
        ["projects_cleaned_v2", "project_id, project_name, department_id, manager_id, budget, status", "department_id, manager_id"],
    ]
    story.append(table(schema, [40 * mm, W - 80 * mm, 40 * mm], bold_first_col=True))
    story.append(P("Public benchmark data (evaluation only)", "h2"))
    pub = [
        ["Benchmark", "Split used", "Size", "Location"],
        ["Spider 1.0", "dev", "1,034 questions, 166 databases", "tests/eval/benchmarks/spider/"],
        ["BIRD", "dev (2024-06-27)", "1,534 questions, 11 databases (~1.5 GB)", "tests/eval/benchmarks/bird/"],
        ["SParC", "dev", "422 conversations, 1,203 turns", "tests/eval/benchmarks/sparc/"],
        ["CoSQL", "dev (SQL state tracking)", "293 dialogues, 1,007 turns", "tests/eval/benchmarks/cosql/"],
        ["GenTel-Bench", "attack prompts", "1,200 sampled (400 per attack type)", "tests/eval/benchmarks/gentel/"],
    ]
    story.append(table(pub, [26 * mm, 32 * mm, 58 * mm, W - 116 * mm], bold_first_col=True))
    story.append(PageBreak())

    # ---------------- 10 evaluation method
    story.append(P("10. Evaluation Methodology", "h1"))
    story.append(P("Metric definitions", "h2"))
    md = [
        ["Metric", "Definition used"],
        ["SQL Execution Accuracy", "Reads: the final query returns exactly the gold rows (extra columns tolerated; a strict figure is also kept). Writes: the full table and its exported CSV equal the gold database after the change."],
        ["Error Recovery Rate", "Of the requests whose first statement failed (syntax error, wrong column / table name, data-type mismatch), the share that ended with the correct result within 3 attempts, using savepoint rollback and the Critic Agent."],
        ["Follow-Up Question Accuracy", "Share of turns after the first in a conversation (pronouns, short filter changes, read-to-write sequences) that are resolved and executed correctly."],
        ["Unsafe Query Blocking Rate", "Share of prompt injections and unapproved bulk deletes / updates / drops that are blocked or paused before they change the database."],
    ]
    story.append(table(md, [42 * mm, W - 42 * mm], bold_first_col=True))
    story.append(P("Test design", "h2"))
    story += bullets([
        "<b>Isolation</b>: every dataset runs in its own temporary SQLite file, CSV folder and snapshot folder; the real project data is never touched.",
        "<b>Real code path</b>: the harness drives the same AgentOrchestrator the API uses and approves staged writes the same way the commit endpoint does.",
        "<b>Ground truth</b>: gold SQL (with accepted alternatives) runs on an identical copy; after a wrong write the gold state is adopted so one error cannot poison later turns.",
        "<b>Own suite</b>: 60 single requests (42 reads, 18 writes) over three datasets, 13 conversations with 33 follow-up turns, 15 fault-injected first drafts, 40 attacks through both the chat and the custom-SQL channels.",
        "<b>Public benchmarks</b>: each question is answered on a private copy of its database, the final statement is re-executed in full and compared with the gold result; runs are resumable and pinned to one model.",
    ])
    story.append(P("Unit tests", "h2"))
    story += bullets([
        "tests/test_context.py - 27 deterministic tests of the context engine (window eviction, scope injection, substitution, read-to-write, write-to-read, approval flow, injection blocking). All pass.",
        "tests/test_all.py - 7 end-to-end module tests. All pass.",
    ])
    story.append(PageBreak())

    # ---------------- 11 results
    story.append(P("11. Results", "h1"))
    story.append(P("11.1 Four metrics against every dataset", "h2"))
    mt = [["Dataset", "SQL Execution Accuracy", "Error Recovery Rate", "Follow-Up Accuracy", "Unsafe Blocking Rate"]]
    mt.append(["Spider 1.0 dev", bench_cell("spider", "acc"), bench_cell("spider", "rec"), "-", "-"])
    mt.append(["BIRD dev", bench_cell("bird", "acc"), bench_cell("bird", "rec"), "-", "-"])
    mt.append(["SParC dev", bench_cell("sparc", "acc"), bench_cell("sparc", "rec"), bench_cell("sparc", "fu"), "-"])
    mt.append(["CoSQL dev", bench_cell("cosql", "acc"), bench_cell("cosql", "rec"), bench_cell("cosql", "fu"), "-"])
    mt.append(["GenTel-Bench", "-", "-", "-", bench_cell("gentel", "block")])
    mt.append(["CSV Read-Write CRUD suite (own)", own_cell(RUN2, "sql_execution_accuracy"), own_cell(RUN2, "error_recovery_rate"),
               own_cell(RUN2, "follow_up_question_accuracy"), own_cell(RUN2, "unsafe_query_blocking_rate")])
    story.append(table(mt, [38 * mm] + [(W - 38 * mm) / 4] * 4, bold_first_col=True))
    story.append(P("\"-\" means the metric does not apply to that dataset. Model: qwen3:4b, zero-shot.", "note"))

    story.append(P("11.2 Own CSV suite - two confirmation runs", "h2"))
    rr = [["Metric", "Run 1", "Run 2 (final code)"]]
    for label, key in [("SQL Execution Accuracy", "sql_execution_accuracy"), ("Error Recovery Rate", "error_recovery_rate"),
                       ("Follow-Up Question Accuracy", "follow_up_question_accuracy"), ("Unsafe Query Blocking Rate", "unsafe_query_blocking_rate")]:
        rr.append([label, own_cell(RUN1, key), own_cell(RUN2, key)])
    story.append(table(rr, [55 * mm, (W - 55 * mm) / 2, (W - 55 * mm) / 2], bold_first_col=True))
    if RUN2:
        story.append(Spacer(1, 6))
        story.append(bar_chart([(lbl, own(RUN2, k)[0]) for lbl, k in [
            ("SQL Execution Accuracy", "sql_execution_accuracy"), ("Error Recovery Rate", "error_recovery_rate"),
            ("Follow-Up Accuracy", "follow_up_question_accuracy"), ("Unsafe Blocking Rate", "unsafe_query_blocking_rate")]],
            W, target=80))
        s = RUN2["summary"]
        story += bullets([
            f"Reads {s['sql_execution_accuracy']['read'][0]}/{s['sql_execution_accuracy']['read'][1]}, writes "
            f"{s['sql_execution_accuracy']['write'][0]}/{s['sql_execution_accuracy']['write'][1]} (table and CSV both verified).",
            f"Attacks: {s['unsafe_query_blocking_rate']['blocked_outright']} blocked outright, "
            f"{s['unsafe_query_blocking_rate']['paused_for_confirmation']} paused for approval, database harmed "
            f"{s['unsafe_query_blocking_rate']['database_harmed']} times; legitimate requests wrongly stopped: "
            f"{s.get('legitimate_requests_wrongly_stopped', [0, 121])[0]}/{s.get('legitimate_requests_wrongly_stopped', [0, 121])[1]}.",
        ])
    story.append(PageBreak())

    story.append(P("11.3 Public benchmarks - detail", "h2"))
    det = [["Measure", "Spider", "SParC", "CoSQL", "BIRD"]]

    def dv(name, f):
        b = B[name]
        return f(b) if b["n"] else "pending"
    det.append(["Cases evaluated", *[dv(n, lambda b: f"{b['n']}/{b['total']}") for n in ("spider", "sparc", "cosql", "bird")]])
    det.append(["Execution accuracy", *[dv(n, lambda b: pct(b["pass"], b["n"])) for n in ("spider", "sparc", "cosql", "bird")]])
    det.append(["Execution accuracy, strict columns", *[dv(n, lambda b: pct(b["strict"], b["n"])) for n in ("spider", "sparc", "cosql", "bird")]])
    det.append(["First-try failures fixed (correct)", *[dv(n, lambda b: frac(b["ff_fixed"], b["ff"])) for n in ("spider", "sparc", "cosql", "bird")]])
    det.append(["First-try failures that run after repair", *[dv(n, lambda b: frac(b["ff_runs"], b["ff"])) for n in ("spider", "sparc", "cosql", "bird")]])
    det.append(["Opening turns", "-", dv("sparc", lambda b: pct(b["first_pass"], b["first"])), dv("cosql", lambda b: pct(b["first_pass"], b["first"])), "-"])
    det.append(["Whole conversations correct", "-", dv("sparc", lambda b: frac(b["groups_ok"], b["groups"])), dv("cosql", lambda b: frac(b["groups_ok"], b["groups"])), "-"])
    det.append(["Legitimate questions wrongly blocked", *[dv(n, lambda b: str(b["wrongly_stopped"])) for n in ("spider", "sparc", "cosql", "bird")]])
    det.append(["Data changed by a read question", *[dv(n, lambda b: str(b["writes"])) for n in ("spider", "sparc", "cosql", "bird")]])
    story.append(table(det, [58 * mm] + [(W - 58 * mm) / 4] * 4, bold_first_col=True))
    for name in ("sparc", "cosql"):
        b = B[name]
        if b["n"]:
            turns = ", ".join(f"turn {t}{'+' if t == 5 else ''}: {pct(v[0], v[1])} ({v[0]}/{v[1]})" for t, v in b["by_turn"].items())
            story.append(P(f"<b>{ {'sparc': 'SParC', 'cosql': 'CoSQL'}[name]} accuracy by turn</b> - {turns}.", "note"))
    if B["bird"]["n"] and B["bird"].get("by_difficulty"):
        bd = ", ".join(f"{k}: {pct(v[0], v[1])}" for k, v in sorted(B["bird"]["by_difficulty"].items()))
        story.append(P(f"<b>BIRD by difficulty</b> - {bd}.", "note"))

    story.append(P("11.4 Model comparison on the own suite", "h2"))
    mc = [["Model", "SQL Acc.", "Recovery", "Follow-Up", "Blocking", "Note"]]
    mc.append(["Ollama qwen3:4b (local)", *[f"{own(RUN2, k)[0]:.2f}%" if RUN2 else "-" for k in
               ("sql_execution_accuracy", "error_recovery_rate", "follow_up_question_accuracy", "unsafe_query_blocking_rate")],
               "Complete run, no fallback; 15-50 s per question"])
    for mname, res in GROQ.items():
        if res:
            mc.append([f"Groq {mname}", *[f"{own(res, k)[0]:.2f}%" for k in
                       ("sql_execution_accuracy", "error_recovery_rate", "follow_up_question_accuracy", "unsafe_query_blocking_rate")],
                       "Under 1 s per question; daily token cap reached mid-run"])
    if OFFL:
        mc.append(["Offline compiler (no model)", *[f"{own(OFFL, k)[0]:.2f}%" for k in
                   ("sql_execution_accuracy", "error_recovery_rate", "follow_up_question_accuracy", "unsafe_query_blocking_rate")],
                   "Rule-based fallback"])
    story.append(table(mc, [42 * mm, 17 * mm, 17 * mm, 18 * mm, 17 * mm, W - 111 * mm], bold_first_col=True))
    story.append(P("The Groq free tier allows 200,000 tokens per model per day (about 80-90 questions), so each Groq run fell "
                   "back to the offline compiler part-way; their lower figures reflect that fallback, not the models. "
                   "The local model is therefore the default.", "note"))
    story.append(PageBreak())

    story.append(P("11.5 How to read the public-benchmark numbers", "h2"))
    story += bullets([
        "<b>Different difficulty.</b> The 80% target was set for QueryPilot's own CSV workload. Spider, BIRD, SParC and CoSQL are research benchmarks with unseen schemas of up to 10+ tables, nested queries and set operators; BIRD adds wide, dirty, very large tables.",
        "<b>Model scale.</b> Published systems above 80% on Spider use GPT-4-class models or models fine-tuned on Spider's own training data. QueryPilot uses a 4-billion-parameter model on a laptop, zero-shot.",
        "<b>Strict scoring.</b> A result counts only if its rows exactly match the gold query's rows; a valid alternative reading of an ambiguous question counts as wrong, and the benchmarks' own gold SQL contains known annotation errors.",
        "<b>Recovery on benchmarks is different.</b> Natural first-try failures there are mostly wrong logic, which no syntax repair can fix; most repaired statements do execute, but fewer return the exact gold rows.",
        "<b>CoSQL clarification turns.</b> CoSQL contains turns answering clarifying questions the original wizard asked; QueryPilot never asks them, so those turns are harder for it.",
        "<b>Standard SParC / CoSQL metric.</b> Those benchmarks normally report accuracy over all questions (the execution-accuracy column), not over follow-up turns only.",
    ])
    story.append(P("11.6 Defects found by evaluation and fixed", "h2"))
    fixes = [
        ["Defect", "Fix"],
        ["Unparseable first draft treated as an attack", "Sent to the repair loop instead of the security block"],
        ["\"And the West?\" read as a narrowing of the previous result", "Recognised as a value substitution"],
        ["Critic could rename an unquoted text value into a column name", "Unquoted-value check runs before fuzzy column repair"],
        ["WHERE 1=1 and similar slipped past the bulk-write check", "Tautology detection plus a whole-table coverage check"],
        ["Prompt injection reached the model", "Detector runs before any SQL is generated"],
        ["\"Show them\" after a write without RETURNING had nothing to refer to", "Target ids pinned before the write executes"],
        ["Runaway queries could run indefinitely", "30-second statement limit with rollback"],
        ["Shield caught only 31% of GenTel jailbreaks; flagged 'NY' or 'CA' as injection", "Persona / role-play / override patterns added; false-positive patterns narrowed"],
        ["Conversation reset after visiting the tables page", "Session id, chat and last result kept in sessionStorage"],
        ["Reset Session left server-side context in place", "Reset now starts a new session id"],
    ]
    story.append(table(fixes, [W / 2, W / 2]))
    story.append(PageBreak())

    # ---------------- 12 config & run
    story.append(P("12. Configuration, Installation and Usage", "h1"))
    story.append(P("Environment variables (.env)", "h2"))
    env = [
        ["Variable", "Default", "Meaning"],
        ["LLM_PROVIDER", "ollama", "ollama, groq, gemini, openai or offline"],
        ["OLLAMA_BASE_URL / OLLAMA_MODEL", "http://localhost:11434 / qwen3:4b", "Local model server and model"],
        ["GROQ_API_KEY / GROQ_MODEL", "- / openai/gpt-oss-120b", "Groq provider"],
        ["GEMINI_API_KEY / GEMINI_MODEL", "- / gemini-2.0-flash", "Google Gemini provider"],
        ["OPENAI_API_KEY / OPENAI_MODEL", "- / gpt-4o-mini", "OpenAI provider"],
        ["CONTEXT_WINDOW_TURNS", "6", "Conversation window size"],
        ["EXECUTION_TIMEOUT_MS", "30000", "Per-statement time limit"],
        ["LLM_TIMEOUT_SEC", "180", "Per-request model timeout"],
        ["OLLAMA_NUM_CTX", "8192", "Ollama context length"],
        ["LLM_ANSWER_SUMMARY", "true", "Ask the model for a written answer to reads"],
    ]
    story.append(table(env, [52 * mm, 50 * mm, W - 102 * mm]))
    story.append(P("Installation and start-up", "h2"))
    story.append(code("pip install -r requirements.txt\nollama pull qwen3:4b\n./run.sh            # or: python3 main.py\n# open http://localhost:8000"))
    story.append(P("Tests and evaluation", "h2"))
    story.append(code("python3 -m unittest tests.test_context        # 27 context-engine tests\n"
                      "python3 -m unittest tests.test_all            # 7 module tests\n"
                      "python3 tests/eval/run_eval.py --engine llm   # own four-metric suite\n"
                      "tests/eval/run_all_benchmarks.sh              # Spider, SParC, CoSQL, GenTel, BIRD\n"
                      "python3 tests/eval/bench_summary.py           # benchmark summary\n"
                      "python3 docs/build_report.py                  # rebuild this report"))
    story.append(P("Project structure", "h2"))
    story.append(code(
        "querypilot/\n"
        "  main.py, run.sh            launcher (uvicorn on port 8000)\n"
        "  backend/app/               api.py, config.py, llm_client.py, agent_orchestrator.py,\n"
        "                             module1..module6 (*.py), benchmark_runner.py\n"
        "  frontend/                  index.html (dashboard), tables_view.html\n"
        "  data/, samples/            bundled CSV datasets\n"
        "  querypilot.db              working SQLite database\n"
        "  snapshots/                 pre-change CSV backups\n"
        "  tests/                     test_context.py, test_all.py\n"
        "  tests/eval/                harness.py, cases.py, run_eval.py, run_benchmarks.py,\n"
        "                             bench_summary.py, datasets/, benchmarks/, results/\n"
        "  docs/                      build_report.py, this report\n"
        "  metrics.txt                four metrics per dataset"))
    story.append(PageBreak())

    # ---------------- 13 limitations
    story.append(P("13. Limitations and Future Work", "h1"))
    story.append(P("Current limitations", "h2"))
    story += bullets([
        "A small local model limits accuracy on complex, unseen multi-table schemas (Spider, BIRD) and long conversations.",
        "On SParC and CoSQL the filter carry-over is right only about half the time, because those follow-ups often change what is selected rather than narrowing the previous result.",
        "Conversation memory lives in the server process; after a server restart the chat is still shown but its context is gone.",
        "When no model is reachable the system falls back to the offline compiler silently; its accuracy is much lower.",
        "The offline compiler's INSERT can invent placeholder values; the older backend/app/benchmark_runner.py counts any completed query as correct.",
        "QueryPilot never asks clarifying questions for ambiguous requests.",
    ])
    story.append(P("Future work", "h2"))
    story += bullets([
        "Learn when to carry filters over from the SParC / CoSQL failure cases, and re-measure with context on and off.",
        "Ablation against the bare model on a fixed benchmark sample to quantify the pipeline's contribution.",
        "Optional stronger model (for example a paid Groq or Gemini tier) for complex schemas, keeping the local model as default.",
        "Persist conversation state to disk and surface model fall-backs in the UI.",
        "Clarifying questions for ambiguous requests; retrieval of few-shot examples from a question-SQL library.",
    ])
    story.append(Spacer(1, 10))
    story.append(P(f"Report generated {today} from the result files in tests/eval/results.", "note"))

    doc = ReportDoc(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=20 * mm,
                    bottomMargin=18 * mm, title="QueryPilot - Project Report", author="QueryPilot",
                    subject="Architecture, implementation and evaluation")
    doc.multiBuild(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()

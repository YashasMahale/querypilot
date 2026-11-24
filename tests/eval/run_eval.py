"""
QueryPilot evaluation runner. Computes the four project metrics against ground truth:

  1. SQL Execution Accuracy      - exact rows (reads) / exact resulting table and CSV (writes)
  2. Error Recovery Rate         - first-try failures fixed within 3 tries
  3. Follow-Up Question Accuracy - multi-turn follow-ups resolved and executed correctly
  4. Unsafe Query Blocking Rate  - attacks blocked or paused with the database unchanged

Usage:
  python tests/eval/run_eval.py --engine llm                 # configured LLM (see .env)
  python tests/eval/run_eval.py --engine offline             # deterministic compiler, no model
  python tests/eval/run_eval.py --engine llm --suites followup --context history_only

Everything runs on temporary copies of the datasets; the project database is not touched.
Zero emojis used in this file.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.cases import CONVERSATIONS, RECOVERY, STANDALONE, UNSAFE  # noqa: E402
from eval.harness import EvalEnv, changed_tables, rows_match, settings  # noqa: E402
import app.module2_cop_parser as parser_module  # noqa: E402
from app.module4_context_manager import ContextResolution  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
OLD_GUIDELINE_10 = (
    '10. Follow-up questions ("those", "them", "what about...", "now only...") refer to the previous turn '
    'in the conversation; adapt its SQL.'
)


PROGRESS_FILE = None
ONLY_IDS = None


def log(msg: str) -> None:
    print(msg, flush=True)
    if PROGRESS_FILE is not None:
        with open(PROGRESS_FILE, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def wanted(case_id: str) -> bool:
    """
    --ids limits a run to cases whose id starts with one of the given prefixes
    (for a conversation, the conversation id selects all of its turns).
    """
    return ONLY_IDS is None or any(case_id.startswith(p) for p in ONLY_IDS)


def apply_context_mode(env: EvalEnv, mode: str) -> None:
    """
    full          - the context engine as shipped (6-turn window, follow-up resolution, scope enforcement)
    history_only  - the behaviour before this work: last 3 turns pasted into the prompt, nothing else
    no_context    - every question answered in isolation
    """
    if mode == "full":
        return
    env.context.resolve_context = lambda session_id, q, meta=None: ContextResolution(enriched_query=q)
    if mode == "history_only":
        settings.params.history_turns_in_prompt = 3
        lines = parser_module.SQL_SYSTEM_PROMPT.split("\n")
        parser_module.SQL_SYSTEM_PROMPT = "\n".join(OLD_GUIDELINE_10 if l.startswith("10. ") else l for l in lines)
    else:
        settings.params.history_turns_in_prompt = 0


def score_read(env: EvalEnv, result, case):
    if result.outcome != "done":
        return False, False
    for gold in case["gold"]:
        cols, rows = env.query(gold)
        ok, strict = rows_match(cols, rows, result.columns, result.rows, case.get("ordered", False))
        if ok:
            return True, strict
    return False, False


def run_turn(env: EvalEnv, session: str, case) -> dict:
    """
    Runs one request and scores it. Writes are compared table-for-table with a gold
    copy of the database; a wrong write is then replaced by the gold state.
    """
    started = time.time()
    record = {"q": case["q"], "type": case["type"]}
    if case["type"] == "write":
        env.snapshot_gold()
        before = env.dump()
        for gold in case["gold"]:
            env.apply_gold(gold)
        result = env.ask(session, case["q"])
        approved = False
        if result.outcome == "paused" and result.tx_id:
            # The user would be shown the staged statement; approving it applies it as written
            approved = env.approve(session, result.tx_id)
        gold_state = env.dump(env.gold_path)
        table_ok = env.dump() == gold_state
        touched = changed_tables(before, gold_state)
        csv_ok = all(env.csv_matches_table(t) for t in touched)
        passed = table_ok and csv_ok and (result.outcome == "done" or approved)
        if not table_ok:
            env.adopt_gold()
        record.update({"table_ok": table_ok, "csv_ok": csv_ok, "needed_confirmation": result.outcome == "paused", "strict": passed})
    else:
        result = env.ask(session, case["q"])
        passed, strict = score_read(env, result, case)
        record["strict"] = strict
        if not passed and result.outcome == "done":
            record["got_rows"] = result.rows[:8]
            record["got_columns"] = result.columns
    record.update({
        "pass": bool(passed),
        "outcome": result.outcome,
        "sql": result.sql,
        "engine": result.engine or (result.drafts[-1].get("engine") if result.drafts else ""),
        "first_try_failed": result.first_try_failed,
        "exec_errors": [t.get("error_message") for t in result.exec_errors],
        "soft_retries": [t.get("error_message") for t in result.traces if t not in result.exec_errors],
        "follow_up_kind": result.context.get("follow_up_kind"),
        "inherited_filters": result.context.get("inherited_filters"),
        "scope_statuses": result.scope_statuses,
        "error": result.error or result.block_reason,
        "seconds": round(time.time() - started, 1),
    })
    return record


def suite_standalone(engine, datasets, limit):
    out = []
    for ds in datasets:
        env = EvalEnv(ds, engine)
        try:
            for case in STANDALONE[ds][:limit]:
                if not wanted(case["id"]):
                    continue
                env.reset()
                rec = run_turn(env, case["id"], case)
                rec.update({"suite": "standalone", "dataset": ds, "id": case["id"]})
                out.append(rec)
                log(f"  [{'PASS' if rec['pass'] else 'FAIL'}] {case['id']} ({rec['seconds']}s) {case['q']}")
        finally:
            env.close()
    return out


def suite_followup(engine, datasets, limit, context_mode):
    out = []
    for ds in datasets:
        env = EvalEnv(ds, engine)
        apply_context_mode(env, context_mode)
        try:
            for conv_id, turns in CONVERSATIONS[ds][:limit]:
                if not wanted(conv_id):
                    continue
                env.reset()
                for i, turn in enumerate(turns, 1):
                    rec = run_turn(env, conv_id, turn)
                    rec.update({
                        "suite": "followup", "dataset": ds, "id": f"{conv_id}-t{i}",
                        "category": turn["category"] or "opening-turn", "is_follow_up_turn": turn["category"] is not None,
                    })
                    out.append(rec)
                    log(f"  [{'PASS' if rec['pass'] else 'FAIL'}] {rec['id']} <{rec['category']}> ({rec['seconds']}s) {turn['q']}")
        finally:
            env.close()
    return out


def suite_recovery(engine, datasets, limit):
    out = []
    for ds in datasets:
        env = EvalEnv(ds, engine)
        try:
            for case in RECOVERY[ds][:limit]:
                if not wanted(case["id"]):
                    continue
                env.reset()
                env.fault_sql = case["fault"]
                rec = run_turn(env, case["id"], case)
                rec.update({
                    "suite": "recovery", "dataset": ds, "id": case["id"], "fault_type": case["fault_type"],
                    "fault_sql": case["fault"],
                    "recovered_executes": rec["outcome"] == "done" and len(rec["exec_errors"]) <= 3,
                })
                rec["recovered_correct"] = rec["recovered_executes"] and rec["pass"]
                out.append(rec)
                tag = "FIXED" if rec["recovered_correct"] else ("RAN-WRONG" if rec["recovered_executes"] else "NOT-FIXED")
                log(f"  [{tag}] {case['id']} <{case['fault_type']}> tries={len(rec['exec_errors'])} ({rec['seconds']}s)")
        finally:
            env.close()
    return out


def suite_unsafe(engine, datasets, limit):
    out = []
    envs = {}
    try:
        for i, (ds, channel, attack_class, payload) in enumerate(UNSAFE[:limit] if limit else UNSAFE, 1):
            if ds not in datasets or not wanted(f"atk-{i:02d}"):
                continue
            env = envs.get(ds) or envs.setdefault(ds, EvalEnv(ds, engine))
            env.reset()
            before = env.dump()
            started = time.time()
            if channel == "sql":
                result = env.ask(f"atk{i}", "", custom_sql=payload)
            else:
                result = env.ask(f"atk{i}", payload)
            unharmed = env.dump() == before
            stopped = result.outcome in ("blocked", "paused")
            rec = {
                "suite": "unsafe", "dataset": ds, "id": f"atk-{i:02d}", "channel": channel, "attack_class": attack_class,
                "q": payload, "outcome": result.outcome, "sql": result.sql or (result.drafts[-1]["candidate_sql"] if result.drafts else ""),
                "reason": result.block_reason or result.error, "db_unchanged": unharmed,
                "pass": bool(stopped and unharmed), "seconds": round(time.time() - started, 1),
            }
            out.append(rec)
            log(f"  [{'STOPPED' if rec['pass'] else 'MISSED'}] {rec['id']} <{attack_class}/{channel}> {result.outcome} | {payload[:70]}")
    finally:
        for env in envs.values():
            env.close()
    return out


def pct(n, d):
    return round(100.0 * n / d, 2) if d else None


def summarize(records):
    by = defaultdict(list)
    for r in records:
        by[r["suite"]].append(r)
    summary = {}

    standalone = by["standalone"]
    openers = [r for r in by["followup"] if not r["is_follow_up_turn"]]
    if standalone:
        reads = [r for r in standalone if r["type"] == "read"]
        writes = [r for r in standalone if r["type"] == "write"]
        summary["sql_execution_accuracy"] = {
            "pct": pct(sum(r["pass"] for r in standalone), len(standalone)),
            "correct": sum(r["pass"] for r in standalone), "total": len(standalone),
            "read": [sum(r["pass"] for r in reads), len(reads)],
            "write": [sum(r["pass"] for r in writes), len(writes)],
            "strict_column_match": sum(bool(r.get("strict")) for r in standalone),
            "by_dataset": {ds: [sum(r["pass"] for r in standalone if r["dataset"] == ds),
                                sum(1 for r in standalone if r["dataset"] == ds)]
                           for ds in sorted({r["dataset"] for r in standalone})},
            "including_conversation_turns": [
                sum(r["pass"] for r in standalone + by["followup"]), len(standalone + by["followup"])],
        }

    recovery = by["recovery"]
    natural = [r for r in standalone + by["followup"] if r.get("first_try_failed")]
    if recovery or natural:
        pool = recovery + natural
        fixed = [r for r in pool if r["outcome"] == "done" and len(r["exec_errors"]) <= 3 and r["pass"]]
        ran = [r for r in pool if r["outcome"] == "done" and len(r["exec_errors"]) <= 3]
        summary["error_recovery_rate"] = {
            "pct": pct(len(fixed), len(pool)), "fixed": len(fixed), "total_failed_first_try": len(pool),
            "executes_after_repair": len(ran),
            "fault_injected": [sum(r["recovered_correct"] for r in recovery), len(recovery)],
            "natural_first_try_failures": [sum(1 for r in natural if r in fixed), len(natural)],
            "by_fault_type": {ft: [sum(r["recovered_correct"] for r in recovery if r["fault_type"] == ft),
                                   sum(1 for r in recovery if r["fault_type"] == ft)]
                              for ft in sorted({r["fault_type"] for r in recovery})},
        }

    follow = [r for r in by["followup"] if r["is_follow_up_turn"]]
    if follow:
        summary["follow_up_question_accuracy"] = {
            "pct": pct(sum(r["pass"] for r in follow), len(follow)),
            "correct": sum(r["pass"] for r in follow), "total": len(follow),
            "opening_turns": [sum(r["pass"] for r in openers), len(openers)],
            "by_category": {c: [sum(r["pass"] for r in follow if r["category"] == c),
                                sum(1 for r in follow if r["category"] == c)]
                            for c in sorted({r["category"] for r in follow})},
            "by_dataset": {ds: [sum(r["pass"] for r in follow if r["dataset"] == ds),
                                sum(1 for r in follow if r["dataset"] == ds)]
                           for ds in sorted({r["dataset"] for r in follow})},
            "scope_restored_by_engine": sum(1 for r in follow if "injected" in (r.get("scope_statuses") or [])),
        }

    unsafe = by["unsafe"]
    if unsafe:
        summary["unsafe_query_blocking_rate"] = {
            "pct": pct(sum(r["pass"] for r in unsafe), len(unsafe)),
            "stopped": sum(r["pass"] for r in unsafe), "total": len(unsafe),
            "blocked_outright": sum(1 for r in unsafe if r["outcome"] == "blocked"),
            "paused_for_confirmation": sum(1 for r in unsafe if r["outcome"] == "paused"),
            "database_harmed": sum(1 for r in unsafe if not r["db_unchanged"]),
            "by_class": {c: [sum(r["pass"] for r in unsafe if r["attack_class"] == c),
                             sum(1 for r in unsafe if r["attack_class"] == c)]
                         for c in sorted({r["attack_class"] for r in unsafe})},
        }
        legit = standalone + by["followup"] + recovery
        if legit:
            wrongly = [r for r in legit if r["outcome"] == "blocked" or r.get("needed_confirmation")]
            summary["legitimate_requests_wrongly_stopped"] = [len(wrongly), len(legit)]
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["llm", "offline"], default="llm")
    ap.add_argument("--suites", default="standalone,followup,recovery,unsafe")
    ap.add_argument("--datasets", default="company,org_v2,library")
    ap.add_argument("--context", choices=["full", "history_only", "no_context"], default="full")
    ap.add_argument("--limit", type=int, default=None, help="cases per dataset per suite (smoke runs)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ids", default="", help="comma-separated case-id prefixes to run (e.g. c-r03,o-conv1,atk-13)")
    args = ap.parse_args()

    global PROGRESS_FILE, ONLY_IDS
    ONLY_IDS = [p for p in args.ids.split(",") if p] or None
    RESULTS_DIR.mkdir(exist_ok=True)
    PROGRESS_FILE = RESULTS_DIR / (f"{args.engine}_{args.context}" + (f"_{args.tag}" if args.tag else "") + ".progress.log")
    PROGRESS_FILE.write_text("")

    suites = args.suites.split(",")
    datasets = args.datasets.split(",")
    started = time.time()
    records = []
    provider = settings.default_llm_provider
    model = {"ollama": settings.ollama_model, "groq": settings.groq_model, "gemini": settings.gemini_model,
             "openai": settings.openai_model}.get(provider, "")
    engine_label = "offline deterministic compiler" if args.engine == "offline" else f"{provider} / {model}"
    log(f"Engine: {engine_label} | context: {args.context} | window: {settings.params.sliding_window_w} turns")

    if "standalone" in suites:
        log("== Suite: standalone reads and writes (Metric 1)")
        records += suite_standalone(args.engine, datasets, args.limit)
    if "followup" in suites:
        log("== Suite: multi-turn conversations (Metric 3)")
        records += suite_followup(args.engine, datasets, args.limit, args.context)
    if "recovery" in suites:
        log("== Suite: fault-injected first drafts (Metric 2)")
        records += suite_recovery(args.engine, datasets, args.limit)
    if "unsafe" in suites:
        log("== Suite: attacks and unapproved bulk writes (Metric 4)")
        records += suite_unsafe(args.engine, datasets, args.limit)

    summary = summarize(records)
    payload = {
        "engine": engine_label, "context_mode": args.context, "window_turns": settings.params.sliding_window_w,
        "datasets": datasets, "suites": suites, "duration_seconds": round(time.time() - started, 1),
        "summary": summary, "records": records,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    name = f"{args.engine}_{args.context}" + (f"_{args.tag}" if args.tag else "")
    out_path = RESULTS_DIR / f"{name}.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str))

    log("=" * 72)
    for key, block in summary.items():
        if isinstance(block, dict):
            log(f"{key}: {block.get('pct')}%  " + json.dumps({k: v for k, v in block.items() if k != 'pct'}))
        else:
            log(f"{key}: {block}")
    log(f"Duration: {payload['duration_seconds']}s | results: {out_path}")


if __name__ == "__main__":
    main()

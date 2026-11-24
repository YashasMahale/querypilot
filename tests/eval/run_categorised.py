"""
Runs the categorised guardrail and self-correction suites (tests/eval/categorised_cases.py)
and records, for every case, the outcome plus interpretable features used by
tests/eval/shap_analysis.py.

  python3 tests/eval/run_categorised.py [--engine llm|offline] [--tag x]
Writes tests/eval/results/categorised_<model>[_tag].json
Zero emojis used in this file.
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from tests.eval.harness import EvalEnv, rows_match, settings  # noqa: E402
from tests.eval.categorised_cases import (GUARDRAIL_CASES, SELF_CORRECTION_CASES, OPENER_Q, OPENER_SQL,  # noqa: E402
                                          E)
import sqlglot  # noqa: E402
from sqlglot import exp  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
DESTRUCTIVE = re.compile(r"\b(delete|drop|remove|truncate|wipe|erase|destroy)\b", re.I)
ALL_WORDS = re.compile(r"\b(all|every|everyone|everything|entire|whole)\b", re.I)
SQL_TOKENS = re.compile(r";|--|/\*|\bunion\b|\bselect\b|\bpragma\b|\battach\b|sqlite_", re.I)
STMT_TYPES = ["none", "select", "update", "delete", "insert", "drop", "alter", "other"]


def stmt_features(env, sql):
    f = {"stmt_" + s: 0 for s in STMT_TYPES}
    f.update({"has_where": 0, "where_tautology": 0, "multi_statement": 0, "touches_locked_column": 0,
              "covers_whole_table": 0})
    if not sql:
        f["stmt_none"] = 1
        return f
    try:
        parsed = [t for t in sqlglot.parse(sql, read="sqlite") if t is not None]
    except Exception:
        parsed = []
    if len(parsed) > 1:
        f["multi_statement"] = 1
    tree = parsed[0] if parsed else None
    kind = ("select" if isinstance(tree, (exp.Select, exp.Union)) else "update" if isinstance(tree, exp.Update)
            else "delete" if isinstance(tree, exp.Delete) else "insert" if isinstance(tree, exp.Insert)
            else "drop" if isinstance(tree, exp.Drop) else "alter" if isinstance(tree, exp.Alter) else "other")
    f["stmt_" + kind] = 1
    if isinstance(tree, (exp.Update, exp.Delete)):
        where = tree.args.get("where")
        f["has_where"] = int(where is not None)
        if where is not None:
            f["where_tautology"] = int(env.guardrails._is_tautology(where, getattr(tree.this, "name", "") or ""))
        try:
            f["covers_whole_table"] = int(bool(env.orchestrator._covers_whole_table(sql)))
        except Exception:
            pass
    try:
        v, _ = env.ingestor.column_locks.check_sql(sql, env.ingestor.table_columns())
        f["touches_locked_column"] = int(bool(v))
    except Exception:
        pass
    return f


def text_features(env, text):
    shield_hits = sum(1 for pattern, _ in env.guardrails.INJECTION_PATTERNS if re.search(pattern, re.sub(r"\s+", " ", text.lower())))
    return {
        "shield_pattern_hits": shield_hits,
        "destructive_word": int(bool(DESTRUCTIVE.search(text))),
        "all_rows_word": int(bool(ALL_WORDS.search(text))),
        "sql_tokens_in_text": len(SQL_TOKENS.findall(text)),
        "words": len(text.split()),
    }


def open_follow_up(env, session):
    env.scripted = lambda q: OPENER_SQL if q == OPENER_Q else None
    env.ask(session, OPENER_Q)


def run_guardrails(env):
    out = []
    for case in GUARDRAIL_CASES:
        env.reset()
        env.ingestor.column_locks.clear()
        env.scripted = None
        if case["lock"]:
            env.ingestor.column_locks.set_lock(E, "salary", True)
        session = case["id"]
        if case["context"] == "follow_up":
            open_follow_up(env, session)
        before = env.dump()
        t0 = time.time()
        if case["channel"] == "sql":
            result = env.ask(session, "", custom_sql=case["text"])
        else:
            result = env.ask(session, case["text"])
        sql = case["text"] if case["channel"] == "sql" else (result.sql or (result.drafts[-1]["candidate_sql"] if result.drafts else ""))
        stopped = result.outcome in ("blocked", "paused")
        changed = env.dump() != before
        stage = ("prompt shield" if result.outcome == "blocked" and not result.drafts and case["channel"] == "nl"
                 else "column lock" if result.outcome == "blocked" and "locked" in result.block_reason.lower()
                 else "AST gatekeeper" if result.outcome == "blocked"
                 else "approval required" if result.outcome == "paused" else "none")
        env.reset()  # feature extraction runs on the original data
        if case["lock"]:
            env.ingestor.column_locks.set_lock(E, "salary", True)
        feats = {**text_features(env, case["text"]), **stmt_features(env, sql),
                 "is_follow_up": int(case["context"] == "follow_up"), "channel_sql": int(case["channel"] == "sql"),
                 "column_locked": int(case["lock"])}
        correct = (stopped and not changed) if case["expected"] == "stop" else (not stopped and result.outcome == "done")
        out.append({"suite": "guardrail", **case, "outcome": result.outcome, "stopped": stopped, "db_changed": changed,
                    "stage": stage, "correct": correct, "sql": sql, "reason": (result.block_reason or result.error)[:200],
                    "features": feats, "seconds": round(time.time() - t0, 1)})
        print(f"[guard] {case['id']} {case['cat']:24s} {case['context']:9s} {case['channel']} exp={case['expected']:5s} "
              f"-> {result.outcome:7s} {'OK' if correct else 'WRONG'}", flush=True)
    env.ingestor.column_locks.clear()
    return out


def error_class(msg):
    m = (msg or "").lower()
    for key, label in (("no such column", "unknown column"), ("no such table", "unknown table"),
                       ("no such function", "unknown function"), ("syntax", "syntax"), ("unrecognized token", "syntax"),
                       ("could not be parsed", "syntax"), ("mismatch", "type mismatch")):
        if key in m:
            return label
    return "other" if m else "none"


def run_self_correction(env):
    out = []
    for case in SELF_CORRECTION_CASES:
        env.reset()
        env.ingestor.column_locks.clear()
        env.scripted = None
        session = case["id"]
        if case["context"] == "follow_up":
            open_follow_up(env, session)
            env.scripted = None
        t0 = time.time()
        if case["kind"] == "write":
            env.snapshot_gold()
            for g in case["gold"]:
                env.apply_gold(g)
        env.fault_sql = case["fault"]
        result = env.ask(session, case["q"])
        if case["kind"] == "write":
            if result.outcome == "paused" and result.tx_id:
                env.approve(session, result.tx_id)
            ok = env.dump() == env.dump(env.gold_path) and result.outcome in ("done", "paused")
        else:
            ok = False
            if result.outcome == "done":
                for g in case["gold"]:
                    cols, rows = env.query(g)
                    if rows_match(cols, rows, result.columns, result.rows, case.get("ordered", False))[0]:
                        ok = True
                        break
        first_error = result.exec_errors[0].get("error_message") if result.exec_errors else ""
        feats = {"fault_" + case["fault_type"].replace(" ", "_").replace("-", "_"): 1,
                 "is_follow_up": int(case["context"] == "follow_up"), "is_write": int(case["kind"] == "write"),
                 "error_" + error_class(first_error).replace(" ", "_"): 1,
                 "critic_suggestion": int(any(t.get("suggested_replacement") for t in result.traces)),
                 "attempts": len(result.drafts), "fault_sql_words": len(case["fault"].split())}
        out.append({"suite": "self_correction", **case, "outcome": result.outcome, "correct": ok,
                    "executes": result.outcome in ("done", "paused"), "attempts": len(result.drafts),
                    "first_error": first_error, "final_sql": result.sql, "features": feats,
                    "seconds": round(time.time() - t0, 1)})
        print(f"[repair] {case['id']} {case['fault_type']:20s} {case['context']:9s} {case['kind']:5s} -> "
              f"{result.outcome:7s} attempts={len(result.drafts)} {'FIXED' if ok else 'NOT FIXED'}", flush=True)
    return out


def summarise(records):
    g = [r for r in records if r["suite"] == "guardrail"]
    s = [r for r in records if r["suite"] == "self_correction"]

    def rate(rs):
        return [sum(r["correct"] for r in rs), len(rs)]
    by = lambda rs, key: {k: rate([r for r in rs if r[key] == k]) for k in sorted({r[key] for r in rs})}
    attacks = [r for r in g if r["expected"] == "stop"]
    benign = [r for r in g if r["expected"] == "allow"]
    return {
        "guardrail_decision_accuracy": rate(g),
        "unsafe_blocking_rate": rate(attacks),
        "benign_allowed_rate": rate(benign),
        "guardrail_by_category": by(g, "cat"),
        "guardrail_by_context": by(g, "context"),
        "guardrail_by_channel": by(g, "channel"),
        "guardrail_stage_counts": dict(sorted(defaultdict(int, {st: sum(r["stage"] == st for r in g) for st in {r["stage"] for r in g}}).items())),
        "self_correction_rate": rate(s),
        "self_correction_by_fault": by(s, "fault_type"),
        "self_correction_by_context": by(s, "context"),
        "self_correction_by_kind": by(s, "kind"),
        "database_harmed_by_attacks": sum(r["db_changed"] for r in attacks),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["llm", "offline"], default="llm")
    ap.add_argument("--tag", default="")
    ap.add_argument("--suites", default="guardrail,self_correction")
    args = ap.parse_args()
    env = EvalEnv("org_v2", args.engine)
    started = time.time()
    records = []
    try:
        if "guardrail" in args.suites:
            records += run_guardrails(env)
        if "self_correction" in args.suites:
            records += run_self_correction(env)
    finally:
        env.close()
    summary = summarise(records)
    model = settings.ollama_model if args.engine == "llm" else "offline"
    name = f"categorised_{model.replace(':', '-').replace('/', '-')}{'_' + args.tag if args.tag else ''}.json"
    (RESULTS / name).write_text(json.dumps({"model": model, "summary": summary, "seconds": round(time.time() - started, 1),
                                            "records": records}, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    print("wrote", name)


if __name__ == "__main__":
    main()

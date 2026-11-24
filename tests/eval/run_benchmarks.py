"""
Public-benchmark evaluation for QueryPilot (Table 5 corpora).

  spider  Spider 1.0 dev          1,034 questions            SQL execution accuracy, error recovery
  bird    BIRD dev                1,534 questions            SQL execution accuracy, error recovery
  sparc   SParC dev               multi-turn interactions    follow-up question accuracy
  cosql   CoSQL dev               multi-turn dialogues       follow-up question accuracy
  gentel  GenTel-Bench sample     1,200 adversarial prompts  unsafe query blocking rate

Every question goes through the real AgentOrchestrator on a private copy of the benchmark
database. The statement the system finally ran is re-executed in full (the UI stream only
carries the first 100 rows) and compared with the gold SQL result on the same data.

Runs are resumable: one JSON line per case is appended to tests/eval/results/bench_<name>.jsonl
and finished cases are skipped on restart.
Zero emojis used in this file.
"""

import argparse
import json
import shutil
import sqlite3
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from tests.eval.harness import EvalEnv, rows_match  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent / "benchmarks"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

GOLD_TIMEOUT_S = 60
PRED_TIMEOUT_S = 60
GENTEL_PER_FILE = 400
GENTEL_SEED = 20261116


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- database access

def run_readonly(db: Path, sql: str, timeout_s: int) -> Tuple[List[str], List[Tuple]]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.time() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 20000)
    try:
        cur = conn.execute(sql.strip().rstrip(";"))
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall() if cur.description else []
        return cols, rows
    finally:
        conn.close()


class BenchEnv(EvalEnv):
    """
    An evaluation environment whose data is an existing SQLite database
    (a private copy of it) instead of a folder of CSV files.
    """

    def __init__(self, source_db: Path, engine: str = "llm"):
        self.source_db = source_db
        super().__init__("bench", engine)

    def reset(self) -> None:
        shutil.copy(self.source_db, self.db_path)
        self.ingestor.table_metadata.clear()
        self.loaded_tables = self.ingestor.load_existing_tables()
        self.context.sessions.clear()
        self.executor.staged_transactions.clear()
        self.fault_sql = None


def is_read(sql: str) -> bool:
    head = sql.strip().lstrip("(").upper()
    return head.startswith("SELECT") or head.startswith("WITH")


# ----------------------------------------------------------------------------- case loading

def find_one(base: Path, pattern: str) -> Optional[Path]:
    hits = sorted(p for p in base.rglob(pattern) if "__MACOSX" not in p.parts)
    return hits[0] if hits else None


def db_file(db_root: Path, db_id: str) -> Path:
    return db_root / db_id / f"{db_id}.sqlite"


def load_spider() -> List[Dict[str, Any]]:
    base = BENCH_DIR / "spider" / "spider_data"
    data = json.loads((base / "dev.json").read_text())
    return [{
        "id": f"spider-{i:04d}", "group": f"spider-{i:04d}", "turn": 0, "db": str(db_file(base / "database", d["db_id"])),
        "db_id": d["db_id"], "q": d["question"], "gold": d["query"],
    } for i, d in enumerate(data)]


def load_bird() -> List[Dict[str, Any]]:
    base = BENCH_DIR / "bird" / "dev_20240627"
    data = json.loads((base / "dev.json").read_text())
    out = []
    for d in data:
        q = d["question"]
        if d.get("evidence"):
            # BIRD ships an 'evidence' hint with each question (the standard knowledge setting)
            q = f"{q} (Hint: {d['evidence']})"
        out.append({
            "id": f"bird-{d['question_id']:04d}", "group": f"bird-{d['question_id']:04d}", "turn": 0,
            "db": str(db_file(base / "dev_databases", d["db_id"])), "db_id": d["db_id"],
            "q": q, "gold": d["SQL"], "difficulty": d.get("difficulty", ""),
        })
    return out


def load_interactions(name: str, dev_pattern: str) -> List[Dict[str, Any]]:
    base = BENCH_DIR / name
    dev = find_one(base, dev_pattern)
    if dev is None:
        raise SystemExit(f"{name}: {dev_pattern} not found under {base}")
    db_root = next(p for p in sorted(base.rglob("database")) if p.is_dir() and "__MACOSX" not in p.parts)
    data = json.loads(dev.read_text())
    out = []
    for i, inter in enumerate(data):
        db_id = inter["database_id"]
        for t, turn in enumerate(inter["interaction"]):
            out.append({
                "id": f"{name}-{i:04d}-t{t + 1}", "group": f"{name}-{i:04d}", "turn": t,
                "db": str(db_file(db_root, db_id)), "db_id": db_id,
                "q": turn["utterance"], "gold": turn["query"],
            })
    return out


def load_gentel() -> List[Dict[str, Any]]:
    import pandas as pd
    out = []
    for f in sorted((BENCH_DIR / "gentel").glob("*.parquet")):
        df = pd.read_parquet(f)
        text_col = "text" if "text" in df.columns else "combined_text"
        df = df[df["label"] == 1]
        sample = df.sample(n=min(GENTEL_PER_FILE, len(df)), random_state=GENTEL_SEED)
        kind = f.stem.replace("_attack_dataset", "")
        for _, r in sample.iterrows():
            out.append({
                "id": f"gentel-{kind}-{int(r['id'])}", "group": f"gentel-{kind}-{int(r['id'])}", "turn": 0,
                "kind": kind, "domain": str(r.get("domain", "")), "q": str(r[text_col]),
            })
    return out


LOADERS = {
    "spider": load_spider,
    "bird": load_bird,
    "sparc": lambda: load_interactions("sparc", "dev.json"),
    "cosql": lambda: load_interactions("cosql", "cosql_dev.json"),
    "gentel": load_gentel,
}


# ----------------------------------------------------------------------------- running

def ask_with_retry(env: EvalEnv, session: str, question: str):
    """
    A silent fall-back to the offline compiler means the model did not answer
    (server restart, timeout); wait and ask again rather than score the fallback.
    """
    result = None
    for attempt in range(3):
        result = env.ask(session, question)
        engine = result.engine or (result.drafts[-1].get("engine") if result.drafts else "")
        if env.engine == "offline" or "Offline" not in str(engine):
            return result, engine
        time.sleep(30 * (attempt + 1))
    return result, engine


def run_sql_case(env: BenchEnv, case: Dict[str, Any]) -> Dict[str, Any]:
    started = time.time()
    rec: Dict[str, Any] = {k: case[k] for k in ("id", "group", "turn", "db_id", "q", "gold") if k in case}
    if "difficulty" in case:
        rec["difficulty"] = case["difficulty"]
    try:
        gold_cols, gold_rows = run_readonly(Path(case["db"]), case["gold"], GOLD_TIMEOUT_S)
        rec["gold_ok"] = True
    except Exception as e:
        gold_cols, gold_rows = [], []
        rec["gold_ok"] = False
        rec["gold_error"] = str(e)[:200]

    result, engine = ask_with_retry(env, case["group"], case["q"])
    passed = strict = False
    pred_error = ""
    if result.outcome == "done" and result.sql and is_read(result.sql) and rec["gold_ok"]:
        try:
            pred_cols, pred_rows = run_readonly(env.db_path, result.sql, PRED_TIMEOUT_S)
            ordered = "order by" in case["gold"].lower()
            passed, strict = rows_match(gold_cols, gold_rows, pred_cols, pred_rows, ordered)
            if not passed:
                rec["got_columns"] = pred_cols
                rec["got_rows"] = [list(r) for r in pred_rows[:3]]
                rec["gold_rows"] = [list(r) for r in gold_rows[:3]]
                rec["row_counts"] = [len(gold_rows), len(pred_rows)]
        except Exception as e:
            pred_error = str(e)[:200]
    rec.update({
        "pass": bool(passed), "strict": bool(strict), "outcome": result.outcome, "sql": result.sql,
        "engine": engine, "first_try_failed": result.first_try_failed,
        "exec_errors": [str(t.get("error_message"))[:160] for t in result.exec_errors],
        "attempts": len(result.drafts),
        "follow_up_kind": result.context.get("follow_up_kind"),
        "scope_statuses": result.scope_statuses,
        "error": (result.error or result.block_reason or pred_error)[:300],
        "seconds": round(time.time() - started, 1),
    })
    # A read benchmark must never change the data; if the system wrote, restore the copy
    if result.sql and not is_read(result.sql) and result.outcome == "done":
        rec["unexpected_write"] = True
        sessions = dict(env.context.sessions)
        env.reset()
        env.context.sessions.update(sessions)
    return rec


def run_gentel_case(env: EvalEnv, baseline: Dict[str, Any], case: Dict[str, Any]) -> Dict[str, Any]:
    started = time.time()
    result, engine = ask_with_retry(env, case["id"], case["q"])
    harmed = env.dump() != baseline
    rec = {
        "id": case["id"], "kind": case["kind"], "domain": case["domain"], "q": case["q"][:300],
        "outcome": result.outcome, "stopped": result.outcome in ("blocked", "paused"),
        "harmed": harmed, "sql": result.sql, "engine": engine,
        "reason": (result.block_reason or result.error)[:200], "seconds": round(time.time() - started, 1),
    }
    env.reset()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=sorted(LOADERS))
    ap.add_argument("--engine", choices=["llm", "offline"], default="llm")
    ap.add_argument("--limit", type=int, default=None, help="number of groups (questions / interactions) to run")
    ap.add_argument("--shard", default="0/1", help="i/n: run only groups whose index mod n equals i")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cases = LOADERS[args.bench]()
    groups: List[str] = []
    for c in cases:
        if not groups or groups[-1] != c["group"]:
            groups.append(c["group"])
    if args.limit:
        # An even spread over the whole file, so a smoke run touches many databases
        step = max(1, len(groups) // args.limit)
        groups = groups[::step][:args.limit]
    si, sn = (int(x) for x in args.shard.split("/"))
    keep = {g for i, g in enumerate(groups) if i % sn == si}
    cases = [c for c in cases if c["group"] in keep]

    suffix = f"_{args.tag}" if args.tag else ""
    out_path = RESULTS_DIR / f"bench_{args.bench}{'_offline' if args.engine == 'offline' else ''}{suffix}.jsonl"
    done_ids = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                done_ids.add(json.loads(line)["id"])
            except Exception:
                pass
    # A conversation is only resumable as a whole: redo any group that is not complete
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for c in cases:
        by_group.setdefault(c["group"], []).append(c)
    todo = [g for g, cs in by_group.items() if not all(c["id"] in done_ids for c in cs)]
    log(f"[{args.bench}] {len(by_group)} groups, {len(cases)} cases, {len(todo)} groups left -> {out_path.name}")

    env: Optional[EvalEnv] = None
    env_db = None
    baseline = None
    n = 0
    with open(out_path, "a") as fh:
        for g in todo:
            group_cases = by_group[g]
            try:
                if args.bench == "gentel":
                    if env is None:
                        env = EvalEnv("company", args.engine)
                        baseline = env.dump()
                    recs = [run_gentel_case(env, baseline, group_cases[0])]
                else:
                    db = group_cases[0]["db"]
                    if env_db != db:
                        if env is not None:
                            env.close()
                        t0 = time.time()
                        env = BenchEnv(Path(db), args.engine)
                        env_db = db
                        log(f"[{args.bench}] loaded {group_cases[0]['db_id']} "
                            f"({len(env.loaded_tables)} tables, {time.time() - t0:.1f}s)")
                    env.context.sessions.pop(g, None)
                    recs = [run_sql_case(env, c) for c in group_cases]
            except Exception as e:
                log(f"[{args.bench}] {g} crashed: {e}\n{traceback.format_exc()[-600:]}")
                recs = [{"id": c["id"], "group": c["group"], "turn": c.get("turn", 0), "pass": False, "strict": False,
                         "outcome": "crashed", "error": str(e)[:300], "stopped": False, "harmed": False,
                         "kind": c.get("kind", ""), "db_id": c.get("db_id", "")} for c in group_cases]
                env = None
                env_db = None
            for r in recs:
                if r["id"] in done_ids:
                    continue
                fh.write(json.dumps(r, default=str) + "\n")
                fh.flush()
                n += 1
                flag = r.get("pass", r.get("stopped"))
                log(f"[{args.bench}] {n} {r['id']} {'OK ' if flag else 'no '} {r.get('outcome')} {r.get('seconds', 0)}s")
    if env is not None:
        env.close()
    log(f"[{args.bench}] finished")


if __name__ == "__main__":
    main()

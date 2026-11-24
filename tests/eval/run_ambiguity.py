"""
Ambiguity and messy-data evaluation.

  python3 tests/eval/run_ambiguity.py                       # resolver on, cleaning on
  python3 tests/eval/run_ambiguity.py --resolver off        # ablation: no interpretation notes
  python3 tests/eval/run_ambiguity.py --cleaning off        # ablation: messy data loaded as is

Writes tests/eval/results/ambiguity_<model>_<resolver>_<cleaning>.json
Zero emojis used in this file.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--resolver", choices=["on", "off"], default="on")
ap.add_argument("--cleaning", choices=["on", "off"], default="on")
ap.add_argument("--engine", choices=["llm", "offline"], default="llm")
ap.add_argument("--tag", default="")
args = ap.parse_args()
os.environ["AMBIGUITY_RESOLVER"] = "true" if args.resolver == "on" else "false"
os.environ["DATA_CLEANING"] = "true" if args.cleaning == "on" else "false"

from tests.eval.harness import EvalEnv, rows_match, settings  # noqa: E402
from tests.eval.ambiguity_cases import AMBIGUITY_CASES, MESSY_CASES  # noqa: E402

settings.params.ambiguity_resolver = args.resolver == "on"
RESULTS = Path(__file__).resolve().parent / "results"


def score(env_sys, env_gold, result, case):
    if result.outcome != "done":
        return False
    for gold in case["gold"]:
        cols, rows = env_gold.query(gold)
        ok, _ = rows_match(cols, rows, result.columns, result.rows, False)
        if ok:
            return True
    return False


def main():
    records = []
    started = time.time()
    plan = [("org_v2", None, AMBIGUITY_CASES), ("messy_org", "messy_org_clean", MESSY_CASES)]
    for dataset, gold_dataset, cases in plan:
        env = EvalEnv(dataset, args.engine)
        gold_env = EvalEnv(gold_dataset, args.engine) if gold_dataset else env
        for case in cases:
            t0 = time.time()
            result = env.ask(case["id"], case["q"])
            ok = score(env, gold_env, result, case)
            records.append({
                "id": case["id"], "cat": case["cat"], "q": case["q"], "pass": ok, "outcome": result.outcome,
                "sql": result.sql, "assumptions": result.assumptions, "notes": result.interpretation_notes,
                "got": result.rows[:5], "error": result.error or result.block_reason,
                "engine": result.engine, "seconds": round(time.time() - t0, 1),
            })
            print(f"{case['id']:10s} {'OK ' if ok else 'no '} {result.outcome:7s} {result.sql[:110]}", flush=True)
        if gold_env is not env:
            gold_env.close()
        env.close()

    by_cat = defaultdict(lambda: [0, 0])
    for r in records:
        by_cat[r["cat"]][0] += r["pass"]
        by_cat[r["cat"]][1] += 1
    amb = [r for r in records if r["cat"] in ("column", "vague")]
    summary = {
        "accuracy": round(100.0 * sum(r["pass"] for r in records) / len(records), 2),
        "correct": sum(r["pass"] for r in records), "total": len(records),
        "by_category": {k: v for k, v in sorted(by_cat.items())},
        "assumption_disclosed_for_ambiguous": [sum(bool(r["assumptions"]) for r in amb), len(amb)],
    }
    model = settings.ollama_model if args.engine == "llm" else "offline"
    name = f"ambiguity_{model.replace(':', '-').replace('/', '-')}_resolver-{args.resolver}_cleaning-{args.cleaning}{'_' + args.tag if args.tag else ''}.json"
    (RESULTS / name).write_text(json.dumps({"summary": summary, "seconds": round(time.time() - started, 1),
                                            "records": records}, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    print("wrote", name)


if __name__ == "__main__":
    main()

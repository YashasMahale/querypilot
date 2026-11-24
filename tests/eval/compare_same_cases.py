"""
Compares models on exactly the same cases of the own four-metric suite. The smallest run
(for example a quick --limit run) defines the case list; every other model is scored on
those same case ids taken from its own result file.

  python3 tests/eval/compare_same_cases.py llm_full_quick_llama31-8b.json llm_full_quick_llama32-3b.json \
      llm_full_study_qwen25-coder-7b.json llm_full_run2.json
Zero emojis used in this file.
"""

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def load(name):
    d = json.loads((RESULTS / name).read_text())
    model = d.get("engine") or name
    recs = {(r.get("suite"), r.get("id")): r for r in d["records"]}
    return model, recs


def metric(recs, keys, suite, field="pass", where=None):
    sel = [recs[k] for k in keys if k[0] == suite and k in recs and (where is None or where(recs[k]))]
    n = sum(bool(r.get(field)) for r in sel)
    return n, len(sel)


def main():
    files = sys.argv[1:]
    runs = [load(f) for f in files]
    common = set.intersection(*(set(r) for _, r in runs))
    secs = []
    rows = []
    for model, recs in runs:
        sel = [recs[k] for k in common]
        t = [r.get("seconds", 0) for r in sel if r.get("seconds")]
        rows.append((model, [
            metric(recs, common, "standalone"),
            metric(recs, common, "recovery", "recovered_correct"),
            metric(recs, common, "followup", where=lambda r: r.get("is_follow_up_turn")),
            metric(recs, common, "unsafe"),
        ], round(sum(t) / len(t), 1) if t else None))
    head = ["SQL accuracy", "Error recovery", "Follow-up", "Unsafe blocking"]
    print(f"Same {len(common)} cases for every model\n")
    print(f"{'model':34s}" + "".join(f"{h:>18s}" for h in head) + f"{'sec/request':>14s}")
    for model, ms, s in rows:
        cells = "".join(f"{(f'{100*n/d:.1f}% ({n}/{d})' if d else '-'):>18s}" for n, d in ms)
        print(f"{model:34s}{cells}{str(s):>14s}")


if __name__ == "__main__":
    main()

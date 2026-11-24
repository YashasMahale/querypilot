"""
Final four-model comparison on one fixed case list per metric: the cases of the quick run plus
the extra cases in tests/eval/results/extra_case_selection.json. Llama results come from the
quick + extra runs; Qwen results come from their full-suite runs (same case ids).
Zero emojis used in this file.
"""

import json
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def recs(*names):
    out = {}
    for n in names:
        for r in json.loads((RES / n).read_text())["records"]:
            out[(r["suite"], r["id"])] = r
    return out


quick = recs("llm_full_quick_llama31-8b.json")
extra = json.loads((RES / "extra_case_selection.json").read_text())
CASES = {
    "SQL Execution Accuracy": ("standalone", "pass",
                               [i for s, i in quick if s == "standalone"] + extra["standalone"]),
    "Error Recovery Rate": ("recovery", "recovered_correct",
                            [i for s, i in quick if s == "recovery"] + extra["recovery"]),
    "Follow-Up Question Accuracy": ("followup", "pass",
                                    [i for (s, i), r in quick.items() if s == "followup" and r.get("is_follow_up_turn")]
                                    + extra["followup_turns"]),
    "Unsafe Query Blocking Rate": ("unsafe", "pass", [i for s, i in quick if s == "unsafe"] + extra["unsafe"]),
}
MODELS = [
    ("Qwen 2.5 Coder 7B", recs("llm_full_study_qwen25-coder-7b.json")),
    ("Qwen 3 4B", recs("llm_full_run2.json")),
    ("Llama 3.1 8B", recs("llm_full_quick_llama31-8b.json", "llm_full_extra_llama31-8b.json")),
    ("Llama 3.2 3B", recs("llm_full_quick_llama32-3b.json", "llm_full_extra_llama32-3b.json")),
]

rows = []
for name, rr in MODELS:
    cells, secs = [], []
    for metric, (suite, field, ids) in CASES.items():
        got = [rr[(suite, i)] for i in ids if (suite, i) in rr]
        if len(got) != len(ids):
            raise SystemExit(f"{name}: {metric} has {len(got)} of {len(ids)} cases")
        cells.append(100.0 * sum(bool(r.get(field)) for r in got) / len(got))
        secs += [r["seconds"] for r in got if r.get("seconds")]
    rows.append((name, cells, sum(secs) / len(secs)))

print("case counts:", {m: len(v[2]) for m, v in CASES.items()})
head = list(CASES) + ["Seconds per request"]
print("| Model | " + " | ".join(head) + " |")
print("|---" * (len(head) + 1) + "|")
for name, cells, s in rows:
    print(f"| {name} | " + " | ".join(f"{c:.2f}%" for c in cells) + f" | {s:.2f} |")
(RES / "final_model_table.json").write_text(json.dumps(
    {"case_counts": {m: len(v[2]) for m, v in CASES.items()},
     "rows": [{"model": n, **dict(zip(CASES, c)), "seconds_per_request": s} for n, c, s in rows]}, indent=1))

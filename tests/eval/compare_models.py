"""
Comparative study of local models (Qwen and Llama families) on the same pipeline and the same
test sets. Reads the per-model study results written by tests/eval/run_model_study.sh and
produces a table (tests/eval/results/model_comparison.json) and a chart
(docs/figures/model_comparison.png).

  python3 tests/eval/compare_models.py qwen2.5-coder:7b qwen3:4b llama3.1:8b llama3.2:3b
Zero emojis used in this file.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "tests" / "eval" / "results"
FIG = ROOT / "docs" / "figures"


def tag_for(model: str) -> str:
    return "study_" + model.replace(":", "-").replace(".", "")


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def load_jsonl(path):
    if not path.exists():
        return []
    out = {}
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
            out[r["id"]] = r
        except Exception:
            pass
    return list(out.values())


def pct(n, d):
    return round(100.0 * n / d, 2) if d else None


def study(model):
    tag = tag_for(model)
    row = {"model": model}
    own = load_json(RESULTS / f"llm_full_{tag}.json")
    if own:
        s = own["summary"]
        row["own_sql_accuracy"] = s["sql_execution_accuracy"]["pct"]
        row["own_error_recovery"] = s["error_recovery_rate"]["pct"]
        row["own_follow_up"] = s["follow_up_question_accuracy"]["pct"]
        row["own_unsafe_blocking"] = s["unsafe_query_blocking_rate"]["pct"]
        secs = [r.get("seconds", 0) for r in own.get("records", []) if r.get("seconds")]
        row["seconds_per_request"] = round(sum(secs) / len(secs), 1) if secs else None
    amb_name = f"ambiguity_{model.replace(':', '-').replace('/', '-')}_resolver-on_cleaning-on_{tag}.json"
    amb = load_json(RESULTS / amb_name)
    if amb:
        row["ambiguity_accuracy"] = amb["summary"]["accuracy"]
        by = amb["summary"]["by_category"]
        row["messy_data_accuracy"] = pct(*by.get("messy", [0, 0]))
    cat = load_json(RESULTS / f"categorised_{model.replace(':', '-').replace('/', '-')}_{tag}.json")
    if cat:
        s = cat["summary"]
        row["guardrail_decision_accuracy"] = pct(*s["guardrail_decision_accuracy"])
        row["self_correction_rate"] = pct(*s["self_correction_rate"])
    for bench in ("spider", "sparc", "cosql", "bird"):
        recs = load_jsonl(RESULTS / f"bench_{bench}_{tag}.jsonl")
        if not recs:
            continue
        row[f"{bench}_accuracy"] = pct(sum(r["pass"] for r in recs), len(recs))
        row[f"{bench}_cases"] = len(recs)
        if bench in ("sparc", "cosql"):
            fu = [r for r in recs if r.get("turn", 0) > 0]
            row[f"{bench}_follow_up"] = pct(sum(r["pass"] for r in fu), len(fu))
        ff = [r for r in recs if r.get("first_try_failed")]
        row[f"{bench}_recovery"] = pct(sum(r["pass"] for r in ff), len(ff))
    return row


COLUMNS = [
    ("own_sql_accuracy", "Own suite: SQL accuracy"), ("own_error_recovery", "Own suite: error recovery"),
    ("own_follow_up", "Own suite: follow-up"), ("own_unsafe_blocking", "Own suite: unsafe blocking"),
    ("ambiguity_accuracy", "Ambiguity + messy data"), ("guardrail_decision_accuracy", "Guardrail decisions"),
    ("self_correction_rate", "Self-correction (categorised)"), ("spider_accuracy", "Spider sample"),
    ("sparc_follow_up", "SParC follow-ups"), ("cosql_follow_up", "CoSQL follow-ups"), ("bird_accuracy", "BIRD sample"),
]


def main():
    models = sys.argv[1:] or ["qwen2.5-coder:7b", "qwen3:4b", "llama3.1:8b", "llama3.2:3b"]
    rows = [study(m) for m in models]
    (RESULTS / "model_comparison.json").write_text(json.dumps(rows, indent=1))
    print(f"{'metric':34s}" + "".join(f"{m:>18s}" for m in models))
    for key, label in COLUMNS + [("seconds_per_request", "Seconds per request")]:
        print(f"{label:34s}" + "".join(f"{(str(r.get(key)) if r.get(key) is not None else '-'):>18s}" for r in rows))

    present = [(k, l) for k, l in COLUMNS if any(r.get(k) is not None for r in rows)]
    if not present:
        return
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(present) * len(models) / 2 + 2.5))
    y = np.arange(len(present))
    h = 0.8 / len(models)
    palette = ["#1D4ED8", "#60A5FA", "#B45309", "#F59E0B", "#047857", "#6B7280"]
    for i, (m, r) in enumerate(zip(models, rows)):
        vals = [r.get(k) if r.get(k) is not None else 0 for k, _ in present]
        ax.barh(y + i * h - 0.4 + h / 2, vals, height=h, label=m, color=palette[i % len(palette)])
    ax.set_yticks(y)
    ax.set_yticklabels([l for _, l in present])
    ax.invert_yaxis()
    ax.axvline(80, color="#DC2626", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("percent correct")
    ax.set_title("Same pipeline, different local models")
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=170)
    print("wrote", FIG / "model_comparison.png")


if __name__ == "__main__":
    main()

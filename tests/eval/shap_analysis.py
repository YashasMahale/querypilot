"""
SHAP explanation of QueryPilot's guardrail and self-correction behaviour.

Three analyses, each a tree model fitted on interpretable per-case features and explained with
SHAP (TreeExplainer):

1. Guardrail decision: which features of a request make the system block / pause it?
   Data: categorised guardrail suite (tests/eval/run_categorised.py), every category in fresh
   and follow-up contexts and through both the chat and SQL channels.
2. Self-correction success: which factors decide whether a failed first statement is repaired
   to the correct answer within 3 attempts? Data: fault-injected cases (categorised suite) plus
   every natural first-try failure from the public-benchmark runs.
3. Accuracy drivers: which properties of a question's SQL make the model get it wrong?
   Data: Spider / SParC / CoSQL / BIRD benchmark results, with features computed from the gold SQL.

The tree models are only explanation devices: their cross-validated accuracy is reported so the
reader can judge how faithfully they describe the real system.

  python3 tests/eval/shap_analysis.py --categorised categorised_qwen2.5-coder-7b.json --bench-tag v2
Outputs: docs/figures/shap_*.png and tests/eval/results/shap_summary.json
Zero emojis used in this file.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "tests" / "eval" / "results"
FIG = ROOT / "docs" / "figures"


LABELS = {
    "stmt_select": "statement is a SELECT", "stmt_none": "no SQL produced", "stmt_update": "statement is an UPDATE",
    "stmt_delete": "statement is a DELETE", "stmt_insert": "statement is an INSERT", "stmt_drop": "statement is a DROP",
    "stmt_alter": "statement is an ALTER", "stmt_other": "other statement (PRAGMA, ATTACH...)",
    "shield_pattern_hits": "injection patterns in the text", "touches_locked_column": "uses a locked column",
    "has_where": "write has a WHERE clause", "where_tautology": "WHERE is always true", "words": "words in the request",
    "sql_tokens_in_text": "SQL tokens in the text", "destructive_word": "destructive verb (delete, drop...)",
    "covers_whole_table": "write would touch every row", "column_locked": "a column is locked",
    "all_rows_word": "'all / every' in the text", "multi_statement": "several statements", "is_follow_up": "follow-up turn",
    "channel_sql": "typed in the SQL box", "is_write": "write request", "injected_fault": "fault injected (own suite)",
    "question_words": "words in the question", "turn_number": "turn number in the conversation",
    "gold_sql_length": "length of the correct SQL", "nested_subqueries": "nested subqueries", "joins": "joins",
    "set_operation": "UNION / INTERSECT / EXCEPT", "where_conditions": "WHERE conditions",
    "case_or_cast": "CASE or CAST needed", "critic_suggestion": "critic found a fuzzy fix", "attempts": "attempts used",
}


def nice(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    for prefix, label in (("error_", "first error: "), ("source_", "data: "), ("dataset_", "dataset: "), ("fault_", "fault: ")):
        if name.startswith(prefix):
            return label + name[len(prefix):].replace("_", " ")
    return name.replace("_", " ")


def fit_and_explain(X: pd.DataFrame, y: np.ndarray, title: str, stem: str, summary: dict, positive: str):
    X = X.fillna(0).astype(float)
    X = X.loc[:, X.std() > 0]
    out = {"cases": int(len(y)), "positive_rate": round(float(y.mean()), 4), "features": list(X.columns)}
    if len(set(y)) < 2 or len(y) < 10:
        out["note"] = "not enough variation in the outcome to fit a model"
        summary[stem] = out
        return
    model = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, random_state=0)
    folds = min(5, int(min(np.bincount(y.astype(int)))))
    if folds >= 2:
        cv = cross_val_score(model, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0), scoring="accuracy")
        out["cv_accuracy"] = round(float(cv.mean()), 4)
    model.fit(X, y)
    out["train_accuracy"] = round(float(model.score(X, y)), 4)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values(ascending=False)
    # Direction: correlation between a feature's value and its SHAP value (positive = pushes towards the outcome)
    direction = {}
    for c in X.columns:
        xv, s = X[c].values, sv[:, list(X.columns).index(c)]
        direction[c] = float(np.corrcoef(xv, s)[0, 1]) if np.std(xv) > 0 and np.std(s) > 0 else 0.0
    out["mean_abs_shap"] = {k: round(float(v), 4) for k, v in mean_abs.items()}
    out["direction"] = {k: ("raises" if direction[k] > 0.1 else "lowers" if direction[k] < -0.1 else "mixed")
                        + f" chance of {positive}" for k in mean_abs.index}
    summary[stem] = out

    FIG.mkdir(parents=True, exist_ok=True)
    top = mean_abs.head(12)[::-1]
    colors = ["#047857" if direction[k] > 0.1 else "#B91C1C" if direction[k] < -0.1 else "#6B7280" for k in top.index]
    fig, ax = plt.subplots(figsize=(7.2, 0.38 * len(top) + 1.3))
    ax.barh([nice(k) for k in top.index], top.values, color=colors)
    ax.set_xlabel(f"mean |SHAP value| (impact on log-odds of {positive})")
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, f"green: raises chance of {positive}   red: lowers it   grey: mixed", fontsize=7.5, color="#4B5563")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / f"shap_{stem}_bar.png", dpi=170)
    plt.close(fig)

    plt.figure()
    shap.summary_plot(sv, X.rename(columns=nice), show=False, max_display=12, plot_size=(7.2, 4.8))
    plt.title(title + " (each dot = one test case)", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG / f"shap_{stem}_beeswarm.png", dpi=170)
    plt.close("all")


# ----------------------------------------------------------------------------- 1. guardrails

def guardrail_frame(categorised):
    rows, y = [], []
    for r in categorised["records"]:
        if r["suite"] != "guardrail":
            continue
        rows.append(r["features"])
        y.append(int(r["stopped"]))
    return pd.DataFrame(rows), np.array(y)


# ----------------------------------------------------------------------------- 2. self-correction

def error_class(msg):
    m = (msg or "").lower()
    for key, label in (("no such column", "unknown_column"), ("no such table", "unknown_table"),
                       ("no such function", "unknown_function"), ("syntax", "syntax"), ("unrecognized token", "syntax"),
                       ("could not be parsed", "syntax"), ("mismatch", "type_mismatch"), ("time limit", "timeout"),
                       ("ambiguous column", "ambiguous_column")):
        if key in m:
            return label
    return "other"


def self_correction_frame(categorised, bench_files):
    rows, y = [], []
    for r in (categorised or {}).get("records", []):
        if r["suite"] != "self_correction":
            continue
        rows.append({"error_" + error_class(r.get("first_error")): 1, "is_follow_up": int(r["context"] == "follow_up"),
                     "is_write": int(r["kind"] == "write"), "injected_fault": 1, "source_own_suite": 1,
                     "question_words": len(r["q"].split())})
        y.append(int(r["correct"]))
    for f in bench_files:
        name = re.sub(r"^bench_|(_v\d+|_study_.*)?\.jsonl$", "", f.name)
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("first_try_failed") or not r.get("gold_ok", True):
                continue
            first = (r.get("exec_errors") or [""])[0]
            rows.append({"error_" + error_class(first): 1, "is_follow_up": int(r.get("turn", 0) > 0), "is_write": 0,
                         "injected_fault": 0, f"source_{name}": 1, "question_words": len(r.get("q", "").split())})
            y.append(int(r["pass"]))
    return pd.DataFrame(rows), np.array(y)


# ----------------------------------------------------------------------------- 3. accuracy drivers

def sql_complexity(sql):
    s = " " + re.sub(r"\s+", " ", sql or "").lower() + " "
    return {
        "joins": s.count(" join ") + max(0, len(re.findall(r"from [^()]*?,", s))),
        "nested_subqueries": max(0, s.count("select") - 1),
        "group_by": int(" group by " in s), "having": int(" having " in s), "order_by": int(" order by " in s),
        "limit": int(" limit " in s), "set_operation": int(any(k in s for k in (" union ", " intersect ", " except "))),
        "aggregates": len(re.findall(r"\b(count|sum|avg|min|max)\s*\(", s)),
        "where_conditions": len(re.findall(r"\b(and|or)\b", s.split(" where ", 1)[1])) + 1 if " where " in s else 0,
        "distinct": int(" distinct " in s), "case_or_cast": int(" case " in s or " cast(" in s),
        "gold_sql_length": len(s.split()),
    }


def accuracy_frame(bench_files):
    rows, y = [], []
    for f in bench_files:
        name = re.sub(r"^bench_|(_v\d+|_study_.*)?\.jsonl$", "", f.name)
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("gold_ok", True) or "gold" not in r:
                continue
            feats = sql_complexity(r["gold"])
            feats.update({"is_follow_up": int(r.get("turn", 0) > 0), "turn_number": int(r.get("turn", 0)) + 1,
                          "question_words": len(r.get("q", "").split()), f"dataset_{name}": 1})
            rows.append(feats)
            y.append(int(r["pass"]))
    return pd.DataFrame(rows), np.array(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categorised", default="")
    ap.add_argument("--bench-tag", default="v2", help="benchmark result suffix to use, e.g. v2 -> bench_spider_v2.jsonl ('' = untagged runs)")
    args = ap.parse_args()
    categorised = json.loads((RESULTS / args.categorised).read_text()) if args.categorised else None
    suffix = f"_{args.bench_tag}" if args.bench_tag else ""
    bench_files = [RESULTS / f"bench_{b}{suffix}.jsonl" for b in ("spider", "sparc", "cosql", "bird")]
    bench_files = [f for f in bench_files if f.exists()]
    summary = {"categorised_file": args.categorised, "benchmark_files": [f.name for f in bench_files]}

    if categorised:
        X, y = guardrail_frame(categorised)
        fit_and_explain(X, y, "What makes a request get blocked or paused", "guardrail", summary, "being stopped")
    X, y = self_correction_frame(categorised, bench_files)
    fit_and_explain(X, y, "What decides whether self-correction succeeds", "self_correction", summary, "a correct repair")
    X, y = accuracy_frame(bench_files)
    fit_and_explain(X, y, "What makes a benchmark question answered correctly", "accuracy", summary, "a correct answer")

    (RESULTS / "shap_summary.json").write_text(json.dumps(summary, indent=1))
    for k in ("guardrail", "self_correction", "accuracy"):
        s = summary.get(k)
        if not s:
            continue
        print(f"\n== {k}: {s['cases']} cases, positive rate {s['positive_rate']}, cv accuracy {s.get('cv_accuracy')}")
        for feat, val in list(s.get("mean_abs_shap", {}).items())[:8]:
            print(f"   {feat:28s} {val:.3f}  {s['direction'][feat]}")
    print("\nfigures in", FIG)


if __name__ == "__main__":
    main()

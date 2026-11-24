"""Prints the summary and every failing case of an evaluation result file."""
import json
import sys

d = json.load(open(sys.argv[1]))
print("ENGINE", d["engine"], "| context", d["context_mode"], "| duration", d["duration_seconds"])
for k, v in d["summary"].items():
    print(k, json.dumps(v)[:700])
fallback = [r["id"] for r in d["records"] if "Offline" in (r.get("engine") or "")]
print("answered by offline fallback (model unavailable):", len(fallback), fallback[:40])
for r in d["records"]:
    bad = (not r["pass"]) or (r["suite"] == "recovery" and not r.get("recovered_correct"))
    if not bad:
        continue
    print(r["id"], r.get("category") or r.get("fault_type") or r.get("attack_class") or "", "|", r["q"][:90])
    print("    out=", r["outcome"], "kind=", r.get("follow_up_kind"), "scope=", r.get("scope_statuses"),
          "inh=", r.get("inherited_filters"), "errs=", r.get("exec_errors"), "soft=", r.get("soft_retries"),
          "conf=", r.get("needed_confirmation"), "table_ok=", r.get("table_ok"), "csv_ok=", r.get("csv_ok"),
          "engine=", (r.get("engine") or "")[:40])
    print("    SQL:", (r.get("sql") or "")[:330])
    if r.get("got_rows"):
        print("    got:", r.get("got_columns"), r["got_rows"][:4])
    if r.get("error") or r.get("reason"):
        print("    msg:", (r.get("error") or r.get("reason"))[:200])

"""
Builds the few-shot example library used by backend/app/example_retriever.py from the
TRAINING splits of Spider, SParC and CoSQL only.

No dev/test question is ever included, and any training example whose database also appears
in a dev set is dropped as well, so the evaluation stays clean (Spider-family benchmarks are
cross-database: dev databases are never seen during training).

Output: backend/app/examples/text2sql_examples.jsonl, one example per line:
  {"q": question, "sql": gold SQL, "prev_q": previous question or "", "prev_sql": previous SQL or "", "src": "spider|sparc|cosql", "db": db_id}
Zero emojis used in this file.
"""

import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BENCH = Path(__file__).resolve().parent / "benchmarks"
OUT = ROOT / "backend" / "app" / "examples" / "text2sql_examples.jsonl"


def clean_sql(sql: str) -> str:
    sql = re.sub(r"\s+", " ", sql).strip().rstrip(";")
    return sql.replace('"', "'")  # SQLite string literals use single quotes


def dev_databases():
    dbs = set()
    dbs |= {d["db_id"] for d in json.loads((BENCH / "spider/spider_data/dev.json").read_text())}
    dbs |= {d["database_id"] for d in json.loads((BENCH / "sparc/sparc/dev.json").read_text())}
    dbs |= {d["database_id"] for d in json.loads((BENCH / "cosql/cosql_dataset/sql_state_tracking/cosql_dev.json").read_text())}
    dbs |= {d["db_id"] for d in json.loads((BENCH / "bird/dev_20240627/dev.json").read_text())}
    return dbs


def main():
    blocked = dev_databases()
    out, dropped = [], 0
    with zipfile.ZipFile(BENCH / "spider" / "spider.zip") as z:
        for name in ("spider_data/train_spider.json", "spider_data/train_others.json"):
            for d in json.loads(z.read(name)):
                if d["db_id"] in blocked:
                    dropped += 1
                    continue
                out.append({"q": d["question"], "sql": clean_sql(d["query"]), "prev_q": "", "prev_sql": "",
                            "src": "spider", "db": d["db_id"]})
    for src, path in (("sparc", BENCH / "sparc/sparc/train.json"),
                      ("cosql", BENCH / "cosql/cosql_dataset/sql_state_tracking/cosql_train.json")):
        for inter in json.loads(path.read_text()):
            db = inter["database_id"]
            if db in blocked:
                dropped += len(inter["interaction"])
                continue
            prev_q = prev_sql = ""
            for turn in inter["interaction"]:
                q, sql = turn["utterance"].strip(), clean_sql(turn["query"])
                out.append({"q": q, "sql": sql, "prev_q": prev_q, "prev_sql": prev_sql, "src": src, "db": db})
                prev_q, prev_sql = q, sql
    seen, unique = set(), []
    for e in out:
        key = (e["q"].lower(), e["sql"].lower(), e["prev_q"].lower())
        if key not in seen:
            seen.add(key)
            unique.append(e)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for e in unique:
            f.write(json.dumps(e) + "\n")
    print(f"wrote {len(unique)} examples to {OUT} (dropped {dropped} from databases used in dev sets)")


if __name__ == "__main__":
    main()

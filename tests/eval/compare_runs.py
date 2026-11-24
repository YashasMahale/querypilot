"""
Compares two benchmark result files on the cases they share.
Usage: python3 tests/eval/compare_runs.py bench_spider.jsonl bench_spider_v2.jsonl
Zero emojis used in this file.
"""

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def load(name):
    p = RESULTS / name
    out = {}
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
            out[r["id"]] = r
        except Exception:
            pass
    return out


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    ids = sorted(set(a) & set(b))
    if not ids:
        print("no shared cases")
        return
    key = "stopped" if "stopped" in next(iter(b.values())) else "pass"

    def rate(d, sel):
        n = len(sel)
        k = sum(bool(d[i][key]) for i in sel)
        return f"{100.0 * k / n:.2f}% ({k}/{n})" if n else "n/a"

    print(f"shared cases: {len(ids)}")
    print(f"  {sys.argv[1]:32s} {rate(a, ids)}")
    print(f"  {sys.argv[2]:32s} {rate(b, ids)}")
    fu = [i for i in ids if b[i].get("turn", 0) > 0]
    if fu:
        print(f"  follow-up turns: {rate(a, fu)} -> {rate(b, fu)}")
    ff = [i for i in ids if b[i].get("first_try_failed")]
    if ff:
        print(f"  recovery (new run's first-try failures): {rate(b, ff)}")
    gained = sum(1 for i in ids if b[i][key] and not a[i][key])
    lost = sum(1 for i in ids if a[i][key] and not b[i][key])
    print(f"  gained {gained}, lost {lost}")


if __name__ == "__main__":
    main()

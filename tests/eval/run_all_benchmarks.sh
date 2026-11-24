#!/bin/zsh
# Runs every public benchmark in sequence on the local model. Safe to re-run: finished cases are skipped.
# LLM_PROVIDER is pinned here (a real environment variable wins over .env) so a provider change
# made in the app's settings during a multi-day run cannot switch the model mid-benchmark.
cd "$(dirname "$0")/../.."
export LLM_PROVIDER=ollama
for b in spider sparc cosql gentel bird; do
  python3 -W ignore -u tests/eval/run_benchmarks.py --bench $b >> tests/eval/results/bench_$b.log 2>&1
done

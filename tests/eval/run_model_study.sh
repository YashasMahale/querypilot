#!/bin/zsh
# Full evaluation of one local model, used for the model comparison:
#   own four-metric suite, ambiguity + messy data, categorised guardrails / self-correction,
#   and fixed samples of the public benchmarks (same samples for every model).
# Usage: tests/eval/run_model_study.sh qwen2.5-coder:7b
cd "$(dirname "$0")/../.."
MODEL=$1
TAG=study_${${MODEL//:/-}//./}
export LLM_PROVIDER=ollama OLLAMA_MODEL=$MODEL
LOG=tests/eval/results/$TAG.log
echo "== $MODEL started $(date)" >> $LOG
python3 -W ignore -u tests/eval/run_eval.py --engine llm --tag $TAG >> $LOG 2>&1
python3 -W ignore -u tests/eval/run_ambiguity.py --tag $TAG >> $LOG 2>&1
python3 -W ignore -u tests/eval/run_categorised.py --tag $TAG >> $LOG 2>&1
for spec in "spider 150" "sparc 40" "cosql 40" "bird 80"; do
  set -- ${=spec}
  python3 -W ignore -u tests/eval/run_benchmarks.py --bench $1 --limit $2 --tag $TAG >> $LOG 2>&1
done
echo "== $MODEL finished $(date)" >> $LOG

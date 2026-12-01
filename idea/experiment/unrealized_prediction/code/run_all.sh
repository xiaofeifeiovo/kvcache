#!/bin/bash
# Run the full pipeline for each model sequentially (one 8B model on the GPU at a time).
# usage: bash run_all.sh [model_tag ...]   (default: all three; waits for download DONE markers)
set -u
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/upred
cd $ROOT/code
declare -A DL=( [llama31-8b-inst]=dl_llama_inst [qwen25-7b-inst]=dl_qwen_inst [llama31-8b-base]=dl_llama_base )
MODELS=${@:-qwen25-7b-inst llama31-8b-base llama31-8b-inst}
for m in $MODELS; do
  log=/root/autodl-tmp/logs/${DL[$m]}.log
  until grep -q "^DONE" $log; do sleep 20; done
  echo "[$(date +%T)] start $m"
  $PY run_model.py --model $m --n_items 900 --out $ROOT/results/$m --time_budget_min 30 > $ROOT/logs/run_$m.log 2>&1
  echo "[$(date +%T)] end $m rc=$?"
done

#!/usr/bin/env bash
# Local queue, second form: rulex end to end and domain generation (Ollama), then the domain measures and
# the scorer transfer on the free GPU, then stop.
# Every step resumes and retries.
cd "/c/Users/Johann Shoni/Documents/Karunya/4th year/Final Project/conflict-rag" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
LOG=logs/overnight
mkdir -p $LOG

step() {   # name, then the command
  local name=$1; shift
  for try in 1 2 3; do
    echo "[$(date +%H:%M)] $name try $try" >> $LOG/chain.log
    if "$@" >> $LOG/$name.log 2>&1; then
      echo "[$(date +%H:%M)] $name ok" >> $LOG/chain.log; return 0
    fi
    sleep 60
  done
  echo "[$(date +%H:%M)] $name FAILED" >> $LOG/chain.log
}
unload() { for m in $(ollama ps | awk 'NR>1{print $1}'); do ollama stop "$m" >/dev/null 2>&1; done; }

CUDA_VISIBLE_DEVICES="" step rulex $PY -m study.run --system top8 gold --model qwen7b llama8b --set eval --strategy rulex
CUDA_VISIBLE_DEVICES="" step domgen $PY -m study.domains.generate --collection housingqa trials doc2dial --model qwen7b llama8b
unload
step measure_housingqa $PY -m study.domains.measure housingqa
step measure_trials $PY -m study.domains.measure trials
step measure_doc2dial $PY -m study.domains.measure doc2dial
step scorer_transfer $PY -m study.domains.scorer_transfer
echo "[$(date +%H:%M)] chain done" >> $LOG/chain.log

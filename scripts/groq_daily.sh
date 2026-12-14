#!/usr/bin/env bash
# gpt-oss-20b's top-8 repeat on Groq, the calls shared over the keys GROQ_KEY-1..n in .env (each free-tier
# key allows about 200K tokens a rolling day, about 35 top-8 calls). Passes run hourly until the cell is complete.
cd "/c/Users/Johann Shoni/Documents/Karunya/4th year/Final Project/conflict-rag" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=""
PY=.venv/Scripts/python.exe
LOG=logs/overnight
mkdir -p $LOG
for pass in $(seq 1 200); do
  echo "[$(date '+%m-%d %H:%M')] groq pool pass $pass" >> $LOG/chain.log
  if $PY -m study.controls groq-pool --workers 4 >> $LOG/oss20b_qcclean.log 2>&1; then
    echo "[$(date '+%m-%d %H:%M')] groq done" >> $LOG/chain.log; exit 0
  fi
  sleep 3600   # an hour; the rolling window frees capacity gradually
done

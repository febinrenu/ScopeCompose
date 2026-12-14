#!/usr/bin/env bash
# gpt-oss-20b on Groq: the free tier allows about 200K tokens a rolling day (about 35 top-8 calls), so hosted2
# runs every three hours until the clean-completion cell and its same-provider top-8 rerun are complete.
cd "/c/Users/Johann Shoni/Documents/Karunya/4th year/Final Project/conflict-rag" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=""
PY=.venv/Scripts/python.exe
LOG=logs/overnight
mkdir -p $LOG
for day in $(seq 1 100); do
  echo "[$(date '+%m-%d %H:%M')] groq pass $day" >> $LOG/chain.log
  if $PY -m study.controls hosted2 --models oss20b --workers 1 >> $LOG/oss20b_qcclean.log 2>&1; then
    echo "[$(date '+%m-%d %H:%M')] groq done" >> $LOG/chain.log; exit 0
  fi
  sleep 10800   # three hours; the rolling window frees capacity gradually
done

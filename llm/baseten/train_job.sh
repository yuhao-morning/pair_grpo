#!/bin/bash
# Baseten 训练任务（1 张 H100）：装环境 → 训练一个臂 150 次迭代 → 用最终检查点在 500 个测试目标上各评测 2 遍
# （llm/prereg.md 第 6 节主指标）。臂和种子来自 job_args.json；日志和指标存进 $BT_CHECKPOINT_DIR 供下载。
set -uo pipefail
cd "$(dirname "$0")"
LLM=$PWD/llm
export HOME=${HOME:-/root}
ARM=$(python3 -c "import json;print(json.load(open('job_args.json'))['arm'])")
SEED=$(python3 -c "import json;print(json.load(open('job_args.json'))['seed'])")
NAME=${ARM}_s${SEED}; RUN=$HOME/pg/runs/$NAME
OUT=${BT_CHECKPOINT_DIR:-$HOME/out}/$NAME; mkdir -p $OUT
log () { echo "[$(date -u +%H:%M:%S)] $*" | tee -a $OUT/job.log; }
log "臂 $ARM 种子 $SEED"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h / $HOME | tail -2

if ! command -v conda >/dev/null; then
  (apt-get update -qq && apt-get install -y -qq git curl unzip procps >/dev/null) || true
  curl -sSL -o /tmp/mf.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/mf.sh -b -p $HOME/miniforge >/dev/null
  export PATH=$HOME/miniforge/bin:$PATH
fi
bash $LLM/server/setup.sh $LLM > $OUT/setup.log 2>&1 || { tail -40 $OUT/setup.log; log "安装失败"; exit 1; }
log "安装完成"

# 训练期间每 10 分钟打印一次最新一步的关键指标，方便从任务日志里看进度
(while sleep 600; do f=$RUN/train.log; [ -f $f ] || continue
  last=$(grep "timing_s/step" $f | tail -1)
  echo "[进度 $(date -u +%H:%M)] $(echo "$last" | grep -o 'step:[0-9]*\|timing_s/step:[0-9.]*\|episode/success_rate:[0-9.]*\|episode/reward/mean:[0-9.-]*\|val/[^ ]*success_rate[^ ]*' | tr '\n' ' ')"
done) &

ENVS_PER_WORKER=16 SAVE_FREQ=150 bash $LLM/server/run_webshop.sh $ARM $SEED > $OUT/train_stdout.log 2>&1; rc=$?
cp $RUN/train.log $OUT/train.log 2>/dev/null
log "训练退出码 $rc"
[ $rc -eq 0 ] || { grep -E "Traceback|Error|out of memory" $OUT/train_stdout.log | tail -10; exit 1; }
grep "val/" $OUT/train.log | tail -1 | tr ' ' '\n' | grep -E "^val/|^step:" | tee -a $OUT/job.log

# 最终评测：500 个测试目标全部各跑一遍，温度 0.4（val_kwargs，与训练脚本一致），共 2 遍（评测环境种子不同）
for r in 1 2; do
  ENVS_PER_WORKER=16 VAL_SIZE=500 VAL_BATCH=500 bash $LLM/server/run_webshop.sh $ARM $SEED \
    trainer.val_only=True trainer.val_before_train=True env.seed=$((SEED + 100 * r)) > $OUT/eval$r.log 2>&1
  log "评测第 $r 遍退出码 $?"
  grep -A3 "Initial validation metrics" $OUT/eval$r.log | tr ',' '\n' | grep -E "success_rate|task_score" | tee -a $OUT/job.log
done
log "结束"

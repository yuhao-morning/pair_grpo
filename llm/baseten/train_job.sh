#!/bin/bash
# Baseten 训练任务（1 张 H100）：装环境 → 训练一个臂 150 次迭代 → 用最终检查点在 500 个测试目标上各评测 2 遍
# （llm/prereg.md 第 6 节主指标）。臂和种子来自 job_args.json；日志和指标存进 $BT_CHECKPOINT_DIR 供下载。
set -uo pipefail
cd "$(dirname "$0")"
LLM=$PWD/llm
export HOME=${HOME:-/root}
ARM=$(python3 -c "import json;print(json.load(open('job_args.json'))['arm'])")
SEED=$(python3 -c "import json;print(json.load(open('job_args.json'))['seed'])")
CALIB=$(python3 -c "import json;print(int(json.load(open('job_args.json')).get('calib',0)))")
# 环境：webshop（默认）或 alfworld（prereg D5）
export PG_ENV=$(python3 -c "import json;print(json.load(open('job_args.json')).get('env','webshop'))")
RUNSH=$LLM/server/run_$PG_ENV.sh; [ -f $RUNSH ] || { echo "没有 $RUNSH"; exit 1; }
if [ $PG_ENV = alfworld ]; then EVAL_ENV='VAL_SIZE=256 VAL_BATCH=128'; else EVAL_ENV='ENVS_PER_WORKER=16 VAL_SIZE=500 VAL_BATCH=500'; fi
NAME=${ARM}_s${SEED}; RUN=$HOME/pg/runs/$NAME
OUT=${BT_CHECKPOINT_DIR:-$HOME/out}/$NAME; mkdir -p $OUT
log () { echo "[$(date -u +%H:%M:%S)] $*" | tee -a $OUT/job.log; }
log "环境 $PG_ENV 臂 $ARM 种子 $SEED"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h / $HOME | tail -2

if ! command -v conda >/dev/null; then
  (apt-get update -qq && apt-get install -y -qq git curl unzip procps build-essential >/dev/null) || true   # build-essential：ALFWorld 依赖的 jericho 要现场编译
  curl -sSL -o /tmp/mf.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/mf.sh -b -p $HOME/miniforge >/dev/null
  export PATH=$HOME/miniforge/bin:$PATH
fi
bash $LLM/server/setup.sh $LLM > $OUT/setup.log 2>&1 || { tail -40 $OUT/setup.log; log "安装失败"; exit 1; }
log "安装完成"

[ "$(python3 -c "import json;print(int(json.load(open('job_args.json')).get('smoke',0)))")" = 1 ] && PROGRESS_S=180
# 训练期间每 10 分钟（冒烟 3 分钟）打印一次最新一步的关键指标，方便从任务日志里看进度
(while sleep ${PROGRESS_S:-600}; do f=$RUN/train.log; [ -f $f ] || continue
  last=$(grep "timing_s/step" $f | tail -1)
  echo "[进度 $(date -u +%H:%M)] $(echo "$last" | grep -o 'step:[0-9]*\|timing_s/step:[0-9.]*\|episode/success_rate:[0-9.]*\|episode/reward/mean:[0-9.-]*\|val/[^ ]*success_rate[^ ]*' | tr '\n' ' ')"
  # 还没有训练步时打印 train.log 尾部、负载和内存，便于看卡在哪（过滤掉含网址的行）
  [ -n "$last" ] || { echo "[尾部] 负载 $(cut -d' ' -f1-3 /proc/loadavg) CPU $(nproc) 可用内存 $(free -g | awk '/Mem/{print $7}')G"
    sed 's/\x1b\[[0-9;]*m//g' $f | grep -v 'http' | grep -v '^\s*$' | tail -4 | cut -c1-240; }
done) &

# 校准运行（prereg 偏差记录 D2 第 4 节）：每 50 步存检查点，结束后把第 50/150 步的模型权重（不含优化器）拷进持久存储
# 冒烟（prereg D4 第 3 节）：单元测试 + 3 次迭代，不存检查点、不评测；只看能跑、优势非零、新指标出现
SMOKE=$(python3 -c "import json;print(int(json.load(open('job_args.json')).get('smoke',0)))")
if [ "$SMOKE" = 1 ]; then
  (eval "$(conda shell.bash hook)"; conda activate $HOME/pg/env; python $LLM/test_pair_adv.py 2>&1 | tail -2 | tee -a $OUT/job.log)
  SSF=-1; [ $PG_ENV = alfworld ] && SSF=3   # ALFWorld 冒烟还要检查最终评测（从检查点 val_only），所以存第 3 步检查点
  ENVS_PER_WORKER=16 SAVE_FREQ=$SSF bash $RUNSH $ARM $SEED trainer.total_epochs=3 > $OUT/train_stdout.log 2>&1; rc=$?
  if [ $PG_ENV = alfworld ] && [ $rc -eq 0 ]; then
    env $EVAL_ENV bash $RUNSH $ARM $SEED trainer.total_epochs=3 trainer.val_only=True trainer.val_before_train=True env.seed=$((SEED + 100)) > $OUT/eval1.log 2>&1
    log "冒烟评测退出码 $?"
    grep -A6 "Initial validation metrics" $OUT/eval1.log | tr ',' '\n' | grep -E "success_rate|episode_length|len_at_max" | tee -a $OUT/job.log
  fi
  cp $RUN/train.log $OUT/train.log 2>/dev/null
  log "冒烟训练退出码 $rc"
  grep -oE "step:[0-9]+ |critic/advantages/(mean|max|min):[-0-9.e]+|episode/length/mean:[0-9.]+|episode/len_at_max_frac:[0-9.]+|val/episode_length/mean:[0-9.]+|val/len_at_max_frac:[0-9.]+" $OUT/train.log | tr '\n' ' ' | tee -a $OUT/job.log; echo
  grep -E "Traceback|Error" $OUT/train_stdout.log | tail -5 | tee -a $OUT/job.log
  log "结束"; exit $rc
fi
SF=150; [ "$CALIB" = 1 ] && SF=50
ENVS_PER_WORKER=16 SAVE_FREQ=$SF bash $RUNSH $ARM $SEED > $OUT/train_stdout.log 2>&1; rc=$?
cp $RUN/train.log $OUT/train.log 2>/dev/null
log "训练退出码 $rc"
[ $rc -eq 0 ] || { grep -E "Traceback|Error|out of memory" $OUT/train_stdout.log | tail -10; exit 1; }
grep "val/" $OUT/train.log | tail -1 | tr ' ' '\n' | grep -E "^val/|^step:" | tee -a $OUT/job.log

if [ "$CALIB" = 1 ]; then
  for st in 50 150; do d=$(find $RUN -type d -path "*global_step_$st/actor" | head -1)
    [ -n "$d" ] || { log "找不到第 $st 步检查点"; continue; }
    mkdir -p $OUT/calib_ckpt/step$st && (cd $d && find . -type f ! -name 'optim*' -exec cp --parents {} $OUT/calib_ckpt/step$st/ \;) && log "已存第 $st 步检查点 $(du -sh $OUT/calib_ckpt/step$st | cut -f1)"
  done
fi

# 最终评测，温度 0.4（val_kwargs，与训练脚本一致），共 2 遍（评测环境种子不同）。
# WebShop：500 个测试目标全部各跑一遍；ALFWorld（prereg D5）：valid_seen 上 256 回合，分 2 批
for r in 1 2; do
  env $EVAL_ENV bash $RUNSH $ARM $SEED \
    trainer.val_only=True trainer.val_before_train=True env.seed=$((SEED + 100 * r)) > $OUT/eval$r.log 2>&1
  log "评测第 $r 遍退出码 $?"
  grep -A6 "Initial validation metrics" $OUT/eval$r.log | tr ',' '\n' | grep -E "success_rate|task_score|episode_length|len_at_max" | tee -a $OUT/job.log
done
log "结束"

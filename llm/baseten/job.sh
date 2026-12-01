#!/bin/bash
# Baseten 训练任务（1 张 H100）里的冒烟测试：装环境 → 环境池等价性测试 → gigpo_bin 跑 3 次迭代，打印耗时和内存。
set -uo pipefail
cd "$(dirname "$0")"
LLM=$PWD/llm
export HOME=${HOME:-/root}
log () { echo "[$(date -u +%H:%M:%S)] $*"; }
log "硬件"; nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; nproc; free -g | sed -n 2p; df -h $HOME | tail -1
(while true; do echo "[mem $(date -u +%H:%M)] ram_used_gb=$(free -g | awk 'NR==2{print $3}') gpu_mb=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 60; done) &

if ! command -v conda >/dev/null; then   # setup.sh 要用 conda 装 Java 和 faiss
  (apt-get update -qq && apt-get install -y -qq git curl unzip procps >/dev/null) || true
  curl -sSL -o /tmp/mf.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/mf.sh -b -p $HOME/miniforge >/dev/null
  export PATH=$HOME/miniforge/bin:$PATH
fi
t0=$(date +%s)
log "安装开始"
bash $LLM/server/setup.sh $LLM > /tmp/setup.log 2>&1 || { tail -60 /tmp/setup.log; log "安装失败"; exit 1; }
tail -14 /tmp/setup.log; log "安装用时 $(( ($(date +%s)-t0)/60 )) 分钟"

eval "$(conda shell.bash hook)"; conda activate $HOME/pg/env
cd $HOME/pg/verl-agent
log "等价性测试开始"
timeout 1800 python $LLM/server/test_env_pool.py > /tmp/equiv.log 2>&1; log "等价性测试退出码 $?"
grep -v "Warning\|warn" /tmp/equiv.log | tail -25

log "冒烟测试开始（gigpo_bin，3 次迭代，每进程 16 个环境）"
t1=$(date +%s)
ENVS_PER_WORKER=16 timeout 3600 bash $LLM/server/run_webshop.sh gigpo_bin 0 trainer.total_epochs=3 trainer.val_before_train=False \
  trainer.test_freq=1000 trainer.save_freq=1000 > /tmp/smoke.log 2>&1; rc=$?
log "冒烟测试退出码 $rc，用时 $(( ($(date +%s)-t1)/60 )) 分钟"
grep -E "Traceback|Error|out of memory" /tmp/smoke.log | head -10 | cut -c1-300
for k in timing_s/step timing_s/gen timing_s/update_actor timing_s/old_log_prob timing_s/ref episode/success_rate episode/reward/mean episode/length/mean perf/max_memory_allocated_gb response_length/mean prompt_length/mean; do
  echo "$k: $(grep -o "$k:[0-9.e+-]*" /tmp/smoke.log | cut -d: -f2 | tr '\n' ' ')"
done
grep -E "^step:" /tmp/smoke.log | cut -c1-400 | tail -3
log "结束"

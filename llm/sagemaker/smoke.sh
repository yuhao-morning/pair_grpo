#!/bin/bash
# SageMaker 冒烟测试（1 张 H100，ml.p5.4xlarge）：装环境 → gigpo_bin 跑 2 次迭代并在第 2 步存检查点 →
# 新开一次训练，总迭代 3，应从第 2 步的检查点续跑、只跑第 3 步。日志和检查点写进 /opt/ml/checkpoints（持续同步到 S3）。
set -uo pipefail
cd "$(dirname "$0")"
LLM=$PWD/llm
export HOME=/opt/ml/work; mkdir -p $HOME        # /opt/ml 在任务的存储卷上，容器根分区小
OUT=/opt/ml/checkpoints/smoke; mkdir -p $OUT
log () { echo "[$(date -u +%H:%M:%S)] $*" | tee -a $OUT/job.log; }
log "硬件"; nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | tee -a $OUT/job.log; nproc; free -g | sed -n 2p; df -h $HOME /tmp / | tee -a $OUT/job.log
if [ ! -x $HOME/miniforge/bin/conda ]; then      # 不用镜像自带的 conda，统一用 Miniforge（与 Baseten 相同）
  (apt-get update -qq && apt-get install -y -qq git curl unzip procps >/dev/null) || true
  curl -sSL -o /tmp/mf.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/mf.sh -b -p $HOME/miniforge >/dev/null
fi
export PATH=$HOME/miniforge/bin:$PATH
t0=$(date +%s); log "安装开始"
bash $LLM/server/setup.sh $LLM > $OUT/setup.log 2>&1 || { tail -60 $OUT/setup.log; log "安装失败"; exit 1; }
log "安装用时 $(( ($(date +%s)-t0)/60 )) 分钟"

CK="trainer.default_local_dir=$OUT/ckpt trainer.max_actor_ckpt_to_keep=1 trainer.val_before_train=False trainer.test_freq=1000"
t1=$(date +%s)
ENVS_PER_WORKER=16 timeout 3000 bash $LLM/server/run_webshop.sh gigpo_bin 0 $CK trainer.total_epochs=2 trainer.save_freq=2 > $OUT/run1.log 2>&1
log "第一段退出码 $?，用时 $(( ($(date +%s)-t1)/60 )) 分钟"; ls -la $OUT/ckpt 2>&1 | tee -a $OUT/job.log; du -sh $OUT/ckpt | tee -a $OUT/job.log
t2=$(date +%s)
ENVS_PER_WORKER=16 timeout 2400 bash $LLM/server/run_webshop.sh gigpo_bin 0 $CK trainer.total_epochs=3 trainer.save_freq=1000 > $OUT/run2.log 2>&1
log "第二段退出码 $?，用时 $(( ($(date +%s)-t2)/60 )) 分钟"
grep -iE "resum|load.*checkpoint|global_step" $OUT/run2.log | head -5 | cut -c1-200 | tee -a $OUT/job.log
for f in run1 run2; do log "$f 的步：$(grep -oE '(^| )step:[0-9]+ ' $OUT/$f.log | tr -d ' ' | tr '\n' ' ')"; done
for k in timing_s/step timing_s/gen timing_s/update_actor perf/max_memory_allocated_gb episode/success_rate; do log "$k: $(grep -o "$k:[0-9.e+-]*" $OUT/run1.log $OUT/run2.log | cut -d: -f3 | tr '\n' ' ')"; done
grep -E "Traceback|Error|out of memory" $OUT/run1.log $OUT/run2.log | head -10 | cut -c1-300 | tee -a $OUT/job.log
log "结束"

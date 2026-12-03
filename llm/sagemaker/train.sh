#!/bin/bash
# SageMaker 正式训练（1 张 H100，ml.p5.4xlarge，托管 Spot）：与 Baseten 的 train_job.sh 相同的训练和评测，
# 区别只在存储：检查点每 25 步存进 /opt/ml/checkpoints（持续同步到 S3）。Spot 被收回后 SageMaker 会重启任务并
# 恢复这个目录，verl 的 resume_mode=auto 从最新检查点续跑；已完成的评测不会重做。
set -uo pipefail
cd "$(dirname "$0")"
LLM=$PWD/llm
export HOME=/opt/ml/work; mkdir -p $HOME
ARM=$(python3 -c "import json;print(json.load(open('job_args.json'))['arm'])")
SEED=$(python3 -c "import json;print(json.load(open('job_args.json'))['seed'])")
NAME=${ARM}_s${SEED}; OUT=/opt/ml/checkpoints/$NAME; mkdir -p $OUT
log () { echo "[$(date -u +%H:%M:%S)] $*" | tee -a $OUT/job.log; }
log "臂 $ARM 种子 $SEED（启动；已有检查点：$(cat $OUT/ckpt/latest_checkpointed_iteration.txt 2>/dev/null || echo 无)）"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ ! -x $HOME/miniforge/bin/conda ]; then
  (apt-get update -qq && apt-get install -y -qq git curl unzip procps >/dev/null) || true
  curl -sSL -o /tmp/mf.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/mf.sh -b -p $HOME/miniforge >/dev/null
fi
export PATH=$HOME/miniforge/bin:$PATH
bash $LLM/server/setup.sh $LLM > $OUT/setup.log 2>&1 || { tail -40 $OUT/setup.log; log "安装失败"; exit 1; }
log "安装完成"
CK="trainer.default_local_dir=$OUT/ckpt trainer.max_actor_ckpt_to_keep=1 trainer.resume_mode=auto"
if [ "$(cat $OUT/ckpt/latest_checkpointed_iteration.txt 2>/dev/null)" != "150" ]; then
  ENVS_PER_WORKER=16 SAVE_FREQ=25 bash $LLM/server/run_webshop.sh $ARM $SEED $CK >> $OUT/train_stdout.log 2>&1; rc=$?
  cp $HOME/pg/runs/$NAME/train.log $OUT/train.log 2>/dev/null
  log "训练退出码 $rc"
  [ $rc -eq 0 ] || { grep -E "Traceback|Error|out of memory" $OUT/train_stdout.log | tail -10; exit 1; }
fi
for r in 1 2; do
  grep -q "Initial validation metrics" $OUT/eval$r.log 2>/dev/null && continue    # Spot 重启后跳过已完成的评测
  ENVS_PER_WORKER=16 VAL_SIZE=500 VAL_BATCH=500 bash $LLM/server/run_webshop.sh $ARM $SEED $CK \
    trainer.val_only=True trainer.val_before_train=True env.seed=$((SEED + 100 * r)) > $OUT/eval$r.log 2>&1
  log "评测第 $r 遍退出码 $?"
  grep "step:150 - val/" $OUT/eval$r.log | tail -1 | tr '-' '\n' | grep -E "success_rate|task_score" | tee -a $OUT/job.log
done
log "结束"

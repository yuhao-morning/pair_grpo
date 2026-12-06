#!/bin/bash
# 一次 ALFWorld 训练运行（prereg D5）。超参取自 verl-agent 20bd331 examples/gigpo_trainer/run_alfworld.sh，
# 只改不影响数学的设置：1 张卡、TP=1、vLLM 显存比例 0.4、微批 32→16（mini batch 256 不变）。
# 用法：bash run_alfworld.sh <臂> <种子> [额外的 hydra 覆盖...]
#   臂：alf_gigpo（官方设置：γ=0.95，mean_std_norm）
#       alf_pair_gigpo_lex（与 prereg_D4.md 相同：γ=1，平局按步数少者 ±0.1，ε=1e-6）
set -euo pipefail
ARM=$1; SEED=$2; shift 2
ROOT=$HOME/pg
cd $ROOT/verl-agent
eval "$(conda shell.bash hook)"; conda activate $ROOT/env
export ALFWORLD_DATA=$ROOT/alfworld_data
ulimit -u 65536 || true
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
[ "${CC%%.*}" -ge 10 ] || export VLLM_ATTENTION_BACKEND=XFORMERS

case $ARM in
  alf_gigpo)          ADV=gigpo;          GAMMA=0.95 ;;
  alf_pair_gigpo_lex) ADV=pair_gigpo_lex; GAMMA=1.0 ;;
  *) echo "未知的臂 $ARM"; exit 1 ;;
esac
NAME=${ARM}_s${SEED}
OUT=$ROOT/runs/$NAME
mkdir -p $OUT

# 训练中的验证：官方 128 个；最终评测用 VAL_SIZE=256、VAL_BATCH=128（分 2 批）
python3 -m examples.data_preprocess.prepare --mode text --train_data_size 16 --val_data_size ${VAL_SIZE:-128} >/dev/null

# ALFWorld 每个环境一个 Ray actor（训练 128 + 验证 128，各 0.1 CPU = 25.6），超过 Ray 在 Baseten 容器里检测到的 CPU 数会死锁；
# 显式给 Ray 足够的逻辑 CPU（只影响调度记账，不改数学）。cgroup 配额打出来备查。
echo "cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)  nproc: $(nproc)" | tee -a $OUT/train.log
python3 -m verl.trainer.main_ppo \
    ray_init.num_cpus=${RAY_CPUS:-64} \
    algorithm.adv_estimator=$ADV \
    data.train_files=$HOME/data/verl-agent/text/train.parquet \
    data.val_files=$HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=16 \
    data.val_batch_size=${VAL_BATCH:-128} \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-1.5B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM:-0.4} \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=$GAMMA \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode=mean_std_norm \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=$SEED \
    env.max_steps=50 \
    env.rollout.n=8 \
    env.resources_per_worker.num_cpus=0.1 \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name=pair_grpo_alfworld \
    trainer.experiment_name=$NAME \
    trainer.default_local_dir=$OUT/ckpt \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=${SAVE_FREQ:-150} \
    trainer.test_freq=5 \
    trainer.total_epochs=150 \
    trainer.val_before_train=True "$@" 2>&1 | tee -a $OUT/train.log

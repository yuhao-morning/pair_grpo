"""Baseten 训练任务（1 张 H100）。上传目录由 make_bundle.sh 生成：
没有 job_args.json 时是冒烟测试（job.sh）；有的话按其中的臂和种子跑完整训练和评测（train_job.sh）。
用法：truss train push baseten_config.py"""
import json
from pathlib import Path
from truss.base.truss_config import AcceleratorSpec
from truss_train import CacheConfig, CheckpointingConfig, Compute, Image, Runtime, TrainingJob, TrainingProject

ARGS = Path(__file__).with_name("job_args.json")
args = json.loads(ARGS.read_text()) if ARGS.exists() else None
NAME = f"{args['arm']}-s{args['seed']}".replace("_", "-") if args else "smoke-gigpo-bin"
START = "bash train_job.sh" if args else "bash job.sh"

training_project = TrainingProject(
    name="pair-grpo-webshop",
    job=TrainingJob(
        name=NAME,
        # 与 DiffusionGemma SFT 用过的同一个固定镜像；我们的环境装在其中的 conda 里，不用镜像自带的 torch
        image=Image(base_image="pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime@sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca"),
        # 8 CPU / 96Gi 与该项目验证过的单卡分配一致；要更多 CPU/内存可能被分到多卡机器
        compute=Compute(accelerator=AcceleratorSpec(accelerator="H100", count=1), cpu_count=8, memory="96Gi"),
        runtime=Runtime(
            start_commands=[START],
            environment_variables={"TOKENIZERS_PARALLELISM": "false"},
            checkpointing_config=CheckpointingConfig(enabled=bool(args)),   # 训练任务把日志和指标存进 $BT_CHECKPOINT_DIR
            cache_config=CacheConfig(enabled=False),
        ),
    ),
)

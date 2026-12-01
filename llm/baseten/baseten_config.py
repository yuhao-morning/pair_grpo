"""Baseten 训练任务：pair-GRPO 的 WebShop 冒烟测试（1 张 H100）。
在由 make_bundle.sh 生成的上传目录里使用：truss train push baseten_config.py"""
from truss.base.truss_config import AcceleratorSpec
from truss_train import CacheConfig, CheckpointingConfig, Compute, Image, Runtime, TrainingJob, TrainingProject

training_project = TrainingProject(
    name="pair-grpo-webshop",
    job=TrainingJob(
        name="smoke-gigpo-bin",
        # 与 DiffusionGemma SFT 用过的同一个固定镜像；我们的环境装在其中的 conda 里，不用镜像自带的 torch
        image=Image(base_image="pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime@sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca"),
        # 8 CPU / 96Gi 与该项目验证过的单卡分配一致；要更多 CPU/内存可能被分到多卡机器
        compute=Compute(accelerator=AcceleratorSpec(accelerator="H100", count=1), cpu_count=8, memory="96Gi"),
        runtime=Runtime(
            start_commands=["bash job.sh"],
            environment_variables={"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"},
            checkpointing_config=CheckpointingConfig(enabled=False),
            cache_config=CacheConfig(enabled=False),
        ),
    ),
)

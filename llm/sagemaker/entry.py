"""SageMaker 训练任务入口：sagemaker-training 工具包用 python 运行本文件。
有 job_args.json（臂和种子）就跑正式训练 train.sh，否则跑冒烟测试 smoke.sh。"""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
script = 'train.sh' if os.path.exists(os.path.join(here, 'job_args.json')) else 'smoke.sh'
sys.exit(subprocess.run(['bash', os.path.join(here, script)]).returncode)

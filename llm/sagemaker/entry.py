"""SageMaker 训练任务入口：sagemaker-training 工具包用 python 运行本文件，这里只转给 bash 脚本。"""
import subprocess, sys
sys.exit(subprocess.run(['bash', sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith('.sh') else 'smoke.sh']).returncode)

#!/bin/bash
# 生成 Baseten 上传目录：只放任务需要的文件（llm 下的补丁、优势估计、服务器脚本），不放 llm/local 等本地文件。
# 用法：bash llm/baseten/make_bundle.sh <输出目录> [臂 种子]   （不给臂和种子就是冒烟测试）
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:?输出目录}
mkdir -p $OUT/llm
cp llm/baseten/job.sh llm/baseten/train_job.sh llm/baseten/baseten_config.py $OUT/
if [ $# -ge 3 ]; then printf '{"arm": "%s", "seed": %s}\n' $2 $3 > $OUT/job_args.json; fi
cp -R llm/verl_patch llm/server $OUT/llm/
cp llm/pair_adv.py llm/test_pair_adv.py $OUT/llm/
find $OUT -name '__pycache__' -prune -exec rm -rf {} +
echo "bundle: $OUT"; find $OUT -type f | sort

#!/bin/bash
# 在一台单卡机器上安装：verl-agent（固定提交）+ 我们的补丁 + 环境（WebShop 或 ALFWorld，由 PG_ENV 选，默认 webshop）。可以重复运行。
# 只有 $HOME 在重启后保留，所以 conda 环境和数据都放在 $HOME/pg 下。
# 用法（在服务器上）：bash setup.sh <本仓库 llm 目录的路径>
set -eo pipefail   # 不用 -u：conda 的 activate/deactivate 脚本（如 openjdk 的）会引用未定义变量
LLM=${1:?需要本仓库 llm 目录的路径}
PG_ENV=${PG_ENV:-webshop}
ROOT=$HOME/pg
COMMIT=20bd331
mkdir -p $ROOT && cd $ROOT
export TMPDIR=$ROOT/tmp && mkdir -p $TMPDIR   # pip 的临时目录和缓存放同一分区，否则 flash-attn 的预编译包挪不过去

# 1. verl-agent 固定提交 + 补丁
if [ ! -d verl-agent ]; then git clone -q https://github.com/langfengQ/verl-agent.git; fi
cd verl-agent
git checkout -q $COMMIT
git checkout -q -- .                       # 重装时先还原，补丁总是打在干净的提交上
git apply $LLM/verl_patch/pair.patch
cp $LLM/pair_adv.py gigpo/pair_adv.py

# 2. 环境的 conda 环境（verl-agent 要求 Python 3.10 单独一个环境）
eval "$(conda shell.bash hook)"
[ -d $ROOT/env ] || conda create -y -q -p $ROOT/env python=3.10
conda activate $ROOT/env

if [ "$PG_ENV" = alfworld ]; then
# 2'. ALFWorld（prereg D5）：按 verl-agent README 的版本安装，数据放 $ROOT/alfworld_data（文本版只用 json 与 logic）
  pip install -q gymnasium==0.29.1 stable-baselines3==2.6.0 alfworld
  export ALFWORLD_DATA=$ROOT/alfworld_data
  [ -d $ALFWORLD_DATA/json_2.1.1/valid_seen ] || alfworld-download -f
  for d in json_2.1.1/train json_2.1.1/valid_seen logic; do [ -d $ALFWORLD_DATA/$d ] || { echo "ALFWorld 数据缺 $d"; exit 1; }; done
  echo "ALFWorld 验证集游戏数 $(find $ALFWORLD_DATA/json_2.1.1/valid_seen -name 'game.tw-pddl' | wc -l)"
else

WS=$ROOT/verl-agent/agent_system/environments/env_package/webshop/webshop
cd $WS
if [ ! -f data/items_human_ins.json ]; then
  ./setup.sh -d small || true               # 依赖、openjdk、faiss、数据、spaCy、索引；下面逐项补齐失败的部分
fi
# 2a. 数据：官方脚本用 gdown 从 Google Drive 下载，常因"访问过多"失败。失败时改用 Hugging Face 镜像
#     YWZBrandon/webshop-data（另两个独立镜像的全量文件大小与它一致），并核对文件大小。
HF=https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/main
mkdir -p data
for f in items_shuffle_1000.json:4467013 items_ins_v2_1000.json:147099 items_human_ins.json:5137548; do
  name=${f%%:*}; size=${f##*:}
  if [ ! -f data/$name ] || [ "$(stat -c %s data/$name)" != "$size" ]; then curl -sSL -o data/$name $HF/$name; fi
  [ "$(stat -c %s data/$name)" == "$size" ] || { echo "$name 大小不对"; exit 1; }
done
# 2b. conda 装 faiss 时会带进 numpy 2.x，和 pip 装的 1.26.4 的文件混在一起，spaCy/thinc 和 scipy 随之报错。
#     WebShop 代码不用 faiss，所以直接移除 conda 的 numpy，再干净地装 1.26.4。
if [ -d $ROOT/env/lib/python3.10/site-packages/numpy-2*.dist-info ] 2>/dev/null || ls -d $ROOT/env/lib/python3.10/site-packages/numpy-2* >/dev/null 2>&1; then
  conda remove -y -q -p $ROOT/env --force numpy || true
  rm -rf $ROOT/env/lib/python3.10/site-packages/numpy $ROOT/env/lib/python3.10/site-packages/numpy-*.dist-info $ROOT/env/lib/python3.10/site-packages/numpy.libs
fi
pip install -q --no-deps numpy==1.26.4
python -c "import numpy, scipy.special; assert numpy.__version__ == '1.26.4'"
# spaCy 模型：`spacy download` 查不到版本时会拼出错误地址（-en_core_web_lg），而且会降级 typer。
#     直接按与 spaCy 3.7 配套的 3.7.1 版本地址安装，不带依赖；装完检查能加载。
for m in en_core_web_sm en_core_web_lg; do
  python -c "import spacy; spacy.load('$m')" 2>/dev/null || \
    pip install -q --no-deps https://github.com/explosion/spacy-models/releases/download/$m-3.7.1/$m-3.7.1-py3-none-any.whl
done
python -c "import spacy; spacy.load('en_core_web_sm'); spacy.load('en_core_web_lg')"
# 2c. 检索索引：转换商品文件后建 Lucene 索引
if [ "$(ls search_engine/indexes_1k 2>/dev/null | wc -l)" -lt 3 ]; then
  cd search_engine && mkdir -p resources resources_100 resources_1k resources_100k indexes
  python convert_product_file_format.py
  ./run_indexing.sh || true                # 也会尝试 100k / 全量索引，small 数据下这些会失败，只要 1k 索引建好即可
  cd ..
fi
[ "$(ls search_engine/indexes_1k | wc -l)" -ge 3 ] || { echo "1k 检索索引没建好"; exit 1; }
fi
cd $ROOT/verl-agent

# 3. 训练栈。H100/L40S 用 verl-agent README WebShop 一节的版本（torch 2.6 / cu124）；
#    Blackwell（计算能力 12.x，例如 g7e）不支持 cu124，改用 README 主安装路线的 vllm 0.11.0（自带 torch 2.8 / cu128）。
#    只换软件版本，不改任何超参（prereg.md 第 1 节）。
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [ "${CC%%.*}" -ge 10 ]; then
  pip install -q vllm==0.11.0
  pip install -q flash-attn==2.8.3 --no-build-isolation
  pip install -q -e .
else
  pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  # 直接装 flash-attn 官方的预编译包（torch 2.6、cu12、cxx11abi=False 与上面的 torch 一致），不现场编译
  pip install -q https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
  pip install -q -e .
  # vllm 0.8.2 钉死的 xgrammar==0.1.16 已从 PyPI 下架；只用于约束解码，本实验用不到。
  # 按 vllm 自己的依赖清单装依赖，只把它换成最接近的 0.1.17，再不带依赖地装 vllm。
  if ! python -c "import vllm" 2>/dev/null; then
    rm -rf $TMPDIR/vw && pip download -q --no-deps vllm==0.8.2 -d $TMPDIR/vw
    unzip -p $TMPDIR/vw/vllm-0.8.2*.whl vllm-0.8.2.dist-info/METADATA | sed -n 's/^Requires-Dist: //p' \
      | grep -v 'extra ==' | sed 's/^xgrammar==0.1.16/xgrammar==0.1.17/' > $TMPDIR/vllm_reqs.txt
    pip install -q -r $TMPDIR/vllm_reqs.txt
    pip install -q --no-deps vllm==0.8.2
  fi
fi
pip install -q --no-deps numpy==1.26.4   # 上面的安装可能又换了 numpy

[ "$PG_ENV" = alfworld ] && python -c "import alfworld, textworld; print('alfworld ok')"
[ "$PG_ENV" = alfworld ] || python -c "import spacy"
python -c "import numpy, torch, vllm, flash_attn; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'vllm', vllm.__version__)"
python $LLM/test_pair_adv.py
echo "安装完成"

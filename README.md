# Vectaix-Chem-1B

面向化学的 1,007,514,368 参数稠密因果语言模型。Shuai Wu 负责模型开发，Zhijun Wang 担任化学专家顾问。预训练入口直接从配置构造随机权重，训练数据和分词器均独立准备。[研究方向与作者书目](research/chemistry.md)

## 架构

| 项目 | 设置 |
|---|---|
| 解码器 | 26 层，隐藏维度 1,792，前馈维度 5,632 |
| 注意力 | 14 个查询头，2 个键值头，每头 128 维，因果 SDPA |
| 其余组件 | RoPE、RMSNorm、SwiGLU、共享输入嵌入与输出权重 |
| 分词 | 字节级 BPE，16,384 个 token |
| 位置配置 | 2,048。每次训练使用的实际序列长度见运行日志 |

## 数据和复现

数据构建和模型训练使用独立的 Python 环境。首阶段原始文档、训练数组、验证数组、分词器和清单位于 data/stage1。专题阶段位于 data/specialist。首阶段语料与专题语料有重叠，计算唯一数据量时应按来源去重。[语料说明和评测协议](research/data.md) · [完整性复核](research/corpus-audit.json)

在数据环境中运行以下命令。归档中提供的 tokenizer.json 和 manifest.json 是本次训练的精确版本。

~~~bash
python -m pip install -r requirements-data.txt
python sources.py eval
python sources.py forum
python sources.py qm9
python sources.py wiki --shards 3
python sources.py cosmo --shards 3
python textbooks.py
python corpus.py --out data/stage1
python specialize.py
~~~

模型环境安装 requirements-model.txt，按运行平台选择对应的 PyTorch 构建。Colab 运行时的 PyTorch 可以直接使用。以下是首个正式 CPU 训练阶段的完整超参数，目录名可按实际部署位置调整。

~~~bash
python train.py --data data/stage1 --out runs/cpu-stage \
  --device cpu --optimizer adamw --threads 4 --length 128 \
  --micro 2 --accum 1 --val-blocks 12 --steps 256 \
  --save-every 32 --lr 0.00015
~~~

脚本写出 metrics.jsonl、含优化器状态的 latest.pt 和 Transformers 可读的 hf-step 目录。相同阶段中断后，在同一条命令末尾加入 --resume。跨阶段继续预训练时，使用新的输出路径、独立采样种子、与父阶段相同的分词器，并以 --parent 指定本项目上一阶段的 latest.pt。推理导出采用 BF16，训练检查点保留全精度参数。

Colab 文件传输使用现有 CLI 的已认证连接。上传在项目根目录执行，例如 python colab_io.py 会话名 push data/stage1。模型目录可用 model 子命令取回，程序逐文件核对 SHA-256。数据与结果保存在私有 Drive 的 Vectaix-Chem-1B 目录。

## 评测

三组对照分别是 SmolLM2-135M、Qwen2.5-0.5B 和 Pythia-1B 的基础权重。每次评测使用两个 MMLU 化学科目、ARC-Challenge 和 ChemBench 单选子集。各任务的逐题预测及置信区间保存在运行输出中。固定版本与实测对照结果可独立检查。[对照模型版本](baselines.py) · [对照模型实测](research/reference-scores.json)

~~~bash
python baselines.py
python evaluate.py --model .cache/baselines/Qwen2.5-0.5B --out runs/eval/Qwen2.5-0.5B
python evaluate.py --model runs/cpu-stage/hf-step-000256 --out runs/eval/Vectaix-step256
~~~

单卡耗时取决于卡型、序列长度、有效批量和优化器。以 10 亿参数、约 200 亿 token 的经典算力最优估算为量级参考，首阶段语料的一遍约占其 0.25%。验收依据是已处理 token、实测化学准确率和推理成本。[Hoffmann 等人的缩放研究](https://arxiv.org/abs/2203.15556)

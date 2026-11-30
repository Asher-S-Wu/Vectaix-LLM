# Vectaix-Chem-1B

面向化学的 1,007,514,368 参数稠密因果语言模型。Shuai Wu 负责模型开发，Zhijun Wang 担任化学专家顾问。预训练入口直接从配置构造随机权重，训练数据和分词器均独立准备。[研究方向与作者书目](research/chemistry.md)

## 权重和运行记录

最终检查点累计处理 243,982,336 个训练 token。ChemBench-SC 六主题单选子集得分为 195/770（25.32%），同协议下 Qwen3-0.6B-Base 为 371/770（48.18%）。模型卡提供本地推理示例，验收报告包含标准任务、生成评测和训练预算曲线。[模型卡](models/Vectaix-Chem-1B/README.md) · [验收报告](RESULTS.md)

主模型的 Transformers 目录为 `models/Vectaix-Chem-1B`。累计训练量记录在 `progress.json`，权重与分词器的散列记录在 `SHA256SUMS`。完整 Transformers 归档和包含优化器状态的原生检查点分别以单文件提供，下载需要项目 Drive 权限。[最终 Transformers 归档](https://drive.google.com/file/d/1yCQR1yqXSiW__r-7hYOPIizy9aqDvMOY/view) · [最终原生检查点](https://drive.google.com/file/d/1vCc1g7prKActAvgYsKEwJ-UjbzZ-7pLe/view) · [项目私有 Drive](https://drive.google.com/drive/folders/1LvyRUZZA72JmVXY22RtG7hrJAWtW8Wkg)

四个阶段各保留一份 Transformers 归档和一份原生检查点。归档清单列出八个文件的 Drive ID、大小和 MD5，可独立核验下载结果。[阶段归档清单](research/checkpoint-archives.json)

单独下载最终 Transformers 归档后，执行 `tar -xf tpu-final-003668-hf.tar`，将模型卡示例的 `path` 设为解压得到的 `hf-step-003668`。此目录可直接由 Hugging Face Transformers 加载。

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

本次 CPU 初始化与训练使用 Colab 随附的 PyTorch 2.14.1+cpu 和 Transformers 5.22.1，独立显卡评测使用 PyTorch 2.8.0+cu128 和 Transformers 4.57.6。本地评测环境可按 requirements-model.txt 安装。以下命令给出首个 CPU 阶段的超参数，默认随机种子为 3407。[实际环境版本](research/environment.json)

~~~bash
python train.py --data data/stage1 --out runs/cpu-stage \
  --device cpu --optimizer adamw --threads 4 --length 128 \
  --micro 2 --accum 1 --val-blocks 12 --steps 256 \
  --save-every 32 --lr 0.00015
~~~

脚本写出 metrics.jsonl、含优化器状态的 latest.pt 和 Transformers 可读的 hf-step 目录。相同阶段中断后，在同一条命令末尾加入 --resume。跨阶段继续预训练时，使用新的输出路径、独立采样种子、与父阶段相同的分词器，并以 --parent 指定本项目上一阶段的 latest.pt。推理导出采用 BF16，训练检查点保留全精度参数。

Colab 文件传输使用现有 CLI 的已认证连接。上传在项目根目录执行，例如 python colab_io.py 会话名 push data/stage1。模型目录可用 model 子命令取回，程序逐文件核对 SHA-256。数据与结果保存在私有 Drive 的 Vectaix-Chem-1B 目录。

### TPU 主训练

V5e 运行入口是 train_tpu.py。它从本项目 CPU 第 32 步的 BF16 权重继续训练，读取其累计 8,192 个 token。TPU 阶段把完整权重转为 FP32 主参数，矩阵乘法使用 BF16，新建因子化 Adafactor 优化器。每批 8 条序列、每条 512 个 token。基础与专题样本按块混洗一遍后进行验证。训练报告同时给出两份语料各自的验证损失。

在本机用 parity.py 从 CPU 导出权重生成 parity.npz。将 parent 目录（含 SHA256SUMS）、parity.npz、基础语料 data、专题语料 specialist 和 train_tpu.py 放入同一个 TPU 工作目录。运行时先核对父检查点，再比较两个实现对同一验证片段的下一词元 logits。TPU 原生检查点 latest.pkl 含优化器状态，HF 目录用于通用推理。

~~~bash
python parity.py --model runs/cpu-stage/hf-step-000032 --data data/stage1 --out parity.npz
# 在 Colab TPU 工作目录执行
python train_tpu.py --out tpu-main
~~~

### 后续训练课程

完成第一遍混合语料后，各阶段直接读取上一阶段的 FP32 原生参数。各阶段重新建立 Adafactor 学习率曲线。下表列出在读取 TPU 检查点的考试成绩前确定的训练安排，实际完成步数以训练日志为准。Colab 使用 JAX 0.11.2 与 Optax 0.2.8。

| 阶段 | 第一份语料 | 第二份语料及采样次数 | 序列长度 × 批大小 | 学习率峰值 |
|---|---|---|---:|---:|
| 基础 | 首阶段 | 专题 × 1 | 512 × 8 | 0.0007 |
| 扩展 | 中英文扩展文章 | 论文引言与结论 × 2 | 1,024 × 4 | 0.0004 |
| 领域 | 新增分片中的化学与分子科学文章 | 化学课程 × 3 | 1,024 × 4 | 0.00025 |
| 收尾 | 专题 | 化学课程 × 2 | 2,048 × 2 | 0.00012 |

固定分词器、语料拆分和具体采样种子保存在代码与运行清单。执行下列命令生成课程材料，随后按阶段向 Colab 放入各自独立的数据目录。首阶段只取最初三个分片，扩展阶段和领域阶段使用后续分片。[课程控制脚本](run_curriculum.py) · [语料与许可](research/data.md)

~~~bash
python sources.py wiki --shards 18
python sources.py cosmo --shards 18
python sources.py wiki-zh --shards 6
python extend.py
python papers.py
python curriculum.py
python extend.py --out data/domain --previous data/stage1 data/specialist data/extension data/curriculum --first 9 --end 18 --zh-first 3 --zh-end 6 --domain-only
~~~

## 评测

实测参照包括 SmolLM2-135M、Qwen2.5-0.5B、Qwen3-0.6B-Base、Pythia-1B、Galactica-1.3B 五个基础模型，以及单独标注的 ChemLLM-2B 化学对话模型。每次评测使用两个 MMLU 化学科目、ARC-Challenge 和 ChemBench 单选子集。各任务的逐题预测及置信区间保存在运行输出中。固定版本与实测对照结果可独立检查。[对照模型版本](baselines.py) · [对照模型实测](research/reference-scores.json)

~~~bash
python baselines.py
python evaluate.py --model .cache/baselines/Qwen2.5-0.5B --out runs/eval/Qwen2.5-0.5B
python evaluate.py --model models/Vectaix-Chem-1B --out runs/eval/Vectaix-Chem-1B
python text_eval.py --model models/Vectaix-Chem-1B --out runs/eval/Vectaix-Chem-1B
python text_eval.py --model models/Vectaix-Chem-1B --out runs/eval/Vectaix-Chem-1B --later-corpora
python -m pip install "lm_eval[hf]==0.4.13" "datasets==3.6.0"
python harness_eval.py --model models/Vectaix-Chem-1B --out runs/eval/Vectaix-Chem-1B
~~~

补充文本面板从扩展、论文、领域和课程语料的留出文档取样。可在数据环境运行 `python validation_passages.py` 复核入选来源及其在六份训练快照中的重合检查。[样本清单](research/later-corpora-panel.json)

单卡耗时取决于卡型、序列长度、有效批量和优化器。以 10 亿参数、约 200 亿 token 的经典算力最优估算为量级参考，首阶段语料的一遍约占其 0.25%。验收依据是已处理 token、实测化学准确率和推理成本。[Hoffmann 等人的缩放研究](https://arxiv.org/abs/2203.15556)

### ChemBench 生成评测

分析化学面板使用 ChemBench 0.3.0 的 CompletionPrompter，对核磁谱峰数、分子结构与晶体学三个完整题组生成答案。每个模型的逐题答案、解析结果与总分写入其评测目录。[协议与固定题组](research/data.md)

~~~bash
python -m pip install chembench==0.3.0 litellm==1.65.8
python chembench_eval.py --model models/Vectaix-Chem-1B --out runs/eval/Vectaix-Chem-1B
~~~

### 私有检查点归档

原生检查点包含 FP32 权重、Adafactor 状态、采样设置和父阶段训练量。训练程序将归档回执写入 `metrics.jsonl`，标明文件名、字节数、MD5 和实际存放处。阶段收尾时两份工件分别保存为原生检查点和 Transformers 归档。恢复阶段使用同一数据清单和采样种子，并从已验证的步数继续。第 2,048 步的两次独立导出具有相同的权重 SHA-256。[恢复核验](research/replay-verification.json) · [归档程序](checkpoint_drive.py)

### 中文化学测评

~~~bash
python chinese_chemistry_eval.py prepare
python chinese_chemistry_eval.py audit
python chinese_chemistry_eval.py score --model models/Vectaix-Chem-1B --out runs/eval/Vectaix-Chem-1B
~~~

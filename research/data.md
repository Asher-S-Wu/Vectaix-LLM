# 语料来源与评测隔离

首阶段以英文为主。数据集的实际单位是分词后的 token。每篇保留文档在 documents.jsonl 中有来源、语料族和拆分标记。打包数组、分词器和文档清单均计算 SHA-256。完整文件保存在私有 Google Drive，训练和评测在 Colab 读取。

| 来源 | 首阶段训练 token | 选取与归属 |
|---|---:|---|
| OpenStax 普通化学及有机化学 | 646,357 | 教材 XML 的标题及正文段落。保留模块链接。仓库快照采用 CC BY-NC-SA 4.0。[普通化学](https://github.com/openstax/osbooks-chemistry-bundle) · [有机化学](https://github.com/openstax/osbooks-organic-chemistry) |
| Chemistry、Matter Modeling、Physics Stack Exchange | 13,574,584 | 每题优先选取获认可且净投票为正的回答，保留帖子地址及回答作者。快照标注 CC BY-SA 4.0，原帖许可版本可按发表日期查询。[数据卡](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences) · [原站许可](https://chemistry.stackexchange.com/help/licensing) |
| QM9 | 3,954,416 | 取编号可被 3 整除的记录，排除发布方列出的 3,054 个几何一致性异常分子。将分子式、偶极矩和轨道能级转为文本，保留原始单位和分子编号。Figshare 数据条目标注 CC0。[数据条目](https://api.figshare.com/v2/articles/1057646) · [异常清单](https://api.figshare.com/v2/articles/1057644) · [原始论文](https://doi.org/10.1038/sdata.2014.22) |
| Cosmopedia v2 | 23,572,138 | 从前三个分片筛选化学、分子科学、数学和物理教育文本。该部分为合成教材类文本，可能包含生成错误。SmolLM-Corpus 数据库标注 ODC-By。[数据卡](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) |
| 英文维基百科 | 7,957,434 | 从 2023-11-01 快照前三个分片筛选，保留文章链接。快照许可标注 CC BY-SA 3.0 和 GFDL。[快照](https://huggingface.co/datasets/wikimedia/wikipedia) |

合计 49,704,929 个训练 token，另有 500,059 个验证 token。验证样本按文档确定，QM9 按结构字符串确定。BPE 使用训练拆分的确定性子样本，词表 16,384。教材与其他来源的许可分别适用，本次工件按研究用途存储。

另行准备的专题语料沿用首阶段分词器。新增部分包含 3,290 篇带有 CC BY 标记、经 DOI 去重的公开论文摘要，以及 12,616 道按公式计算答案的练习。专题围绕均相催化、选择性与计算机理检索，练习涵盖自由能、对映体过量、周转频率、光谱和轨道能级。为保留基础语言分布，混入首阶段文档的确定性子样本，原有训练与验证归属逐篇保留。该语料共有 9,428,202 个训练 token 和 99,446 个验证 token。[Europe PMC 数据接口](https://www.ebi.ac.uk/europepmc/webservices/rest/)

## 后续预训练语料

2026 年 12 月 1 日核对了本轮扩展池 `h100-scale-v1` 的 37 个训练分片。共 2,000,171,340 个 token，其中通识教育 1,498,319,252 个，STEM 基础 425,044,145 个，标为化学与分子科学的有 76,807,943 个，占 3.84%。这个分类来自筛选器。训练每条序列以 80% 概率抽取扩展池，另外 20% 来自六份历史语料。评估化学专长时单独观察专题与领域验证集，并报告固定化学基准的成绩。[本轮训练与验收](../HANDOFF.md)

为后续化学预训练单独准备的 `chemistry-extension-v2` 已完成打包和 Drive 校验。从先前未使用的 16 个 Cosmopedia 分片和 6 个英文维基分片选取化学与分子科学文档。训练拆分有 112,724 篇、84,867,143 tokens，验证拆分有 1,167 篇、897,923 tokens。每条记录保留来源、分片、行号和快照版本。回查六份历史语料、本轮扩展池的训练及验证正文、固定评测题干和 531 段文本面板后，排除了 10,047 条重复记录及 15 条命中评测文本的记录。[准备程序](../prepare_chemistry_extension.py) · [文件摘要与数据清单](https://drive.google.com/open?id=1NgpAuV9McbfVXum_sYheYTNi2OoWEMEa)

另核对了三项可按结构或来源系列拆分的专题数据。tmQMg Δ-ML v2 提供 73,821 个过渡金属配合物在不同理论层级的计算数据，采用 CC BY 4.0。Open Reaction Database v0.1.0 记录反应角色和实验观测，数据采用 CC BY-SA 4.0。SPICE 2.0.1 的 CC0 构象数据适合比较同一母体分子的相对能量。这三项是来源调研记录。当前 2B-token 实验的实际数据清单见上文。[tmQMg](https://zenodo.org/records/18361287) · [ORD 固定快照](https://zenodo.org/records/6028405) · [ORD 许可](https://docs.open-reaction-database.org/en/latest/data.html) · [SPICE](https://zenodo.org/records/10975225)

Colab 已将 tmQMg 的性质表与作者发布的结构表按 CSD 编号对齐，73,813 条在两份快照中都有记录。候选语料只从作者两套划分共同列入训练的配合物中取样，再排除与保留结构具有相同六字母编号或相同 SMILES 的条目。每段中英文记录给出真实配位结构、金属中心以及低保真计算相对于参考能隙和偶极矩的比值。训练拆分有 17,244 段、3,798,936 tokens，独立验证拆分有 895 段、198,641 tokens。这一候选池供后续专题实验使用。[语料清单与来源校验](https://drive.google.com/open?id=1WV3t0LbO-fNQ1L5YYm98d4U7tgjEs3uQ)

扩展语料沿用同一分词器。六个新的英文百科分片、六个新的 Cosmopedia 分片和三个中文百科分片中，共保留 88,635 篇文档，训练拆分计 79,001,460 个 token，其中中文占 19,279,201 个。来源标识、规范化正文与此前两套语料逐条比对后再进行混合。[维基百科快照](https://huggingface.co/datasets/wikimedia/wikipedia) · [扩展语料审计](staged-audit.json)

定向课程另收录 3,518 道 SciQ 科学题、11,985 条水溶液电离测量与 4,627 篇化学论文摘要，数量含各自的验证拆分。SciQ 只取发布方的训练题，依据化学和物理词汇筛选，有共同背景材料的题目沿用同一拆分。IUPAC 部分保留原始常数类型、温度和可靠性等级，按结构字符串拆分。论文使用 Europe PMC 的 CC BY 条目，按 DOI 隔离，排除已用过的摘要。三类合计 2,801,655 个训练 token。[SciQ 数据卡及 CC BY-NC 3.0 许可](https://huggingface.co/datasets/allenai/sciq) · [IUPAC 数据与 CC BY-NC 4.0 许可](https://github.com/IUPAC/Dissociation-Constants/tree/a1e958d264edf35ddf548ed594684d60a73b8f08) · [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/)

IUPAC 数据署名为 Jonathan W. Zheng 与 Olivier Lafontant-Joseph，*IUPAC Digitized pKa Dataset*, v2.4a (2026). Reproduced by permission of International Union of Pure and Applied Chemistry. [数据 DOI](https://doi.org/10.5281/zenodo.7236452)

## 题库与评分

先冻结题库，再构建训练文档。对 ChemBench 全部九个主题、两个 MMLU 化学科目全部拆分、ARC-Challenge 全部拆分的题干进行 Unicode 规范化。至少 13 词的题干索引连续 13 词片段，5 至 12 词的题干索引完整序列。命中片段或已有文档全文归一化摘要的候选文档会被丢弃，首阶段合计丢弃 140 篇。这个检查覆盖文字重合，跨语言改写和语义近重复属于剩余风险。[ChemBench 数据卡](https://huggingface.co/datasets/jablonkagroup/ChemBench) · [MMLU](https://huggingface.co/datasets/cais/mmlu) · [ARC](https://huggingface.co/datasets/allenai/ai2_arc)

正式比较统一使用基础模型、零样本提示、候选答案字母的条件对数似然和同一个评分程序。ARC-Challenge 计 1,172 题。MMLU 高中化学计 203 题，大学化学计 100 题。ChemBench 计 770 题，是六个化学子领域中满足纯文本过滤和单一正确选项要求的子集。后者记作 ChemBench-SC。官方 ChemBench 还包含自由回答、多选和专门的答案解析，因此表中分数只用于本项目的同协议对照。[ChemBench 官方评测说明](https://lamalab-org.github.io/chembench/)

每个模型保留逐题预测、题目 ID、权重散列、各科样本量、Wilson 95% 区间和均匀随机猜测的期望准确率。推理测量采用单样本、128 个输入 token、32 个新增 token、一次预热及三次计时。消费级显卡上的延迟会随显卡负载和频率变化。

参照组涵盖通用基础模型 SmolLM2-135M、Qwen2.5-0.5B、Qwen3-0.6B-Base、Pythia-1B，以及面向科学文本的基础模型 Galactica-1.3B。另选上海人工智能实验室发布的 ChemLLM 2B 系列作为化学专项参照，使用同一套裸文本试题，单列于对话模型对照。项目主页提供原团队的评测口径，本次成绩以本地逐题记录计算。[Qwen3 基础模型](https://huggingface.co/Qwen/Qwen3-0.6B-Base) · [Galactica 模型卡](https://huggingface.co/facebook/galactica-1.3b) · [ChemLLM 2B 模型卡](https://huggingface.co/AI4Chem/CHEMLLM-2b-1_5) · [上海人工智能实验室发布说明](https://www.shlab.org.cn/news/5443853.html)

另设两项对照。EleutherAI lm-eval 0.4.13 的标准任务使用包内模板，MMLU 取 5 个示例，ARC-Challenge 使用零样本并报告普通准确率和长度归一化准确率。读取的数据替换为同版本本地 Parquet 文件，保持每道题的题干、选项和划分。[标准任务实现](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13/lm_eval/tasks)

文本建模测量使用相同的 531 段验证文本，共 225,187 个 UTF-8 字节。各来源按来源标识的散列排序，最多取 100 篇，每篇取开头最多 512 字节的完整字符。将模型对正文的负对数似然换算为每字节比特数，数值越低越好。逐段验证分词往返还原。该测量可以比较不同词表，公开基础模型此前接触过哪些百科或合成语料是额外的不确定因素。

训练预算另按五个预先指定的 TPU 检查点分析，即第一个混合阶段的第 2,048 步和四个阶段各自的终点。横轴取累计训练 token，纵轴取同一 531 段验证文本的每字节比特数。保留增加预算后验证损失创下新低的点，在两轴线性归一化后计算各内部点相对首尾连线的改善量。最大改善量超过 0.05 且在按来源分层的 2,000 次文档重抽样中至少 75% 选中同一点，才报告为这条训练轨迹的稳定拐点。扫描前已锁定这套判定准则。它衡量本模型的训练预算回报；与公开模型的参数量、准确率前沿分别计算。[训练预算分析](../budget_curve.py)

另用 QM9 检查模型能否从结构表示判断轨道能隙的相对大小。固定种子 472606，从预训练未采用的编号中剔除已收录结构及发布方标记异常的分子。将分子式相同、真实能隙相差至少 0.01 hartree 的结构成对抽样，每个结构只出现一次，取 512 对，正确选项 A、B 各 256 次。模型只看到两个 SMILES，分别就原始及交换顺序计算选项对数似然差，两次相减确定预测。平局计半分，随机参考值为 50%。表中记作 QM9 能隙排序，这一项目指标与 QM9 常见的数值回归 MAE 分开报告。[原始数据 DOI](https://doi.org/10.6084/m9.figshare.978904_D12) · [抽样与评分代码](../qm9_eval.py)

Galactica 的模型配置指定起始、结束、填充 token 的 ID 为 0、2、1，评测时将这些 ID 绑定到其发布词表的对应条目。它可以逐字节还原固定文本面板的 525 段。跨五个基础参照模型的补充文本对照采用这 525 段，共 222,115 个字节；531 段的原始面板另外保留。[Galactica 配置](https://huggingface.co/facebook/galactica-1.3b/blob/f711c69357d598defb703ddce93c5d7f7bc6e6da/config.json)

另用原版 ChemBench 0.3.0 的 CompletionPrompter 补测分析化学。范围固定为 number_1h_nmr_shifts 的全部 50 题、molecular_structure 的全部 17 题和 xray_crystallography 的全部 11 题。三组分别涉及氢核磁谱峰数、分子结构与衍射读数。78 个 UUID 排序后的 SHA-256 为 `96618c0b8f8840011526d2d7e07b6286ef32c52749c719371a32146dab9dc70c`。保留官方补全提示、答案提取与逐题 all_correct 计分，采用裸文本贪心生成，每次最多生成 32 个新 token。需要再次提取答案时调用被测模型自身，拒答检测采用关键词方式，拒答重试设为零。报告额外列出成功解析的数值题量及条件平均绝对误差。这个生成面板与 770 题选项似然测评有部分题目重合，两个指标分别报告。[ChemBench 开发者说明](https://lamalab-org.github.io/chembench/development/) · [固定版本](https://pypi.org/project/chembench/0.3.0/) · [生成评测入口](../chembench_eval.py)

中文化学测评采用 EleutherAI lm-eval 0.4.13 配置中的零样本选项似然，保留原题目顺序和提示模板。C-Eval 使用公开带标签的验证集，初中、高中和大学化学分别有 20、19、24 题。CMMLU 使用高中化学测试集 132 题。C-Eval 验证集结果与官方隐藏测试榜分开报告。中文题组在预训练语料冻结后加入，另对六份训练快照回溯核对规范化题干，以及题干和选项连接后的连续 32 个字符。相关数据只进入评测目录。[C-Eval 数据发布页](https://huggingface.co/datasets/ceval/ceval-exam/tree/617524a00b307ff6f9933702f724131fe12ca7ce) · [CMMLU 发布页](https://huggingface.co/datasets/haonan-li/cmmlu/tree/efcc940752ea4a1ea94d2727f11f83858d64fc8e) · [中文题组审计](chinese-chemistry-audit.json)

为解释扩展阶段在原始文本面板上的变化，在 A、B 两阶段的主要评测完成后固定了第二组验证文本。它来自扩展、论文、领域和课程四份语料的十个来源分组。每组取来源标识散列排序后的 32 条合格记录，保留开头至多 512 个完整 UTF-8 字节。选入前，在六份训练快照的全文查找经过 NFKC、大小写折叠和词边界规范化的完整片段，并排除原面板片段及组间重复。阶段 A 至 D 使用同一份清单。原始 531 段面板用于预算拐点分析，补充面板用于衡量数据分布变化。[片段清单及校验值](later-corpora-panel.json) · [选样与审计程序](../validation_passages.py)

对原始 531 段面板追加相同的全文回查后，发现一段教材和一段教育文章的规范化节选也出现在训练文档。主结果保留预设面板，同时用其余 529 段、224,163 个 UTF-8 字节重算每个检查点的损失与拐点。两次计算采用相同的分层抽样方法。使用数据环境运行 `python validation_passages.py --audit-primary` 可复核这两条记录。[原始面板重合记录](primary-text-overlap.json)

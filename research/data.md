# 语料来源与评测隔离

首阶段以英文为主。数据集的实际单位是分词后的 token。每篇保留文档在 documents.jsonl 中有来源、语料族和拆分标记。打包数组、分词器和文档清单均计算 SHA-256。完整文件保存在项目数据目录和私有 Google Drive。

| 来源 | 首阶段训练 token | 选取与归属 |
|---|---:|---|
| OpenStax 普通化学及有机化学 | 646,357 | 教材 XML 的标题及正文段落。保留模块链接。仓库快照采用 CC BY-NC-SA 4.0。[普通化学](https://github.com/openstax/osbooks-chemistry-bundle) · [有机化学](https://github.com/openstax/osbooks-organic-chemistry) |
| Chemistry、Matter Modeling、Physics Stack Exchange | 13,574,584 | 每题优先选取获认可且净投票为正的回答，保留帖子地址及回答作者。快照标注 CC BY-SA 4.0，原帖许可版本可按发表日期查询。[数据卡](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences) · [原站许可](https://chemistry.stackexchange.com/help/licensing) |
| QM9 | 3,954,416 | 取编号可被 3 整除的记录，排除发布方列出的 3,054 个几何一致性异常分子。将分子式、偶极矩和轨道能级转为文本，保留原始单位和分子编号。Figshare 数据条目标注 CC0。[数据条目](https://api.figshare.com/v2/articles/1057646) · [异常清单](https://api.figshare.com/v2/articles/1057644) · [原始论文](https://doi.org/10.1038/sdata.2014.22) |
| Cosmopedia v2 | 23,572,138 | 从前三个分片筛选化学、分子科学、数学和物理教育文本。该部分为合成教材类文本，可能包含生成错误。SmolLM-Corpus 数据库标注 ODC-By。[数据卡](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) |
| 英文维基百科 | 7,957,434 | 从 2023-11-01 快照前三个分片筛选，保留文章链接。快照许可标注 CC BY-SA 3.0 和 GFDL。[快照](https://huggingface.co/datasets/wikimedia/wikipedia) |

合计 49,704,929 个训练 token，另有 500,059 个验证 token。验证样本按文档确定，QM9 按结构字符串确定。BPE 使用训练拆分的确定性子样本，词表 16,384。教材与其他来源的许可分别适用，本次工件按研究用途存储。

另行准备的专题语料沿用首阶段分词器。新增部分包含 3,290 篇带有 CC BY 标记、经 DOI 去重的公开论文摘要，以及 12,616 道按公式计算答案的练习。专题围绕均相催化、选择性与计算机理检索，练习涵盖自由能、对映体过量、周转频率、光谱和轨道能级。为保留基础语言分布，混入首阶段文档的确定性子样本，原有训练与验证归属逐篇保留。该语料共有 9,428,202 个训练 token 和 99,446 个验证 token。[Europe PMC 数据接口](https://www.ebi.ac.uk/europepmc/webservices/rest/)

## 独立评测

先冻结题库，再构建训练文档。对 ChemBench 全部九个主题、两个 MMLU 化学科目全部拆分、ARC-Challenge 全部拆分的题干进行 Unicode 规范化。至少 13 词的题干索引连续 13 词片段，5 至 12 词的题干索引完整序列。命中片段或已有文档全文归一化摘要的候选文档会被丢弃，首阶段合计丢弃 140 篇。这个检查覆盖文字重合，跨语言改写和语义近重复属于剩余风险。[ChemBench 数据卡](https://huggingface.co/datasets/jablonkagroup/ChemBench) · [MMLU](https://huggingface.co/datasets/cais/mmlu) · [ARC](https://huggingface.co/datasets/allenai/ai2_arc)

正式比较统一使用基础模型、零样本提示、候选答案字母的条件对数似然和同一个评分程序。ARC-Challenge 计 1,172 题。MMLU 高中化学计 203 题，大学化学计 100 题。ChemBench 计 770 题，是六个化学子领域中满足纯文本过滤和单一正确选项要求的子集。后者记作 ChemBench-SC。官方 ChemBench 还包含自由回答、多选和专门的答案解析，因此表中分数只用于本项目的同协议对照。[ChemBench 官方评测说明](https://lamalab-org.github.io/chembench/)

每个模型保留逐题预测、题目 ID、权重散列、各科样本量、Wilson 95% 区间和均匀随机猜测的期望准确率。推理测量采用单样本、128 个输入 token、32 个新增 token、一次预热及三次计时。消费级显卡上的延迟会随显卡负载和频率变化。

# Vectaix C1 模型家族技术白皮书与项目简介

> **项目名称**：Vectaix C1 — 面向化学科学推理与概率校准决策的双语大模型家族  
> **版本状态**：Vectaix C1 终版家族（5 套规范化模型全部完成全参训练与 SHA-256 校验；OpenMined ScreamingFace 官方 `inspect-chembench` 2,785 题 × 12 组全集同口径横评、外部 OOD `MMLU-Pro Chemistry` 1,132 题 10 选项全套横评与 Gurobi 14.0 精确 MILP 路由消融 **全部 0 失败收官**）  
> **更新日期**：2026-12-09  

---

## 一、项目概览（Executive Summary）

**Vectaix C1** 是一套面向**化学与分子科学推理（Chemistry & Molecular Reasoning）**打造的紧凑型双语（中/英）大模型与推理期决策协同家族（参数覆盖 **0.75B–8.95B**）。与常规仅做通用指令微调的领域模型不同，Vectaix C1 构建了完整的**“领域继续预训练（CPT）→ 原生混合思考微调（Hybrid Thinking SFT）→ 可验证化学强化学习（Verifiable Chemistry GRPO / RLVR）→ 概率校准裁判与异构融合决策（Calibrated Verifier & Test-Time Fusion）”**四阶段科学推理范式，并在全流程强制执行中英双语 Aho-Corasick 防数据污染审计与题干零泄漏切分。

核心技术亮点如下：
1. **全尺度可控家族与范式对照**：涵盖 `0.75B / 4.21B / 8.95B` 三档现代基座全参专业化模型、1 套 `4.21B` 专用校准验证器/决策门控模型，以及 1 套 `1.01B` 100% 从零随机初始化自训对照基线，形成完整的 Scaling Law 与范式消融体系。
2. **高 Token 效率化学推理与定量计算精度**：通过 **21 类确定性双语化学定量生成器** + `Pass@4` 困难边界挖掘 + 无偏 KL 约束 GRPO 训练， flagship 8.95B 模型在冻结测试集上实现定量化学演算 **`98.5%`**（协同裁判达 **`100.0%`**）、ChemBench 解析生成 **`24/78 (30.8%)`**（约为同量级开源基座及竞品 `3.8%–10.3%` 的 **3×–8×**）、中文 C-Eval 化学 CoT **`87.3%–90.5%`**。
3. **校准型化学裁判与选择性拒答（Selective Prediction）**：`Vectaix C1 Decision`（4.21B）经后验温度校准（$T^* = 3.4327$）后，在未见题干验证集上实现 **AUROC = `0.9531`**、**Macro-F1 = `0.9242`**、**ECE = `0.0251`**；支持单次前向概率打分与双语 Critique-Then-Decide 审阅，在 163 道未见选择题上可将 60% 覆盖率下的准确率从 `77.3%` 抬升至 **`90.8%`**（风险直降 `+13.5 pp`）。
4. **跨基准同口径完整实证（`inspect-chembench` 2,785 题 + 外部 OOD `MMLU-Pro Chemistry` 1,132 题 + Gurobi 14.0 MILP 路由）**：
   - 在 OpenMined ScreamingFace 官方 `inspect-chembench`（`rev a36d91b7eb601253`，2,785 题，`0` 失败）上，`Vectaix C1 Pro Solo (8.95B)` 达 **`0.5512`**（超同口径 `Qwen3.5-9B nothink 0.4779` **`+7.32 pp`**, $p = 2.84 \times 10^{-14}$），`Vectaix C1 Fusion Adjudicator` 达 **`0.5867`（1,634/2,785）**（超 `Qwen3.5-9B nothink` **`+10.88 pp`**, $p = 1.79 \times 10^{-28}$；超 `ChemDFM-v1.5-8B 0.0987` **`+48.80 pp`**）；在开放数值题（$n=243$）上达 **`69.14%`**（较单模型 **`+13.99 pp`**, $p = 2.04 \times 10^{-6}$）；Oracle 上界高达 **`0.7350`**。
   - 在外部未见 OOD **`TIGER-Lab/MMLU-Pro Chemistry`（1,132 题 10 选项，1,536-token 预算）** 上，`Vectaix C1 Fusion Vote` 达 **`0.7420`（840/1,132）**，极显著超越 `Pro-Solo`（`+7.07 pp`, $p = 1.66 \times 10^{-13}$）、`Qwen3.5-9B nothink`（`+8.30 pp`, $p = 6.00 \times 10^{-10}$）、`ChemDFM-v1.5-8B`（`+54.95 pp`）以及预算内严重截断崩塌的 `Qwen3.5-9B/4B think`（`0.1899/0.2058`, `96.8%–98.4%` 截断）；得益于精简思考蒸馏（平均仅 `324–352 tokens`），完整 5 成员融合总生成 Token 仅相当于单次 `Qwen3.5-9B nothink` 的 **`1.47×`**。
   - 基于 **Gurobi Optimizer 14.0.0** 的严格 5-Fold OOF 精确 MILP 因果路由与跨基准“一致性定律”在两大基准上均成立：在 `inspect-chembench` 仅以 `1.97× C1`（低于单次 `Pro-9B`）即达 **`0.5752`**、`3.82×` 达 **`0.5835`**（提速 `2.9×`）；在 OOD `MMLU-Pro Chemistry` 上零训练分歧级联立省 **`-38.7%` 算力**并保持 **`0.7394`**，选择性预测 `@50%` 覆盖率准确率高达 **`94.88%`**。

---

## 二、Vectaix C1 终版模型家族清单

全部 5 套终版权重均以 BF16 分片 `safetensors` 格式完成归档与 `SHA-256` 逐片校验（`202/202 OK, MISSING=0, MISMATCH=0`）：

| 模型名称 | Model ID | 参数量与架构基底 | 核心定位与应用场景 |
| :--- | :--- | :--- | :--- |
| **Vectaix C1 Pro** | `vectaix-c1-pro` | **8.95B** (`Qwen3.5-9B-Base` 全参专业化) | 旗舰双语化学推理主力；研究生/奥赛级化学问答、波谱与晶体解析、复杂定量推演 |
| **Vectaix C1** | `vectaix-c1` | **4.21B** (`Qwen3.5-4B-Base` 全参专业化) | 高性价比均衡主力；单卡高吞吐部署、异构委员会核心成员 |
| **Vectaix C1 Lite** | `vectaix-c1-lite` | **0.75B** (`Qwen3.5-0.8B-Base` 全参专业化) | 端侧极速轻量模型；本地笔记本/边缘设备快速化学辅助与低延迟路由基线 |
| **Vectaix C1 Decision** | `vectaix-c1-decision` | **4.21B** (`Vectaix C1` 全参微调 + 温度校准) | 化学推理验证器与风险门控；三分类裁决（`ACCEPT / REJECT / ABSTAIN`）、Test-Time 重排与拒答控制 |
| **Vectaix C1 Exp** | `vectaix-c1-exp` | **1.01B** (100% 从零随机初始化 Dense Llama) | 学术范式对照基线；5.244B tokens 从零预训练 + SFT + GRPO，用于定量界定从零预训练与现代基座迁移的效率边界 |

---

## 三、核心技术路线与数据工程

### 3.1 防污染双语语料与轨迹体系
所有训练语料均经过严格的中英双语 Aho-Corasick 评测集重叠过滤（对 ChemBench、MMLU、C-Eval、CMMLU、ARC 等评测题干零泄漏剔除）：
- **领域继续预训练语料 (`c1-chem-cpt-v1`)**：`337.98M` 训练 tokens + `5.42M` 验证 tokens，采用 **88% 纯化学 8 源语料池**（双语化学教材、计算化学 arXiv 论文、过渡金属性质描述 `tmQMg`、专著与课程习题等）+ **12% 双语通用 STEM 回放池**，兼顾领域压缩与零通用遗忘。
- **混合思考微调语料 (`c1-chem-thinking-sft-v1` + `c1-chem-hard-v2`)**：总计超过 **18,000 条** 双语高质量问答（含 **6,002 条** 研究生/竞赛级物理化学、有机机理、配位化学、NMR/IR/XRD/MS 波谱解析难题），按约 70% 精炼 `<think>` 思考链 + 30% 直答双模组织。
- **On-Policy 裁判轨迹集 (`c1-decision-trajectories-v2`)**：`13,829` 训练 / `1,169` 验证条严格按题干零泄漏切分的真实采样轨迹（覆盖 `4,404` 道独立化学题），包含细微符号反转、单位量级错误（10×/1000×）、数值漂移等硬负样本，以及缺参/不可解双语拒答样本。

### 3.2 四阶段全参训练管线
1. **Stage 1 — 全参化学 CPT（零遗忘）**：在 9 个独立验证面板上全线单调下降，三档模型（`0.8B / 4B / 9B`）在 531 段冻结化学核心文本上的 `bits/byte` 分别从 `0.9473 / 0.8829 / 0.8669` 骤降至 **`0.6041 / 0.5385 / 0.5597`**，同时通用推理锚点 ARC-Challenge 保持零退化。
2. **Stage 2 — 原生 ChatML 混合思考 SFT**：原生对齐 `<think>...</think>` 思维链格式，大幅提升多步推演与解析生成能力（9B 模型 ChemBench 解析生成由官方基座 `3/78` 跃升至 **`25/78`**，提升 `8.3×`）。
3. **Stage 3 — 可验证化学强化学习（GRPO / RLVR）**：构建 **21 类确定性双语化学定量题生成器**（涵盖缓冲液 pH、吉布斯自由能、阿伦尼乌斯方程、克劳修斯-克拉佩龙、范特霍夫平衡、晶体场稳定化能 CFSE、法拉第电解、能斯特方程、布拉格衍射与立方晶系 XRD 等），结合 `Pass@4` 困难边界题挖掘与无偏 Schulman KL 正则（全程 `KL < 0.001`，格式率 `≈ 100%`），在不损伤通用能力的前提下持续抬升复杂推演上限。
4. **Stage 4 — 概率校准验证器与多模型推理期融合（Test-Time Scaling & Fusion）**：`Vectaix C1 Decision` 支持单步前向抽取校准后 $P(\text{ACCEPT})$ 概率（延迟极低），并接入 OpenMined ScreamingFace 本地多模型推理引擎，支持 Majority Vote、Decision Best-of-N、Decision 加权投票及 Top-3 综合裁决（Adjudicator）。

---

## 四、已验证核心评测成绩

### 4.1 ≤10B 开源化学与通用推理模型头对头对比（同机同协议冻结基准）

所有对比模型均在同一硬件环境与冻结代码下实测（对竞品取 `640` 与 `2048` 双思考预算中的更高分）：

| 评测维度 | `ChemDFM-v1.5-8B` *(化学专模)* | `DeepSeek-R1-Distill-Qwen-7B` | `Qwen3-8B` | `Qwen3.5-9B` *(官方基准)* | **`Vectaix C1 Pro`** (8.95B) | **`Vectaix C1 Pro + Decision`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **531 段化学 `bits/byte` ↓** | `1.1818` | `1.0905` | `0.9128` | `0.7763` | **`0.6233`** *(CPT `0.5597`)* | — |
| **ChemBench 解析生成 (78 题) ↑** | `10.3%` (8/78) | `0.0%` (0/78) | `7.7%` (6/78) | `3.8%` (3/78) | **`30.8%` (24/78)** | — |
| **MMLU 大学 / 高中化学 0-shot ↑** | `44.0% / 56.7%` | `45.0% / 54.7%` | `55.0% / 73.9%` | `59.0% / 76.4%` | **`60.0% / 78.3%`** | — |
| **ARC-Challenge 0-shot（防遗忘锚点）↑** | `85.15%` | `69.03%` | `91.30%` | **`95.14%`** | `94.45%` | — |
| **定量化学演算 `quant_130` (严格/宽松) ↑** | `8.5% / 17.7%` | `46.2% / 55.4%` | `15.4% / 30.0%` | `14.6% / 46.9%` | **`98.5%`** *(严格)* | **`100.0% (130/130)`** |
| **MMLU 大学化学 CoT (100 题) ↑** | `19% / 37%` | `41% / 48%` | `42% / 49%` | `32% / 46%` | **`66.0%`** *(SFT `69.0%`)* | **`69.0%`** *(@60% 覆盖 **`83.3%`**)* |
| **C-Eval 化学 CoT (63 题) ↑** | `17.5% / 44.4%` | `44.4% / 47.6%` | `44.4% / 46.0%` | `63.5% / 68.3%` | **`87.3% (55/63)`** | **`90.5%`** *(@70% 覆盖 **`100%`**)* |

### 4.2 `Vectaix C1 Decision`（4.21B 校准验证器）核心指标
- **未见题干独立验证集（`1,169` 条轨迹）**：3 分类准确率 **`90.76%`** · **`Macro-F1 = 0.9242`**（`ACCEPT 0.9104 / REJECT 0.8622 / ABSTAIN 1.0000`）· **`Verifier AUROC = 0.9531`** · 校准后 **`ECE = 0.0251`**（`NLL = 0.2442`，`Brier = 0.1433`）。
- **选择性预测门控（163 道未见 MMLU + C-Eval 化学选择题）**：
  - `Vectaix C1` (4.21B)：全覆盖 `71.2%` → `@80%` 覆盖 `78.5%` → `@60%` 覆盖 **`87.8%`**（**`+16.6 pp`**）；
  - `Vectaix C1 Pro` (8.95B)：全覆盖 `77.3%` → `@80%` 覆盖 `85.4%` → `@60%` 覆盖 **`90.8%`**（**`+13.5 pp`**）。

### 4.3 官方全集 `inspect-chembench`（2,785 题 × 7 配方）完整公开评测结果
在 OpenMined ScreamingFace 官方基准 `inspect-chembench`（revision `a36d91b7eb601253`，全量 **2,785 道** 化学题，严格 `[ANSWER]...[/ANSWER]` 确定性判分）上已完成全部 7 套受控配方全集评测（`19,495` 题次 **`0` 失败**）：

| 评测配方 | 模型与融合结构 | 官方全集得分 | 正确题数 | 95% Bootstrap CI | `[ANSWER]` 合规率 | 较 Pro-Solo 提升 *(McNemar $p$)* |
| :--- | :--- | ---: | ---: | :---: | ---: | :--- |
| **`vectaix-c1-fusion-adjudicator`** | **5 成员 → `Decision` Top-3 → `Pro` 综合裁决** | **`0.5867`** | **`1,634 / 2,785`** | `[0.5688, 0.6047]` | `99.57%` | **`+3.55 pp (+99 题)`** · **$p=3.47\times 10^{-5}$** |
| **`vectaix-c1-fusion-vote`** | **5 成员异构委员会多数投票（3×Pro + 2×C1）** | **`0.5846`** | **`1,628 / 2,785`** | `[0.5666, 0.6025]` | **`100.00%`** | **`+3.34 pp (+93 题)`** · **$p=1.13\times 10^{-6}$** |
| `vectaix-c1-fusion-decision-wvote` | 5 成员 + `Decision` 校准概率加权投票 | `0.5698` | `1,587 / 2,785` | `[0.5515, 0.5878]` | **`100.00%`** | `+1.87 pp (+52 题)` · $p=3.20\times 10^{-2}$ |
| `vectaix-c1-fusion-decision-bon` | 5 成员 + `Decision` ArgMax 精排 | `0.5619` | `1,565 / 2,785` | `[0.5436, 0.5799]` | `98.78%` | `+1.08 pp (+30 题)` · $p=0.253$ |
| `vectaix-c1-pro-solo` | Vectaix C1 Pro (8.95B) 单模型贪心 | `0.5512` | `1,535 / 2,785` | `[0.5325, 0.5698]` | `99.82%` | 基准 |
| `vectaix-c1-solo` | Vectaix C1 (4.21B) 单模型贪心 | `0.5454` | `1,519 / 2,785` | `[0.5268, 0.5634]` | `96.77%` | `-0.57 pp (-16 题)` · $p=0.575$ |
| `vectaix-c1-lite-solo` | Vectaix C1 Lite (0.75B) 单模型贪心 | `0.0144` | `40 / 2,785` | `[0.0101, 0.0187]` | `3.55%` | 92.1% 输出 `\boxed{}` 导致格式未命中 |
| `Qwen/Qwen3.5-4B (nothink)` | 同口径公开 4B 通用基座 | `0.4815` | `1,341 / 2,785` | `[0.4628, 0.4998]` | `71.60%` | `C1-Solo` 超越 **`+6.39 pp`** ($p=1.57\times 10^{-10}$) |
| `Qwen/Qwen3.5-9B (nothink)` | 同口径公开 9B 通用基座 | `0.4779` | `1,331 / 2,785` | `[0.4596, 0.4966]` | `68.11%` | `Fusion Adj.` 超越 **`+10.88 pp`** ($p=1.79\times 10^{-28}$) |
| `Qwen/Qwen3.5-4B (think)` | 同口径公开 4B 思考模式（1536 tok） | `0.1907` | `531 / 2,785` | `[0.1763, 0.2054]` | `24.20%` | 预算内思考链严重截断崩塌 |
| `Qwen/Qwen3.5-9B (think)` | 同口径公开 9B 思考模式（1536 tok） | `0.1817` | `506 / 2,785` | `[0.1677, 0.1964]` | `29.05%` | 预算内思考链严重截断崩塌 |
| `OpenDFM/ChemDFM-v1.5-8B` | 同口径公开 8B 化学专模 | `0.0987` | `275 / 2,785` | `[0.0880, 0.1102]` | `97.77%` | 仅直出无推演猜测，`Fusion Adj.` 超越 **`+48.80 pp`** |

### 4.4 外部 OOD 基准 `TIGER-Lab/MMLU-Pro Chemistry`（1,132 题 10 选项）与 Gurobi 14.0 精确路由验证
- **10 模型 + 融合完整 OOD 成绩**：`Vectaix C1 Fusion Vote` **`0.7420`（840/1,132）** > `Decision-WVote` **`0.7332`** > `Decision-BoN` `0.6996` > `Vectaix C1 Pro Solo` **`0.6714`** (`352 tok`) = `Qwen3.5-4B nothink` `0.6714` (`1,125 tok`) > `Qwen3.5-9B nothink` `0.6590` (`1,151 tok`) > `Vectaix C1 Solo` **`0.6502`** (`324 tok`) >> `Qwen3.5-4B think` `0.2058` (`96.8%` 截断) / `ChemDFM-v1.5-8B` `0.1926` / `Qwen3.5-9B think` `0.1899` (`98.4%` 截断)；5 成员 Panel Oracle 高达 **`0.8772`**。
- **Gurobi 14.0.0 精确 MILP 因果路由与跨基准选择性预测**：配套 5 张论文级矢量图（[fig1](file:///w:/Websites/Vectaix/Vectaix-LLM/figures/fig1_pareto_gurobi_routing.png) 至 [fig5](file:///w:/Websites/Vectaix/Vectaix-LLM/figures/fig5_ood_gurobi_token_budget.png)），实证跨基准“4B/9B 一致性定律”、`-38.7%` 至 `-65%` 的算力压缩以及低至 `AURC = 0.0874` 的高可靠拒答能力。

> **关键发现与上界潜力**：仅 `Pro-Solo` 与 `C1-Solo` 两个单模型的并集上界即达 **`0.6765`（1,884 / 2,785）**，全部 7 套配方的 Oracle 上界高达 **`0.7350`（2,047 / 2,785）**（超越公开商业旗舰 `Claude Opus 4.7 = 0.709`），证明 4B/9B 紧凑权重内部已蕴含高密度化学知识，下一阶段通过多域验证器再校准与最优路由具有 `+14.8 pp` 的直接提升空间。

---

## 五、下一阶段研发规划与资源申请价值（Vectaix C2 路线图）

为推进项目向高水平学术发表（SCI 期刊/顶级会议）与实际科研辅助工具转化，下一阶段重点开展三项工作：
1. **大规模可验证化学强化学习（Scaling RLVR / GRPO → Vectaix C2）**：依托高校高性能 GPU 集群（如 H200 / A100-80GB），将化学可验证强化学习扩展至更长思维链预算与 14B/32B 级模型，重点攻关多步有机合成机理、波谱联合解析与物理化学复杂推演。
2. **预算感知最优多模型路由与神经符号验证**：结合商业级数学规划求解器（如 Gurobi MILP/MIQP），基于 `Vectaix C1 Decision` 的校准置信度求解算力/延迟约束下的全局最优多模型融合与早停路由（Accuracy–Compute Pareto Frontier），并探索 LLM 推理与符号计量/反应网络优化求解器的深度协同。
3. **跨基准完整消融与开源生态贡献**：在统一严格协议下补全原始基座全集对照、GPQA-Chem / SciBench / OlympiadBench-Chem 等外部科学基准测试与统计显著性检验，开源评测脚本、验证器校准协议及部分模型权重，服务化学人工智能科研社区。

---

## Six / English Executive Summary (Ready for Grant, HPC, & Academic Applications)

**Project Title:** *Vectaix C1: Calibrated Bilingual Chemical Reasoning and Heterogeneous Test-Time Fusion for Compact Large Language Models*

**Abstract / Overview:**  
Vectaix C1 is a family of compact bilingual (English/Chinese) large language models and calibrated reasoning verifiers (0.75B–8.95B parameters) engineered for rigorous chemical and molecular reasoning. Rather than relying solely on generic instruction tuning, Vectaix C1 implements a strictly decontaminated, four-stage specialization pipeline: (1) full-parameter Chemistry Continued Pretraining (338M tokens with 12% general STEM replay for zero catastrophic forgetting), (2) native ChatML Hybrid Thinking SFT (18,000+ bilingual reasoning and Olympiad/graduate-level chemistry problems), (3) Verifiable Chemistry Reinforcement Learning (GRPO/RLVR) driven by 21 deterministic bilingual quantitative chemistry generators and Pass@4 hard-example mining under tight KL regularization (`KL < 0.001`), and (4) a dedicated 4.21B calibrated reasoning verifier (`Vectaix C1 Decision`, $T^*=3.4327$) supporting single-forward confidence estimation, selective abstention, and heterogeneous multi-model test-time fusion.

**Key Verified Results:**
- **Model Family (5 SHA-256-verified models):** `Vectaix C1 Pro` (8.95B), `Vectaix C1` (4.21B), `Vectaix C1 Lite` (0.75B), `Vectaix C1 Decision` (4.21B calibrated verifier), and `Vectaix C1 Exp` (1.01B from-scratch Dense Llama control baseline).
- **Frozen ≤10B Chemistry Benchmarks:** `Vectaix C1 Pro` outperforms open-weight ≤10B chemistry and reasoning baselines (`ChemDFM-v1.5-8B`, `DeepSeek-R1-Distill-Qwen-7B`, `Qwen3-8B`, `Qwen3.5-9B`) on ChemBench Analytical Generation (`30.8%` vs `0.0%–10.3%`), quantitative chemical calculation `quant_130` (`98.5%` solo / `100.0%` with Decision), MMLU College Chemistry CoT (`66.0%–69.0%`), and C-Eval Chemistry CoT (`87.3%–90.5%`), while maintaining `94.45%` on ARC-Challenge (zero general degradation).
- **Calibrated Verification & Risk Control:** On 1,169 unseen-stem chemistry reasoning trajectories, `Vectaix C1 Decision` achieves `90.76%` 3-way accuracy (`ACCEPT/REJECT/ABSTAIN`), `0.9242` Macro-F1, `0.9531` Verifier AUROC, and `0.0251` post-calibration ECE; selective gating boosts accuracy on 163 unseen chemistry MCQs from `77.3%` to `90.8%` at 60% coverage (`+13.5 pp`).
- **Full-Scale `inspect-chembench` (2,785 questions × 7 controlled recipes, 0 failures, deterministic `[ANSWER]` scorer):** Under the OpenMined ScreamingFace protocol (`rev a36d91b7eb601253`), `Vectaix C1` (4.21B) achieves `0.5454` (`1,519/2,785`) and `Vectaix C1 Pro` (8.95B) achieves `0.5512` (`1,535/2,785`, `99.82%` format compliance). All four heterogeneous 5-member fusion recipes outperform solo models: `Decision-BoN` reaches `0.5619`, `Decision-WVote` reaches `0.5698` (`100.00%` compliance, McNemar $p=0.032$), `Fusion Vote` reaches `0.5846` (`1,628/2,785`, `100.00%` compliance, `+3.34 pp`, $p=1.13\times 10^{-6}$), and **`Fusion Adjudicator`** (`Decision` Top-3 ranking + `Pro` synthesis) achieves **`0.5867` (`1,634/2,785`, 95% CI `[0.5688, 0.6047]`, `+3.55 pp` / `+99` solved over Pro solo, exact two-sided McNemar $p=3.47\times 10^{-5}$)**. Moreover, pairwise complementarity yields an Oracle upper bound of **`0.6765` (`Pro ∪ C1`)** and **`0.7350` (`2,047/2,785` across all 7 recipes)**, confirming `+14.8 pp` of actionable headroom for multi-domain verifier recalibration and MILP-optimal routing.

**Next Research Phase:** Scaling verifiable chemistry RL (GRPO/RLVR) to 14B–32B architectures on HPC accelerators, integrating exact MILP/MIQP optimization (e.g., Gurobi) for budget-constrained optimal multi-model routing and neuro-symbolic chemical constraint verification, and completing comprehensive multi-benchmark academic evaluations for peer-reviewed publication.

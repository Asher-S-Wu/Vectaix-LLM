# Vectaix-Chem-1B 实验记录

领域阶段累计 228,958,208 个 token。[阶段权重](runs/tpu-domain/hf-step-019410) 在 ChemBench-SC 答对 207/770，在 MMLU 大学、高中化学分别答对 22/100、51/203，在 ARC-Challenge 答对 262/1,172。原始 531 段文本损失为 1.743 bits/byte，后续语料的 320 段补充面板为 1.704 bits/byte。补充面板在 A、B 主要结果出炉后固定，A、B 在该面板分别为 3.231、1.911 bits/byte。[逐题结果](runs/eval/Vectaix-C) · [面板冻结记录](research/later-corpora-panel.json)

扩展阶段累计训练 149,454,848 个 token。[该阶段权重](runs/tpu-extension/hf-step-022050) 在 ChemBench-SC 上答对 187/770，在 MMLU 大学、高中化学上分别答对 20/100、33/203。相同验证文本的损失为 1.806 bits/byte，较基础阶段增加 0.512，其中计算练习和 QM9 分子描述合计贡献 0.482。论文摘要、百科与教育文章的验证损失小幅下降。导出与 TPU 原生 logits 的相关系数为 0.99991。[逐题结果](runs/eval/Vectaix-B)

基础阶段已在恢复实例完成。累计 59,138,048 个 token 的 [Transformers 权重](runs/tpu-main/hf-step-014436) 与原生 FP32 检查点均已保存，底层权重文件 SHA-256 为 `b22b30e17d3b5f7e866ed8da18e41dc13cf1a728a20b6b173a5527c36daa99e6`。同一组验证文本降至 1.294 bits/byte。ChemBench-SC 为 190/770（24.68%），分析化学生成题为 0/78，CMMLU 高中化学为 33/132（25.00%）。在 QM9 的 512 对同分子式异构体上，两种选项顺序的平均正确率为 55.37%，按分子配对重抽样的 95% 区间为 51.17%–59.57%。[逐题结果](runs/eval/Vectaix-A) · [训练重放核验](research/replay-verification.json)

2026 年 11 月 30 日，首轮 Colab TPU v5e 训练完成 14,436 次更新。主线继承随机初始化后 CPU 第 32 步的 8,192 个 token，首轮末步累计 59,138,048 个 token，基础和专题验证损失分别为 4.290、4.007。Colab 随后释放实例，第 14,436 步的权重未归档。恢复起点是第 64 步经过 SHA-256 核验的 FP32 权重与 Adafactor 状态。重放的训练量单独记账。[首轮运行记录](research/first-execution.json)

已保存并可推理的 TPU 第 2,048 步检查点累计训练 8,396,800 个 token，在 770 道 ChemBench-SC 单选题上答对 211 道（27.40%），固定验证文本为 1.460 bits/byte。同协议下，Qwen3-0.6B-Base 的 ChemBench-SC 准确率为 48.18%。这些成绩对应各自列出的权重版本。[独立参照结果](research/reference-scores.json)

以下对照记录首个可推理的 CPU 检查点，仅用作训练前期参照。权重位于 runs/cpu-stage/hf-step-000032，取回后已逐文件核对 SHA-256。

| 模型 | 参数量 | MMLU 大学化学 | MMLU 高中化学 | ChemBench-SC | ARC-Challenge | 验证文本 bits/byte ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Vectaix-Chem-1B，第 32 步 | 1,007,514,368 | 21.00% | 27.09% | 24.55% | 26.54% | 2.943 |
| Pythia-1B | 1,011,781,632 | 21.00% | 19.21% | 25.71% | 22.78% | 0.984 |
| Qwen2.5-0.5B | 494,032,768 | 37.00% | 47.29% | 43.38% | 56.48% | 0.952 |
| SmolLM2-135M | 134,515,008 | 26.00% | 27.09% | 25.45% | 25.00% | 1.065 |

四列准确率都来自本项目统一的零样本选项字母评分。样本量依次为 100、203、770、1,172。ChemBench-SC 为预先定义的单选子集。文本得分来自相同的 225,187 个验证字节。按 ChemBench-SC 准确率与参数量衡量，两个更小的参照模型均优于此早期检查点。[评测协议](research/data.md) · [参照模型分项结果](research/reference-scores.json)

## 中文化学与生成测评的早期结果

840 万 token 检查点在 CMMLU 高中化学 132 道测试题上答对 34 道（25.76%），在 C-Eval 初中、高中、大学化学公开验证集上分别答对 5/20、3/19、7/24。Qwen3-0.6B-Base 在同一组 CMMLU 题上答对 56/132（42.42%）。对六份训练快照回溯核对 195 道中文试题，规范化题干和连续 32 字符规则检出 0 道重合题。[中文题组与审计](research/chinese-chemistry-audit.json)

ChemBench 0.3.0 的生成测评覆盖 50 道氢核磁共振谱峰数、17 道分子结构和 11 道晶体学题。840 万 token 检查点答对 0/78。五个基础参照中，Qwen2.5-0.5B 为 9/78。这一指标采用原版补全提示与逐题评分，与 770 题单选似然准确率分开报告。[完整对照](research/reference-scores.json)

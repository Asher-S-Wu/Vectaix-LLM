"""Write the project report and standalone model card from verified measurements."""
import csv
import json
from pathlib import Path
import statistics


ROOT=Path("runs/eval")
MODEL="Vectaix-Chem-1B"
NAMES=[MODEL,"Qwen3-0.6B-Base","Qwen2.5-0.5B","SmolLM2-135M","pythia-1b","galactica-1.3b","CHEMLLM-2b-1_5"]
LABELS={MODEL:MODEL,"Qwen3-0.6B-Base":"Qwen3-0.6B-Base","Qwen2.5-0.5B":"Qwen2.5-0.5B",
        "SmolLM2-135M":"SmolLM2-135M","pythia-1b":"Pythia-1B","galactica-1.3b":"Galactica-1.3B","CHEMLLM-2b-1_5":"ChemLLM-2B（对话参照）"}
TASKS=["MMLU/college_chemistry","MMLU/high_school_chemistry","ChemBench-SC/micro","ARC-Challenge"]


def read(path):
    return Path(path).read_text(encoding="utf-8")


def obj(path):
    return json.loads(read(path))


def pct(x):
    return f"{100*x:.2f}%"


def chinese_table(refs):
    names=("ceval-valid_middle_school_chemistry","ceval-valid_high_school_chemistry","ceval-valid_college_chemistry","cmmlu_high_school_chemistry")
    rows=["## 中文化学","",
          "| 模型 | C-Eval 初中 | C-Eval 高中 | C-Eval 大学 | CMMLU 高中 | 未知词元 / 往返变化题数 |",
          "|---|---:|---:|---:|---:|---:|"]
    for name in NAMES:
        if name=="CHEMLLM-2b-1_5":
            continue
        data=obj(ROOT/name/"chinese-chemistry-scores.json")
        if data["weights"]!=dict(refs[name]["weights"]) or data["input_texts"]!=195:
            raise ValueError("Chinese task identity differs from the other evaluations")
        cells=[LABELS[name],*(pct(data["results"][n]["acc,none"]) for n in names),
               f"{data['inputs_with_unknown_tokens']} / {data['inputs_with_changed_roundtrip']}"]
        rows.append("| "+" | ".join(cells)+" |")
    galactica=obj(ROOT/"galactica-1.3b"/"chinese-chemistry-scores.json")
    rows+=["","C-Eval 的三列来自公开验证集，依次为 20、19、24 题。CMMLU 为 132 道公开测试题。"
           "均为基础模型零样本结果。最后一列分别统计 195 道题中出现未知词元，以及编码后解码的字符串与原文有差异的题数。"
           f"在 Galactica 的 {galactica['inputs_with_changed_roundtrip']} 道往返变化题中，Unicode NFKC 规范化后还有 {galactica['inputs_with_changed_nfkc_roundtrip']} 道存在差异。"
           "六份训练快照的规范化字符重合检查记录在[中文评测审计](research/chinese-chemistry-audit.json)。",""]
    return rows


def main():
    release=obj("research/release-check.json")
    curve=obj("research/budget-curve.json")
    audit=obj("research/staged-audit.json")
    distinct_tokens=sum(d["distinct_tokens_added"]["train"] for d in audit.values())
    distinct_docs=sum(d["distinct_documents_added"]["train"] for d in audit.values())
    parity=obj(ROOT/MODEL/"export-parity.json")
    refs={n:obj(ROOT/n/"scores.json") for n in NAMES}
    if refs[MODEL]["weights"]!=[["model.safetensors",release["weights_sha256"]]] or not parity["passed"]:
        raise ValueError("Evaluation identity or cross-runtime verification failed")
    with Path("runs/comparison-final/comparison.csv").open(encoding="utf-8-sig") as stream:
        comparison=next(row for row in csv.DictReader(stream) if row["run"]==MODEL)
    external=comparison["dominated_on_size_and_ChemBench_SC_by"]
    size_conclusion=(f"按实测参数量和 ChemBench-SC 准确率比较，{'、'.join(external.split(', '))} 均以更少参数取得更高分。" if external
                     else "在本次实际测量的基础模型中，该检查点位于参数量与 ChemBench-SC 准确率的非支配前沿。")
    costs=curve["bootstrap_selection"]
    if curve["stable_knee"]:
        knee=curve["stable_knee"]
        point=next(p for p in curve["points"] if p["model"]==knee)
        budget=(f"五个检查点中，{knee} 是训练预算曲线的稳定拐点。累计训练量为 {point['tokens']:,} 个 token，"
                f"验证文本损失为 {point['bits_per_byte']:.3f} bits/byte，分层重抽样中有 {pct(costs[knee])} 选中它。"
                f" [拐点检查点权重]({point['weights_directory']})")
    else:
        budget="五个检查点的训练预算曲线未达到预设的稳定拐点标准。逐点损失及重抽样结果见机器可读报告。"
    sensitivity=curve["unmatched_text_sensitivity"]
    stable_clean=sensitivity["stable_knee"] or "无稳定拐点"
    overlap=obj("research/primary-text-overlap.json")
    sensitivity_note=(f"回查全部训练正文，预设面板有 {len(overlap['matches'])} 段的规范化文本在训练语料出现，涉及教材和教育文章。"
                      f"去除这些片段后，保留 {sensitivity['passages']} 段、{sensitivity['bytes']:,} 个字节，"
                      f"最终模型损失为 {sensitivity['points'][-1]['bits_per_byte']:.3f} bits/byte，"
                      f"按相同规则得到的拐点判断为“{stable_clean}”。[片段重合审计](research/primary-text-overlap.json)")
    cpu_events=[json.loads(l) for l in read("runs/cpu-stage/metrics.jsonl").splitlines()]
    cpu_loss=next(e["loss"] for e in cpu_events if e["event"]=="validation" and e["step"]==32)
    cs=refs[MODEL]["scores"]["ChemBench-SC/micro"]
    base_references=[n for n in NAMES if n not in (MODEL,"CHEMLLM-2b-1_5")]
    best_name=max(base_references,key=lambda n:refs[n]["scores"]["ChemBench-SC/micro"]["accuracy"])
    best=refs[best_name]["scores"]["ChemBench-SC/micro"]
    analytical=obj(ROOT/MODEL/"chembench-analytical-scores.json")
    gap=obj(ROOT/MODEL/"qm9-scores.json")
    gap_lo,gap_hi=gap["bootstrap95"]
    report=["# Vectaix-Chem-1B 验收报告","",
        f"Shuai Wu 负责模型开发，Zhijun Wang 担任化学专家顾问。模型从随机权重起步，实测参数量 {release['parameters']:,}，"
        f"最终检查点累计处理 {release['lifetime_tokens']:,} 个训练 token。去掉规范化全文重复后，各训练池共有 {distinct_docs:,} 篇文档、"
        f"{distinct_tokens:,} 个 token。实际曝光量包含课程中的重复采样，约为每个参数 {release['lifetime_tokens']/release['parameters']:.2f} 个训练 token。","",
        f"最终检查点在 ChemBench-SC 答对 {cs['correct']}/{cs['total']} 题（{pct(cs['accuracy'])}），均匀猜测期望为 {pct(cs['uniform_chance'])}。"
        f"同协议最高分来自 {LABELS[best_name]}（{pct(best['accuracy'])}）。本次未达到化学榜单 SOTA。"
        f"按 ChemBench 官方生成协议，分析化学子集得分 {analytical['correct']}/{analytical['total']}。"
        f"QM9 同分子式异构体能隙排序为 {pct(gap['accuracy'])}，按分子对重抽样的 95% 区间为 {pct(gap_lo)}–{pct(gap_hi)}。","",
        "英文催化剂续写样例给出了缺乏依据的数值，中文样例重复颜色词。现阶段可用于研究化学文本预训练与复现实验，生成的解释和数值需要化学专家复核。"
        " [原始生成样例](research/release-check.json)","",
        "## 训练记录","","| 阶段 | 新增 token | 累计 token | 两份固定验证样本的末次损失 | 稳态吞吐（token/s） | 训练进程时长（分钟） |",
        "|---|---:|---:|---|---:|---:|",f"| CPU 随机初始化至第 32 步 | 8,192 | 8,192 | {cpu_loss:.3f} | — | — |"]
    for s in release["stages"]:
        events=[json.loads(l) for l in read(Path("runs")/s["stage"]/"metrics.jsonl").splitlines()]
        val=next(e for e in reversed(events) if e["event"]=="validation")
        speed=statistics.median(e["tokens_per_s"] for e in events if e["event"]=="train" and e["step"]>=100)
        report.append(f"| {s['stage']} | {s['stage_tokens']:,} | {s['lifetime_tokens']:,} | {val['stage1_loss']:.3f} / {val['specialist_loss']:.3f} | {speed:,.0f} | {s['trainer_seconds']/60:.1f} |")
    replay=obj("research/first-execution.json")
    reproduced=obj("research/replay-verification.json")["complete_replayed_stage"]["records_after_resume"]
    report+=["","训练使用单芯片 Colab TPU v5e，序列长度依次为 512、1,024、1,024、2,048。表中吞吐为训练日志中更新区间的中位数。"
             "进程时长累加各次生效训练的初始化或恢复记录至该次最后日志，包含验证与检查点写入。各阶段两份验证样本的来源不同。独立 CPU 延长实验抵达第 256 步，主线只继承第 32 步。"
             f"最终 Transformers 导出与 TPU 原生输出的 logits 相关系数为 {parity['correlation']:.6f}。[运行环境](research/environment.json) · [权重与谱系复核](research/release-check.json)","",
             f"首次执行 A 阶段后 Colab 释放了实例。第二个实例从第 64 步的原生权重与优化器状态恢复，相同训练片段在两个实例上各执行一次。"
             f"首次执行中超出恢复点的 {replay['first_execution_tokens_outside_recovered_prefix']:,} 个 token 单独计入算力开销，表中的模型累计曝光量只计一次。"
             f"恢复点之后，同步记录的 {reproduced['train']['exactly_equal_steps']} 次训练损失及 {reproduced['validation']['exactly_equal_steps']} 个验证时点的两项损失逐项相同。"
             " [首轮记录](research/first-execution.json) · [重放核验](research/replay-verification.json)","",
             "## 相同题目下的模型比较","",
             "| 模型 | 参数（十亿） | 大学化学 | 高中化学 | ChemBench-SC | ARC-Challenge | 生成 32 token 用时 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for model,s in refs.items():
        cells=[LABELS[model],f"{s['parameters']/1e9:.3f}",*[pct(s["scores"][t]["accuracy"]) for t in TASKS],f"{s['inference_cost']['median_seconds']:.2f} 秒"]
        report.append("| "+" | ".join(cells)+" |")
    paired=[r for r in obj("runs/comparison-final/paired-differences.json") if r["task"]=="ChemBench-SC/micro"]
    strongest=max(paired,key=lambda r:refs[r["reference"]]["scores"]["ChemBench-SC/micro"]["accuracy"])
    low,high=strongest["paired_bootstrap95_pp"]
    report+=["",f"四组题量依次为 100、203、770、1,172。统一采用零样本选项字母似然。Vectaix 在 ChemBench-SC 答对 {cs['correct']}/770 题，"
             f"Wilson 95% 区间为 {pct(cs['wilson95'][0])}–{pct(cs['wilson95'][1])}。"
             f"按每题选项数计算的均匀猜测期望为 {pct(cs['uniform_chance'])}。同场基础参照得分最高的是 {LABELS[strongest['reference']]}。"
             f"以 Vectaix 减去该参照，差值为 {strongest['delta_percentage_points']:+.2f} 个百分点，逐题配对重抽样 95% 区间为 {low:+.2f} 至 {high:+.2f}。"
             "ChemBench-SC 覆盖六个主题中的纯文本单选题。ChemLLM 使用相同裸文本输入。推理耗时来自 RTX 3060 Ti、批大小 1、128 个输入 token、三次计时的中位数。"
             " [协议和来源](research/data.md) · [逐对比较](runs/comparison-final/paired-differences.json)","",
             "| ChemBench-SC 分科 | 题量 | Vectaix-Chem-1B | "+LABELS[strongest["reference"]]+" | ChemLLM-2B（对话参照） |",
             "|---|---:|---:|---:|---:|"]
    for suffix,subject in (("organic_chemistry","有机化学"),("inorganic_chemistry","无机化学"),
                           ("physical_chemistry","物理化学"),("analytical_chemistry","分析化学"),
                           ("materials_science","材料科学"),("general_chemistry","普通化学")):
        key="ChemBench-SC/"+suffix
        measures=[refs[n]["scores"][key] for n in (MODEL,strongest["reference"],"CHEMLLM-2b-1_5")]
        report.append("| "+" | ".join([subject,str(measures[0]["total"]),*(pct(s["accuracy"]) for s in measures)])+" |")
    report+=["",
             "## 标准任务与分子性质","",
             "| 模型 | 大学化学 5-shot | 高中化学 5-shot | ARC 0-shot acc / acc_norm | ChemBench 分析化学生成题 | QM9 能隙排序 | 验证文本 bits/byte ↓ |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for n in NAMES:
        loc=ROOT/n
        standard=["—","—","—"]
        if (loc/"harness-scores.json").is_file():
            h=obj(loc/"harness-scores.json")["results"]
            standard=[pct(h["mmlu_college_chemistry"]["acc,none"]),pct(h["mmlu_high_school_chemistry"]["acc,none"]),
                      pct(h["arc_challenge"]["acc,none"])+" / "+pct(h["arc_challenge"]["acc_norm,none"])]
        gap=pct(obj(loc/"qm9-scores.json")["accuracy"])
        bpb=f"{obj(loc/'text-scores.json')['all']['bits_per_byte']:.3f}" if (loc/"text-scores.json").exists() else "—"
        analytical="—"
        if n!="CHEMLLM-2b-1_5":
            a=obj(loc/"chembench-analytical-scores.json")
            if a["total"]!=78 or a["weights"]!=dict(refs[n]["weights"]):
                raise ValueError("Analytical evaluation identity differs from the comparison model")
            analytical=f"{a['correct']}/78"
        report.append("| "+" | ".join([LABELS[n],*standard,analytical,gap,bpb])+" |")
    report+=["","MMLU 与 ARC 标准任务由 lm-eval 0.4.13 评分。分析化学生成测评采用 ChemBench 0.3.0 的补全提示和官方计分，覆盖 50 道氢核磁数值题、17 道分子结构题和 11 道晶体学题。"
             "QM9 为项目自定的同分子式配对测试，512 对分子各测试两种选项顺序，随机参考值为 50%。"
             "文本指标比较 531 段、225,187 个相同 UTF-8 字节，数值越低越好。Galactica 在其分词器可还原的 525 段上得到 "
             f"{obj(ROOT/'galactica-1.3b'/'text-common-scores.json')['all']['bits_per_byte']:.3f} bits/byte。其余基础参照在相同 525 段上的结果亦已保存。"
             " [参照模型实测](research/reference-scores.json)","",
             *chinese_table(refs),
             "## 训练预算与前沿","",size_conclusion+" 本次结果覆盖表中参照和项目定义的化学子集。","",
             budget+" [预算曲线与抽样结果](research/budget-curve.json)","",sensitivity_note,"",
             "| 检查点 | 累计 token | 验证文本 bits/byte ↓ | ChemBench-SC |",
             "|---|---:|---:|---:|"]
    for point in curve["points"]:
        checkpoint=point["model"]
        score=obj(ROOT/checkpoint/"scores.json")
        if dict(score["weights"])!={"model.safetensors":point["weights_sha256"]}:
            raise ValueError(f"Checkpoint and benchmark refer to different weights: {checkpoint}")
        chem=score["scores"]["ChemBench-SC/micro"]
        report.append(f"| [{checkpoint}]({point['weights_directory']}) | {point['tokens']:,} | {point['bits_per_byte']:.3f} | {chem['correct']}/770（{pct(chem['accuracy'])}） |")
    breakdown=[obj(ROOT/n/"text-scores.json") for n in ("Vectaix-A","Vectaix-B","Vectaix-C",MODEL)]
    report+=["","固定文本面板来自基础和专题语料的留出集，以下列出同一来源在各阶段末步的每字节比特数。","",
             "| 验证文本来源 | 段数 | 基础 | 扩展 | 领域 | 收尾 |","|---|---:|---:|---:|---:|---:|"]
    for key,label in (("EuropePMC","论文摘要"),("books","教材"),("calculated","计算练习"),("cosmo","教育文章"),
                      ("forum","论坛"),("qm9","QM9 分子描述"),("wiki","百科")):
        measures=[d[key] for d in breakdown]
        if len({(s["passages"],s["bytes"]) for s in measures})!=1:
            raise ValueError("Validation text differs across the training stages")
        row=[label,str(measures[0]["passages"]),*(f"{s['bits_per_byte']:.3f}" for s in measures)]
        report.append("| "+" | ".join(row)+" |")
    a,b=breakdown[:2]
    change=b["all"]["bits_per_byte"]-a["all"]["bits_per_byte"]
    component=sum((b[k]["bits_per_byte"]-a[k]["bits_per_byte"])*a[k]["bytes"]/a["all"]["bytes"] for k in ("calculated","qm9"))
    report+=["",f"从基础到扩展阶段，总体损失变化为 {change:+.3f} bits/byte，其中计算练习和 QM9 分子描述的按字节加权贡献合计为 {component:+.3f} bits/byte。","",
             "补充面板覆盖后续语料中的十个分组，每组 32 段。它在观察 A、B 的主要成绩后固定，用于检查来源变化。"
             "各列为每字节比特数，整体按字节数加权。[固定样本和去重审计](research/later-corpora-panel.json)","",
             "| 阶段 | 补充面板整体 | 论文正文 | 电离常数 | SciQ 练习 | 领域中文百科 |","|---|---:|---:|---:|---:|---:|"]
    late_panel=obj("research/later-corpora-panel.json")
    for point in [p for p in curve["points"] if p["model"]!="Vectaix-tpu2048"]:
        later=obj(ROOT/point["model"]/"later-corpora-scores.json")
        if later["weights"]!=[["model.safetensors",point["weights_sha256"]]] or later["panel_sha256"]!=late_panel["panel_sha256"]:
            raise ValueError("Later-course evaluation differs from the frozen model or text panel")
        cols=("all","papers/paper_sections","curriculum/IUPAC-pKa","curriculum/SciQ","domain/wiki-zh")
        row=[point["model"],*(f"{later['groups'][k]['bits_per_byte']:.3f}" for k in cols)]
        report.append("| "+" | ".join(row)+" |")
    report+=["",
             "![训练预算及化学准确率](research/training-and-benchmarks.png)","",
             "## 工件","",f"最终权重 SHA-256 为 `{release['weights_sha256']}`。模型目录含 Transformers 配置、分词器、BF16 Safetensors、训练进度和散列清单。"
             "原生 FP32 检查点另行归档，保留优化器状态。[最终 Transformers 归档](https://drive.google.com/file/d/1yCQR1yqXSiW__r-7hYOPIizy9aqDvMOY/view) · [原生检查点](https://drive.google.com/file/d/1vCc1g7prKActAvgYsKEwJ-UjbzZ-7pLe/view) · [模型卡](models/Vectaix-Chem-1B/README.md) · [语料审计](research/staged-audit.json)"]
    Path("RESULTS.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    card=["---","language:","- en","- zh","library_name: transformers","pipeline_tag: text-generation","tags:","- chemistry","- pretrained","---","",
        "# Vectaix-Chem-1B","",f"面向有机合成方法学、有机金属与催化、理论与计算化学的稠密基础语言模型。"
        f"Shuai Wu 负责模型开发，Zhijun Wang 担任化学专家顾问。模型从随机初始化训练，累计处理 {release['lifetime_tokens']:,} 个 token。"
        " [Shuai Wu 的 ORCID](https://orcid.org/0009-0007-7657-6208) · [Zhijun Wang 的 ORCID](https://orcid.org/0009-0000-0742-6985) · [Shuai Wu 的 ResearchGate](https://www.researchgate.net/profile/Shuai-Wu-42) · [Zhijun Wang 的 ResearchGate](https://www.researchgate.net/profile/Zhijun-Wang-31)","",
        "26 层解码器，隐藏维度 1,792，前馈维度 5,632，14 个查询头、2 个键值头。使用 RoPE、RMSNorm、SwiGLU、共享嵌入及 16,384 词元的字节级 BPE。最长训练上下文 2,048。","",
        "## 本地推理","","~~~python","import torch","from transformers import AutoModelForCausalLM, AutoTokenizer","",
        'path = "models/Vectaix-Chem-1B"','tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)',
        'model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).cuda().eval()',
        'inputs = tokenizer("Two molecules are constitutional isomers when", return_tensors="pt").to("cuda")',
        'with torch.inference_mode():','    output = model.generate(**inputs, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.pad_token_id)',
        'print(tokenizer.decode(output[0], skip_special_tokens=True))',"~~~","",
        "## 测量与使用范围","",f"化学单选子集 ChemBench-SC 实测 {cs['correct']}/770（{pct(cs['accuracy'])}）。{size_conclusion}",
        "","本模型用于研究性文本续写与离线评测。训练包括教材、论坛、百科、合成教育文本、开放论文、科学练习、QM9 及 IUPAC 电离常数。"
        "化学论证、数值和结构推断需与原始文献或计算核对。各语料分别适用其原始许可，部分来源含非商业或相同方式共享条款。"
        " [项目数据、原生检查点和逐题结果](https://drive.google.com/drive/folders/1LvyRUZZA72JmVXY22RtG7hrJAWtW8Wkg)","",
        f"权重的 SHA-256 为 `{release['weights_sha256']}`。"]
    (Path("models")/MODEL/"README.md").write_text("\n".join(card)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

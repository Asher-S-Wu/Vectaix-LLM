---
language:
- en
- zh
library_name: transformers
pipeline_tag: text-generation
tags:
- chemistry
- pretrained
---

# Vectaix-Chem-1B

面向有机合成方法学、有机金属与催化、理论与计算化学的稠密基础语言模型。Shuai Wu 负责模型开发，Zhijun Wang 担任化学专家顾问。模型从随机初始化训练，累计处理 243,982,336 个 token。 [Shuai Wu 的 ORCID](https://orcid.org/0009-0007-7657-6208) · [Zhijun Wang 的 ORCID](https://orcid.org/0009-0000-0742-6985) · [Shuai Wu 的 ResearchGate](https://www.researchgate.net/profile/Shuai-Wu-42) · [Zhijun Wang 的 ResearchGate](https://www.researchgate.net/profile/Zhijun-Wang-31)

26 层解码器，隐藏维度 1,792，前馈维度 5,632，14 个查询头、2 个键值头。使用 RoPE、RMSNorm、SwiGLU、共享嵌入及 16,384 词元的字节级 BPE。最长训练上下文 2,048。

## 本地推理

~~~python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "models/Vectaix-Chem-1B"
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
inputs = tokenizer("Two molecules are constitutional isomers when", return_tensors="pt").to("cuda")
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.pad_token_id)
print(tokenizer.decode(output[0], skip_special_tokens=True))
~~~

## 测量与使用范围

化学单选子集 ChemBench-SC 实测 195/770（25.32%）。按实测参数量和 ChemBench-SC 准确率比较，SmolLM2-135M、Qwen2.5-0.5B、Qwen3-0.6B-Base 均以更少参数取得更高分。

本模型用于研究性文本续写与离线评测。训练包括教材、论坛、百科、合成教育文本、开放论文、科学练习、QM9 及 IUPAC 电离常数。化学论证、数值和结构推断需与原始文献或计算核对。各语料分别适用其原始许可，部分来源含非商业或相同方式共享条款。 [项目数据、原生检查点和逐题结果](https://drive.google.com/drive/folders/1LvyRUZZA72JmVXY22RtG7hrJAWtW8Wkg)

权重的 SHA-256 为 `f2948908eb77b5129a916693f330409a0f21b316340ebe3a3352906b20a11904`。

# Vectaix C1: Compact Bilingual Chemistry Reasoning, Calibrated Verification, and Budget-Optimal Multi-Model Fusion

<p align="center">
  <a href="paper/main.pdf"><strong>Technical Report (PDF)</strong></a> ·
  <a href="https://huggingface.co/Asher-Wu"><strong>Hugging Face Checkpoints</strong></a> ·
  <a href="RESULTS.md"><strong>Full Evaluation Log</strong></a> ·
  <a href="VECTAIX_C1_OVERVIEW.md"><strong>中文技术白皮书</strong></a>
</p>

**Vectaix C1** is an open-weight family of compact English and Chinese chemistry reasoning models and calibrated verifiers spanning **0.75B to 8.95B** parameters, designed for on-premise chemical research, quantitative derivation auditing, and budget-optimal multi-model Fusion on a single workstation GPU.

- **Authors:** Shuai Wu\* (University of Colorado Boulder, `shuai.wu@colorado.edu`) and Zhijun Wang (University of North Dakota, `zhijun.wang@und.edu`)
- **Code & Reproducibility Artifacts:** [github.com/Asher-S-Wu/Vectaix-LLM](https://github.com/Asher-S-Wu/Vectaix-LLM)
- **Model Checkpoints (SHA-256 Verified BF16):** [huggingface.co/Asher-Wu](https://huggingface.co/Asher-Wu)

<p align="center">
  <img src="paper/figures/fig1_architecture_overview.png" width="95%" alt="Vectaix C1 Ecosystem Overview"/>
</p>

---

## Model Family

All five final BF16 `safetensors` checkpoints are verified end-to-end across **202 / 202 shards (0 mismatches)** and hosted on Hugging Face under [`Asher-Wu`](https://huggingface.co/Asher-Wu):

| Model | Hugging Face Repo | Parameters | Lineage | SHA-256 Audit | Role |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Vectaix C1 Pro** | [`Asher-Wu/vectaix-c1-pro`](https://huggingface.co/Asher-Wu/vectaix-c1-pro) | **8.95B** | `Qwen3.5-9B-Base`, 4-stage | 73/73 OK | Flagship bilingual solver & Fusion Adjudicator |
| **Vectaix C1** | [`Asher-Wu/vectaix-c1`](https://huggingface.co/Asher-Wu/vectaix-c1) | **4.21B** | `Qwen3.5-4B-Base`, 4-stage | 41/41 OK | High-throughput solver & heterogeneous panel core |
| **Vectaix C1 Lite** | [`Asher-Wu/vectaix-c1-lite`](https://huggingface.co/Asher-Wu/vectaix-c1-lite) | **0.75B** | `Qwen3.5-0.8B-Base`, 4-stage | 14/14 OK | Edge solver & scaling anchor |
| **Vectaix C1 Decision** | [`Asher-Wu/vectaix-c1-decision`](https://huggingface.co/Asher-Wu/vectaix-c1-decision) | **4.21B** | Vectaix C1 + Temp. Calib. | 41/41 OK | Calibrated verifier (`T* = 3.4327`, `ECE = 0.0251`, `AUROC = 0.9531`) |
| **Vectaix C1 Exp** | [`Asher-Wu/vectaix-c1-exp`](https://huggingface.co/Asher-Wu/vectaix-c1-exp) | **1.01B** | From-scratch Dense Llama (5.24B tok) | 33/33 OK | Paradigm control baseline |

---

## Key Empirical Highlights

### 1. Official Full `inspect-chembench` (2,785 items, 1,536-tok budget, 0 failures)

| Model / Recipe | Accuracy | Solved / 2,785 | 95% Bootstrap CI | Paired McNemar Comparison |
| :--- | :---: | :---: | :---: | :--- |
| **Vectaix C1 Fusion Adjudicator** | **0.5867** | **1,634** | `[0.5688, 0.6047]` | **+10.88 pp** vs `Qwen3.5-9B nothink` ($p=1.79\times 10^{-28}$); **69.14%** open-numeric (+13.99 pp, $p=2.04\times 10^{-6}$) |
| **Vectaix C1 Fusion Vote** (3x Pro + 2x C1) | **0.5846** | **1,628** | `[0.5666, 0.6025]` | **+10.66 pp** vs `Qwen3.5-9B nothink` ($p=6.80\times 10^{-29}$); +3.34 pp vs Pro Solo |
| **Vectaix C1 Pro Solo** (8.95B) | **0.5512** | **1,535** | `[0.5325, 0.5698]` | **+7.32 pp** vs `Qwen3.5-9B nothink` ($p=2.84\times 10^{-14}$); +45.24 pp vs `ChemDFM-v1.5-8B` |
| **Vectaix C1 Solo** (4.21B) | **0.5454** | **1,519** | `[0.5268, 0.5634]` | **+6.39 pp** vs `Qwen3.5-4B nothink` ($p=1.57\times 10^{-10}$) |
| `Qwen3.5-4B nothink` | 0.4815 | 1,341 | `[0.4628, 0.4998]` | Unmodified 4B base control |
| `Qwen3.5-9B nothink` | 0.4779 | 1,331 | `[0.4596, 0.4966]` | Unmodified 9B base control |
| `Qwen3.5-9B think` (1,536 tok) | 0.1817 | 506 | `[0.1677, 0.1964]` | Severe truncation under 1,536-token budget |
| `ChemDFM-v1.5-8B` | 0.0987 | 275 | `[0.0880, 0.1102]` | Domain baseline |
| *Panel Oracle (all 7 Vectaix recipes)* | *0.7350* | *2,047* | — | Exceeds public `Claude Opus 4.7` (0.709) |

### 2. External Out-of-Distribution `MMLU-Pro Chemistry` (1,132 ten-option items, 0 failures)

| Model / Recipe | Accuracy | Solved / 1,132 | Mean Tokens | Truncation | Paired McNemar Comparison |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Vectaix C1 Fusion Vote** | **0.7420** | **840** | 1,688 (total panel) | — | **+8.30 pp** vs `Qwen3.5-9B nothink` ($p=6.00\times 10^{-10}$); **+7.07 pp** vs Pro Solo ($p=1.66\times 10^{-13}$) |
| **Vectaix C1 Fusion Decision-WVote** | **0.7332** | **830** | 1,688 + verifier | — | +6.18 pp vs Pro Solo ($p=4.81\times 10^{-7}$) |
| **Vectaix C1 Pro Solo** (8.95B) | **0.6714** | **760** | **352.1** | **0.35%** | **3.3x shorter** than `Qwen3.5-9B nothink` |
| **Vectaix C1 Solo** (4.21B) | **0.6502** | **736** | **324.1** | **0.09%** | **3.5x shorter** than `Qwen3.5-4B nothink` |
| `Qwen3.5-9B nothink` | 0.6590 | 746 | 1,151.2 | 36.40% | Base control |
| `ChemDFM-v1.5-8B` | 0.1926 | 218 | 190.4 | 1.15% | −54.95 pp vs Fusion Vote |
| `Qwen3.5-9B think` (1,536 tok) | 0.1899 | 215 | 1,528.8 | 98.41% | −55.21 pp vs Fusion Vote |
| *5-Member Panel Oracle* | *0.8772* | *993* | — | — | +13.52 pp headroom for future routing |

### 3. Gurobi 14.0.0 Exact MILP Routing & Cross-Benchmark Agreement Law

- **Cross-Benchmark Agreement Law:** Whenever `Vectaix C1` (4.21B) and `Vectaix C1 Pro` (8.95B) agree on Stage-1 greedy passes (55.8% of `inspect-chembench`, 61.7% of OOD `MMLU-Pro Chemistry`), accuracy reaches **70.64%** and **88.40%** respectively, allowing a training-free early exit that cuts OOD compute by **−38.7%** while retaining **73.94%** accuracy.
- **Exact MILP Pareto Frontier (5-fold OOF):** Up to **2.9x compute speedup** on `inspect-chembench` (reaching 0.5835 at 3.82x cost vs full 11.1x Adjudicator).
- **Selective Prediction with Calibrated Abstention:** Reduces OOD `AURC` from `0.2580` to **`0.0874`**, reaching **94.88% accuracy at 50% coverage** (`ABSTAIN` F1 = `1.0000`).

---

## Quickstart

### Single-Model Inference (`transformers`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Asher-Wu/vectaix-c1-pro"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

messages = [
    {"role": "user", "content": "Calculate the pH of a buffer containing 0.20 M acetic acid (Ka = 1.8e-5) and 0.15 M sodium acetate. Put the final numerical answer in \\boxed{}."}
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=1536, do_sample=False)
print(tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

### Local Heterogeneous Fusion (OpenMined ScreamingFace) & Gurobi MILP Routing

- **Four-stage training pipeline:** [`c1/train_cpt.py`](c1/train_cpt.py), [`c1/train_thinking_sft.py`](c1/train_thinking_sft.py), [`c1/train_grpo.py`](c1/train_grpo.py), [`c1/train_decision.py`](c1/train_decision.py)
- **21 deterministic bilingual quantitative chemistry generators:** [`c1/hard_generators.py`](c1/hard_generators.py)
- **Local ScreamingFace server & virtual route alias Fusion runner:** [`c1/sf_local_server.py`](c1/sf_local_server.py), [`c1/run_sf_chembench.py`](c1/run_sf_chembench.py)
- **OOD MMLU-Pro Chemistry evaluation & statistical analysis:** [`c1/eval_mmlu_pro_chem.py`](c1/eval_mmlu_pro_chem.py), [`c1/analyze_sci_suite.py`](c1/analyze_sci_suite.py)
- **Gurobi 14.0.0 MILP causal cascade optimizer & figure scripts:** [`c1/optimize_gurobi_routing.py`](c1/optimize_gurobi_routing.py), [`c1/plot_sci_figures.py`](c1/plot_sci_figures.py)
- **Frozen empirical results:** [`evaluation_sci_suite.json`](evaluation_sci_suite.json), [`evaluation_gurobi_routing.json`](evaluation_gurobi_routing.json)

---

## Acknowledgments

We thank **Irina Bejan**, **Osam Kyemenu-Sarsah**, and **OpenMined** for developing the ScreamingFace multi-model Fusion runtime and supporting reproducible local evaluation on `inspect-chembench`. We also thank **StepFun** for research and ecosystem support. Compute resources were provided by **University of Colorado Boulder Research Computing (CURC Alpine HPC)** and **Google Colab**. Exact mixed-integer linear programming experiments were supported by **Gurobi Optimization, LLC** under an Academic License.

## Citation

```bibtex
@article{wu2026vectaixc1,
  title   = {Vectaix C1: Compact Bilingual Chemistry Reasoning, Calibrated Verification, and Budget-Optimal Multi-Model Fusion},
  author  = {Wu, Shuai and Wang, Zhijun},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/Asher-S-Wu/Vectaix-LLM}
}
```

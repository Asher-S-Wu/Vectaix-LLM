# Vectaix-LLM

**Vectaix-LLM** is an open-weight suite of compact domain-specialized scientific reasoning models, calibrated verifiers, and budget-optimal multi-model Fusion engines.

The repository is organized by **three-letter domain subdirectories** so each scientific vertical maintains its own clean training pipeline, evaluation artifacts, figures, and technical reports as new model families are released.

---

## Domain Directory

| Code | Domain | Active Generation | Technical Report | Hugging Face Weights | Directory |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **`CHM`** | **Chemistry & Molecular Sciences** | **Vectaix C1** (0.75B–35B-A3B Multimodal) | [Vectaix C1 Technical Report (PDF)](CHM/paper/main.pdf) | [`Asher-Wu` (7 BF16 models)](https://huggingface.co/Asher-Wu) | [`CHM/`](CHM/) |

---

## Active Release: [`CHM/`](CHM/) — Vectaix C1 (Chemistry, Generation 1)

`Vectaix C1` is the first-generation bilingual (English & Chinese) and multimodal chemistry reasoning, calibrated verification, and cross-scale fusion family under **`CHM/`**:

- **Seven SHA-256-verified BF16 checkpoints on Hugging Face (246 / 246 files verified):**
  - [`Asher-Wu/vectaix-c1-ultra`](https://huggingface.co/Asher-Wu/vectaix-c1-ultra) — **35B-A3B Multimodal Hybrid-MoE** (56.8B total / 3.0B active, `Qwen4-35B-A3B` + Gurobi 14.0 MILP + Modality-Decoupled WiSE-FT)
  - [`Asher-Wu/vectaix-c1-decision-pro`](https://huggingface.co/Asher-Wu/vectaix-c1-decision-pro) — **35B-A3B Multimodal Calibrated Verifier** (56.8B total / 3.0B active, `T* = 1.1850`, `ECE = 0.0087`, `AUROC = 0.9598` text / `0.9503` 6-panel visual, `6/6` EN/ZH critique)
  - [`Asher-Wu/vectaix-c1-pro`](https://huggingface.co/Asher-Wu/vectaix-c1-pro) — 8.95B compact flagship bilingual chemistry solver & Fusion Adjudicator
  - [`Asher-Wu/vectaix-c1`](https://huggingface.co/Asher-Wu/vectaix-c1) — 4.21B high-throughput solver & heterogeneous panel core
  - [`Asher-Wu/vectaix-c1-lite`](https://huggingface.co/Asher-Wu/vectaix-c1-lite) — 0.75B edge solver & scaling anchor
  - [`Asher-Wu/vectaix-c1-decision`](https://huggingface.co/Asher-Wu/vectaix-c1-decision) — 4.21B compact calibrated verifier (`T* = 3.4327`, `ECE = 0.0251`, `AUROC = 0.9531`)
  - [`Asher-Wu/vectaix-c1-exp`](https://huggingface.co/Asher-Wu/vectaix-c1-exp) — 1.01B from-scratch Dense Llama paradigm control
- **Headline Benchmarks (Live on Official [`ChemBench Leaderboard`](https://huggingface.co/spaces/jablonkagroup/ChemBench-Leaderboard) Split `2.0.9`):**
  - **Official full `ChemBench` (2,785 items, 0 failures):** **`Vectaix C1 Ultra Cross-Scale Fusion`** reaches **0.6948** (**#4 globally**, beating `Claude Opus 4.8` at 0.6729, `Kimi K2.5` at 0.6722, `DeepSeek-V3.2` at 0.6528, and `DeepSeek-R1` at 0.6373, with **95.97%** in General Chemistry); standalone 3B-active **`Vectaix C1 Ultra Solo`** reaches **0.6582** (**#7 globally** on a single 96 GB GPU, surpassing `Claude Opus 4.5`, `DeepSeek-V3.2`, `DeepSeek-R1`, `o1-preview`, `Gemini 2.5 Flash`, and `Qwen3-235B-A22B`); compact ≤9B candidates weighted by **`Vectaix C1 Decision Pro`** break 60% at **0.6018** (+3.20 pp vs 4.21B Decision, $p=2.23\times 10^{-7}$, surpassing compact Adjudicator **0.5867**).
  - **Multimodal `ChemVision-120` & Visual Verification:** `Vectaix C1 Ultra Solo` reaches **0.9583** (beating stock `Qwen4-35B-A3B` at 0.9500); **Ultra SF Multimodal Adjudicator** lifts 2D stereochemical `mol2d` accuracy to **0.9595** (+4.06 pp vs stock, **100.0% Panel Oracle**); **`Vectaix C1 Decision Pro`** achieves **0.9503 visual AUROC** and **91.67%** 3-way accuracy on image-disjoint 6-panel visual verification.
  - **External OOD `MMLU-Pro Chemistry` (1,132 ten-option items, 0 failures):** `Vectaix C1 Ultra Solo` reaches **0.8657**; **Ultra SF Vote** achieves **0.8763** ($p=5.52\times 10^{-3}$); **Cross-Scale SF Fusion** reaches **0.8825** (+2.38 pp vs stock, $p=3.55\times 10^{-4}$; **0.9408 Family Oracle**); compact ≤9B candidates weighted by **`Vectaix C1 Decision Pro`** reach **0.7898** (+5.66 pp vs 4.21B Decision, $p=6.04\times 10^{-10}$; +11.84 pp vs Pro Solo).
  - **Gurobi 14.0.0 Exact MILP Training & Causal Routing:** **94.0%–94.6%** MILP sequence packing efficiency, **99.93%** heterogeneous LoRA budget utilization, up to **2.9x compute speedup** on `ChemBench`, **+4.33 pp** OOD cascade gain at 1.5x compute ($p=5.10\times 10^{-5}$), **95.58%** selective accuracy at 50% OOD coverage (`AURC = 0.0682`), and **83.48%** selective accuracy at 50% frontier `ChemBench` coverage (`AURC = 0.1550`).

<p align="center">
  <img src="CHM/paper/figures/fig7_chembench_global_comparison.png" width="96%" alt="Official ChemBench Global Frontier Comparison"/>
</p>

See [**`CHM/README.md`**](CHM/README.md) for full benchmark tables, quickstart code, ScreamingFace Fusion & Gurobi routing documentation, and BibTeX citation.

---

## Repository Structure

```text
Vectaix-LLM/
├── README.md                  # Multi-domain catalog (this file)
└── CHM/                       # Chemistry domain (Vectaix C1)
    ├── README.md              # Vectaix C1 technical homepage & quickstart
    ├── c1/                    # 4-stage training, ScreamingFace Fusion, Gurobi MILP routing
    ├── paper/                 # arXiv LaTeX source & compiled technical report PDF
    ├── figures/               # Publication vector figures
    ├── research/              # Domain literature, corpora & benchmark notes
    ├── evaluation_sci_suite.json
    ├── evaluation_gurobi_routing.json
    ├── evaluation_ultra_summary.json
    ├── evaluation_ultra_4tier.json
    ├── evaluation_decision_pro_summary.json
    └── RESULTS.md             # Full ablation & evaluation record
```

## Authors & Acknowledgments

Maintained by **Shuai Wu** (University of Colorado Boulder, `shuai.wu@colorado.edu`) and **Zhijun Wang** (University of North Dakota, `zhijun.wang@und.edu`).

We thank **Irina Bejan**, **Osam Kyemenu-Sarsah**, and **OpenMined** for ScreamingFace; **StepFun** for research and ecosystem support; **CU Boulder Research Computing (CURC Alpine HPC)** and **Google Colab** for compute; and **Gurobi Optimization, LLC** for an Academic License.

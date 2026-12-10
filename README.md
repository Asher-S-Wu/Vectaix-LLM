# Vectaix-LLM

**Vectaix-LLM** is an open-weight suite of compact domain-specialized scientific reasoning models, calibrated verifiers, and budget-optimal multi-model Fusion engines.

The repository is organized by **three-letter domain subdirectories** so each scientific vertical maintains its own clean training pipeline, evaluation artifacts, figures, and technical reports as new model families are released.

---

## Domain Directory

| Code | Domain | Active Generation | Technical Report | Hugging Face Weights | Directory |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **`CHM`** | **Chemistry & Molecular Sciences** | **Vectaix C1** (0.75B–35B-A3B Multimodal) | [Vectaix C1 Technical Report (PDF)](CHM/paper/main.pdf) | [`Asher-Wu` (6 BF16 models)](https://huggingface.co/Asher-Wu) | [`CHM/`](CHM/) |

---

## Active Release: [`CHM/`](CHM/) — Vectaix C1 (Chemistry, Generation 1)

`Vectaix C1` is the first-generation bilingual (English & Chinese) and multimodal chemistry reasoning, calibrated verification, and cross-scale fusion family under **`CHM/`**:

- **Six SHA-256-verified BF16 checkpoints on Hugging Face (224 / 224 files verified):**
  - [`Asher-Wu/vectaix-c1-ultra`](https://huggingface.co/Asher-Wu/vectaix-c1-ultra) — **35B-A3B Multimodal Hybrid-MoE** (56.8B total / 3.0B active, `Qwen4-35B-A3B` + Gurobi 14.0 MILP + Modality-Decoupled WiSE-FT)
  - [`Asher-Wu/vectaix-c1-pro`](https://huggingface.co/Asher-Wu/vectaix-c1-pro) — 8.95B compact flagship bilingual chemistry solver & Fusion Adjudicator
  - [`Asher-Wu/vectaix-c1`](https://huggingface.co/Asher-Wu/vectaix-c1) — 4.21B high-throughput solver & heterogeneous panel core
  - [`Asher-Wu/vectaix-c1-lite`](https://huggingface.co/Asher-Wu/vectaix-c1-lite) — 0.75B edge solver & scaling anchor
  - [`Asher-Wu/vectaix-c1-decision`](https://huggingface.co/Asher-Wu/vectaix-c1-decision) — 4.21B calibrated verifier (`T* = 3.4327`, `ECE = 0.0251`, `AUROC = 0.9531`)
  - [`Asher-Wu/vectaix-c1-exp`](https://huggingface.co/Asher-Wu/vectaix-c1-exp) — 1.01B from-scratch Dense Llama paradigm control
- **Headline Benchmarks:**
  - **Multimodal `ChemVision-120` (120 unseen 6-panel chemistry images):** `Vectaix C1 Ultra Solo` reaches **0.9583** (beating stock `Qwen4-35B-A3B` at 0.9500 while running shorter and faster); **Ultra SF Multimodal Adjudicator** lifts 2D stereochemical `mol2d` accuracy to **0.9595** (+4.06 pp vs stock) with a **100.0% Panel Oracle**.
  - **External OOD `MMLU-Pro Chemistry` (1,132 ten-option items, 0 failures):** `Vectaix C1 Ultra Solo` reaches **0.8657** (beating stock `Qwen4-35B-A3B` at 0.8587 in fewer tokens and 15.9% fewer active FLOPs than dense 9B Pro); **Ultra SF Vote** achieves **0.8763** ($p=5.52\times 10^{-3}$); **Cross-Scale SF Fusion** (3x Ultra + Pro + C1) reaches **0.8825** (+2.38 pp vs stock, $p=3.55\times 10^{-4}$; **0.9408 Family Oracle**); compact ≤9B `Fusion Vote` reaches **0.7420** (+8.30 pp vs `Qwen3.5-9B nothink`, $p=6.00\times 10^{-10}$).
  - **Official full `inspect-chembench` (2,785 items, 0 failures):** Compact `Vectaix C1 Fusion Adjudicator` reaches **0.5867** (+10.88 pp over `Qwen3.5-9B nothink`, $p=1.79\times 10^{-28}$; **69.14%** on open-ended numeric items; panel oracle **0.7350**).
  - **Gurobi 14.0.0 Exact MILP Training & Causal Routing:** **94.0%** MILP sequence packing efficiency, **99.93%** heterogeneous LoRA budget utilization, up to **2.9x compute speedup** on `inspect-chembench`, **94.88%** selective accuracy at 50% OOD coverage (`AURC = 0.0874`), and **0.8781** four-tier OOD accuracy at 81.6% of full cross-scale compute.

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
    └── RESULTS.md             # Full ablation & evaluation record
```

## Authors & Acknowledgments

Maintained by **Shuai Wu** (University of Colorado Boulder, `shuai.wu@colorado.edu`) and **Zhijun Wang** (University of North Dakota, `zhijun.wang@und.edu`).

We thank **Irina Bejan**, **Osam Kyemenu-Sarsah**, and **OpenMined** for ScreamingFace; **StepFun** for research and ecosystem support; **CU Boulder Research Computing (CURC Alpine HPC)** and **Google Colab** for compute; and **Gurobi Optimization, LLC** for an Academic License.

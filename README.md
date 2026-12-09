# Vectaix-LLM

**Vectaix-LLM** is an open-weight suite of compact domain-specialized scientific reasoning models, calibrated verifiers, and budget-optimal multi-model Fusion engines.

The repository is organized by **three-letter domain subdirectories** so each scientific vertical maintains its own clean training pipeline, evaluation artifacts, figures, and technical reports as new model families are released.

---

## Domain Directory

| Code | Domain | Active Generation | Technical Report | Hugging Face Weights | Directory |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **`CHM`** | **Chemistry & Molecular Sciences** | **Vectaix C1** (0.75B–8.95B) | [Vectaix C1 Technical Report (PDF)](CHM/paper/main.pdf) | [`Asher-Wu` (5 BF16 models)](https://huggingface.co/Asher-Wu) | [`CHM/`](CHM/) |

---

## Active Release: [`CHM/`](CHM/) — Vectaix C1 (Chemistry, Generation 1)

`Vectaix C1` is the first-generation bilingual (English & Chinese) chemistry reasoning and calibrated verification family under **`CHM/`**:

- **Five SHA-256-verified BF16 checkpoints on Hugging Face:**
  - [`Asher-Wu/vectaix-c1-pro`](https://huggingface.co/Asher-Wu/vectaix-c1-pro) — 8.95B flagship bilingual chemistry solver & Fusion Adjudicator
  - [`Asher-Wu/vectaix-c1`](https://huggingface.co/Asher-Wu/vectaix-c1) — 4.21B high-throughput solver & heterogeneous panel core
  - [`Asher-Wu/vectaix-c1-lite`](https://huggingface.co/Asher-Wu/vectaix-c1-lite) — 0.75B edge solver & scaling anchor
  - [`Asher-Wu/vectaix-c1-decision`](https://huggingface.co/Asher-Wu/vectaix-c1-decision) — 4.21B calibrated verifier (`T* = 3.4327`, `ECE = 0.0251`, `AUROC = 0.9531`)
  - [`Asher-Wu/vectaix-c1-exp`](https://huggingface.co/Asher-Wu/vectaix-c1-exp) — 1.01B from-scratch Dense Llama paradigm control
- **Headline Benchmarks:**
  - **Official full `inspect-chembench` (2,785 items, 0 failures):** `Vectaix C1 Fusion Adjudicator` reaches **0.5867** (+10.88 pp over `Qwen3.5-9B nothink`, $p=1.79\times 10^{-28}$; **69.14%** on open-ended numeric items; panel oracle **0.7350**).
  - **External OOD `MMLU-Pro Chemistry` (1,132 ten-option items, 0 failures):** `Vectaix C1 Fusion Vote` achieves **0.7420** (+8.30 pp over `Qwen3.5-9B nothink`, $p=6.00\times 10^{-10}$; panel oracle **0.8772**).
  - **Gurobi 14.0.0 Exact MILP Causal Routing:** Up to **2.9x compute speedup** on `inspect-chembench`, **−38.7%** training-free OOD compute reduction, and **94.88%** selective prediction accuracy at 50% coverage (`AURC = 0.0874`).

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
    └── RESULTS.md             # Full ablation & evaluation record
```

## Authors & Acknowledgments

Maintained by **Shuai Wu** (University of Colorado Boulder, `shuai.wu@colorado.edu`) and **Zhijun Wang** (University of North Dakota, `zhijun.wang@und.edu`).

We thank **Irina Bejan**, **Osam Kyemenu-Sarsah**, and **OpenMined** for ScreamingFace; **StepFun** for research and ecosystem support; **CU Boulder Research Computing (CURC Alpine HPC)** and **Google Colab** for compute; and **Gurobi Optimization, LLC** for an Academic License.

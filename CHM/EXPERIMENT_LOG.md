# Vectaix C1 — SCI Publication Ablation Plan & Empirical Experiment Log

> **Protocol**: Designed and executed under `auto-empirical-research-skills` (`ablation-planner`) — every experiment specifies its falsifiable research hypothesis (`What It Tests`), statistical rigor (`10,000×` bootstrap 95% CIs, exact two-sided McNemar $p$-values, strict 5-fold stratified OOF CV), and transparently reports both positive and null findings.  
> **Compute**: Local Windows + **Gurobi Optimizer 14.0.0** (Academic License) + **CU Boulder CURC Alpine HPC** (`artxpro6000` NVIDIA RTX PRO 6000 Blackwell; 100% jobs completed and shut down cleanly, `0` active GPUs) + Colab (`0.00 CU/hr`, `244.84 CU` remaining).  
> **Last Updated**: `2026-12-09` — **ALL 8 / 8 EXPERIMENTS 100% COMPLETE (`0` FAILED CASES)**.

---

## 1. Claim-Driven Ablation Matrix (100% Completed)

| # | Experiment / Ablation | What It Tests (Reviewer Question) | Observed Outcome & Statistical Proof | Priority | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **A1** | Matched 2,785-case `inspect-chembench`: `Qwen3.5-9B` (`nothink` & `think`) vs `Vectaix C1 Pro` (`0.5512`) & `Fusion` (`0.5867`) | Does 4-stage chemistry specialization genuinely beat unmodified `Qwen3.5-9B` under identical `rev a36d91b7eb601253`, 2-shot `[ANSWER]` & 1,536-token budget? | **STRONGLY CONFIRMED**: `Pro-Solo` (`0.5512`) beats `Qwen3.5-9B nothink` (`0.4779`) by **`+7.32 pp`** ($p = 2.84 \times 10^{-14}$) and `Qwen3.5-9B think` (`0.1817`) by **`+36.95 pp`** ($p = 5.46 \times 10^{-259}$); `Fusion-Adjudicator` (`0.5867`) widens margin to **`+10.88 pp`** ($p = 1.79 \times 10^{-28}$). | **1** | **DONE** (`0` fails) |
| **A2** | Matched 2,785-case `inspect-chembench`: `Qwen3.5-4B` (`nothink` & `think`) vs `Vectaix C1` (`0.5454`) | Does 4.21B chemistry specialization beat unmodified `Qwen3.5-4B` under identical budget & protocol? | **STRONGLY CONFIRMED**: `C1-Solo` (`0.5454`) beats `Qwen3.5-4B nothink` (`0.4815`) by **`+6.39 pp`** ($p = 1.57 \times 10^{-10}$, `[ANSWER]` `71.6% → 96.8%`) and `Qwen3.5-4B think` (`0.1907`) by **`+35.48 pp`** ($p = 1.39 \times 10^{-239}$). | **1** | **DONE** (`0` fails) |
| **A3** | Matched 2,785-case `inspect-chembench`: `ChemDFM-v1.5-8B` vs `Vectaix C1` family | How does `Vectaix C1` compare against leading public ≤10B chemistry specialist on full 2,785 cases? | **STRONGLY CONFIRMED**: `ChemDFM-v1.5-8B` scores `0.0987` (`275/2,785`, `[ANSWER]=97.8%`, `0` fails — bare-guess outputs lacking CoT); `Pro-Solo` leads by **`+45.24 pp`** ($p = 2.83 \times 10^{-312}$) and `Fusion-Adjudicator` by **`+48.80 pp`**. | **1** | **DONE** (`0` fails) |
| **B1** | External OOD Benchmark: `TIGER-Lab/MMLU-Pro` Chemistry (`1,132` hard 10-option items, 1,536-token budget) | Do Vectaix C1 concise thinking, heterogeneous Fusion, `C1 Decision`, and Gurobi cascade generalize OOD beyond ChemBench? | **STRONGLY CONFIRMED**: `Vectaix C1 Fusion Vote` reaches **`0.7420` (`840/1,132`)**, beating `Pro-Solo` (`0.6714`) by **`+7.07 pp`** ($p = 1.66 \times 10^{-13}$), `Qwen3.5-9B nothink` (`0.6590`) by **`+8.30 pp`** ($p = 6.00 \times 10^{-10}$), `ChemDFM-v1.5-8B` (`0.1926`) by **`+54.95 pp`**, and collapsed `Qwen3.5-9B/4B think` (`0.1899`/`0.2058`) by **`+55.21/+53.62 pp`**; Agreement Law & Gurobi cascade generalize OOD (`-38.7%` cost at `0.7394`, selective `@50%` = **`94.88%`**). | **1** | **DONE** (`10` passes) |
| **C1** | Gurobi 14.0 MILP Meta-Fusion Selector (5-fold OOF, $N=2,785$) | Can observable consensus + `Decision` features beat static `Fusion-Adjudicator` without leakage? | Reaches `0.5889` (`+3.77 pp` vs Pro-Solo, $p = 4.46 \times 10^{-6}$); **honest null gain** vs `Adjudicator 0.5867` (`+0.22 pp`, $p = 0.634$). | **1** | **DONE** |
| **C2** | Gurobi 14.0 Exact 2-Stage Causal MILP Cascade Router vs Heuristic vs Random (5-fold OOF, $N=2,785$) | Does exact MILP global budget allocation outperform simple confidence-threshold routing and slash inference cost? | **CONFIRMED**: At `1.97× C1` cost (7.5% cheaper than standalone `Pro-9B` `2.13×`), Gurobi OOF hits **`0.5752`** (`+2.40 pp` vs Pro-Solo, `+1.51 pp` vs Heuristic); at `3.82×` hits **`0.5835`** (**2.9× cheaper** than Adjudicator!). | **1** | **DONE** |
| **C3** | Full 2,785-case Selective Prediction (Risk–Coverage & AURC) | Does combining `C1 Decision` + panel consensus yield reliable abstention at full benchmark scale? | **CONFIRMED**: Joint OOF risk drops AURC `0.2790 → 0.2313` (`-17.1%`), reaching **`70.34%` @ 70% coverage** and **`76.58%` @ 50% coverage** (and on OOD MMLU-Pro Chemistry, AURC `0.2580 → 0.0874`, **`94.88%` @ 50% coverage**!). | **1** | **DONE** |
| **C4** | Question-Type Stratified Ablation (Multi-MCQ $n=2,542$ vs Open-Numeric $n=243$) | Why did uncalibrated `Decision-BoN/WVote` trail `Vote` overall? | **KEY MECHANISTIC FINDING**: On Open-Numeric ($n=243$), `Decision-BoN` (`65.84%`) & `Decision-WVote` (`64.61%`) **beat** `Vote` (`62.55%`), and `Adjudicator` rockets to **`69.14%` (`+13.99 pp` vs Pro-Solo, $p = 2.04 \times 10^{-6}$)**! | **1** | **DONE** |

---

## 2. Artifacts, Scripts & Publication Vector Figures

- **Complete Statistical Analysis JSON**:
  - [evaluation_sci_suite.json](file:///w:/Websites/Vectaix/Vectaix-LLM/evaluation_sci_suite.json) (Exp A 12-model 2,785-case matrix + Exp B 10-model 1,132-case matrix + OOD Gurobi MILP)
  - [evaluation_gurobi_routing.json](file:///w:/Websites/Vectaix/Vectaix-LLM/evaluation_gurobi_routing.json) (Exp C 2,785-case Gurobi 14.0 MILP routing, selective prediction, question-type stratification)
- **Reproducible Evaluation & Plotting Scripts**:
  - [run_sf_baselines_alpine.py](file:///w:/Websites/Vectaix/Vectaix-LLM/c1/run_sf_baselines_alpine.py) & [replay_sf_cache_alpine.py](file:///w:/Websites/Vectaix/Vectaix-LLM/c1/replay_sf_cache_alpine.py)
  - [eval_mmlu_pro_chem.py](file:///w:/Websites/Vectaix/Vectaix-LLM/c1/eval_mmlu_pro_chem.py)
  - [optimize_gurobi_routing.py](file:///w:/Websites/Vectaix/Vectaix-LLM/c1/optimize_gurobi_routing.py)
  - [analyze_sci_suite.py](file:///w:/Websites/Vectaix/Vectaix-LLM/c1/analyze_sci_suite.py) & [plot_sci_figures.py](file:///w:/Websites/Vectaix/Vectaix-LLM/c1/plot_sci_figures.py)
- **5 Visually Verified Publication-Grade Vector Figures (`PDF` + `300-DPI PNG`)**:
  - [fig1_pareto_gurobi_routing.png](file:///w:/Websites/Vectaix/Vectaix-LLM/figures/fig1_pareto_gurobi_routing.png) — Gurobi 14.0 MILP 2-Stage Causal Cascade Pareto Frontier (`inspect-chembench`, $n=2,785$)
  - [fig2_risk_coverage_2785.png](file:///w:/Websites/Vectaix/Vectaix-LLM/figures/fig2_risk_coverage_2785.png) — Full 2,785-Case Selective Prediction Risk–Coverage Curve
  - [fig3_question_type_ablation.png](file:///w:/Websites/Vectaix/Vectaix-LLM/figures/fig3_question_type_ablation.png) — Mechanistic Question-Type Breakdown (MCQ vs Open-Numeric `+13.99 pp`)
  - [fig4_chembench_mmlupro_baselines.png](file:///w:/Websites/Vectaix/Vectaix-LLM/figures/fig4_chembench_mmlupro_baselines.png) — Head-to-Head Evaluation vs Matched ≤10B Baselines on Both `inspect-chembench` ($n=2,785$) and External OOD `MMLU-Pro Chemistry` ($n=1,132$)
  - [fig5_ood_gurobi_token_budget.png](file:///w:/Websites/Vectaix/Vectaix-LLM/figures/fig5_ood_gurobi_token_budget.png) — Mechanistic Proof of Budget-Constrained Thinking Collapse & Cross-Benchmark OOD Cascade Generalization

---

## 3. Core Scientific Discoveries (Ready for Paper Narrative)

1. **Token-Budget Thinking Collapse & Concise Domain Specialization**:
   - Under a realistic 1,536-token budget, unmodified `Qwen3.5-4B (think)` and `Qwen3.5-9B (think)` suffer catastrophic truncation (**`96.8%` / `98.4%`** truncated on MMLU-Pro Chemistry, mean `1,526 / 1,531` tokens), collapsing to `0.2058 / 0.1899` on MMLU-Pro Chemistry and `0.1907 / 0.1817` on `inspect-chembench`. Even `nothink` base models average `1,125–1,151` tokens with `34–36%` truncation.
   - Four-stage Vectaix C1 specialization compresses chemistry reasoning chains to **`324.1` tokens (`4.21B`)** and **`352.1` tokens (`8.95B`)** (**`4.3×–4.7×` shorter**, truncation slashed to **`0.1% / 0.4%`**). Consequently, an entire **5-member heterogeneous `Vectaix C1 Fusion Vote` panel** consumes only **`~1,688` total generated tokens (~`1.47×` a single verbose `Qwen3.5-9B nothink` call)** while beating `Qwen3.5-9B nothink` by **`+8.30 pp`** on MMLU-Pro Chemistry ($p = 6.00 \times 10^{-10}$) and **`+10.66 pp`** on `inspect-chembench` ($p = 6.80 \times 10^{-29}$).
2. **Universal Cross-Benchmark Agreement Law & Gurobi 14.0 MILP Cascade**:
   - On `inspect-chembench` ($n=2,785$): `C1-4B == Pro-9B` agreement (`55.8%`) already yields `70.64%` accuracy; disagreement (`44.2%`) drops `Pro-Solo` to `35.55%` where Fusion surges `+8.85 pp` to `44.40%`. Gurobi 14.0 MILP hits **`0.5752` at `1.97× C1`** (7.5% cheaper than standalone `Pro-9B`) and **`0.5835` at `3.82×`** (2.9× cheaper than Adjudicator).
   - On external OOD `MMLU-Pro Chemistry` ($n=1,132$): `C1-4B == Pro-9B` agreement (`61.7%`) achieves **`88.40%`**; disagreement (`38.3%`) drops `Pro-Solo` to `32.95%` where 5-member Fusion Vote rockets **`+17.74 pp`** to **`50.69%`** ($p = 7.41 \times 10^{-13}$). A zero-ML agreement exit saves **`-38.7%` compute** (`5.15×` vs `8.39×`) at **`0.7394`** (within `0.27 pp` of full `0.7420`).
3. **Transparent Negative / Nuanced Findings (AERS Standard)**:
   - On MMLU-Pro Chemistry (`10-option MCQ`), single-pass `Vectaix C1 Solo (4.21B)` (`0.6502`) trails `Qwen3.5-4B nothink` (`0.6714`) by a non-significant `-2.12 pp` ($p = 0.169$, while running `3.5×` fewer tokens), and `Vectaix C1 Pro Solo (8.95B)` (`0.6714`) leads `Qwen3.5-9B nothink` (`0.6590`) by a non-significant `+1.24 pp` ($p = 0.431$, `3.3×` fewer tokens); it is the **concise thinking + heterogeneous test-time Fusion** (`0.7420`) that delivers massive, highly significant OOD gains (`+8.30 pp`, $p = 6.00 \times 10^{-10}$).
   - On `inspect-chembench`, full-budget `Gurobi Meta-Fusion` (`0.5889`) does not significantly beat `Adjudicator` (`0.5867`, $p = 0.634$); Gurobi's rigorous contribution is **budget-constrained causal cascade routing** (`Exp C2`) and **cross-benchmark selective risk control** (`Exp C3`).

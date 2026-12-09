"""Generate publication-grade vector figures (PDF + 300-DPI PNG) for Experiment A & B.

Outputs:
  - figures/fig4_chembench_mmlupro_baselines.pdf / .png
  - figures/fig5_ood_gurobi_token_budget.pdf / .png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "evaluation_sci_suite.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def make_fig4(data: dict) -> None:
    ea = data["experiment_a_inspect_chembench_2785"]["models"]
    eb = data["experiment_b_mmlu_pro_chemistry_1132"]["summary_results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5), dpi=300)
    fig.subplots_adjust(wspace=0.58, left=0.18, right=0.98, top=0.86, bottom=0.14)

    # Panel A: Matched 2,785-case inspect-chembench
    order_a = [
        ("vectaix-c1-fusion-adjudicator", "Vectaix C1 Fusion Adj. (<=9B)", "#0B5394"),
        ("vectaix-c1-fusion-vote", "Vectaix C1 Fusion Vote (<=9B)", "#1E78B4"),
        ("vectaix-c1-fusion-decision-wvote", "Vectaix C1 Decision-WVote", "#4FA3D1"),
        ("vectaix-c1-pro-solo", "Vectaix C1 Pro Solo (8.95B)", "#2E8B57"),
        ("vectaix-c1-solo", "Vectaix C1 Solo (4.21B)", "#5BB381"),
        ("qwen3.5-4b-nothink", "Qwen3.5-4B (nothink)", "#7F8C8D"),
        ("qwen3.5-9b-nothink", "Qwen3.5-9B (nothink)", "#95A5A6"),
        ("qwen3.5-4b-think", "Qwen3.5-4B (think, 1536 tok)", "#C0392B"),
        ("qwen3.5-9b-think", "Qwen3.5-9B (think, 1536 tok)", "#E74C3C"),
        ("chemdfm-v1.5-8b", "ChemDFM-v1.5-8B", "#D35400"),
    ]
    y_a = np.arange(len(order_a))[::-1]
    vals_a = [ea[k]["score"] * 100 for k, _, _ in order_a]
    err_lo_a = [(ea[k]["score"] - ea[k]["ci_95"][0]) * 100 for k, _, _ in order_a]
    err_hi_a = [(ea[k]["ci_95"][1] - ea[k]["score"]) * 100 for k, _, _ in order_a]
    cols_a = [c for _, _, c in order_a]
    labs_a = [l for _, l, _ in order_a]

    ax1.barh(y_a, vals_a, height=0.68, color=cols_a, alpha=0.92, edgecolor="none")
    ax1.errorbar(vals_a, y_a, xerr=[err_lo_a, err_hi_a], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.5)
    for yi, v in zip(y_a, vals_a):
        ax1.text(v + 2.1, yi, f"{v:.2f}%", va="center", ha="left", fontsize=8.5, fontweight="bold" if v > 54 else "normal")
    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labs_a, fontsize=8.8)
    ax1.set_xlim(0, 72)
    ax1.set_xlabel("Official Accuracy (%) with 95% Bootstrap CI")
    ax1.set_title("A. Matched inspect-chembench (n = 2,785)", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)
    ax1.axvline(ea["qwen3.5-9b-nothink"]["score"] * 100, color="#7F8C8D", linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.text(
        30.5,
        0.55,
        "Fusion Adj. vs Qwen3.5-9B (nothink):\n+10.88 pp (McNemar p = 1.79e-28)",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F8FB", edgecolor="#1E78B4", linewidth=0.8),
    )

    # Panel B: External OOD MMLU-Pro Chemistry (1,132 10-option items)
    order_b = [
        ("vectaix-c1-fusion-vote", "Vectaix C1 Fusion Vote (5-mem)", "#0B5394"),
        ("vectaix-c1-fusion-decision-wvote", "Vectaix C1 Decision-WVote", "#1E78B4"),
        ("vectaix-c1-fusion-decision-bon", "Vectaix C1 Decision-BoN", "#4FA3D1"),
        ("vectaix-c1-pro-solo", "Vectaix C1 Pro Solo (8.95B)", "#2E8B57"),
        ("qwen3.5-4b-nothink", "Qwen3.5-4B (nothink)", "#7F8C8D"),
        ("qwen3.5-9b-nothink", "Qwen3.5-9B (nothink)", "#95A5A6"),
        ("vectaix-c1-solo", "Vectaix C1 Solo (4.21B)", "#5BB381"),
        ("qwen3.5-4b-think", "Qwen3.5-4B (think, 1536 tok)", "#C0392B"),
        ("chemdfm-v1.5-8b", "ChemDFM-v1.5-8B", "#D35400"),
        ("qwen3.5-9b-think", "Qwen3.5-9B (think, 1536 tok)", "#E74C3C"),
    ]
    y_b = np.arange(len(order_b))[::-1]
    vals_b = [eb[k]["accuracy"] * 100 for k, _, _ in order_b]
    err_lo_b = [(eb[k]["accuracy"] - eb[k]["ci_95"][0]) * 100 for k, _, _ in order_b]
    err_hi_b = [(eb[k]["ci_95"][1] - eb[k]["accuracy"]) * 100 for k, _, _ in order_b]
    cols_b = [c for _, _, c in order_b]
    labs_b = [l for _, l, _ in order_b]

    ax2.barh(y_b, vals_b, height=0.68, color=cols_b, alpha=0.92, edgecolor="none")
    ax2.errorbar(vals_b, y_b, xerr=[err_lo_b, err_hi_b], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.5)
    for yi, v in zip(y_b, vals_b):
        ax2.text(v + 2.8, yi, f"{v:.2f}%", va="center", ha="left", fontsize=8.5, fontweight="bold" if v > 69 else "normal")
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labs_b, fontsize=8.8)
    ax2.set_xlim(0, 90)
    ax2.set_xlabel("10-Option MCQ Accuracy (%) with 95% Bootstrap CI")
    ax2.set_title("B. External OOD MMLU-Pro Chemistry (n = 1,132)", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    ax2.axvline(eb["qwen3.5-9b-nothink"]["accuracy"] * 100, color="#7F8C8D", linestyle=":", linewidth=1.1, alpha=0.8)
    ax2.text(
        36.5,
        0.65,
        "Fusion Vote vs Qwen3.5-9B (nothink):\n+8.30 pp (p = 6.00e-10)\nvs Pro Solo: +7.07 pp (p = 1.66e-13)",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F8FB", edgecolor="#0B5394", linewidth=0.8),
    )

    fig.suptitle(
        "Head-to-Head Evaluation of Vectaix C1 Family vs. Matched <=10B Baselines (1,536-Token Budget)",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig4_chembench_mmlupro_baselines.{ext}"
        fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved fig4_chembench_mmlupro_baselines.pdf/.png")


def make_fig5(data: dict) -> None:
    eb = data["experiment_b_mmlu_pro_chemistry_1132"]
    diag = eb["token_budget_collapse_diagnostics"]
    pareto = eb["ood_gurobi_milp_pareto_5fold_oof"]
    zml = eb["ood_zero_ml_disagreement_cascade"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.85, bottom=0.14)

    # Panel A: Token-Budget Efficiency & Collapse Scatter
    pts = [
        ("chemdfm-v1.5-8b", "ChemDFM-v1.5-8B\n(no CoT, 16 tok)", "#D35400", (12, 8)),
        ("vectaix-c1-solo", "Vectaix C1 (4.2B)\n324 tok, 0.1% trunc", "#5BB381", (-48, -34)),
        ("vectaix-c1-pro-solo", "Vectaix C1 Pro (9.0B)\n352 tok, 0.4% trunc", "#2E8B57", (-42, 16)),
        ("qwen3.5-4b-nothink", "Qwen3.5-4B nothink\n1125 tok, 34% trunc", "#7F8C8D", (-54, 15)),
        ("qwen3.5-9b-nothink", "Qwen3.5-9B nothink\n1151 tok, 36% trunc", "#616A6B", (-54, -32)),
        ("qwen3.5-4b-think", "Qwen3.5-4B think\n1526 tok, 97% trunc", "#C0392B", (-118, 12)),
        ("qwen3.5-9b-think", "Qwen3.5-9B think\n1531 tok, 98% trunc", "#E74C3C", (-118, -26)),
    ]
    for key, lbl, col, (dx, dy) in pts:
        x = diag[key]["mean_tokens"]
        y = diag[key]["accuracy"] * 100
        tr = diag[key]["truncation_rate_1536"] * 100
        sz = 95 + 1.8 * tr
        ax1.scatter(x, y, s=sz, color=col, alpha=0.92, edgecolors="#222222", linewidth=0.9, zorder=4)
        ax1.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, color="#1A1A1A")

    # Add 5-member Fusion Vote star at total ~1676 tokens across 5 members
    total_fusion_tok = (
        diag["vectaix-c1-pro-solo"]["mean_tokens"]
        + diag["vectaix-c1-pro-t06-s1"]["mean_tokens"]
        + diag["vectaix-c1-pro-t06-s2"]["mean_tokens"]
        + diag["vectaix-c1-solo"]["mean_tokens"]
        + diag["vectaix-c1-t06-s1"]["mean_tokens"]
    )
    ax1.scatter(total_fusion_tok, 74.20, s=220, marker="*", color="#0B5394", edgecolors="#111111", linewidth=0.9, zorder=5)
    ax1.annotate(
        f"Vectaix C1 Fusion Vote (5-mem)\n{total_fusion_tok:.0f} total tok -> 74.20%",
        (total_fusion_tok, 74.20),
        xytext=(-138, 13),
        textcoords="offset points",
        fontsize=8.2,
        fontweight="bold",
        color="#0B5394",
    )
    ax1.axvline(1536, color="#C0392B", linestyle="--", linewidth=1.0, alpha=0.65)
    ax1.text(1515, 42, "1,536-tok\nsingle-call cap", rotation=90, va="center", ha="right", fontsize=7.8, color="#C0392B")
    ax1.set_xlim(-60, 1840)
    ax1.set_ylim(8, 86)
    ax1.set_xlabel("Mean Generated Tokens per Question (Single-Call or 5-Member Sum)")
    ax1.set_ylabel("MMLU-Pro Chemistry Accuracy (%)")
    ax1.set_title("A. Concise Thinking Eliminates Budget Truncation Collapse", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.28)

    # Panel B: OOD Gurobi 14.0 MILP 5-Fold OOF Pareto Frontier on MMLU-Pro Chemistry
    xs = [r["actual_cost_c1_equiv"] for r in pareto]
    g_y = [r["gurobi_oof_acc"] * 100 for r in pareto]
    h_y = [r["heuristic_acc"] * 100 for r in pareto]
    r_y = [r["random_acc"] * 100 for r in pareto]

    ax2.plot(xs, g_y, "-o", color="#0B5394", linewidth=2.2, markersize=5.5, label="Gurobi 14.0 MILP Cascade (5-fold OOF)")
    ax2.plot(xs, h_y, "--s", color="#2E8B57", linewidth=1.6, markersize=4.5, alpha=0.85, label="Disagreement + Verifier Heuristic")
    ax2.plot(xs, r_y, ":^", color="#95A5A6", linewidth=1.6, markersize=4.5, label="Random Escalation Baseline")
    ax2.scatter(
        [zml["cost_c1_equiv"]],
        [zml["accuracy"] * 100],
        s=150,
        marker="D",
        color="#D35400",
        edgecolors="#111111",
        linewidth=0.9,
        zorder=6,
        label="Zero-ML Disagreement Exit (5.15x, 73.94%)",
    )
    ax2.annotate(
        "Agreement Exit (-38.7% cost)\n73.94% vs 74.20% full",
        (zml["cost_c1_equiv"], zml["accuracy"] * 100),
        xytext=(10, -28),
        textcoords="offset points",
        fontsize=8.0,
        fontweight="bold",
        color="#B03A00",
    )
    ax2.annotate(
        "C1+Pro Base\n(3.13x, 67.14%)",
        (3.13, 67.14),
        xytext=(8, -4),
        textcoords="offset points",
        fontsize=7.8,
        color="#333333",
    )
    ax2.set_xlim(2.8, 8.75)
    ax2.set_ylim(66.0, 75.5)
    ax2.set_xlabel("Mean Compute Cost (Vectaix C1 4.21B-Equivalent Calls)")
    ax2.set_ylabel("MMLU-Pro Chemistry 5-Fold OOF Accuracy (%)")
    ax2.set_title("B. OOD Generalization of Gurobi MILP & Agreement Cascade", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.28)
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "Mechanistic Analysis: Token-Budget Thinking Efficiency & Cross-Benchmark Cascade Generalization (MMLU-Pro Chemistry)",
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
    )
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig5_ood_gurobi_token_budget.{ext}"
        fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved fig5_ood_gurobi_token_budget.pdf/.png")


def main() -> None:
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    make_fig4(data)
    make_fig5(data)


if __name__ == "__main__":
    main()

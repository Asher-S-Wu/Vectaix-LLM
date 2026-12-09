"""Generate Publication Figures 2–5 (vector PDF + 300-DPI PNG) for Vectaix C1 Technical Report.

All metrics are read directly from:
  - evaluation_sci_suite.json
  - evaluation_gurobi_routing.json
  - verified frozen benchmark results in RESULTS.md

Outputs in paper/figures/:
  - fig2_chembench_mmlupro_baselines.pdf / .png
  - fig3_token_budget_ood_cascade.pdf / .png
  - fig4_pareto_selective_2785.pdf / .png
  - fig5_scaling_and_qtype.pdf / .png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCI_JSON = ROOT / "evaluation_sci_suite.json"
GUROBI_JSON = ROOT / "evaluation_gurobi_routing.json"
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Unified Vectaix Palette
NAVY = "#0B3D91"
ROYAL = "#2B6CB0"
SKY = "#5B9BD5"
TEAL = "#1B7A6E"
MINT = "#4AA392"
AMBER = "#C85A17"
CRIMSON = "#B83A3A"
CORAL = "#D46A6A"
SLATE = "#6C7A89"
SLATE_LIGHT = "#95A5A6"
INK = "#1A202C"
MUTED = "#4A5568"
GRID = "#CBD5E1"

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.6,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#E2E8F0",
        "legend.framealpha": 0.94,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    }
)


def save_both(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


# =============================================================================
# FIGURE 2: Matched inspect-chembench (n=2,785) & External OOD MMLU-Pro (n=1,132)
# =============================================================================
def make_fig2(sci: dict) -> None:
    ea = sci["experiment_a_inspect_chembench_2785"]["models"]
    eb = sci["experiment_b_mmlu_pro_chemistry_1132"]["summary_results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=300)
    fig.subplots_adjust(wspace=0.52, left=0.19, right=0.98, top=0.80, bottom=0.12)

    # Panel A: Matched inspect-chembench (n=2,785, 10 models)
    order_a = [
        ("vectaix-c1-fusion-adjudicator", r"Vectaix C1 Fusion Adj. ($\leq$9B)", NAVY),
        ("vectaix-c1-fusion-vote", r"Vectaix C1 Fusion Vote ($\leq$9B)", ROYAL),
        ("vectaix-c1-fusion-decision-wvote", "Vectaix C1 Decision-WVote", SKY),
        ("vectaix-c1-pro-solo", "Vectaix C1 Pro Solo (8.95B)", TEAL),
        ("vectaix-c1-solo", "Vectaix C1 Solo (4.21B)", MINT),
        ("qwen3.5-4b-nothink", "Qwen3.5-4B (nothink)", SLATE),
        ("qwen3.5-9b-nothink", "Qwen3.5-9B (nothink)", SLATE_LIGHT),
        ("qwen3.5-4b-think", "Qwen3.5-4B (think, 1536 tok)", CRIMSON),
        ("qwen3.5-9b-think", "Qwen3.5-9B (think, 1536 tok)", CORAL),
        ("chemdfm-v1.5-8b", "ChemDFM-v1.5-8B", AMBER),
    ]
    y_a = np.arange(len(order_a))[::-1]
    vals_a = [ea[k]["score"] * 100 for k, _, _ in order_a]
    err_lo_a = [(ea[k]["score"] - ea[k]["ci_95"][0]) * 100 for k, _, _ in order_a]
    err_hi_a = [(ea[k]["ci_95"][1] - ea[k]["score"]) * 100 for k, _, _ in order_a]
    cols_a = [c for _, _, c in order_a]
    labs_a = [l for _, l, _ in order_a]

    ax1.barh(y_a, vals_a, height=0.68, color=cols_a, alpha=0.94, edgecolor="none", zorder=3)
    ax1.errorbar(
        vals_a,
        y_a,
        xerr=[err_lo_a, err_hi_a],
        fmt="none",
        ecolor=INK,
        elinewidth=1.05,
        capsize=2.6,
        zorder=4,
    )
    for yi, v, hi in zip(y_a, vals_a, err_hi_a):
        ax1.text(
            v + hi + 0.9,
            yi,
            f"{v:.2f}%",
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if v >= 54.5 else "normal",
            color=INK,
        )
    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labs_a, fontsize=8.8)
    ax1.set_xlim(0, 76.0)
    ax1.set_xlabel("Official Accuracy (%) with 95% Bootstrap CI")
    ax1.set_title(r"A. Matched inspect-chembench ($n = 2{,}785$)", pad=10, color=INK)
    ax1.grid(axis="x", linestyle="--", color=GRID, alpha=0.65, zorder=0)
    ref_a = ea["qwen3.5-9b-nothink"]["score"] * 100
    ax1.axvline(ref_a, color=SLATE, linestyle=":", linewidth=1.2, alpha=0.85, zorder=2)
    ax1.text(
        29.2,
        0.85,
        "Exact two-sided McNemar tests:\n"
        r"$\bullet$ Fusion Adj. vs 9B (nothink): $\mathbf{+10.88\ pp}$ ($p = 1.79\times 10^{-28}$)" + "\n"
        r"$\bullet$ Pro Solo vs 9B (nothink): $\mathbf{+7.32\ pp}$ ($p = 2.84\times 10^{-14}$)" + "\n"
        r"$\bullet$ Fusion Adj. vs Pro Solo: $\mathbf{+3.55\ pp}$ ($p = 3.47\times 10^{-5}$)",
        fontsize=7.2,
        color=INK,
        va="center",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F4F8FC", edgecolor=NAVY, linewidth=0.9),
        zorder=5,
    )

    # Panel B: External OOD MMLU-Pro Chemistry (n=1,132, 10 models)
    order_b = [
        ("vectaix-c1-fusion-vote", "Vectaix C1 Fusion Vote (5-mem)", NAVY),
        ("vectaix-c1-fusion-decision-wvote", "Vectaix C1 Decision-WVote", ROYAL),
        ("vectaix-c1-fusion-decision-bon", "Vectaix C1 Decision-BoN", SKY),
        ("vectaix-c1-pro-solo", "Vectaix C1 Pro Solo (8.95B)", TEAL),
        ("qwen3.5-4b-nothink", "Qwen3.5-4B (nothink)", SLATE),
        ("qwen3.5-9b-nothink", "Qwen3.5-9B (nothink)", SLATE_LIGHT),
        ("vectaix-c1-solo", "Vectaix C1 Solo (4.21B)", MINT),
        ("qwen3.5-4b-think", "Qwen3.5-4B (think, 1536 tok)", CRIMSON),
        ("chemdfm-v1.5-8b", "ChemDFM-v1.5-8B", AMBER),
        ("qwen3.5-9b-think", "Qwen3.5-9B (think, 1536 tok)", CORAL),
    ]
    y_b = np.arange(len(order_b))[::-1]
    vals_b = [eb[k]["accuracy"] * 100 for k, _, _ in order_b]
    err_lo_b = [(eb[k]["accuracy"] - eb[k]["ci_95"][0]) * 100 for k, _, _ in order_b]
    err_hi_b = [(eb[k]["ci_95"][1] - eb[k]["accuracy"]) * 100 for k, _, _ in order_b]
    cols_b = [c for _, _, c in order_b]
    labs_b = [l for _, l, _ in order_b]

    ax2.barh(y_b, vals_b, height=0.68, color=cols_b, alpha=0.94, edgecolor="none", zorder=3)
    ax2.errorbar(
        vals_b,
        y_b,
        xerr=[err_lo_b, err_hi_b],
        fmt="none",
        ecolor=INK,
        elinewidth=1.05,
        capsize=2.6,
        zorder=4,
    )
    for yi, v, hi in zip(y_b, vals_b, err_hi_b):
        ax2.text(
            v + hi + 1.1,
            yi,
            f"{v:.2f}%",
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if v >= 69.5 else "normal",
            color=INK,
        )
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labs_b, fontsize=8.8)
    ax2.set_xlim(0, 95.5)
    ax2.set_xlabel("10-Option MCQ Accuracy (%) with 95% Bootstrap CI")
    ax2.set_title(r"B. External OOD MMLU-Pro Chemistry ($n = 1{,}132$)", pad=10, color=INK)
    ax2.grid(axis="x", linestyle="--", color=GRID, alpha=0.65, zorder=0)
    ref_b = eb["qwen3.5-9b-nothink"]["accuracy"] * 100
    ax2.axvline(ref_b, color=SLATE, linestyle=":", linewidth=1.2, alpha=0.85, zorder=2)
    ax2.text(
        34.0,
        0.95,
        "Exact two-sided McNemar tests:\n"
        r"$\bullet$ Fusion Vote vs 9B (nothink): $\mathbf{+8.30\ pp}$ ($p = 6.00\times 10^{-10}$)" + "\n"
        r"$\bullet$ Fusion Vote vs Pro Solo: $\mathbf{+7.07\ pp}$ ($p = 1.66\times 10^{-13}$)" + "\n"
        r"$\bullet$ 5-Member Panel Oracle ceiling: $\mathbf{87.72\%}$ ($993/1{,}132$)",
        fontsize=7.2,
        color=INK,
        va="center",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F4F8FC", edgecolor=NAVY, linewidth=0.9),
        zorder=5,
    )

    # Shared compact legend under suptitle
    legend_handles = [
        Patch(facecolor=NAVY, label="Vectaix C1 Fusion (5-mem)"),
        Patch(facecolor=TEAL, label="Vectaix C1 Specialized Solo"),
        Patch(facecolor=SLATE, label="Qwen3.5 Base (nothink)"),
        Patch(facecolor=CRIMSON, label="Qwen3.5 Base (think, truncated)"),
        Patch(facecolor=AMBER, label="ChemDFM-v1.5-8B"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.915),
        ncol=5,
        fontsize=8.3,
        frameon=True,
        handlelength=1.2,
        columnspacing=1.2,
    )
    fig.suptitle(
        r"Head-to-Head Evaluation of Vectaix C1 Family vs. Matched $\leq$10B Baselines (1,536-Token Budget)",
        fontsize=12.6,
        fontweight="bold",
        color=INK,
        y=0.975,
    )
    save_both(fig, "fig2_chembench_mmlupro_baselines")


# =============================================================================
# FIGURE 3: Token-Budget Collapse & OOD Gurobi MILP Cascade (MMLU-Pro Chemistry)
# =============================================================================
def make_fig3(sci: dict) -> None:
    eb = sci["experiment_b_mmlu_pro_chemistry_1132"]
    diag = eb["token_budget_collapse_diagnostics"]
    pareto = eb["ood_gurobi_milp_pareto_5fold_oof"]
    zml = eb["ood_zero_ml_disagreement_cascade"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)
    fig.subplots_adjust(wspace=0.25, left=0.065, right=0.98, top=0.84, bottom=0.14)

    # ---- Panel A: Mean Generated Tokens vs Accuracy & Truncation Rate ----
    # Shaded truncation collapse danger zone near 1,536 cap
    ax1.axvspan(1460, 1590, color="#FEE2E2", alpha=0.45, zorder=0)
    ax1.axvline(1536, color=CRIMSON, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2)
    ax1.text(
        1512,
        43.0,
        "1,536-tok single-call cap",
        rotation=90,
        va="center",
        ha="right",
        fontsize=8.0,
        fontweight="bold",
        color=CRIMSON,
    )

    pts = [
        ("chemdfm-v1.5-8b", "ChemDFM-v1.5-8B\n(no CoT, 16 tok)", AMBER, (130, 26.5), "left"),
        ("vectaix-c1-solo", "Vectaix C1 (4.21B)\n324 tok, 0.1% trunc", MINT, (240, 52.0), "center"),
        ("vectaix-c1-pro-solo", "Vectaix C1 Pro (8.95B)\n352 tok, 0.4% trunc", TEAL, (355, 76.5), "center"),
        ("qwen3.5-4b-nothink", "Qwen3.5-4B nothink\n1,125 tok, 34.2% trunc", SLATE, (845, 75.5), "center"),
        ("qwen3.5-9b-nothink", "Qwen3.5-9B nothink\n1,151 tok, 36.4% trunc", SLATE_LIGHT, (1010, 52.0), "center"),
        ("qwen3.5-4b-think", "Qwen3.5-4B think\n1,526 tok, 96.8% trunc", CRIMSON, (1185, 29.0), "center"),
        ("qwen3.5-9b-think", "Qwen3.5-9B think\n1,531 tok, 98.4% trunc", CORAL, (1185, 13.0), "center"),
    ]
    for key, lbl, col, (tx, ty), ha in pts:
        x = diag[key]["mean_tokens"]
        y = diag[key]["accuracy"] * 100
        tr = diag[key]["truncation_rate_1536"] * 100
        sz = 85 + 2.2 * tr
        ax1.scatter(x, y, s=sz, color=col, alpha=0.92, edgecolors=INK, linewidth=0.95, zorder=4)
        ax1.annotate(
            lbl,
            xy=(x, y),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=7.8,
            color=INK,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.85, shrinkA=2, shrinkB=6),
            zorder=5,
        )

    # 5-Member Fusion Vote star at exact sum of 5 members
    total_fusion_tok = (
        diag["vectaix-c1-pro-solo"]["mean_tokens"]
        + diag["vectaix-c1-pro-t06-s1"]["mean_tokens"]
        + diag["vectaix-c1-pro-t06-s2"]["mean_tokens"]
        + diag["vectaix-c1-solo"]["mean_tokens"]
        + diag["vectaix-c1-t06-s1"]["mean_tokens"]
    )
    ratio_vs_9b = total_fusion_tok / diag["qwen3.5-9b-nothink"]["mean_tokens"]
    ax1.scatter(
        total_fusion_tok,
        74.20,
        s=260,
        marker="*",
        color=NAVY,
        edgecolors=INK,
        linewidth=0.9,
        zorder=6,
    )
    ax1.annotate(
        f"Vectaix C1 Fusion Vote (5-mem)\n{total_fusion_tok:.0f} total tok ({ratio_vs_9b:.2f}× 9B nothink) → 74.20%",
        xy=(total_fusion_tok, 74.20),
        xytext=(1060, 86.2),
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EFF6FF", edgecolor=NAVY, linewidth=0.9),
        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, shrinkA=2, shrinkB=7),
        zorder=7,
    )

    # Subtle bubble-size legend note cleanly in open top-left area
    ax1.text(
        10,
        88.2,
        "Marker area scales with 1,536-tok\ntruncation rate (0.1% – 98.4%)",
        fontsize=7.3,
        style="italic",
        color=MUTED,
        va="top",
        ha="left",
    )

    ax1.set_xlim(-60, 1860)
    ax1.set_ylim(7, 92)
    ax1.set_xlabel("Mean Generated Tokens per Question (Single-Call or 5-Member Sum)")
    ax1.set_ylabel("MMLU-Pro Chemistry Accuracy (%)")
    ax1.set_title("A. Concise Chemistry Thinking Eliminates Truncation Collapse", pad=10, color=INK)
    ax1.grid(True, linestyle="--", color=GRID, alpha=0.55, zorder=0)

    # ---- Panel B: OOD Gurobi 14.0 MILP 5-Fold OOF Pareto Frontier ----
    xs = [r["actual_cost_c1_equiv"] for r in pareto]
    g_y = [r["gurobi_oof_acc"] * 100 for r in pareto]
    h_y = [r["heuristic_acc"] * 100 for r in pareto]
    r_y = [r["random_acc"] * 100 for r in pareto]

    ax2.plot(
        xs,
        g_y,
        "-o",
        color=NAVY,
        linewidth=2.2,
        markersize=5.6,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.6,
        label="Gurobi 14.0 MILP Cascade (5-fold OOF)",
        zorder=4,
    )
    ax2.plot(
        xs,
        h_y,
        "--s",
        color=TEAL,
        linewidth=1.65,
        markersize=4.8,
        alpha=0.9,
        label="Disagreement + Verifier Heuristic",
        zorder=3,
    )
    ax2.plot(
        xs,
        r_y,
        ":^",
        color=SLATE_LIGHT,
        linewidth=1.65,
        markersize=4.8,
        label="Random Escalation Baseline",
        zorder=2,
    )
    ax2.scatter(
        [zml["cost_c1_equiv"]],
        [zml["accuracy"] * 100],
        s=125,
        marker="D",
        color=AMBER,
        edgecolors=INK,
        linewidth=0.95,
        zorder=6,
        label=f"Zero-ML Agreement Exit ({zml['cost_c1_equiv']:.2f}×, {zml['accuracy']*100:.2f}%)",
    )
    ax2.annotate(
        f"Zero-ML Agreement Exit\n−{zml['cost_saving_vs_full_pct']:.1f}% cost ({zml['cost_c1_equiv']:.2f}×)\n{zml['accuracy']*100:.2f}% vs 74.20% full",
        xy=(zml["cost_c1_equiv"], zml["accuracy"] * 100),
        xytext=(5.05, 72.10),
        fontsize=7.6,
        fontweight="bold",
        color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF7ED", edgecolor=AMBER, linewidth=0.9),
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.2, shrinkB=6),
        zorder=7,
    )
    ax2.annotate(
        "C1+Pro Stage-1\n(3.13×, 67.14%)",
        xy=(3.13, 67.14),
        xytext=(3.28, 66.25),
        fontsize=7.7,
        color=INK,
        arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.85, shrinkB=5),
        zorder=5,
    )
    ax2.annotate(
        "Full 5-Member Vote\n(8.39×, 74.20%)",
        xy=(8.39, 74.20),
        xytext=(7.05, 74.72),
        fontsize=7.7,
        fontweight="bold",
        color=NAVY,
        arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.9, shrinkB=5),
        zorder=5,
    )

    ax2.set_xlim(2.85, 8.75)
    ax2.set_ylim(65.8, 75.5)
    ax2.set_xlabel("Mean Compute Cost (Vectaix C1 4.21B-Equivalent Calls)")
    ax2.set_ylabel("MMLU-Pro Chemistry 5-Fold OOF Accuracy (%)")
    ax2.set_title("B. OOD Gurobi 14.0 MILP Pareto Frontier & Agreement Exit", pad=10, color=INK)
    ax2.grid(True, linestyle="--", color=GRID, alpha=0.55, zorder=0)
    ax2.legend(loc="lower right", fontsize=7.9, markerscale=0.85)

    fig.suptitle(
        r"Token-Budget Thinking Efficiency & OOD Cascade Generalization on MMLU-Pro Chemistry ($n = 1{,}132$)",
        fontsize=12.4,
        fontweight="bold",
        color=INK,
        y=0.96,
    )
    save_both(fig, "fig3_token_budget_ood_cascade")


# =============================================================================
# FIGURE 4: inspect-chembench Gurobi MILP Pareto (A) + Cross-Benchmark Risk-Coverage (B)
# =============================================================================
def make_fig4(sci: dict, gur: dict) -> None:
    cas = gur["exp_c2_gurobi_cascade"]
    milp = cas["causal_milp_oof"]
    heur = cas["heuristic_s1_thresh"]
    rand = cas["random_matched_cost"]

    sel_cb = gur["exp_c3_selective_prediction"]
    sel_ood = sci["experiment_b_mmlu_pro_chemistry_1132"]["ood_selective_prediction_1132"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=300)
    fig.subplots_adjust(wspace=0.28, left=0.065, right=0.935, top=0.84, bottom=0.14)

    # ---- Panel A: inspect-chembench (n=2,785) Gurobi MILP 2-Stage Causal Cascade ----
    mx = [r["realized_cost"] for r in milp]
    my = [r["accuracy"] * 100 for r in milp]
    hx = [r["realized_cost"] for r in heur]
    hy = [r["accuracy"] * 100 for r in heur]
    rx = [r["realized_cost"] for r in rand]
    ry = [r["accuracy"] * 100 for r in rand]

    ax1.plot(
        mx,
        my,
        "-o",
        color=NAVY,
        linewidth=2.3,
        markersize=5.6,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.6,
        label="Gurobi 14.0 MILP 2-Stage Cascade (5-fold OOF)",
        zorder=5,
    )
    ax1.plot(
        hx,
        hy,
        "--s",
        color=TEAL,
        linewidth=1.65,
        markersize=4.7,
        alpha=0.9,
        label="Confidence-Threshold Heuristic",
        zorder=4,
    )
    ax1.plot(
        rx,
        ry,
        ":^",
        color=SLATE_LIGHT,
        linewidth=1.65,
        markersize=4.7,
        label="Cost-Matched Random Escalation",
        zorder=3,
    )

    # Static reference endpoints
    ax1.scatter([1.00], [54.54], s=85, marker="o", color=MINT, edgecolors=INK, lw=0.9, zorder=6)
    ax1.scatter([2.13], [55.12], s=95, marker="D", color=AMBER, edgecolors=INK, lw=0.9, zorder=6)
    ax1.scatter([8.88], [58.46], s=95, marker="s", color=ROYAL, edgecolors=INK, lw=0.9, zorder=6)
    ax1.scatter([11.01], [58.67], s=185, marker="*", color=NAVY, edgecolors=INK, lw=0.8, zorder=7)

    # Clean non-overlapping annotations for key operating points
    ax1.annotate(
        "C1 Solo\n(1.00×, 54.54%)",
        xy=(1.00, 54.54),
        xytext=(1.15, 53.75),
        fontsize=7.5,
        color=INK,
        arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.8),
    )
    ax1.annotate(
        "Pro Solo\n(2.13×, 55.12%)",
        xy=(2.13, 55.12),
        xytext=(3.25, 54.15),
        fontsize=7.5,
        fontweight="bold",
        color="#9A3412",
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=0.95, shrinkB=5),
    )
    ax1.annotate(
        "1.97× → 57.52%\n(+2.40 pp over Pro Solo\nat −7.5% lower cost!)",
        xy=(1.974, 57.52),
        xytext=(0.75, 59.10),
        fontsize=7.55,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#EFF6FF", edgecolor=NAVY, lw=0.85),
        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, shrinkB=5),
        zorder=8,
    )
    ax1.annotate(
        "3.82× → 58.35%\n(2.9× faster than full Adj.)",
        xy=(3.82, 58.35),
        xytext=(4.35, 59.35),
        fontsize=7.55,
        fontweight="bold",
        color=NAVY,
        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.0, shrinkB=5),
        zorder=8,
    )
    ax1.annotate(
        "8.65× → 58.67%\n(matches full, −21% cost)",
        xy=(8.649, 58.67),
        xytext=(7.35, 59.65),
        fontsize=7.45,
        color=NAVY,
        arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.9, shrinkB=5),
    )
    ax1.annotate(
        "Full Vote\n(8.88×, 58.46%)",
        xy=(8.88, 58.46),
        xytext=(6.65, 56.55),
        fontsize=7.35,
        color=ROYAL,
        arrowprops=dict(arrowstyle="-", color=ROYAL, lw=0.85, shrinkB=5),
    )
    ax1.annotate(
        "Full Adj.\n(11.01×, 58.67%)",
        xy=(11.01, 58.67),
        xytext=(9.45, 57.15),
        fontsize=7.5,
        fontweight="bold",
        color=INK,
        arrowprops=dict(arrowstyle="-", color="#475569", lw=0.85, shrinkB=6),
    )

    ax1.set_xlim(0.4, 11.65)
    ax1.set_ylim(53.4, 60.45)
    ax1.set_xlabel("Mean Compute Cost (Vectaix C1 4.21B-Equivalent Calls)")
    ax1.set_ylabel("inspect-chembench 5-Fold OOF Accuracy (%)")
    ax1.set_title(r"A. inspect-chembench ($n = 2{,}785$) Gurobi MILP Causal Cascade", pad=10, color=INK)
    ax1.grid(True, linestyle="--", color=GRID, alpha=0.55, zorder=0)
    ax1.legend(loc="lower right", fontsize=7.8)

    # ---- Panel B: Cross-Benchmark Selective Prediction Risk-Coverage Curves ----
    covs_ood = np.array([50, 60, 70, 80, 90, 100])
    keys_ood = ["acc_at_50pct", "acc_at_60pct", "acc_at_70pct", "acc_at_80pct", "acc_at_90pct", "acc_at_100pct"]
    ood_vm = [sel_ood["vote_margin_only"][k] * 100 for k in keys_ood]
    ood_joint = [sel_ood["joint_calibrated_oof"][k] * 100 for k in keys_ood]
    ood_dec = [sel_ood["decision_verifier_only"][k] * 100 for k in keys_ood]

    # inspect-chembench curves restricted to [50%, 100%] coverage for aligned comparison
    cb_joint_pts = [(c * 100, a * 100) for c, a in sel_cb["adjudicator_joint_calibrated_oof"]["curve"] if c >= 0.50 - 1e-9]
    cb_pro_pts = [(c * 100, a * 100) for c, a in sel_cb["pro_solo_decision_score"]["curve"] if c >= 0.50 - 1e-9]

    ax2.plot(
        covs_ood,
        ood_vm,
        "-o",
        color=NAVY,
        linewidth=2.3,
        markersize=5.8,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.6,
        label="OOD MMLU-Pro: Vote Margin (AURC 0.0874)",
        zorder=6,
    )
    ax2.plot(
        covs_ood,
        ood_joint,
        "-.d",
        color=ROYAL,
        linewidth=1.55,
        markersize=4.6,
        alpha=0.9,
        label="OOD MMLU-Pro: Joint Calibrated OOF (AURC 0.0955)",
        zorder=5,
    )
    ax2.plot(
        covs_ood,
        ood_dec,
        ":s",
        color=SKY,
        linewidth=1.5,
        markersize=4.5,
        label="OOD MMLU-Pro: Decision Only (AURC 0.1487)",
        zorder=4,
    )
    ax2.plot(
        [p[0] for p in cb_joint_pts],
        [p[1] for p in cb_joint_pts],
        "-^",
        color=TEAL,
        linewidth=2.2,
        markersize=5.4,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.5,
        label="ChemBench: Adj. Joint Calibrated (AURC 0.2313)",
        zorder=5,
    )
    ax2.plot(
        [p[0] for p in cb_pro_pts],
        [p[1] for p in cb_pro_pts],
        "--v",
        color=AMBER,
        linewidth=1.65,
        markersize=4.8,
        alpha=0.9,
        label="ChemBench: Pro-Solo + Decision (AURC 0.2790)",
        zorder=4,
    )

    # Highlight 50% coverage callouts cleanly
    ax2.annotate(
        "OOD MMLU-Pro: 94.88% @50%\n(AURC: 0.2580 → 0.0874)",
        xy=(50, 94.88),
        xytext=(58.5, 96.2),
        fontsize=7.6,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor=NAVY, lw=0.85),
        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, shrinkB=5),
        zorder=8,
    )
    ax2.annotate(
        "ChemBench: 76.58% @50%\n(AURC: 0.2790 → 0.2313)",
        xy=(50, 76.58),
        xytext=(53.5, 67.5),
        fontsize=7.5,
        fontweight="bold",
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDFA", edgecolor=TEAL, lw=0.85),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.1, shrinkB=5),
        zorder=8,
    )

    ax2.set_xlim(47.5, 102.5)
    ax2.set_ylim(43.5, 101.5)
    ax2.set_xlabel("Coverage (% of Questions Answered; Remainder Abstained)")
    ax2.set_ylabel("Selective Accuracy (%) ↑")
    ax2.set_title("B. Cross-Benchmark Selective Prediction (Risk–Coverage)", pad=10, color=INK)
    ax2.grid(True, linestyle="--", color=GRID, alpha=0.55, zorder=0)

    # Right twin axis showing Selective Risk = 100 - Accuracy
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color("#64748B")
    ax2_r.set_ylim(100.0 - 43.5, 100.0 - 101.5)  # aligned inverted risk ticks
    ax2_r.set_ylabel("Selective Error Risk (%) ↓", color=MUTED, fontsize=9.2)
    ax2_r.tick_params(axis="y", colors=MUTED)

    ax2.legend(loc="lower left", fontsize=7.25, framealpha=0.96)

    fig.suptitle(
        "Budget-Constrained Gurobi MILP Routing & Cross-Benchmark Selective Risk Control",
        fontsize=12.4,
        fontweight="bold",
        color=INK,
        y=0.96,
    )
    save_both(fig, "fig4_pareto_selective_2785")


# =============================================================================
# FIGURE 5: Question-Type Breakthrough (A) & Cross-Scale / Paradigm Comparison (B)
# =============================================================================
def make_fig5(gur: dict) -> None:
    qt = gur["exp_c4_question_types"]
    mcq = qt["multi_mcq"]
    num = qt["open_numeric"]

    fig = plt.figure(figsize=(14.6, 6.0), dpi=300)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.15], wspace=0.24, left=0.055, right=0.985, top=0.84, bottom=0.13)
    ax1 = fig.add_subplot(outer[0])
    inner_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.55, 1.0], hspace=0.36)
    ax2_top = fig.add_subplot(inner_b[0])
    ax2_bot = fig.add_subplot(inner_b[1])

    # ---- Panel A: Question-Type Stratified Breakthrough (inspect-chembench) ----
    methods = [
        ("c1_solo", "C1 Solo (4.21B)", MINT),
        ("pro_solo", "Pro Solo (8.95B)", TEAL),
        ("dec_bon", "Decision-BoN", SKY),
        ("dec_wvote", "Decision-WVote", ROYAL),
        ("vote", "Fusion Vote", "#1D4ED8"),
        ("adjudicator", "Fusion Adjudicator", NAVY),
    ]
    n_m = len(methods)
    x_groups = np.array([0.0, 1.0])
    bar_w = 0.125
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    for idx, (k, lbl, col) in enumerate(methods):
        vals = [mcq[k] * 100, num[k] * 100]
        bars = ax1.bar(
            x_groups + offsets[idx],
            vals,
            width=bar_w * 0.90,
            color=col,
            alpha=0.94,
            edgecolor="none",
            label=lbl,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.65,
                f"{v + 1e-6:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold" if k in ("pro_solo", "dec_bon", "adjudicator") else "normal",
                color=INK,
            )

    # Oracle ceiling lines over each group
    ax1.hlines(mcq["oracle_all"] * 100, -0.40, 0.40, colors=AMBER, linestyles="--", linewidth=1.3, zorder=4)
    ax1.text(0.0, mcq["oracle_all"] * 100 + 0.7, f"7-Recipe Oracle: {mcq['oracle_all']*100 + 1e-6:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=AMBER)

    ax1.hlines(num["oracle_all"] * 100, 0.60, 1.40, colors=AMBER, linestyles="--", linewidth=1.3, zorder=4)
    ax1.text(1.0, num["oracle_all"] * 100 + 0.7, f"7-Recipe Oracle: {num['oracle_all']*100 + 1e-6:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=AMBER)

    # Significance bracket on Open-Numeric: Pro Solo -> Fusion Adjudicator (+13.99 pp, p=2.04e-6)
    x_pro_num = 1.0 + offsets[1]
    x_adj_num = 1.0 + offsets[5]
    y_br = 72.3
    ax1.plot([x_pro_num, x_pro_num, x_adj_num, x_adj_num], [58.5, y_br, y_br, 71.5], color=NAVY, lw=1.25, zorder=5)
    ax1.text(
        (x_pro_num + x_adj_num) / 2.0,
        y_br + 0.6,
        r"$\mathbf{+13.99\ pp}$ ($p = 2.04\times 10^{-6}$)",
        ha="center",
        va="bottom",
        fontsize=7.9,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor=NAVY, lw=0.8),
        zorder=6,
    )

    # Significance note on MCQ: Pro Solo -> Fusion Adjudicator (+2.56 pp, p=4.59e-3)
    x_pro_mcq = 0.0 + offsets[1]
    x_adj_mcq = 0.0 + offsets[5]
    y_br_m = 63.0
    ax1.plot([x_pro_mcq, x_pro_mcq, x_adj_mcq, x_adj_mcq], [58.2, y_br_m, y_br_m, 60.4], color=ROYAL, lw=1.1, zorder=5)
    ax1.text(
        (x_pro_mcq + x_adj_mcq) / 2.0,
        y_br_m + 0.6,
        r"$+2.56\ \mathrm{pp}$ ($p = 4.59\times 10^{-3}$)",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color=ROYAL,
    )

    ax1.set_xticks(x_groups)
    ax1.set_xticklabels(
        [
            "Multi-Choice MCQ\n(n = 2,542, 91.3%)",
            "Open-Numeric Calculation\n(n = 243, 8.7%)",
        ],
        fontsize=9.1,
        fontweight="bold",
    )
    ax1.set_ylim(45, 89.5)
    ax1.set_ylabel("inspect-chembench Accuracy (%)")
    ax1.set_title("A. Question-Type Stratified Fusion Breakthrough", pad=10, color=INK)
    ax1.grid(axis="y", linestyle="--", color=GRID, alpha=0.55, zorder=0)
    ax1.legend(loc="upper center", ncol=3, fontsize=7.35, framealpha=0.96, columnspacing=1.0, handlelength=1.2)

    # ---- Panel B (Top): Cross-Scale Reasoning Accuracy Benchmarks (4 Models) ----
    # Verified final numbers from RESULTS.md (Section 零-A & 四-C & 五)
    models_b = [
        "C1 Exp\n(1.01B Scratch)",
        "C1 Lite\n(0.75B)",
        "Vectaix C1\n(4.21B)",
        "C1 Pro\n(8.95B)",
    ]
    x_b = np.arange(len(models_b))
    metrics_acc = [
        ("quant_130 (Strict)", [0.0, 90.0, 98.5, 98.5], NAVY),
        ("C-Eval Chem CoT (/63)", [19.0, 54.0, 82.5, 87.3], TEAL),
        ("MMLU College CoT (/100)", [15.0, 46.0, 70.0, 66.0], ROYAL),
        ("ChemBench Analytical (/78)", [2.6, 5.1, 21.8, 30.8], AMBER),
    ]
    bw = 0.19
    offs_b = (np.arange(len(metrics_acc)) - 1.5) * bw
    for i, (mlbl, vals, col) in enumerate(metrics_acc):
        bars = ax2_top.bar(
            x_b + offs_b[i],
            vals,
            width=bw * 0.88,
            color=col,
            alpha=0.94,
            label=mlbl,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax2_top.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.4,
                f"{v:.1f}" if v > 0 else "0.0",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold" if (i == 3 and v > 20) or v >= 85 else "normal",
                color=INK,
            )

    # Paradigm divider between Exp (From-Scratch) and Qwen3.5-Specialized family
    ax2_top.axvline(0.5, color="#64748B", linestyle=":", linewidth=1.25, zorder=2)
    ax2_top.text(0.0, 111.5, "From-Scratch\nControl", ha="center", va="center", fontsize=7.3, style="italic", color=MUTED)
    ax2_top.text(2.0, 112.0, "Four-Stage Chemistry Specialization Scaling (0.75B → 8.95B)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=NAVY)

    ax2_top.set_xticks(x_b)
    ax2_top.set_xticklabels(models_b, fontsize=8.4, fontweight="bold")
    ax2_top.set_ylim(0, 140)
    ax2_top.set_yticks([0, 20, 40, 60, 80, 100])
    ax2_top.set_ylabel("Accuracy (%) ↑")
    ax2_top.set_title("B. Cross-Scale Specialization & Paradigm Comparison", pad=10, color=INK)
    ax2_top.grid(axis="y", linestyle="--", color=GRID, alpha=0.55, zorder=0)
    ax2_top.legend(loc="upper center", ncol=2, fontsize=7.25, framealpha=0.96, columnspacing=1.2, handlelength=1.2)

    # ---- Panel B (Bottom): 531-Passage Chemistry bits/byte ↓ (CPT/Base vs Final) ----
    bpb_cpt = [1.0710, 0.6041, 0.5385, 0.5597]
    bpb_fin = [1.4232, 0.7304, 0.6437, 0.6233]
    bw2 = 0.30
    b1 = ax2_bot.bar(x_b - bw2 / 2, bpb_cpt, width=bw2 * 0.90, color=TEAL, alpha=0.92, label="Stage 1 CPT / Base", zorder=3)
    b2 = ax2_bot.bar(x_b + bw2 / 2, bpb_fin, width=bw2 * 0.90, color=NAVY, alpha=0.92, label="Final (+SFT +GRPO)", zorder=3)

    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2_bot.text(
                b.get_x() + b.get_width() / 2.0,
                v - 0.065,
                f"{v:.3f}",
                ha="center",
                va="top",
                fontsize=7.2,
                fontweight="bold",
                color="#FFFFFF",
                zorder=5,
            )

    ax2_bot.axvline(0.5, color="#64748B", linestyle=":", linewidth=1.25, zorder=2)
    ax2_bot.axhline(0.7763, color=SLATE, linestyle="--", linewidth=1.1, zorder=2)
    ax2_bot.text(3.46, 0.805, "Qwen3.5-9B Ref (0.776)", ha="right", va="bottom", fontsize=7.1, color=SLATE, zorder=5)
    ax2_bot.axhline(1.1818, color=CRIMSON, linestyle=":", linewidth=1.1, zorder=2)
    ax2_bot.text(3.46, 1.21, "ChemDFM-v1.5-8B (1.182)", ha="right", va="bottom", fontsize=7.1, color=CRIMSON, zorder=5)

    ax2_bot.set_xticks(x_b)
    ax2_bot.set_xticklabels(models_b, fontsize=8.4, fontweight="bold")
    ax2_bot.set_ylim(0.0, 1.72)
    ax2_bot.set_ylabel("531-Text bits/byte ↓")
    ax2_bot.grid(axis="y", linestyle="--", color=GRID, alpha=0.55, zorder=0)
    ax2_bot.legend(loc="upper right", fontsize=7.2, ncol=2, framealpha=0.95)

    fig.suptitle(
        "Question-Type Fusion Stratification & Cross-Scale Chemistry Specialization Scaling",
        fontsize=12.4,
        fontweight="bold",
        color=INK,
        y=0.96,
    )
    save_both(fig, "fig5_scaling_and_qtype")


def main() -> None:
    sci = json.loads(SCI_JSON.read_text(encoding="utf-8"))
    gur = json.loads(GUROBI_JSON.read_text(encoding="utf-8"))
    make_fig2(sci)
    make_fig3(sci)
    make_fig4(sci, gur)
    make_fig5(gur)


if __name__ == "__main__":
    main()

"""Generate publication-grade Figure 6 (PDF + 300-DPI PNG) for Vectaix C1 Ultra.

Outputs:
  - CHM/paper/figures/fig6_ultra_multimodal_frontier.pdf / .png
  - CHM/figures/fig6_ultra_multimodal_frontier.pdf / .png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_JSON = ROOT / "evaluation_ultra_summary.json"
TIER4_JSON = ROOT / "evaluation_ultra_4tier.json"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
REPO_FIG_DIR = ROOT / "figures"
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
REPO_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def main() -> None:
    summ = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    t4 = json.loads(TIER4_JSON.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0), dpi=300)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.935, bottom=0.075, wspace=0.25, hspace=0.35)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel A: Mechanistic Ablation & Fusion Progression
    # =========================================================================
    stages = [
        "v1 String\n<think>",
        "v2 Native\nreasoning",
        "Stock\nQwen4-35B",
        "C1 Ultra\nSolo",
        "C1 Ultra\nSF Fusion",
        "Cross-Scale\nSF Fusion",
    ]
    mp = summ["mmlu_pro_chemistry_1132"]
    cv = summ["chemvision_120"]

    mp_vals = [
        mp["ablation_v1_string_think"]["accuracy"] * 100,
        mp["ablation_v2_native_reasoning_unmerged"]["accuracy"] * 100,
        mp["stock_qwen4_35b_a3b"]["accuracy"] * 100,
        mp["vectaix_c1_ultra_solo"]["accuracy"] * 100,
        mp["vectaix_c1_ultra_sf_vote"]["accuracy"] * 100,
        mp["vectaix_c1_cross_scale_sf_fusion"]["accuracy"] * 100,
    ]
    cv_vals = [
        cv["ablation_v1_string_think"]["accuracy"] * 100,
        cv["ablation_v2_native_reasoning_unmerged"]["accuracy"] * 100,
        cv["stock_qwen4_35b_a3b"]["accuracy"] * 100,
        cv["vectaix_c1_ultra_solo"]["accuracy"] * 100,
        cv["vectaix_c1_ultra_sf_adjudicator"]["accuracy"] * 100,
    ]

    x = np.arange(len(stages))
    w = 0.36
    bars_mp = ax_a.bar(x - w / 2, mp_vals, width=w, color="#0B5394", alpha=0.92, label="MMLU-Pro Chemistry (n=1,132)")
    bars_cv = ax_a.bar(x[:5] + w / 2, cv_vals, width=w, color="#2E8B57", alpha=0.90, label="ChemVision-120 (6-panel visual)")

    for b, v in zip(bars_mp, mp_vals):
        ax_a.text(b.get_x() + b.get_width() / 2, v + 0.55, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0B5394")
    for b, v in zip(bars_cv, cv_vals):
        ax_a.text(b.get_x() + b.get_width() / 2, v + 0.55, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1E6B40")

    ax_a.axhline(mp_vals[2], color="#7F8C8D", linestyle=":", linewidth=1.0, alpha=0.85)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(stages, fontsize=8.0)
    ax_a.set_ylim(68, 108.5)
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.set_title("A. Native Reasoning, WiSE-FT, and Fusion Progression", pad=9)
    ax_a.grid(axis="y", linestyle="--", alpha=0.28)
    ax_a.legend(loc="upper center", ncol=2, fontsize=8.0, bbox_to_anchor=(0.5, 1.00))
    # Clean white space above v1 and v2 bars (y=88.5..101.5)
    ax_a.text(
        0.015,
        0.60,
        "v1->v2 native reasoning: +11.05 pp\n"
        "WiSE-FT (0.35 / 0.0): +11.66 pp Vis\n"
        "Cross-Scale SF vs Stock: +2.38 pp\n"
        "(McNemar p = 3.55e-4)",
        transform=ax_a.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F8FB", edgecolor="#1E78B4", linewidth=0.8),
    )

    # =========================================================================
    # Panel B: Gurobi 14.0.0 Heterogeneous LoRA Rank Allocation (42 Groups)
    # =========================================================================
    lora = summ["gurobi_training_optimization"]["heterogeneous_lora_knapsack"]
    g_ranks = lora["group_ranks"]
    g_sens = lora["group_sensitivities"]

    order_b = ["vision_top", "vision_merger"] + [f"lang_L{i:02d}" for i in range(40)]
    sens_vals = [g_sens[g] for g in order_b]
    rank_vals = [g_ranks[g] for g in order_b]
    rank_colors = {64: "#0B5394", 32: "#3B8CC4", 16: "#5BB381", 8: "#95A5A6"}
    cols_b = [rank_colors[r] for r in rank_vals]

    xb = np.arange(len(order_b))
    ax_b.bar(xb, sens_vals, width=0.76, color=cols_b, alpha=0.92, edgecolor="none")
    ax_b.axvline(1.5, color="#444444", linestyle="--", linewidth=0.9, alpha=0.75)

    # Non-overlapping arrow annotations for vision_top (r=8) and vision_merger (r=64)
    ax_b.annotate(
        "vis_merger (r=64)",
        xy=(1.0, sens_vals[1]),
        xytext=(3.2, 1.80),
        fontsize=7.3,
        fontweight="bold",
        color="#0B5394",
        arrowprops=dict(arrowstyle="->", color="#0B5394", lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )
    ax_b.annotate(
        "vis_top (r=8)",
        xy=(0.0, sens_vals[0]),
        xytext=(2.6, 1.50),
        fontsize=7.3,
        fontweight="bold",
        color="#566573",
        arrowprops=dict(arrowstyle="->", color="#566573", lw=0.9, connectionstyle="arc3,rad=-0.10"),
    )
    for idx_lbl, lbl_txt in [
        (13, "L11"),
        (17, "L15"),
        (21, "L19\n(peak)"),
        (25, "L23"),
        (41, "L39"),
    ]:
        ax_b.text(idx_lbl, sens_vals[idx_lbl] + 0.06, lbl_txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#222222")

    tick_pos = [0.5, 4, 10, 18, 26, 34, 41]
    tick_lbl = ["Vis", "L02", "L08", "L16", "L24", "L32", "L39"]
    ax_b.set_xticks(tick_pos)
    ax_b.set_xticklabels(tick_lbl, fontsize=8.0)
    ax_b.set_xlim(-1.0, 42.3)
    ax_b.set_ylim(0, 2.82)
    ax_b.set_xlabel("Qwen4-35B-A3B Module Group (Vision | 40 Hybrid DeltaNet-Attention MoE Layers)")
    ax_b.set_ylabel("Gradient Sensitivity Score")
    ax_b.set_title("B. Gurobi 14.0 MILP Heterogeneous LoRA Allocation (99.93% Budget)", pad=9)
    ax_b.grid(axis="y", linestyle="--", alpha=0.28)

    patches = [
        mpatches.Patch(color="#0B5394", label="r=64 (14 grps)"),
        mpatches.Patch(color="#3B8CC4", label="r=32 (18 grps)"),
        mpatches.Patch(color="#5BB381", label="r=16 (9 grps)"),
        mpatches.Patch(color="#95A5A6", label="r=8 (1 grp)"),
    ]
    ax_b.legend(handles=patches, loc="upper right", ncol=2, fontsize=7.7)

    # =========================================================================
    # Panel C: ChemVision-120 Six-Panel Breakdown
    # =========================================================================
    panels = [
        ("mol2d", "2D Mol & Chiral\n(n=74)"),
        ("physchem", "PhysChem\nPlots (n=31)"),
        ("rxn2d", "2D Reactions\n(n=6)"),
        ("energy_mo", "Energy & MO\n(n=5)"),
        ("nmr", "1H/13C NMR\n(n=2)"),
        ("spec_ir_ms", "IR / MS Spec\n(n=2)"),
    ]
    stock_p = [cv["stock_qwen4_35b_a3b"]["by_panel"][k]["acc"] * 100 for k, _ in panels]
    solo_p = [cv["vectaix_c1_ultra_solo"]["by_panel"][k]["acc"] * 100 for k, _ in panels]
    sf_p = [cv["vectaix_c1_ultra_sf_adjudicator"]["by_panel"][k]["sf_adjudicator"] * 100 for k, _ in panels]

    xc = np.arange(len(panels))
    wc = 0.25
    b1 = ax_c.bar(xc - wc, stock_p, width=wc, color="#85929E", alpha=0.90, label="Stock Qwen4-35B-A3B (95.00%)")
    b2 = ax_c.bar(xc, solo_p, width=wc, color="#2E8B57", alpha=0.92, label="Vectaix C1 Ultra Solo (95.83%)")
    b3 = ax_c.bar(xc + wc, sf_p, width=wc, color="#0B5394", alpha=0.92, label="Ultra SF Multimodal Adj. (mol2d 95.95%)")

    for bi, vals, col in [(b1, stock_p, "#566573"), (b2, solo_p, "#1E6B40"), (b3, sf_p, "#0B5394")]:
        for idx_p, (bar, v) in enumerate(zip(bi, vals)):
            if idx_p == 0 or v < 99.9:
                ax_c.text(bar.get_x() + bar.get_width() / 2, v + 0.55, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=col)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in panels], fontsize=8.0)
    ax_c.set_ylim(78, 114.5)
    ax_c.set_yticks([80, 85, 90, 95, 100])
    ax_c.set_ylabel("Panel Accuracy (%)")
    ax_c.set_title("C. ChemVision-120 Multimodal Breakdown (120 Unseen Images)", pad=9)
    ax_c.grid(axis="y", linestyle="--", alpha=0.28)
    ax_c.legend(loc="upper left", ncol=1, fontsize=7.5, bbox_to_anchor=(0.005, 0.99))
    ax_c.text(
        0.525,
        0.745,
        "mol2d chiral R/S: 91.9% -> 93.2% -> 96.0%\n"
        "Ultra Solo shorter: 1,971 vs 2,116 tok\n"
        "3-Cand. Panel Oracle: 100.0% (120/120)",
        transform=ax_c.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4FBF6", edgecolor="#2E8B57", linewidth=0.8),
    )

    # =========================================================================
    # Panel D: 4-Tier Cross-Scale Gurobi 14.0 OOF MILP Pareto Frontier
    # =========================================================================
    costs = t4["standalone_mean_active_costs"]
    recs = t4["recipes"]
    pareto = t4["gurobi_4tier_oof_pareto"]

    px = [p["oof_mean_cost"] for p in pareto]
    py = [p["oof_accuracy"] * 100 for p in pareto]
    ax_d.plot(px, py, "-o", color="#0B5394", linewidth=2.2, markersize=5.6, label="Gurobi 14.0 5-Fold OOF 4-Tier Cascade", zorder=4)

    pts = [
        (costs["c1_solo"], recs["c1_solo"]["accuracy"] * 100, "C1 Solo (4.2B)", "#5BB381", "s", (6, -12)),
        (costs["pro_solo"], recs["pro_solo"]["accuracy"] * 100, "Pro Solo (9.0B)", "#2E8B57", "s", (6, -3)),
        (costs["compact_sf_vote"], recs["compact_sf_vote"]["accuracy"] * 100, "Compact 5-Mem SF", "#17A589", "D", (-88, -14)),
        (3.0 * 902.8 / 1000.0, recs["stock_qwen4"]["accuracy"] * 100, "Stock Qwen4-35B", "#7F8C8D", "^", (8, -15)),
        (costs["ultra_solo"], recs["ultra_solo"]["accuracy"] * 100, "Ultra Solo (3B act., 86.57%)", "#D68910", "*", (8, 6)),
        (costs["ultra_sf_vote"], recs["ultra_sf_vote"]["accuracy"] * 100, "Ultra SF Vote (87.63%)", "#C0392B", "P", (-86, 12)),
        (costs["stage1_plus_ultra_sf_vote"], recs["cross_scale_fusion"]["accuracy"] * 100, "Cross-Scale SF (88.25%)", "#6C3483", "*", (-116, 13)),
    ]
    for cx, cy, lbl, col, mk, (dx, dy) in pts:
        ms = 9.5 if mk == "*" else 7.0
        ax_d.scatter([cx], [cy], color=col, marker=mk, s=ms**2, zorder=5, edgecolors="#222222", linewidths=0.5)
        ax_d.annotate(
            lbl,
            xy=(cx, cy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.4,
            fontweight="bold" if col in ("#D68910", "#C0392B", "#6C3483") else "normal",
            color=col,
        )

    # Highlight Gurobi sweet spot (87.81% at 81.6% cost, p=0.0054)
    ax_d.annotate(
        "Gurobi OOF: 87.81%\n(81.6% cost, p=0.0054)",
        xy=(px[5], py[5]),
        xytext=(px[5] - 3.6, py[5] - 7.8),
        fontsize=7.3,
        fontweight="bold",
        color="#0B5394",
        arrowprops=dict(arrowstyle="->", color="#0B5394", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F8FB", edgecolor="#0B5394", linewidth=0.75),
    )

    ax_d.axhline(recs["family_oracle"]["accuracy"] * 100, color="#6C3483", linestyle="--", linewidth=1.0, alpha=0.65)
    ax_d.text(0.9, recs["family_oracle"]["accuracy"] * 100 - 1.5, "Vectaix C1 Family Oracle: 94.08% (1,065/1,132)", fontsize=7.6, color="#6C3483", fontweight="bold")

    ax_d.set_xlim(0.5, 14.4)
    ax_d.set_ylim(62, 96.8)
    ax_d.set_xlabel("Active-Parameter Compute Cost (Active B Params x Tokens / 1,000)")
    ax_d.set_ylabel("MMLU-Pro Chemistry Accuracy (%)")
    ax_d.set_title("D. 4-Tier Cross-Scale Active-FLOP Frontier & Gurobi Cascade", pad=9)
    ax_d.grid(True, linestyle="--", alpha=0.28)
    ax_d.legend(loc="lower right", fontsize=7.8)

    for out_dir in (PAPER_FIG_DIR, REPO_FIG_DIR):
        fig.savefig(out_dir / "fig6_ultra_multimodal_frontier.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig6_ultra_multimodal_frontier.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved polished fig6_ultra_multimodal_frontier.pdf/.png.")


if __name__ == "__main__":
    main()

"""Generate publication-grade Figure 8 (PDF + 300-DPI PNG) for Vectaix C1 Decision Pro (56.8B / 3.0B active).

Outputs:
  - CHM/paper/figures/fig8_decision_pro_scaling_verification.pdf / .png
  - CHM/figures/fig8_decision_pro_scaling_verification.pdf / .png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_JSON = ROOT / "evaluation_decision_pro_summary.json"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
REPO_FIG_DIR = ROOT / "figures"
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
REPO_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def main() -> None:
    d = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    b = d["benchmarks"]
    e1 = b["exp1_heldout_and_showcases"]
    e2 = b["exp2_mmlu_pro_compact_1132"]
    e3 = b["exp3_chembench_compact_2785"]
    e4 = b["exp4_chembench_ultra_2785"]
    zs = d["zero_shot_qwen4_baseline"]
    lora = d["gurobi_training_opt"]["heterogeneous_lora"]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.2), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.935, bottom=0.075, wspace=0.24, hspace=0.36)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel A: Verifier Scaling Ladder & Multimodal Calibration
    # =========================================================================
    models_a = [
        "Qwen4-35B\nZero-Shot",
        "C1 Decision v1\n(0.75B)",
        "C1 Decision\n(4.21B)",
        "C1 Decision Pro\n(56.8B / 3B act.)",
    ]
    acc3_vals = [
        zs["val_v2"]["accuracy_3class"] * 100,
        89.63,
        90.76,
        e1["val_v2_calibrated"]["accuracy_3class"] * 100,
    ]
    auroc_vals = [
        zs["val_v2"]["verifier_auroc"] * 100,
        94.93,
        95.31,
        e1["val_v2_calibrated"]["verifier_auroc"] * 100,
    ]
    mm_auroc_vals = [
        zs["val_mm"]["verifier_auroc"] * 100,
        np.nan,
        np.nan,
        e1["val_mm_calibrated"]["verifier_auroc"] * 100,
    ]

    xa = np.arange(len(models_a))
    wa = 0.27
    b1 = ax_a.bar(xa - wa, acc3_vals, width=wa, color="#1F4E79", alpha=0.93, label="Unseen-Stem val_v2 3-Way Acc (N=1,169)")
    b2 = ax_a.bar(xa, auroc_vals, width=wa, color="#008080", alpha=0.90, label="Unseen-Stem val_v2 Verifier AUROC (%)")
    # Plot Multimodal bars only where supported (Zero-shot Qwen4 & Decision Pro)
    for idx_m in (0, 3):
        ax_a.bar(
            xa[idx_m] + wa,
            mm_auroc_vals[idx_m],
            width=wa,
            color="#D95F02",
            alpha=0.90,
            label="Image-Disjoint 6-Panel Visual AUROC (N=252)" if idx_m == 0 else None,
        )
        ax_a.text(
            xa[idx_m] + wa,
            mm_auroc_vals[idx_m] + 0.6,
            f"{mm_auroc_vals[idx_m]:.2f}%",
            ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#B34700",
        )
    for bar, v in zip(b1, acc3_vals):
        ax_a.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1F4E79")
    for bar, v in zip(b2, auroc_vals):
        ax_a.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#006666")

    ax_a.annotate(
        f"ECE: 0.0251 -> {e1['val_v2_calibrated']['ece']:.4f} (2.9x lower)  |  ABSTAIN F1: 1.0000  |  Bilingual Critique: 6/6",
        xy=(3, 98.5), xytext=(1.55, 104.6),
        ha="center", fontsize=7.6, fontweight="bold", color="#1A365D",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EDF4FB", edgecolor="#2B6CB0", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2B6CB0", lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(models_a, fontsize=8.2)
    ax_a.set_ylim(58, 115)
    ax_a.set_ylabel("Score (%)")
    ax_a.set_title("A. Verifier Scaling Ladder & Native Multimodal Calibration")
    ax_a.grid(axis="y", linestyle="--", alpha=0.3)
    ax_a.legend(loc="upper left", fontsize=7.3, framealpha=0.9, facecolor="white", edgecolor="none")

    # =========================================================================
    # Panel B: Gurobi 14.0.0 Exact Heterogeneous LoRA Rank Allocation (42 groups)
    # =========================================================================
    g_ranks = lora["group_ranks"]
    lang_keys = [f"lang_L{i:02d}" for i in range(40) if f"lang_L{i:02d}" in g_ranks]
    extra_keys = [k for k in ("vision_merger", "vision_top") if k in g_ranks]
    ordered_keys = lang_keys + extra_keys
    ranks = [g_ranks[k] for k in ordered_keys]
    color_map = {8: "#94A3B8", 16: "#3B82F6", 32: "#0D9488", 64: "#B91C1C"}
    bar_colors = [color_map.get(r, "#475569") for r in ranks]

    xb = np.arange(len(ordered_keys))
    ax_b.bar(xb, ranks, color=bar_colors, width=0.78, edgecolor="white", linewidth=0.4)
    ax_b.axvline(len(lang_keys) - 0.5, color="#334155", linestyle="--", linewidth=0.9, alpha=0.8)
    ax_b.text(len(lang_keys) - 0.2, 72.5, "Vision\nMerger/Top", fontsize=7.2, fontweight="bold", color="#334155", ha="left", va="top")

    xtick_pos = list(range(0, 40, 5)) + [40, 41.3]
    xtick_lbl = [f"L{i:02d}" for i in range(0, 40, 5)] + ["VM", "VT"]
    ax_b.set_xticks(xtick_pos)
    ax_b.set_xticklabels(xtick_lbl, fontsize=7.5)
    ax_b.set_xlim(-1.0, 43.8)
    ax_b.set_yticks([0, 8, 16, 32, 64])
    ax_b.set_ylim(0, 77)
    ax_b.set_xlabel("Qwen4-35B-A3B Layer Group (L00–L39 Hybrid Backbone + Vision Merger / Top)")
    ax_b.set_ylabel("Gurobi-Optimal LoRA Rank r")
    rs = lora["rank_stats"]
    ax_b.set_title(
        f"B. Gurobi 14.0.0 MILP Verifier LoRA Knapsack ({rs['used_params']/1e6:.2f}M / {rs['total_param_budget']/1e6:.0f}M, {rs['budget_utilization']*100:.2f}%)"
    )
    ax_b.grid(axis="y", linestyle="--", alpha=0.3)
    patches = [
        mpatches.Patch(color=color_map[r], label=f"r={r} ({rs['rank_histogram'].get(str(r), 0)} groups)")
        for r in (8, 16, 32, 64)
    ]
    ax_b.legend(handles=patches, loc="upper left", ncol=2, fontsize=7.5)

    # =========================================================================
    # Panel C: Downstream Test-Time Reranking & WVote Gains (MMLU-Pro & ChemBench)
    # =========================================================================
    cats_c = [
        "Pro Solo\n(8.95B)",
        "4.21B Dec.\nBoN",
        "4.21B Dec.\nWVote",
        "Unweighted\nVote-5",
        "Dec. Pro\nBoN",
        "Dec. Pro\nWVote",
    ]
    mp_m = e2["methods"]
    cb_m = e3["methods"]
    mp_c = [
        mp_m["pro_solo"]["acc"] * 100,
        mp_m["decision_4b_bon"]["acc"] * 100,
        mp_m["decision_4b_wvote"]["acc"] * 100,
        mp_m["vote5"]["acc"] * 100,
        mp_m["decision_pro_bon"]["acc"] * 100,
        mp_m["decision_pro_wvote"]["acc"] * 100,
    ]
    cb_c = [
        cb_m["pro_solo"]["overall"] * 100,
        cb_m["decision_4b_bon"]["overall"] * 100,
        cb_m["decision_4b_wvote"]["overall"] * 100,
        cb_m["vote5"]["overall"] * 100,
        cb_m["decision_pro_bon"]["overall"] * 100,
        cb_m["decision_pro_wvote"]["overall"] * 100,
    ]

    xc = np.arange(len(cats_c))
    wc = 0.36
    c_mp = ["#64748B", "#93C5FD", "#60A5FA", "#94A3B8", "#1D4ED8", "#0F2C59"]
    c_cb = ["#78716C", "#86EFAC", "#4ADE80", "#A8A29E", "#15803D", "#065F46"]
    bars_m = ax_c.bar(xc - wc / 2, mp_c, width=wc, color=c_mp, edgecolor="white", linewidth=0.5, label="OOD MMLU-Pro Chemistry (N=1,132)")
    bars_cb = ax_c.bar(xc + wc / 2, cb_c, width=wc, color=c_cb, edgecolor="white", linewidth=0.5, label="Official ChemBench 2.0.9 (N=2,785)")

    for bar, v in zip(bars_m, mp_c):
        ax_c.text(bar.get_x() + bar.get_width() / 2, v + 0.55, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#0F2C59")
    for bar, v in zip(bars_cb, cb_c):
        ax_c.text(bar.get_x() + bar.get_width() / 2, v + 0.55, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#065F46")

    ax_c.axhline(60.0, color="#065F46", linestyle=":", linewidth=0.9, alpha=0.65)
    ax_c.annotate(
        "+5.66 pp vs 4.21B\n(p = 6.0e-10)",
        xy=(5 - wc / 2, mp_c[-1] + 2.2), xytext=(3.85, 85.4),
        fontsize=7.4, fontweight="bold", color="#0F2C59",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#1D4ED8", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9),
    )
    ax_c.annotate(
        "60.18% (+3.20 pp vs 4.21B,\np = 2.2e-7; beats Adj 58.67%)",
        xy=(5 + wc / 2, cb_c[-1]), xytext=(2.40, 49.4),
        fontsize=7.2, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#059669", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9),
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats_c, fontsize=8.0)
    ax_c.set_ylim(47, 92)
    ax_c.set_ylabel("Accuracy (%)")
    ax_c.set_title("C. Compact <=9B Panel Reranking: 4.21B Decision vs 56.8B Decision Pro")
    ax_c.grid(axis="y", linestyle="--", alpha=0.3)
    ax_c.legend(
        handles=[
            mpatches.Patch(color="#0F2C59", label="OOD MMLU-Pro Chemistry (N=1,132, cand AUROC 0.7286 -> 0.8656)"),
            mpatches.Patch(color="#065F46", label="Official ChemBench 2.0.9 (N=2,785, cand AUROC 0.6822 -> 0.7602)"),
        ],
        loc="upper left", fontsize=7.3,
    )

    # =========================================================================
    # Panel D: Selective Prediction Risk-Coverage Curves (ChemBench & MMLU-Pro)
    # =========================================================================
    covs = [100, 90, 80, 70, 60, 50]
    cov_keys = [f"{c}%" for c in covs]

    def _accs(sel_dict: dict) -> list[float]:
        return [sel_dict["coverage_curve"][k]["accuracy"] * 100 for k in cov_keys]

    mp_4b_sel = e2["selective_prediction"]["d4b_wvote_joint"]
    mp_dp_sel = e2["selective_prediction"]["dp_wvote_joint"]
    cb_4b_sel = e3["selective_prediction"]["pro_solo_by_4b"]
    cb_dp_pro = e3["selective_prediction"]["pro_solo_by_dp"]
    cb_dp_wv = e3["selective_prediction"]["dp_wvote_joint"]
    cb_u_xs6 = e4["selective_prediction"]["ultra_xs6_dp_joint"]

    ax_d.plot(covs, _accs(mp_dp_sel), "-o", color="#0F2C59", lw=2.2, ms=5.2,
              label=f"MMLU-Pro WVote + Dec. Pro (AURC {mp_dp_sel['aurc']:.4f})")
    ax_d.plot(covs, _accs(mp_4b_sel), "--s", color="#60A5FA", lw=1.6, ms=4.5,
              label=f"MMLU-Pro WVote + 4.21B Dec. (AURC {mp_4b_sel['aurc']:.4f})")
    ax_d.plot(covs, _accs(cb_u_xs6), "-D", color="#7C3AED", lw=2.2, ms=5.0,
              label=f"ChemBench Ultra XS6 + Dec. Pro (AURC {cb_u_xs6['aurc']:.4f})")
    ax_d.plot(covs, _accs(cb_dp_wv), "-^", color="#065F46", lw=2.0, ms=5.0,
              label=f"ChemBench Compact WVote + Dec. Pro (AURC {cb_dp_wv['aurc']:.4f})")
    ax_d.plot(covs, _accs(cb_dp_pro), "-.", color="#10B981", lw=1.7,
              label=f"ChemBench Pro Solo + Dec. Pro (AURC {cb_dp_pro['aurc']:.4f})")
    ax_d.plot(covs, _accs(cb_4b_sel), ":x", color="#9CA3AF", lw=1.6, ms=5.0,
              label=f"ChemBench Pro Solo + 4.21B Dec. (AURC {cb_4b_sel['aurc']:.4f})")

    # Direct endpoint labels at 50% coverage
    ax_d.text(49.2, _accs(mp_dp_sel)[-1] + 0.5, "95.58%", fontsize=7.6, fontweight="bold", color="#0F2C59", ha="left")
    ax_d.text(49.2, _accs(cb_u_xs6)[-1] + 0.4, "83.48%", fontsize=7.6, fontweight="bold", color="#7C3AED", ha="left")
    ax_d.text(49.2, _accs(cb_dp_wv)[-1] + 0.4, "77.66%", fontsize=7.6, fontweight="bold", color="#065F46", ha="left")
    ax_d.text(49.2, _accs(cb_4b_sel)[-1] - 1.4, "66.74%", fontsize=7.3, color="#6B7280", ha="left")

    ax_d.invert_xaxis()
    ax_d.set_xlim(103, 43)
    ax_d.set_ylim(38, 100)
    ax_d.set_xlabel("Coverage (% of Queries Accepted Without Abstention / Escalation)")
    ax_d.set_ylabel("Selective Accuracy (%)")
    ax_d.set_title("D. Selective Prediction Risk–Coverage Curves (1,132 MMLU-Pro & 2,785 ChemBench)")
    ax_d.grid(True, linestyle="--", alpha=0.3)
    ax_d.legend(loc="lower left", fontsize=7.0, framealpha=0.92, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle(
        "Vectaix C1 Decision Pro (Qwen4-35B-A3B, 56.8B / 3.0B Active): Verifier Scaling, Gurobi 14.0 MILP Allocation, Reranking & Selective Risk",
        fontsize=11.6, fontweight="bold", y=0.98,
    )

    for out_dir in (PAPER_FIG_DIR, REPO_FIG_DIR):
        fig.savefig(out_dir / "fig8_decision_pro_scaling_verification.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig8_decision_pro_scaling_verification.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig8_decision_pro_scaling_verification.pdf/.png successfully!")


if __name__ == "__main__":
    main()

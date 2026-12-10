"""Generate launch-grade official ChemBench 2.0.9 global frontier comparison chart (PDF + 300-DPI PNG).

All reference model scores are loaded directly from the live official
`jablonkagroup/ChemBench-Results` (split 2.0.9, N=2,785) parquet.

Outputs:
  - CHM/paper/figures/fig7_chembench_global_comparison.pdf / .png
  - CHM/figures/fig7_chembench_global_comparison.pdf / .png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
PAPER_FIG_DIR = ROOT / "paper" / "figures"
REPO_FIG_DIR = ROOT / "figures"
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
REPO_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def main() -> None:
    api = HfApi()
    fs = sorted(f for f in api.list_repo_files("jablonkagroup/ChemBench-Results", repo_type="dataset") if "2.0.9" in f and f.endswith(".parquet"))
    rows = pq.read_table(hf_hub_download("jablonkagroup/ChemBench-Results", filename=fs[0], repo_type="dataset")).to_pylist()
    by_name = {r["name"]: r for r in rows}

    # Panel A: Selected flagship global & domestic frontier models benchmarked on official ChemBench 2.0.9
    # Ordered from highest to lowest score; all numbers verified verbatim from ChemBench-Results 2.0.9.
    panel_a_spec = [
        ("Vectaix C1 Ultra Cross-Scale Fusion", "Vectaix C1 Ultra Cross-Scale Fusion (Ours)", "ours_top"),
        ("Claude Opus 4.8", "Claude Opus 4.8 (Anthropic)", "closed"),
        ("Kimi K2.5", "Kimi K2.5 (Moonshot, Open)", "open"),
        ("Vectaix C1 Ultra (35B-A3B)", "Vectaix C1 Ultra Solo (Ours, 3B Active)", "ours_solo"),
        ("Claude Opus 4.5", "Claude Opus 4.5 (Anthropic)", "closed"),
        ("DeepSeek V3.2", "DeepSeek-V3.2 (DeepSeek, Open)", "open"),
        ("meta-llama/llama-4-maverick-17b-128e-instruct", "Llama-4-Maverick (Meta)", "open"),
        ("o1-preview", "o1-preview (OpenAI)", "closed"),
        ("gemini-2.5-flash-preview-04-17", "Gemini 2.5 Flash (Google)", "closed"),
        ("DeepSeek R1", "DeepSeek-R1 (DeepSeek, 671B Open)", "open"),
        ("GPT-5-nano", "GPT-5-nano (OpenAI)", "closed"),
        ("gpt-oss-120b", "gpt-oss-120b (OpenAI, 120B Open)", "open"),
        ("Claude-3.5 (Sonnet)", "Claude 3.5 Sonnet (Anthropic)", "closed"),
        ("GPT-4o", "GPT-4o (OpenAI)", "closed"),
        ("Qwen3-235B-A22B-2507", "Qwen3-235B-A22B (Alibaba, 235B Open)", "open"),
        ("GLM-5", "GLM-5 (Zhipu AI, Open)", "open"),
        ("Vectaix C1 Fusion Adjudicator", "Vectaix C1 Fusion Adj. (Ours, <=9B)", "ours_compact"),
        ("Llama-3.1-405B-Instruct", "Llama-3.1-405B (Meta, 405B Open)", "open"),
    ]

    color_map = {
        "ours_top": "#0A3D7A",      # Signature Deep Navy
        "ours_solo": "#15803D",     # Signature Emerald
        "ours_compact": "#2563EB",  # Signature Bright Cobalt
        "closed": "#94A3B8",        # Cool Slate (Proprietary)
        "open": "#CBD5E1",          # Soft Silver-Slate (Open Frontier)
    }

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(16.0, 7.2),
        dpi=300,
        gridspec_kw={"width_ratios": [1.22, 1.0]},
    )
    fig.subplots_adjust(left=0.22, right=0.985, top=0.87, bottom=0.16, wspace=0.20)

    fig.suptitle(
        "Official ChemBench (N = 2,785) Global Frontier Comparison — Vectaix C1 Family",
        fontsize=13.0,
        fontweight="bold",
        y=0.965,
        color="#0F172A",
    )

    # ---- Panel A: Overall Accuracy Horizontal Bar Chart ----
    y_pos = np.arange(len(panel_a_spec))[::-1]
    scores_a = [by_name[k]["overall_score"] * 100.0 for k, _, _ in panel_a_spec]
    labels_a = [lbl for _, lbl, _ in panel_a_spec]
    kinds_a = [kind for _, _, kind in panel_a_spec]
    colors_a = [color_map[kind] for kind in kinds_a]

    bars = ax1.barh(y_pos, scores_a, height=0.72, color=colors_a, edgecolor="none", zorder=3)
    for yi, val, kind in zip(y_pos, scores_a, kinds_a):
        is_ours = kind.startswith("ours")
        txt_col = color_map[kind] if is_ours else "#334155"
        ax1.text(
            val + 0.35,
            yi,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=8.3 if is_ours else 7.9,
            fontweight="bold" if is_ours else "normal",
            color=txt_col,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_a, fontsize=8.4)
    for tick_lbl, kind in zip(ax1.get_yticklabels(), kinds_a):
        if kind.startswith("ours"):
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(color_map[kind])

    ax1.set_xlim(52, 74.2)
    ax1.set_xlabel("Official ChemBench Overall Accuracy (%) — Split 2.0.9")
    ax1.set_title("A. Overall Score vs. Global & Domestic Frontier Models", pad=10, color="#0F172A")
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax1.axvline(by_name["Vectaix C1 Ultra Cross-Scale Fusion"]["overall_score"] * 100.0, color="#0A3D7A", linestyle=":", linewidth=1.1, alpha=0.7)

    legend_handles_a = [
        mpatches.Patch(color="#0A3D7A", label="Vectaix Ultra Fusion"),
        mpatches.Patch(color="#15803D", label="Vectaix Ultra Solo (3B Act.)"),
        mpatches.Patch(color="#2563EB", label="Vectaix Compact (<=9B)"),
        mpatches.Patch(color="#94A3B8", label="Closed Frontier"),
        mpatches.Patch(color="#CBD5E1", label="Open Frontier"),
    ]
    ax1.legend(handles=legend_handles_a, loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # ---- Panel B: Core Chemistry Five-Discipline Breakdown ----
    disciplines = [
        ("General Chemistry", "General\nChem"),
        ("Inorganic Chemistry", "Inorganic\nChem"),
        ("Organic Chemistry", "Organic\nChem"),
        ("Physical Chemistry", "Physical\nChem"),
        ("Analytical Chemistry", "Analytical\nChem"),
    ]
    comp_models = [
        ("Vectaix C1 Ultra Cross-Scale Fusion", "Vectaix Ultra Fusion (69.48%)", "#0A3D7A"),
        ("Vectaix C1 Ultra (35B-A3B)", "Vectaix Ultra Solo (65.82%, 3B Act.)", "#15803D"),
        ("Claude Opus 4.8", "Claude Opus 4.8 (67.29%)", "#64748B"),
        ("Kimi K2.5", "Kimi K2.5 (67.22%)", "#94A3B8"),
        ("DeepSeek V3.2", "DeepSeek-V3.2 (65.28%)", "#CBD5E1"),
        ("DeepSeek R1", "DeepSeek-R1 (63.73%, 671B)", "#E2E8F0"),
    ]

    x_d = np.arange(len(disciplines))
    n_m = len(comp_models)
    bw = 0.132

    for mi, (mkey, mlbl, mcol) in enumerate(comp_models):
        offset = (mi - (n_m - 1) / 2.0) * bw
        vals = [by_name[mkey][col_name] * 100.0 for col_name, _ in disciplines]
        edge = "#475569" if mcol == "#E2E8F0" else "none"
        bars_b = ax2.bar(x_d + offset, vals, width=bw * 0.94, color=mcol, edgecolor=edge, linewidth=0.5, label=mlbl, zorder=3)
        if mi in (0, 1):
            for bar, v in zip(bars_b, vals):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.65,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color=mcol,
                    rotation=90,
                )

    ax2.set_xticks(x_d)
    ax2.set_xticklabels([short for _, short in disciplines], fontsize=8.6, fontweight="bold")
    ax2.set_ylim(50, 108.5)
    ax2.set_yticks([55, 65, 75, 85, 95, 100])
    ax2.set_ylabel("Sub-Discipline Accuracy (%)")
    ax2.set_title("B. Core Chemistry Discipline Breakdown vs. Leading Frontier Models", pad=10, color="#0F172A")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    ax2.text(
        0.50,
        -0.155,
        "Official ChemBench 2.0.9 (N = 2,785): Ultra Fusion (69.48%) beats Claude Opus 4.8 (+2.19 pp), Kimi K2.5 (+2.26 pp),\n"
        "DeepSeek-V3.2 (+4.20 pp), & DeepSeek-R1 (+5.75 pp); Ultra Solo (65.82%, 3B active) beats DeepSeek-V3.2 & R1 on 1x 96GB GPU.",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=7.4,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#0A3D7A", linewidth=0.85),
    )

    for out_dir in (PAPER_FIG_DIR, REPO_FIG_DIR):
        fig.savefig(out_dir / "fig7_chembench_global_comparison.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig7_chembench_global_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig7_chembench_global_comparison.pdf/.png successfully.")


if __name__ == "__main__":
    main()

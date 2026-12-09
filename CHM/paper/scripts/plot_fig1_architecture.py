"""Generate Figure 1: Vectaix C1 Architecture Overview Schematic.

Calm, classic academic vector flowchart with understated pale-mint, light-grey,
warm-sand, and pale-slate thin-bordered blocks and minimal parentheticals.

Outputs:
  - paper/figures/fig1_architecture_overview.pdf
  - paper/figures/fig1_architecture_overview.png (300 DPI)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Calm Classic Academic Palette (pale-mint / light-grey / warm-sand / pale-slate)
INK = "#111827"
TEXT_MAIN = "#1F2937"
TEXT_MUTED = "#4B5563"
ARROW_COL = "#374151"

# Subtle zone frames
ZONE_BG = "#FCFCFB"
ZONE_EC = "#9CA3AF"

# Understated thin-bordered node fills & borders
GREY_FC, GREY_EC, GREY_HDR = "#F4F5F6", "#6B7280", "#E8EAEE"
MINT_FC, MINT_EC, MINT_HDR = "#F1F7F3", "#4F7A65", "#E2EFE7"
SAND_FC, SAND_EC, SAND_HDR = "#FAF5EC", "#8F7043", "#F2E7D3"
SLATE_FC, SLATE_EC, SLATE_HDR = "#F2F5F9", "#526982", "#E4EBF2"
STONE_FC, STONE_EC, STONE_HDR = "#F7F6F3", "#57534E", "#EAE7E1"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def add_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = "#6B7280",
    lw: float = 0.85,
    r: float = 0.35,
    ls: str = "-",
    zorder: int = 2,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)


def add_clean_node(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    hdr_h: float,
    *,
    fc: str,
    ec: str,
    hdr_fc: str,
    title: str,
    lines: list[tuple[str, bool, str]],
    title_fs: float = 8.4,
    body_fs: float = 7.45,
    line_gap: float = 1.88,
    top_pad: float = 0.88,
    zorder: int = 3,
) -> None:
    # Subtle tinted top title band inside thin-bordered academic card
    add_box(ax, x, y, w, h, fc=fc, ec=ec, lw=0.85, r=0.35, zorder=zorder)
    hdr_patch = FancyBboxPatch(
        (x + 0.06, y + h - hdr_h),
        w - 0.12,
        hdr_h - 0.05,
        boxstyle="round,pad=0.0,rounding_size=0.30",
        facecolor=hdr_fc,
        edgecolor="none",
        zorder=zorder + 0.2,
    )
    ax.add_patch(hdr_patch)
    sq_patch = FancyBboxPatch(
        (x + 0.06, y + h - hdr_h),
        w - 0.12,
        hdr_h * 0.40,
        boxstyle="square,pad=0.0",
        facecolor=hdr_fc,
        edgecolor="none",
        zorder=zorder + 0.15,
    )
    ax.add_patch(sq_patch)
    # Thin horizontal rule separating title from body
    ax.plot(
        [x, x + w],
        [y + h - hdr_h, y + h - hdr_h],
        color=ec,
        linewidth=0.65,
        zorder=zorder + 0.4,
    )
    # Title in dark ink (no loud white-on-navy header)
    ax.text(
        x + w / 2.0,
        y + h - hdr_h / 2.0,
        title,
        ha="center",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color=INK,
        zorder=zorder + 0.6,
    )
    # Body lines
    curr_y = y + h - hdr_h - top_pad
    for text, is_bold, col in lines:
        ax.text(
            x + 0.58,
            curr_y,
            text,
            ha="left",
            va="top",
            fontsize=body_fs,
            fontweight="bold" if is_bold else "normal",
            color=col,
            zorder=zorder + 0.6,
        )
        curr_y -= line_gap


def add_arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: str = ARROW_COL,
    lw: float = 1.15,
    rad: float = 0.0,
    ls: str = "-",
    zorder: int = 5,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=4.6,head_width=2.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def add_tag(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    fc: str = "#FFFFFF",
    ec: str = "#9CA3AF",
    tc: str = INK,
    fs: float = 7.2,
    ha: str = "center",
    bold: bool = False,
    pad: float = 0.22,
    zorder: int = 6,
) -> None:
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        bbox=dict(
            boxstyle=f"round,pad={pad},rounding_size=0.22",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.65,
        ),
        zorder=zorder,
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 8.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54.0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # =========================================================================
    # PANEL A: FOUR-STAGE CHEMISTRY SPECIALIZATION PIPELINE
    # =========================================================================
    add_box(ax, 1.0, 30.2, 98.0, 22.8, fc=ZONE_BG, ec=ZONE_EC, lw=0.85, r=0.45, ls="--", zorder=1)
    ax.text(
        2.2,
        51.65,
        "A. Four-Stage Full-Parameter Chemistry Specialization Pipeline",
        ha="left",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=INK,
        zorder=3,
    )
    ax.text(
        97.8,
        51.65,
        "Bilingual EN/ZH Aho–Corasick Guarded  ·  Full-Parameter BF16 at 0.75B, 4.21B, and 8.95B",
        ha="right",
        va="center",
        fontsize=8.0,
        style="italic",
        color=TEXT_MUTED,
        zorder=3,
    )
    ax.plot([2.2, 97.8], [50.65, 50.65], color="#D1D5DB", linewidth=0.65, zorder=2)

    card_w = 17.5
    card_gap = 2.025
    card_y = 34.45
    card_h = 15.1
    hdr_h = 2.65
    xs_a = [2.2 + i * (card_w + card_gap) for i in range(5)]

    stage_specs = [
        (
            GREY_FC, GREY_EC, GREY_HDR,
            "Zero-Leakage Corpora",
            [
                ("• EN/ZH Aho–Corasick audit", False, TEXT_MAIN),
                ("  ChemBench, MMLU, C-Eval", False, TEXT_MUTED),
                ("• CPT: 337.98M total tokens", False, TEXT_MAIN),
                ("  88% chem + 12% STEM replay", False, TEXT_MUTED),
                ("• SFT: 18,008 EN/ZH items", False, TEXT_MAIN),
                ("  70% thinking, 30% direct", True, INK),
            ],
        ),
        (
            MINT_FC, MINT_EC, MINT_HDR,
            "Stage 1: Chemistry CPT",
            [
                ("• Full-param BF16, 248K CE", False, TEXT_MAIN),
                ("• Monotonic 9-panel loss drop", False, TEXT_MAIN),
                ("• 531-text bits/byte on 9B:", False, TEXT_MUTED),
                ("  0.867 → 0.560, −35.4%", True, INK),
                ("• Zero catastrophic forgetting", False, TEXT_MAIN),
                ("  ARC-Challenge: 94.45%", True, TEXT_MAIN),
            ],
        ),
        (
            MINT_FC, MINT_EC, MINT_HDR,
            "Stage 2: Hybrid-Think SFT",
            [
                ("• Native ChatML <think> mode", False, TEXT_MAIN),
                ("• Paired direct-answer control", False, TEXT_MAIN),
                ("• 18,008 Olympiad & Grad Qs", False, TEXT_MAIN),
                ("• Val loss: 0.912 → 0.566", False, TEXT_MAIN),
                ("• ChemBench Analytical:", False, TEXT_MUTED),
                ("  3/78 → 25/78, 8.3× base", True, INK),
            ],
        ),
        (
            SAND_FC, SAND_EC, SAND_HDR,
            "Stage 3: Verifiable GRPO",
            [
                ("• 21 deterministic EN/ZH gens", False, TEXT_MAIN),
                (r"• Pass@4 mining, $1 \leq h \leq 3$", False, TEXT_MAIN),
                ("• Schulman KL < 0.001", False, TEXT_MAIN),
                ("• Concise trace: 324–352 tok", True, INK),
                ("• Truncation rate < 0.5%", False, TEXT_MAIN),
                ("• quant_130 strict: 98.5%", True, TEXT_MAIN),
            ],
        ),
        (
            SLATE_FC, SLATE_EC, SLATE_HDR,
            "Stage 4: Calibrated Verifier",
            [
                ("• Vectaix C1 Decision, 4.21B", True, INK),
                ("• 15k on-policy trajectories", False, TEXT_MAIN),
                ("• Single-fwd accept + critique", False, TEXT_MAIN),
                (r"• Post-hoc temp. $T^* = 3.4327$", False, TEXT_MAIN),
                ("• ECE 0.0251 · AUROC 0.9531", True, INK),
                ("• ABSTAIN F1 = 1.0000", True, TEXT_MAIN),
            ],
        ),
    ]

    for i, (fc, ec, hdr_fc, title, lines) in enumerate(stage_specs):
        add_clean_node(
            ax,
            xs_a[i],
            card_y,
            card_w,
            card_h,
            hdr_h,
            fc=fc,
            ec=ec,
            hdr_fc=hdr_fc,
            title=title,
            lines=lines,
            title_fs=8.3,
            body_fs=7.35,
            line_gap=1.86,
            top_pad=0.82,
            zorder=3,
        )
        if i < 4:
            add_arrow(
                ax,
                (xs_a[i] + card_w + 0.12, card_y + card_h * 0.46),
                (xs_a[i + 1] - 0.12, card_y + card_h * 0.46),
                lw=1.15,
            )

    # Bottom 5-Model Open Family Bar
    add_box(ax, 2.2, 31.15, 95.6, 2.35, fc="#F4F5F6", ec="#9CA3AF", lw=0.75, r=0.25, zorder=2)
    ax.text(
        50.0,
        32.32,
        "SHA-256 Verified 5-Model Open Family · 202/202 Shards OK:    "
        "Vectaix C1 Pro 8.95B   ·   Vectaix C1 4.21B   ·   Vectaix C1 Lite 0.75B   ·   "
        "Vectaix C1 Decision 4.21B   ·   Vectaix C1 Exp 1.01B Control",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=TEXT_MAIN,
        zorder=3,
    )

    # =========================================================================
    # BRIDGE BETWEEN PANEL A AND PANEL B
    # =========================================================================
    add_arrow(ax, (50.0, 30.15), (50.0, 26.85), color=INK, lw=1.35, zorder=5)
    add_tag(
        ax,
        50.0,
        28.60,
        "Deployed Local Checkpoints:  Vectaix C1 Pro 8.95B  +  Vectaix C1 4.21B  +  Vectaix C1 Decision 4.21B",
        fc="#FFFFFF",
        ec="#6B7280",
        tc=INK,
        fs=7.65,
        bold=True,
        pad=0.26,
        zorder=7,
    )

    # =========================================================================
    # PANEL B: LOCAL HETEROGENEOUS FUSION & TWO-STAGE CAUSAL MILP CASCADE
    # =========================================================================
    add_box(ax, 1.0, 1.0, 98.0, 25.8, fc=ZONE_BG, ec=ZONE_EC, lw=0.85, r=0.45, ls="--", zorder=1)
    ax.text(
        2.2,
        25.45,
        "B. Local ScreamingFace Heterogeneous Fusion and Gurobi 14.0.0 Two-Stage Causal MILP Cascade",
        ha="left",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=INK,
        zorder=3,
    )
    ax.text(
        97.8,
        25.45,
        "Zero Extra VRAM via Virtual Route Aliases  ·  SQLite WAL Cache: 114,043 Hits, 0 Failures  ·  1.47× Single Base Call Tokens",
        ha="right",
        va="center",
        fontsize=7.95,
        style="italic",
        color=TEXT_MUTED,
        zorder=3,
    )
    ax.plot([2.2, 97.8], [24.45, 24.45], color="#D1D5DB", linewidth=0.65, zorder=2)

    # Column 1: Stage-1 Fast Agreement Check
    add_clean_node(
        ax,
        2.2,
        2.4,
        17.6,
        21.0,
        2.65,
        fc=MINT_FC,
        ec=MINT_EC,
        hdr_fc=MINT_HDR,
        title="1. Stage-1 Agreement Check",
        lines=[
            ("Input: EN/ZH Chemistry Query", True, INK),
            ("  MCQ, numeric, or spectral", False, TEXT_MUTED),
            ("• Fast greedy pass:", True, TEXT_MAIN),
            ("  C1 4.21B + Pro 8.95B", False, TEXT_MAIN),
            ("• Concise reasoning trace:", False, TEXT_MAIN),
            ("  324–352 tok, <0.5% trunc.", False, TEXT_MUTED),
            ("• Single-fwd Decision score:", False, TEXT_MAIN),
            (r"  Calibrated $P_{\mathrm{acc}}$, $T^*=3.43$", False, TEXT_MUTED),
            ("• Evaluate C1 = Pro consensus", True, INK),
        ],
        title_fs=8.2,
        body_fs=7.35,
        line_gap=1.88,
        top_pad=0.85,
        zorder=3,
    )

    # Upper Branch: Fast Early Exit (Agreement Law)
    add_clean_node(
        ax,
        25.8,
        17.25,
        51.4,
        6.15,
        2.15,
        fc=MINT_FC,
        ec=MINT_EC,
        hdr_fc=MINT_HDR,
        title="Fast Early Exit  —  Cross-Benchmark Agreement Law, Zero ML Overhead",
        lines=[
            (
                "• inspect-chembench, 2,785 items:  55.8% agree → 70.64% acc    |    OOD MMLU-Pro, 1,132 items:  61.7% agree → 88.40% acc",
                False,
                TEXT_MAIN,
            ),
            (
                "• Parameter-free disagreement exit saves 38.7% OOD compute, 5.15× vs 8.39×, retaining 73.94% within 0.27 pp of full Vote",
                True,
                INK,
            ),
        ],
        title_fs=8.35,
        body_fs=7.35,
        line_gap=1.78,
        top_pad=0.68,
        zorder=3,
    )

    # Branching arrows from Stage-1
    add_arrow(ax, (19.9, 18.2), (25.65, 20.3), color=MINT_EC, lw=1.25, rad=-0.06)
    add_tag(ax, 22.75, 21.45, "Agree\n55.8–61.7%", fc=MINT_FC, ec=MINT_EC, tc=INK, fs=6.95, bold=True, pad=0.20)

    add_arrow(ax, (19.9, 9.2), (25.65, 9.2), color=SAND_EC, lw=1.25)
    add_tag(ax, 22.75, 11.45, "Disagree\n38.3–44.2%", fc=SAND_FC, ec=SAND_EC, tc=INK, fs=6.95, bold=True, pad=0.20)

    # Lower Escalation Path: 3 Modules
    mod_w = 15.8
    mod_gap = 2.0
    mod_y = 2.4
    mod_h = 13.4
    xs_b = [25.8 + i * (mod_w + mod_gap) for i in range(3)]

    lower_specs = [
        (
            SAND_FC, SAND_EC, SAND_HDR,
            "2. Gurobi 14.0 MILP Router",
            [
                ("• Causal Stage-1 observables", False, TEXT_MAIN),
                (r"• Binary MILP: $x_{i,a} \in \{0,1\}$", False, TEXT_MAIN),
                (r"• Budget: $\sum c_a x_{i,a} \leq B\cdot N$", False, TEXT_MAIN),
                ("• 5-fold OOF Pareto frontier:", False, TEXT_MUTED),
                ("  1.97× → 57.52% accuracy", True, INK),
                ("  3.82× → 58.35%, 2.9× faster", True, TEXT_MAIN),
            ],
        ),
        (
            GREY_FC, GREY_EC, GREY_HDR,
            "3. 5-Member Committee",
            [
                ("• ScreamingFace 0.1.19 server", False, TEXT_MAIN),
                ("• 3× Pro 8.95B + 2× C1 4.21B", True, INK),
                ("• Route aliases: 0 extra VRAM", True, TEXT_MAIN),
                ("  shares 2 BF16 checkpoints", False, TEXT_MUTED),
                ("• 1,688 tok total, 1.47× base", False, TEXT_MAIN),
                ("• Dynamic GPU micro-batch", False, TEXT_MUTED),
            ],
        ),
        (
            SLATE_FC, SLATE_EC, SLATE_HDR,
            "4. Top-3 + Adjudicator",
            [
                ("• Decision ranks 5 candidates", False, TEXT_MAIN),
                ("• Pro 8.95B adjudicates Top-3", False, TEXT_MAIN),
                ("• ChemBench: 58.67% overall", True, INK),
                ("  open-numeric: 69.14%", False, TEXT_MAIN),
                ("• OOD MMLU-Pro Vote: 74.20%", True, INK),
                ("• Disagree lift: +8.9 / +17.7 pp", False, TEXT_MUTED),
            ],
        ),
    ]

    for i, (fc, ec, hdr_fc, title, lines) in enumerate(lower_specs):
        add_clean_node(
            ax,
            xs_b[i],
            mod_y,
            mod_w,
            mod_h,
            2.55,
            fc=fc,
            ec=ec,
            hdr_fc=hdr_fc,
            title=title,
            lines=lines,
            title_fs=7.95,
            body_fs=7.2,
            line_gap=1.68,
            top_pad=0.68,
            zorder=3,
        )
        if i < 2:
            add_arrow(
                ax,
                (xs_b[i] + mod_w + 0.12, mod_y + mod_h * 0.44),
                (xs_b[i + 1] - 0.12, mod_y + mod_h * 0.44),
                lw=1.15,
            )

    # Converging arrows into Column 5
    add_arrow(ax, (77.3, 20.3), (80.65, 18.6), color=MINT_EC, lw=1.25, rad=0.05)
    add_arrow(ax, (77.3, 9.2), (80.65, 14.2), color=SLATE_EC, lw=1.25, rad=-0.06)

    # Column 5: Two Clean Stacked Boxes (Selective Abstention Gate -> Lab Deployment)
    add_clean_node(
        ax,
        80.8,
        13.5,
        17.0,
        9.9,
        2.45,
        fc=SLATE_FC,
        ec=SLATE_EC,
        hdr_fc=SLATE_HDR,
        title="5. Selective Abstention Gate",
        lines=[
            ("• OOD AURC: 0.258 → 0.087", True, INK),
            ("• OOD: 94.88% at 50% cov.", False, TEXT_MAIN),
            ("• CB: 76.58% at 50% cov.", False, TEXT_MAIN),
            ("• Ill-posed ABSTAIN F1 = 1.00", False, TEXT_MUTED),
        ],
        title_fs=7.95,
        body_fs=7.2,
        line_gap=1.68,
        top_pad=0.62,
        zorder=3,
    )

    add_arrow(ax, (89.3, 13.4), (89.3, 12.1), color=ARROW_COL, lw=1.15, zorder=5)

    add_clean_node(
        ax,
        80.8,
        2.4,
        17.0,
        9.6,
        2.45,
        fc=STONE_FC,
        ec=STONE_EC,
        hdr_fc=STONE_HDR,
        title="On-Premise Lab Deployment",
        lines=[
            ("• Single 24–48 GB GPU", False, TEXT_MAIN),
            ("• Zero cloud IP or SMILES leak", True, INK),
            ("• ELN and spectral copilot", False, TEXT_MAIN),
            ("• Low confidence → chemist", False, TEXT_MUTED),
        ],
        title_fs=7.95,
        body_fs=7.2,
        line_gap=1.62,
        top_pad=0.60,
        zorder=3,
    )

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    for ext in ("pdf", "png"):
        out_path = OUT_DIR / f"fig1_architecture_overview.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'fig1_architecture_overview.pdf'} and .png")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate clean publication-grade vector architecture diagram for ARGOS-NS."""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "paper" / "figures"
PREVIEW_DIR = REPO_ROOT / "experiments" / "fig_previews"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_col="#111111", lw=1.1, title_sz=8.0, body_sz=6.7):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top",
            fontsize=title_sz, fontweight="bold", color=title_col, zorder=4)
    ax.text(x + w / 2, y + h / 2 - 0.13, body, ha="center", va="center",
            fontsize=body_sz, color="#222222", linespacing=1.24, zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#333333", ls="-", rad=0.0, lw=1.1):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=color, linestyle=ls, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}", zorder=5,
    )
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(10.2, 4.15))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    # Background stage zones
    zones = [
        (0.08, 0.18, 2.25, 3.98, "#F4F8FC", "#B8D0E8", "Stage 1: Intent & DSL Parsing"),
        (2.50, 0.18, 3.05, 3.98, "#F5FAF6", "#B5DEC0", "Stages 2–3: 4-Stream Retrieval & QPP WRRF"),
        (5.72, 0.18, 2.58, 3.98, "#FFF8F0", "#ECC9A0", "Stages 4–5: Symbolic Verify & Exact B&B"),
        (8.46, 0.18, 2.06, 3.98, "#F8F5FC", "#C9BCE0", "Stage 6: Constrained Par+"),
    ]
    for zx, zy, zw, zh, zfc, zec, zlbl in zones:
        bg = FancyBboxPatch((zx, zy), zw, zh, boxstyle="round,pad=0.04,rounding_size=0.16",
                            facecolor=zfc, edgecolor=zec, linewidth=0.9, linestyle="--", zorder=1)
        ax.add_patch(bg)
        ax.text(zx + zw / 2, zy + zh - 0.08, zlbl, ha="center", va="top",
                fontsize=7.4, fontweight="bold", color="#2C3E50", zorder=2)

    # Stage 1
    draw_box(ax, 0.22, 2.80, 1.97, 0.96, "Dialogue History & Session",
             "Multi-turn utterances $H_t$\nTyped state $S_{t-1}$ (accum.,\noverwrite, excl. reversal)",
             "#FFFFFF", "#4A7EBB")
    draw_box(ax, 0.22, 1.32, 1.97, 1.15, "LLM Profiler (1 Call)",
             "Open-weight Qwen2.5 (7B–32B)\nExtracts: queries $Q$, seeds $E$,\ntyped $C = C_{\\mathrm{sym}} \\cup C_{\\mathrm{sem}}$,\nparametric list $P_0$",
             "#E3EFFA", "#0072B2", title_col="#004C78")
    draw_box(ax, 0.22, 0.34, 1.97, 0.72, "In-Memory Typed KG $\\mathcal{G}$",
             "Inverted indexes & 2-hop graph\nSub-ms COUNT oracle $|M_{\\mathcal{G}}(C)|$",
             "#FFF3CD", "#C79200", title_col="#7A5600")
    arrow(ax, 1.20, 2.80, 1.20, 2.49)

    # Stage 2 (4 streams)
    draw_box(ax, 2.66, 3.12, 1.56, 0.70, "Sem (BGE-Large)",
             "Multi-query + last-2\nturn dense FAISS", "#FFFFFF", "#2E8B57", title_sz=7.4, body_sz=6.3)
    draw_box(ax, 2.66, 2.26, 1.56, 0.70, "Con (KG Symbolic)",
             "Weighted $C_{\\mathrm{sym}}$ match\n+ KG selectivity QPP", "#FFFFFF", "#2E8B57", title_sz=7.4, body_sz=6.3)
    draw_box(ax, 2.66, 1.40, 1.56, 0.70, "Col (Multi-Gran. CF)",
             "MV-SBNet + EASE$^R$\n+ Dlg-kNN + 2-hop KG", "#FFFFFF", "#2E8B57", title_sz=7.4, body_sz=6.3)
    draw_box(ax, 2.66, 0.54, 1.56, 0.70, "Par (KG-Grounded)",
             "Grounded $P_0 \\cap V$\n(0.0% OOC halluc.)", "#FFFFFF", "#2E8B57", title_sz=7.4, body_sz=6.3)

    # Arrows from Profiler to 4 streams
    for sy in (3.47, 2.61, 1.75, 0.89):
        arrow(ax, 2.19, 1.90, 2.65, sy, color="#2E6B9E", lw=0.9)

    # Stage 3 QPP Router
    draw_box(ax, 4.44, 1.35, 0.98, 1.68, "QPP\nDynamic\nWRRF",
             "NQC, gap,\nentropy,\nselectivity\n(Prop. 3)\n$K{=}300$\n0.45x seen",
             "#DDF3E4", "#009E73", title_col="#005F45", title_sz=7.5, body_sz=6.3)
    for sy in (3.47, 2.61, 1.75, 0.89):
        arrow(ax, 4.22, sy, 4.43, 2.19, color="#2E8B57", lw=0.85)

    # Stage 4: Tier-Gated Neuro-Symbolic Verifier
    draw_box(ax, 5.88, 2.48, 2.26, 1.28, "Stage 4: Tier-Gated Verifier",
             "Binding gate: CORE / NOT_IN /\nMAX_MPAA / ALL / 2-hop / $|C|{\\geq}3$\n4a: Exact KG check $m \\in M_{\\mathcal{G}}(C)$\n4b: Cross-Encoder plot check",
             "#FFEAD5", "#D55E00", title_col="#8C3B00")
    arrow(ax, 5.42, 2.55, 5.87, 3.05, color="#333333", lw=1.15)

    # Stage 5: Exact Best-First B&B Relaxation
    draw_box(ax, 5.88, 0.56, 2.26, 1.44, "Stage 5: Exact B&B Relaxation",
             "Triggered iff $|V_{\\mathrm{pass}}| < \\tau{=}3$\nMonotone lattices $\\mathcal{L}(c_j)$\nMin-heap $J(C') = \\sum \\alpha_j \\delta(c_j, c'_j)$\nThm 1 (Optimal) & Thm 2 (Core)",
             "#FFF0DB", "#E69F00", title_col="#7A5200")
    arrow(ax, 7.01, 2.48, 7.01, 2.02, color="#D55E00", lw=1.15)
    ax.text(7.09, 2.24, "$|V_{\\mathrm{pass}}|<\\tau$", fontsize=6.4, color="#A84300", fontweight="bold")
    # Dashed arrow from KG to Stage 5 (cleanly below Par box)
    arrow(ax, 2.19, 0.42, 5.87, 0.62, color="#C79200", ls=":", rad=0.05, lw=1.0)
    ax.text(4.02, 0.24, "Deterministic KG COUNT oracle (0 LLM calls, ~8 ms)", fontsize=6.4, color="#7A5600", style="italic", ha="center")

    # Stage 6a & 6b
    draw_box(ax, 8.60, 2.66, 1.78, 1.08, "6a: BF16 Cross-Enc.",
             "bge-reranker-v2-m3\n0.72 ret + 0.28 CE\nPreserves Top-120",
             "#EFEAF8", "#6A4C93", title_col="#422966", title_sz=7.4, body_sz=6.3)
    draw_box(ax, 8.60, 1.24, 1.78, 1.12, "6b: Constrained Par+",
             "1 LLM call w/ CF hints\n& train exemplars;\nstrict filter $m \\in M_{\\mathcal{G}}(C^*)$",
             "#E3DAF5", "#5B3E8C", title_col="#391E63", title_sz=7.4, body_sz=6.3)
    draw_box(ax, 8.60, 0.34, 1.78, 0.66, "Auditable Top-$K$ Output",
             "0.0% OOC, core-safe,\nminimal relax trace",
             "#D9EDF7", "#0072B2", title_col="#004C78", title_sz=7.4, body_sz=6.3)

    # Arrows into Stage 6a and down
    arrow(ax, 8.14, 3.16, 8.59, 3.16, color="#333333", lw=1.15)
    arrow(ax, 8.14, 1.38, 8.59, 2.95, color="#E69F00", ls="--", rad=-0.12, lw=1.05)
    arrow(ax, 9.49, 2.66, 9.49, 2.38, color="#5B3E8C", lw=1.15)
    arrow(ax, 9.49, 1.24, 9.49, 1.02, color="#0072B2", lw=1.15)
    # Feasible set enforcement arrow from Stage 4/5 to Stage 6b
    arrow(ax, 8.14, 1.68, 8.59, 1.68, color="#B22222", ls=":", lw=1.0)
    ax.text(8.36, 1.80, "$M_{\\mathcal{G}}(C^*)$", fontsize=6.2, color="#B22222", ha="center", fontweight="bold")

    fig.tight_layout(pad=0.1)
    fig.savefig(FIG_DIR / "fig0_architecture.pdf", format="pdf", dpi=300)
    fig.savefig(PREVIEW_DIR / "fig0_architecture.png", format="png", dpi=220)
    plt.close(fig)
    print("Saved fig0_architecture.pdf & preview.")


if __name__ == "__main__":
    main()

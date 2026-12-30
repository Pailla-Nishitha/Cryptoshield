"""Conceptual diagrams for the multi-factor scam-transaction risk manuscript.

These figures are explicitly conceptual: they describe the proposed framework and the
evaluation workflow. They are not empirical results. Empirical figures (ROC, PR,
confusion matrices, drift, calibration, latency) are produced by
make_manuscript_figures.py from committed result artifacts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "plots" / "manuscript"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                     "figure.dpi": 300, "savefig.bbox": "tight"})

PALETTE = {
    "data": "#dbe9f6",
    "factor": "#d9f0d3",
    "model": "#fde9d9",
    "decision": "#f6dbdb",
    "output": "#e8e0f2",
    "neutral": "#f2f2f2",
}
EDGE = "#4d4d4d"


def box(ax, x, y, w, h, text, color, fontsize=8.0, weight="normal"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=0.9, edgecolor=EDGE, facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=weight, wrap=True)


def arrow(ax, p0, p1, style="-|>", color=EDGE, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=9,
                                 linewidth=1.0, color=color, linestyle=ls,
                                 shrinkA=1, shrinkB=1))


def fig_framework():
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.975, "Multi-factor cryptocurrency scam risk-assessment framework",
            ha="center", va="top", fontsize=10, fontweight="bold")

    # layer 1 - data
    ax.text(0.02, 0.885, "A. Blockchain intelligence acquisition", fontsize=8.5,
            fontweight="bold", va="center")
    box(ax, 0.02, 0.72, 0.22, 0.135,
        "Transaction records\n(amount, fee, timestamps)", PALETTE["data"])
    box(ax, 0.26, 0.72, 0.22, 0.135,
        "Address behavioural\nindicators", PALETTE["data"])
    box(ax, 0.50, 0.72, 0.22, 0.135,
        "Transaction-graph\nrelationships", PALETTE["data"])
    box(ax, 0.74, 0.72, 0.24, 0.135,
        "External scam\nindicator lists", PALETTE["data"])

    # layer 2 - factorisation
    ax.text(0.02, 0.655, "B. Factor construction", fontsize=8.5,
            fontweight="bold", va="center")
    box(ax, 0.03, 0.50, 0.44, 0.12,
        "Local behavioural factor block\nF$_{loc}$ (transaction-local evidence)",
        PALETTE["factor"])
    box(ax, 0.53, 0.50, 0.44, 0.12,
        "Neighbourhood-aggregate factor block\nF$_{agg}$ (one-hop relational evidence)",
        PALETTE["factor"])

    # layer 3 - risk engine
    ax.text(0.02, 0.435, "C. Multi-factor risk engine", fontsize=8.5,
            fontweight="bold", va="center")
    box(ax, 0.10, 0.285, 0.34, 0.115,
        "Factor fusion and risk scoring\nS(x) = g(F$_{loc}$, F$_{agg}$)",
        PALETTE["model"])
    box(ax, 0.56, 0.285, 0.34, 0.115,
        "Supervised classifier\nP(illicit | x) ∈ [0, 1]", PALETTE["model"])
    arrow(ax, (0.44, 0.3425), (0.56, 0.3425))

    # layer 4 - decision
    ax.text(0.02, 0.225, "D. Cost-sensitive decision layer", fontsize=8.5,
            fontweight="bold", va="center")
    box(ax, 0.03, 0.075, 0.28, 0.115,
        "Threshold calibration\nunder FN:FP cost ratio", PALETTE["decision"])
    box(ax, 0.36, 0.075, 0.28, 0.115,
        "Risk tier assignment\n(low / medium / high)", PALETTE["decision"])
    box(ax, 0.69, 0.075, 0.28, 0.115,
        "Explainable alert\n(factor attribution)", PALETTE["decision"])
    arrow(ax, (0.31, 0.1325), (0.36, 0.1325))
    arrow(ax, (0.64, 0.1325), (0.69, 0.1325))

    # vertical connectors
    for x in (0.25, 0.75):
        arrow(ax, (x, 0.72), (x, 0.62))
    arrow(ax, (0.25, 0.50), (0.27, 0.40))
    arrow(ax, (0.75, 0.50), (0.73, 0.40))
    arrow(ax, (0.27, 0.285), (0.17, 0.19))
    arrow(ax, (0.73, 0.285), (0.83, 0.19))

    # feedback
    arrow(ax, (0.97, 0.1325), (0.97, 0.55), style="-|>", color="#7f7f7f", ls="--")
    ax.text(0.965, 0.63, "analyst feedback /\nrecalibration", fontsize=7,
            color="#7f7f7f", ha="right", va="center")
    save(fig, "fig14_framework_architecture.png")


def fig_methodology():
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.98, "Research methodology and evaluation workflow",
            ha="center", va="top", fontsize=10, fontweight="bold")

    steps = [
        (0.03, 0.80, "Elliptic Bitcoin\ntransaction dataset"),
        (0.27, 0.80, "Preparation and\nchronological split"),
        (0.51, 0.80, "Factor grouping\n(local / aggregate)"),
        (0.75, 0.80, "Model training\n(LR, RF)"),
        (0.75, 0.58, "Validation-only\nmodel selection"),
        (0.51, 0.58, "Frozen threshold\nselection"),
        (0.27, 0.58, "One-shot test\nevaluation"),
        (0.03, 0.58, "Feature ablation\n(6 configurations)"),
        (0.03, 0.36, "Cost-sensitive\nthreshold sweep"),
        (0.27, 0.36, "Statistical robustness\n(bootstrap, DeLong)"),
        (0.51, 0.36, "Calibration and\nlatency measurement"),
        (0.75, 0.36, "Drift and temporal\ngeneralisation audit"),
        (0.39, 0.11, "Interpretation, threats to validity, limitations", 0.22),
    ]
    for s in steps:
        x, y, t = s[0], s[1], s[2]
        w = s[3] if len(s) > 3 else 0.22
        box(ax, x, y, w, 0.13, t, PALETTE["neutral"], fontsize=7.6)

    # row 1 arrows
    arrow(ax, (0.25, 0.865), (0.27, 0.865))
    arrow(ax, (0.49, 0.865), (0.51, 0.865))
    arrow(ax, (0.73, 0.865), (0.75, 0.865))
    # down to row 2
    arrow(ax, (0.86, 0.80), (0.86, 0.71))
    arrow(ax, (0.73, 0.645), (0.73, 0.71))
    arrow(ax, (0.51, 0.645), (0.62, 0.645))
    arrow(ax, (0.27, 0.645), (0.38, 0.645))
    arrow(ax, (0.03, 0.645), (0.14, 0.645))
    # down to row 3
    arrow(ax, (0.14, 0.58), (0.14, 0.49))
    arrow(ax, (0.38, 0.58), (0.38, 0.49))
    arrow(ax, (0.62, 0.58), (0.62, 0.49))
    arrow(ax, (0.86, 0.58), (0.86, 0.49))
    # to conclusion
    for x in (0.14, 0.38, 0.62, 0.86):
        arrow(ax, (x, 0.36), (0.5, 0.24), color="#7f7f7f")
    save(fig, "fig15_methodology_workflow.png")


def fig_risk_matrix():
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted illicit probability  P(illicit | x)")
    ax.set_ylabel("Aggregate factor evidence F$_{agg}$ (relative)")
    ax.set_title("Risk prioritisation space (conceptual)")
    for (x0, y0, c, lab) in [
        (0.0, 0.0, "#eaf5e9", "Low priority"),
        (0.5, 0.0, "#fdf3d6", "Medium priority"),
        (0.0, 0.5, "#fdf3d6", "Medium priority"),
        (0.5, 0.5, "#f8d7da", "High priority"),
    ]:
        ax.add_patch(plt.Rectangle((x0, y0), 0.5, 0.5, facecolor=c,
                                   edgecolor="white", linewidth=1.2))
        ax.text(x0 + 0.25, y0 + 0.25, lab, ha="center", va="center", fontsize=8.5)
    ax.plot([0.5, 0.5], [0, 1], "k--", linewidth=0.8)
    ax.plot([0, 1], [0.5, 0.5], "k--", linewidth=0.8)
    ax.grid(False)
    save(fig, "fig16_risk_prioritisation.png")


def save(fig, name):
    p = OUT / name
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    fig_framework()
    fig_methodology()
    fig_risk_matrix()
    print("done")

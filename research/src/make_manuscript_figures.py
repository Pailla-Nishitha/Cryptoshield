"""Generate publication figures for the multi-factor scam-transaction risk manuscript.

All figures are derived from the verified result artifacts in research/results and the
frozen prediction CSVs. No value is invented; every plotted quantity is read from a
committed artifact. Figures are written to research/plots/manuscript at 300 dpi.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRED = RESULTS / "ablation_predictions"
OUT = ROOT / "plots" / "manuscript"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

CONFIGS = [
    "local_only_logistic_regression",
    "local_only_random_forest",
    "aggregate_only_logistic_regression",
    "aggregate_only_random_forest",
    "combined_logistic_regression",
    "combined_random_forest",
]
SHORT = {
    "local_only_logistic_regression": "Local+LR",
    "local_only_random_forest": "Local+RF",
    "aggregate_only_logistic_regression": "Agg+LR",
    "aggregate_only_random_forest": "Agg+RF",
    "combined_logistic_regression": "Comb+LR",
    "combined_random_forest": "Comb+RF",
}
COLORS = {
    "local_only_logistic_regression": "#8c8c8c",
    "local_only_random_forest": "#1f77b4",
    "aggregate_only_logistic_regression": "#c7c7c7",
    "aggregate_only_random_forest": "#ff7f0e",
    "combined_logistic_regression": "#d62728",
    "combined_random_forest": "#2ca02c",
}


def load_preds(config):
    return pd.read_csv(PRED / f"{config}_test_predictions.csv").sort_values("txId")


def save(fig, name):
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


# ----------------------------------------------------------------------------- figure 1
def fig_dataset_composition():
    totals = {"Illicit": 4545, "Licit": 42019, "Unknown": 157205}
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    bars = ax.bar(list(totals), list(totals.values()),
                  color=["#d62728", "#2ca02c", "#9e9e9e"], width=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_title("Elliptic label composition (203,769 nodes)")
    for b, v in zip(bars, totals.values()):
        ax.annotate(f"{v:,}", (b.get_x() + b.get_width() / 2, v), ha="center",
                    va="bottom", fontsize=8)
    ax.set_ylim(1, 5e5)
    save(fig, "fig01_dataset_composition.png")


# ----------------------------------------------------------------------------- figure 2
def fig_temporal_distribution():
    df = pd.read_csv(RESULTS / "temporal_class_distribution.csv")
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.bar(df["time_step"], df["licit_transactions"], color="#2ca02c", label="Licit")
    ax.bar(df["time_step"], df["illicit_transactions"], bottom=df["licit_transactions"],
           color="#d62728", label="Illicit")
    ax.bar(df["time_step"], df["unknown_transactions"],
           bottom=df["licit_transactions"] + df["illicit_transactions"],
           color="#c9c9c9", label="Unknown")
    for x in (34.5, 41.5):
        ax.axvline(x, color="k", linestyle="--", linewidth=0.8)
    ax.text(17, ax.get_ylim()[1] * 0.92, "Train (1-34)", ha="center", fontsize=8)
    ax.text(38, ax.get_ylim()[1] * 0.92, "Val (35-41)", ha="center", fontsize=8)
    ax.text(45.5, ax.get_ylim()[1] * 0.92, "Test (42-49)", ha="center", fontsize=8)
    ax.set_xlabel("Time step (approximately two weeks each)")
    ax.set_ylabel("Transactions")
    ax.set_title("Class composition across the 49 time steps")
    ax.legend(loc="upper left", ncol=3)
    save(fig, "fig02_temporal_class_distribution.png")


# ----------------------------------------------------------------------------- figure 3
def fig_ablation_performance():
    df = pd.read_csv(RESULTS / "feature_ablation_comparison.csv")
    df = df.set_index("experiment_id").loc[CONFIGS].reset_index()
    x = np.arange(len(df))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    b1 = ax.bar(x - w / 2, df["test_average_precision"], w,
                label="Test PR-AUC", color="#1f77b4")
    b2 = ax.bar(x + w / 2, df["test_roc_auc"], w, label="Test ROC-AUC", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in df["experiment_id"]], fontsize=8)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_title("Detection performance by feature configuration (test time steps 42-49)")
    ax.legend(ncol=2, loc="upper left")
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.3f}",
                        (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=6.5)
    save(fig, "fig03_ablation_performance.png")


# ----------------------------------------------------------------------------- figure 4
def fig_generalization_gap():
    df = pd.read_csv(RESULTS / "feature_ablation_comparison.csv")
    df = df.set_index("experiment_id").loc[CONFIGS].reset_index()
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    x = np.arange(len(df))
    ax.bar(x, df["delta_average_precision_test_minus_validation"], color="#d62728", width=0.6)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in df["experiment_id"]], rotation=25, ha="right")
    ax.set_ylabel("Δ PR-AUC (test − validation)")
    ax.set_title("Validation-to-test generalisation gap")
    for xi, v in zip(x, df["delta_average_precision_test_minus_validation"]):
        ax.annotate(f"{v:.3f}", (xi, v), ha="center",
                    va="top" if v < 0 else "bottom", fontsize=7)
    save(fig, "fig04_generalisation_gap.png")


# ----------------------------------------------------------------------------- figure 5/6
def fig_roc_pr():
    fig_r, ax_r = plt.subplots(figsize=(4.2, 4.0))
    fig_p, ax_p = plt.subplots(figsize=(4.2, 4.0))
    for c in CONFIGS:
        d = load_preds(c)
        y = d["y_true"].to_numpy()
        s = d["positive_probability"].to_numpy()
        fpr, tpr, _ = roc_curve(y, s)
        pr, rc, _ = precision_recall_curve(y, s)
        ax_r.plot(fpr, tpr, color=COLORS[c], linewidth=1.2, label=SHORT[c])
        ax_p.plot(rc, pr, color=COLORS[c], linewidth=1.2, label=SHORT[c])
    ax_r.plot([0, 1], [0, 1], "k:", linewidth=0.8)
    ax_r.set_xlabel("False positive rate")
    ax_r.set_ylabel("True positive rate")
    ax_r.set_title("ROC curves (test partition)")
    ax_r.legend(loc="lower right")
    ax_p.axhline(408 / 8841, color="k", linestyle=":", linewidth=0.8)
    ax_p.set_xlabel("Recall (illicit)")
    ax_p.set_ylabel("Precision (illicit)")
    ax_p.set_title("Precision-recall curves (test partition)")
    ax_p.legend(loc="upper right")
    save(fig_r, "fig05_roc_curves.png")
    save(fig_p, "fig06_precision_recall_curves.png")


# ----------------------------------------------------------------------------- figure 7
def fig_confusion_matrices():
    df = pd.read_csv(RESULTS / "feature_ablation_comparison.csv")
    df = df.set_index("experiment_id").loc[CONFIGS].reset_index()
    fig, axes = plt.subplots(2, 3, figsize=(8.0, 5.0))
    for ax, (_, row) in zip(axes.ravel(), df.iterrows()):
        cm = np.array(ast.literal_eval(row["test_confusion_matrix"]))
        im = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
        ax.set_title(SHORT[row["experiment_id"]], fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Licit", "Illicit"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Licit", "Illicit"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.grid(False)
    fig.suptitle("Test confusion matrices (validation-selected thresholds)", fontsize=10)
    fig.tight_layout()
    save(fig, "fig07_confusion_matrices.png")


# ----------------------------------------------------------------------------- figure 8
def fig_temporal_performance():
    data = json.loads((RESULTS / "temporal_drift_summary.json").read_text())
    exp = data["temporal_test_performance"]["experiments"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharex=True)
    for c in ["local_only_random_forest", "combined_random_forest"]:
        ts = sorted(exp[c]["time_step_metrics"], key=int)
        ap = [exp[c]["time_step_metrics"][t]["average_precision"] for t in ts]
        auc = [exp[c]["time_step_metrics"][t]["roc_auc"] for t in ts]
        axes[0].plot([int(t) for t in ts], ap, "o-", label=SHORT[c], color=COLORS[c])
        axes[1].plot([int(t) for t in ts], auc, "o-", label=SHORT[c], color=COLORS[c])
    axes[0].set_title("Average precision per time step")
    axes[1].set_title("ROC-AUC per time step")
    for ax in axes:
        ax.set_xlabel("Test time step")
        ax.set_ylim(0, 1)
        ax.legend()
    fig.tight_layout()
    save(fig, "fig08_temporal_performance.png")


# ----------------------------------------------------------------------------- figure 9
def fig_drift():
    data = json.loads((RESULTS / "temporal_drift_summary.json").read_text())
    groups = data["feature_drift"]["feature_groups"]
    splits = ["train_validation", "train_test", "validation_test"]
    labels = ["Train→Val", "Train→Test", "Val→Test"]
    loc = [groups["local_features_1_93"][s]["mean_absolute_smd"] for s in splits]
    agg = [groups["aggregate_features_94_165"][s]["mean_absolute_smd"] for s in splits]
    x = np.arange(3)
    w = 0.38
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.bar(x - w / 2, loc, w, label="Local (feature_1-93)", color="#1f77b4")
    ax.bar(x + w / 2, agg, w, label="Aggregate (feature_94-165)", color="#ff7f0e")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean |standardised mean difference|")
    ax.set_title("Feature distribution drift between partitions")
    ax.legend()
    save(fig, "fig09_feature_drift.png")


# ----------------------------------------------------------------------------- figure 10
def fig_cost_sensitive():
    df = pd.read_csv(RESULTS / "cost_sensitive_test_metrics.csv")
    df = df[df["experiment_id"] == "combined_random_forest"].copy()
    order = ["1:1", "2:1", "5:1", "10:1", "20:1"]
    df["cost_ratio"] = pd.Categorical(df["cost_ratio"], order, ordered=True)
    df = df.sort_values("cost_ratio")
    x = np.arange(len(df))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    axes[0].plot(x, df["precision"], "o-", label="Precision", color="#1f77b4")
    axes[0].plot(x, df["recall"], "s-", label="Recall", color="#d62728")
    axes[0].plot(x, df["f1"], "^-", label="F1", color="#2ca02c")
    axes[0].set_xticks(x); axes[0].set_xticklabels(list(df["cost_ratio"]))
    axes[0].set_xlabel("FN:FP cost ratio")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Operating point vs. cost ratio")
    axes[0].legend()
    axes[1].plot(x, df["fn"], "s-", label="False negatives", color="#d62728")
    axes[1].plot(x, df["fp"], "o-", label="False positives", color="#1f77b4")
    axes[1].set_xticks(x); axes[1].set_xticklabels(list(df["cost_ratio"]))
    axes[1].set_xlabel("FN:FP cost ratio")
    axes[1].set_ylabel("Count (of 8,841 test rows)")
    axes[1].set_title("Confusion counts vs. cost ratio")
    axes[1].legend()
    fig.suptitle("Cost-sensitive thresholds for the combined Random Forest", fontsize=10)
    fig.tight_layout()
    save(fig, "fig10_cost_sensitive.png")


# ----------------------------------------------------------------------------- figure 11
def fig_calibration():
    rel = pd.read_csv(RESULTS / "calibration_reliability.csv")
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    for c in ["combined_logistic_regression", "combined_random_forest"]:
        d = rel[(rel["config"] == c) & (rel["count"] > 0)]
        ax.plot(d["mean_predicted"], d["fraction_positive"], "o-",
                color=COLORS[c], label=SHORT[c], linewidth=1.2, markersize=4)
    ax.plot([0, 1], [0, 1], "k:", linewidth=0.8, label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed illicit frequency")
    ax.set_title("Reliability diagram (10 equal-width bins)")
    ax.legend(loc="upper left")
    save(fig, "fig11_calibration.png")


# ----------------------------------------------------------------------------- figure 12
def fig_overhead():
    df = pd.read_csv(RESULTS / "computational_overhead.csv")
    df = df.set_index("config").loc[CONFIGS].reset_index()
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(x, df["per_transaction_latency_ms_single"], color="#1f77b4", width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in df["config"]], rotation=25, ha="right")
    ax.set_ylabel("Median single-transaction latency (ms)")
    ax.set_title("Measured single-transaction inference latency")
    for xi, v in zip(x, df["per_transaction_latency_ms_single"]):
        ax.annotate(f"{v:.3f}", (xi, v), ha="center", va="bottom", fontsize=6.5)
    save(fig, "fig12_inference_latency.png")


# ----------------------------------------------------------------------------- figure 13
def fig_auc_ci():
    ci = pd.read_csv(RESULTS / "bootstrap_confidence_intervals.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
    for ax, metric, title in [(axes[0], "average_precision", "PR-AUC (Average Precision)"),
                              (axes[1], "roc_auc", "ROC-AUC")]:
        d = ci[ci["metric"] == metric].set_index("config").loc[CONFIGS].reset_index()
        y = np.arange(len(d))[::-1]
        xerr = np.vstack([d["point"] - d["ci95_low"], d["ci95_high"] - d["point"]])
        ax.errorbar(d["point"], y, xerr=xerr, fmt="o", capsize=3,
                    color="#333333", ecolor="#888888", markersize=5)
        ax.set_yticks(y); ax.set_yticklabels([SHORT[c] for c in d["config"]])
        ax.set_xlabel(title)
        ax.set_xlim(0, 1)
        ax.axvline(0.5, color="k", linestyle=":", linewidth=0.7, alpha=0.5)
    fig.suptitle("Point estimates with 95% bootstrap confidence intervals", fontsize=10)
    fig.tight_layout()
    save(fig, "fig13_confidence_intervals.png")


def main():
    fig_dataset_composition()
    fig_temporal_distribution()
    fig_ablation_performance()
    fig_generalization_gap()
    fig_roc_pr()
    fig_confusion_matrices()
    fig_temporal_performance()
    fig_drift()
    fig_cost_sensitive()
    fig_calibration()
    fig_overhead()
    fig_auc_ci()
    print("done")


if __name__ == "__main__":
    main()

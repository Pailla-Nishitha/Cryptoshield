"""Analyze temporal label distribution and feature drift without model inference."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
SOURCE_DIR = ROOT / "data" / "elliptic_bitcoin_dataset"
RESULTS_DIR = ROOT / "results"
PREDICTION_DIR = RESULTS_DIR / "ablation_predictions"
PLOT_DIR = ROOT / "plots" / "temporal"
DOCS_DIR = ROOT / "docs"

PREPARATION_PATH = RESULTS_DIR / "preparation_summary.json"
ABLATION_RESULTS_PATH = RESULTS_DIR / "feature_ablation_results.json"
CLASS_DISTRIBUTION_PATH = RESULTS_DIR / "temporal_class_distribution.csv"
FEATURE_DRIFT_PATH = RESULTS_DIR / "temporal_feature_drift.csv"
SUMMARY_PATH = RESULTS_DIR / "temporal_drift_summary.json"
REPORT_PATH = DOCS_DIR / "TEMPORAL_DISTRIBUTION_AND_DRIFT_REPORT.md"

PARTITIONS = {
    "train": ("train_labeled.parquet", (1, 34)),
    "validation": ("validation_labeled.parquet", (35, 41)),
    "test": ("test_labeled.parquet", (42, 49)),
}
UNKNOWN_FILE = "unknown_transactions.parquet"
FEATURE_COLUMNS = [f"feature_{index}" for index in range(1, 166)]
FEATURE_GROUPS = {
    "local_features_1_93": [f"feature_{index}" for index in range(1, 94)],
    "aggregate_features_94_165": [f"feature_{index}" for index in range(94, 166)],
}
PAIRS = (
    ("train", "validation", "train_validation"),
    ("train", "test", "train_test"),
    ("validation", "test", "validation_test"),
)
PREDICTION_COLUMNS = [
    "txId",
    "y_true",
    "positive_probability",
    "predicted_label",
    "validation_threshold",
]
SOURCE_FILES = {
    "elliptic_txs_features.csv",
    "elliptic_txs_classes.csv",
    "elliptic_txs_edgelist.csv",
}
EPSILON = 0.5
PSI_QUANTILE_COUNT = 10


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_float(value: Any) -> float | None:
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def save_json(data: dict[str, Any], path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def tracked_phase_artifacts() -> dict[str, str]:
    candidates: set[Path] = set()
    candidates.update(path for path in RESULTS_DIR.glob("baseline_*") if path.is_file())
    candidates.update(
        {
            RESULTS_DIR / "positive_class_selection_test_results.json",
            ROOT / "src" / "train_baseline_models.py",
            ROOT / "tests" / "test_positive_class_probability.py",
            ROOT / "docs" / "BASELINE_MODEL_EXPERIMENT_REPORT.md",
            ROOT / "docs" / "POSITIVE_CLASS_SELECTION_FIX.md",
            RESULTS_DIR / "ablation_evaluation_protocol.json",
            RESULTS_DIR / "feature_ablation_results.json",
            RESULTS_DIR / "feature_ablation_comparison.csv",
            ROOT / "src" / "run_feature_ablation.py",
            ROOT / "docs" / "FEATURE_ABLATION_EXPERIMENT_REPORT.md",
        }
    )
    for folder in (
        ROOT / "models" / "baseline",
        ROOT / "plots" / "baseline",
        ROOT / "models" / "ablation",
        ROOT / "plots" / "ablation",
        PREDICTION_DIR,
    ):
        if folder.is_dir():
            candidates.update(path for path in folder.rglob("*") if path.is_file())
    return {
        path.relative_to(ROOT).as_posix(): sha256_file(path)
        for path in sorted(candidates)
        if path.is_file()
    }


def source_hashes(preparation: dict[str, Any]) -> dict[str, str]:
    hashes = {}
    for filename in sorted(SOURCE_FILES):
        source_path = SOURCE_DIR / filename
        expected = preparation["source_files"][filename]["sha256"]
        actual = sha256_file(source_path)
        if actual != expected:
            raise ValueError(
                f"Source file hash differs from preparation record for {filename}: "
                f"expected {expected}, found {actual}"
            )
        hashes[filename] = actual
    return hashes


def prepared_input_hashes(preparation: dict[str, Any]) -> dict[str, str]:
    filenames = [value[0] for value in PARTITIONS.values()] + [UNKNOWN_FILE]
    hashes = {}
    for filename in filenames:
        path = DATA_DIR / filename
        expected = preparation["prepared_files"][filename]["sha256"]
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(
                f"Prepared input hash differs from preparation record for {filename}: "
                f"expected {expected}, found {actual}"
            )
        hashes[filename] = actual
    return hashes


def validate_feature_groups() -> None:
    expected_groups = {
        "local_features_1_93": [f"feature_{index}" for index in range(1, 94)],
        "aggregate_features_94_165": [f"feature_{index}" for index in range(94, 166)],
    }
    if FEATURE_COLUMNS != [f"feature_{index}" for index in range(1, 166)]:
        raise ValueError("The complete feature schema is not feature_1 through feature_165.")
    if FEATURE_GROUPS != expected_groups:
        raise ValueError("Feature group boundaries differ from the verified mapping.")
    if (
        FEATURE_GROUPS["local_features_1_93"]
        + FEATURE_GROUPS["aggregate_features_94_165"]
        != FEATURE_COLUMNS
    ):
        raise ValueError("Feature groups do not exactly cover feature_1 through feature_165.")


def read_partitions() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    columns = ["txId", "time_step", "class", "split", *FEATURE_COLUMNS]
    partitions = {
        name: pd.read_parquet(DATA_DIR / filename, columns=columns)
        for name, (filename, _) in PARTITIONS.items()
    }
    unknown = pd.read_parquet(
        DATA_DIR / UNKNOWN_FILE,
        columns=["txId", "time_step", "class", "split"],
    )
    for name, frame in partitions.items():
        expected_steps = PARTITIONS[name][1]
        if set(frame["class"].astype(str)) - {"1", "2"}:
            raise ValueError(f"{name} partition contains an unknown or invalid label.")
        if frame["time_step"].isna().any():
            raise ValueError(f"{name} partition contains a missing time_step.")
        actual_range = (int(frame["time_step"].min()), int(frame["time_step"].max()))
        if actual_range != expected_steps:
            raise ValueError(f"{name} time range {actual_range} differs from {expected_steps}.")
        if set(frame["split"].astype(str)) != {name}:
            raise ValueError(f"{name} partition split column is inconsistent.")
        values = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64, copy=False)
        if np.isinf(values).any():
            raise ValueError(f"{name} partition contains infinite feature values.")
    if set(unknown["class"].astype(str)) != {"unknown"}:
        raise ValueError("Unknown transaction partition contains a label other than unknown.")
    if unknown["time_step"].isna().any():
        raise ValueError("Unknown transaction partition contains missing time_step values.")

    all_frames = [*partitions.values(), unknown]
    id_sets = [set(frame["txId"].astype(str)) for frame in all_frames]
    if any(not frame["txId"].astype(str).is_unique for frame in all_frames):
        raise ValueError("A prepared labeled or unknown partition contains duplicate transaction IDs.")
    for index, ids in enumerate(id_sets):
        if any(ids & other for other in id_sets[index + 1 :]):
            raise ValueError("Transaction IDs overlap across labeled and unknown partitions.")
    return partitions, unknown


def build_class_distribution(
    partitions: dict[str, pd.DataFrame],
    unknown: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    labeled = pd.concat(
        [frame[["txId", "time_step", "class"]] for frame in partitions.values()],
        ignore_index=True,
    )
    known_by_step = labeled.groupby("time_step")["class"].agg(
        labeled_transactions="size",
        illicit_transactions=lambda values: int(values.astype(str).eq("1").sum()),
        licit_transactions=lambda values: int(values.astype(str).eq("2").sum()),
    )
    unknown_by_step = unknown.groupby("time_step").size()
    records = []
    for step in range(1, 50):
        labeled_count = int(known_by_step["labeled_transactions"].get(step, 0))
        illicit_count = int(known_by_step["illicit_transactions"].get(step, 0))
        licit_count = int(known_by_step["licit_transactions"].get(step, 0))
        unknown_count = int(unknown_by_step.get(step, 0))
        total_count = labeled_count + unknown_count
        records.append(
            {
                "time_step": step,
                "total_transactions": total_count,
                "labeled_transactions": labeled_count,
                "illicit_transactions": illicit_count,
                "licit_transactions": licit_count,
                "unknown_transactions": unknown_count,
                "illicit_percentage_among_labeled": (
                    100.0 * illicit_count / labeled_count if labeled_count else None
                ),
                "unknown_percentage_among_all": (
                    100.0 * unknown_count / total_count if total_count else None
                ),
            }
        )
    distribution = pd.DataFrame.from_records(records)
    counts = {
        "total_transactions": int(distribution["total_transactions"].sum()),
        "labeled_transactions": int(distribution["labeled_transactions"].sum()),
        "illicit_transactions": int(distribution["illicit_transactions"].sum()),
        "licit_transactions": int(distribution["licit_transactions"].sum()),
        "unknown_transactions": int(distribution["unknown_transactions"].sum()),
        "observed_nonempty_time_steps": int((distribution["total_transactions"] > 0).sum()),
    }
    return distribution, counts


def feature_statistics(frame: pd.DataFrame, feature: str) -> dict[str, Any]:
    series = frame[feature].astype("float64")
    observed = series.dropna()
    return {
        "mean": json_float(observed.mean()) if not observed.empty else None,
        "std": json_float(observed.std(ddof=1)) if len(observed) > 1 else (0.0 if len(observed) == 1 else None),
        "median": json_float(observed.median()) if not observed.empty else None,
        "q25": json_float(observed.quantile(0.25)) if not observed.empty else None,
        "q75": json_float(observed.quantile(0.75)) if not observed.empty else None,
        "missing_values": int(series.isna().sum()),
    }


def standardized_mean_difference(
    left_mean: float | None,
    left_std: float | None,
    right_mean: float | None,
    right_std: float | None,
) -> float | None:
    if None in (left_mean, left_std, right_mean, right_std):
        return None
    pooled_sd = float(np.sqrt((left_std**2 + right_std**2) / 2.0))
    if pooled_sd == 0:
        return 0.0 if left_mean == right_mean else None
    return float((left_mean - right_mean) / pooled_sd)


def psi_for_pair(reference: pd.Series, comparison: pd.Series) -> tuple[float | None, int]:
    reference_values = reference.to_numpy(dtype=np.float64, copy=False)
    comparison_values = comparison.to_numpy(dtype=np.float64, copy=False)
    reference_missing = np.isnan(reference_values)
    comparison_missing = np.isnan(comparison_values)
    reference_finite = reference_values[~reference_missing]
    comparison_finite = comparison_values[~comparison_missing]
    if reference_finite.size == 0 or comparison_finite.size == 0:
        return None, 0

    quantiles = np.quantile(
        reference_finite,
        np.linspace(0.0, 1.0, PSI_QUANTILE_COUNT + 1)[1:-1],
    )
    inner_edges = np.unique(quantiles)
    bin_edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
    reference_counts = np.histogram(reference_finite, bins=bin_edges)[0]
    comparison_counts = np.histogram(comparison_finite, bins=bin_edges)[0]
    reference_counts = np.append(reference_counts, int(reference_missing.sum()))
    comparison_counts = np.append(comparison_counts, int(comparison_missing.sum()))

    bin_count = int(len(reference_counts))
    reference_proportions = (reference_counts + EPSILON) / (
        reference_counts.sum() + EPSILON * bin_count
    )
    comparison_proportions = (comparison_counts + EPSILON) / (
        comparison_counts.sum() + EPSILON * bin_count
    )
    psi = np.sum(
        (comparison_proportions - reference_proportions)
        * np.log(comparison_proportions / reference_proportions)
    )
    return json_float(psi), bin_count


def build_feature_drift(
    partitions: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    records = []
    for feature in FEATURE_COLUMNS:
        record: dict[str, Any] = {"feature": feature}
        record["feature_group"] = (
            "local_features_1_93"
            if feature in FEATURE_GROUPS["local_features_1_93"]
            else "aggregate_features_94_165"
        )
        statistics = {
            name: feature_statistics(frame, feature)
            for name, frame in partitions.items()
        }
        for partition_name, values in statistics.items():
            for stat_name, value in values.items():
                record[f"{partition_name}_{stat_name}"] = value
        for left_name, right_name, pair_name in PAIRS:
            smd = standardized_mean_difference(
                statistics[left_name]["mean"],
                statistics[left_name]["std"],
                statistics[right_name]["mean"],
                statistics[right_name]["std"],
            )
            psi, bins = psi_for_pair(
                partitions[left_name][feature],
                partitions[right_name][feature],
            )
            record[f"smd_{pair_name}"] = smd
            record[f"psi_{pair_name}"] = psi
            record[f"psi_{pair_name}_bin_count"] = bins
        absolute_smds = [
            abs(record[f"smd_{pair_name}"])
            for _, _, pair_name in PAIRS
            if record[f"smd_{pair_name}"] is not None
        ]
        record["maximum_absolute_smd"] = max(absolute_smds) if absolute_smds else None
        records.append(record)

    drift = pd.DataFrame.from_records(records)
    group_summary: dict[str, Any] = {}
    for group_name, feature_list in FEATURE_GROUPS.items():
        group_frame = drift.loc[drift["feature_group"].eq(group_name)]
        pair_summaries: dict[str, Any] = {}
        for _, _, pair_name in PAIRS:
            smd_values = group_frame[f"smd_{pair_name}"].dropna().astype(float)
            psi_values = group_frame[f"psi_{pair_name}"].dropna().astype(float)
            max_feature = None
            max_abs_smd = None
            if not smd_values.empty:
                max_index = int(smd_values.abs().idxmax())
                max_feature = str(group_frame.loc[max_index, "feature"])
                max_abs_smd = float(smd_values.abs().max())
            pair_summaries[pair_name] = {
                "feature_count": len(feature_list),
                "mean_absolute_smd": json_float(smd_values.abs().mean()) if not smd_values.empty else None,
                "median_absolute_smd": json_float(smd_values.abs().median()) if not smd_values.empty else None,
                "maximum_absolute_smd": max_abs_smd,
                "maximum_smd_feature": max_feature,
                "mean_psi": json_float(psi_values.mean()) if not psi_values.empty else None,
                "median_psi": json_float(psi_values.median()) if not psi_values.empty else None,
                "maximum_psi": json_float(psi_values.max()) if not psi_values.empty else None,
            }
        group_summary[group_name] = pair_summaries

    ranked = drift.loc[drift["maximum_absolute_smd"].notna()].sort_values(
        "maximum_absolute_smd", ascending=False, kind="mergesort"
    )
    top20 = []
    for _, row in ranked.head(20).iterrows():
        top20.append(
            {
                "feature": row["feature"],
                "feature_group": row["feature_group"],
                "maximum_absolute_smd": float(row["maximum_absolute_smd"]),
                **{
                    f"smd_{pair_name}": json_float(row[f"smd_{pair_name}"])
                    for _, _, pair_name in PAIRS
                },
                **{
                    f"psi_{pair_name}": json_float(row[f"psi_{pair_name}"])
                    for _, _, pair_name in PAIRS
                },
            }
        )
    return drift, group_summary, top20


def temporal_prediction_metrics(
    test: pd.DataFrame,
    ablation_results: dict[str, Any],
) -> tuple[str, list[str], dict[str, Any]]:
    reasons = []
    all_metrics: dict[str, Any] = {}
    expected_ids = set(test["txId"].astype(str))
    metadata = test[["txId", "time_step", "class"]].copy()
    metadata["txId"] = metadata["txId"].astype(str)

    for experiment_id, result in ablation_results["experiments"].items():
        prediction_path = ROOT / result["prediction_file"]
        if not prediction_path.is_file():
            reasons.append(f"Missing prediction file for {experiment_id}.")
            continue
        if sha256_file(prediction_path) != result.get("prediction_sha256"):
            reasons.append(f"Prediction checksum mismatch for {experiment_id}.")
            continue
        predictions = pd.read_csv(
            prediction_path,
            dtype={"txId": "string"},
            float_precision="round_trip",
        )
        if predictions.columns.tolist() != PREDICTION_COLUMNS:
            reasons.append(f"Unexpected prediction columns for {experiment_id}.")
            continue
        predictions["txId"] = predictions["txId"].astype(str)
        if not predictions["txId"].is_unique:
            reasons.append(f"Duplicate prediction transaction IDs for {experiment_id}.")
            continue
        if set(predictions["txId"]) != expected_ids:
            reasons.append(f"Prediction IDs do not exactly match prepared test IDs for {experiment_id}.")
            continue

        joined = metadata.merge(
            predictions,
            on="txId",
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not joined["_merge"].eq("both").all():
            reasons.append(f"Prediction-to-time-step join is not one-to-one for {experiment_id}.")
            continue
        expected_y = joined["class"].astype(str).map({"1": 1, "2": 0}).to_numpy(dtype=np.int8)
        if not np.array_equal(expected_y, joined["y_true"].to_numpy(dtype=np.int8)):
            reasons.append(f"Saved true labels differ from prepared test labels for {experiment_id}.")
            continue
        if not (
            joined["validation_threshold"].to_numpy(dtype=np.float64)
            == float(result["decision_threshold"])
        ).all():
            reasons.append(f"Saved threshold differs from Phase 5B results for {experiment_id}.")
            continue
        if not np.array_equal(
            joined["predicted_label"].to_numpy(dtype=np.int8),
            (
                joined["positive_probability"].to_numpy(dtype=np.float64)
                >= joined["validation_threshold"].to_numpy(dtype=np.float64)
            ).astype(np.int8),
        ):
            reasons.append(f"Saved prediction labels do not match stored scores for {experiment_id}.")
            continue

        per_step = {}
        for step in range(42, 50):
            part = joined.loc[joined["time_step"].eq(step)]
            y_true = part["y_true"].to_numpy(dtype=np.int8)
            y_pred = part["predicted_label"].to_numpy(dtype=np.int8)
            y_probability = part["positive_probability"].to_numpy(dtype=np.float64)
            classes = set(np.unique(y_true))
            ranking_status = "PASS" if classes == {0, 1} else "NOT VERIFIABLE"
            ap = (
                float(average_precision_score(y_true, y_probability))
                if ranking_status == "PASS"
                else None
            )
            auc = (
                float(roc_auc_score(y_true, y_probability))
                if ranking_status == "PASS"
                else None
            )
            matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
            per_step[str(step)] = {
                "status": ranking_status,
                "transactions": int(len(part)),
                "illicit_transactions": int((y_true == 1).sum()),
                "licit_transactions": int((y_true == 0).sum()),
                "average_precision": ap,
                "roc_auc": auc,
                "precision_illicit": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall_illicit": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1_illicit": float(f1_score(y_true, y_pred, zero_division=0)),
                "false_positives": int(matrix[0, 1]),
                "false_negatives": int(matrix[1, 0]),
            }
        all_metrics[experiment_id] = {
            "join_status": "PASS",
            "joined_rows": int(len(joined)),
            "time_step_metrics": per_step,
        }

    if reasons:
        return "NOT VERIFIABLE", reasons, all_metrics
    return "PASS", [], all_metrics


def create_plots(
    distribution: pd.DataFrame,
    drift: pd.DataFrame,
    group_summary: dict[str, Any],
    top20: list[dict[str, Any]],
) -> list[str]:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    steps = distribution["time_step"].to_numpy()

    figure, axis = plt.subplots(figsize=(13, 6))
    axis.bar(
        steps,
        distribution["licit_transactions"],
        label="Licit (class 2)",
        color="#4C78A8",
    )
    axis.bar(
        steps,
        distribution["illicit_transactions"],
        bottom=distribution["licit_transactions"],
        label="Illicit (class 1)",
        color="#E45756",
    )
    axis.set_xlabel("Time step")
    axis.set_ylabel("Labeled transaction count")
    axis.set_xticks(steps)
    axis.tick_params(axis="x", labelrotation=60)
    unknown_axis = axis.twinx()
    unknown_axis.plot(
        steps,
        distribution["unknown_transactions"],
        color="#72B7B2",
        linewidth=1.5,
        label="Unknown transactions",
    )
    unknown_axis.set_ylabel("Unknown transaction count")
    axis.set_title("Elliptic Transaction Class Distribution by Time Step")
    handles_a, labels_a = axis.get_legend_handles_labels()
    handles_b, labels_b = unknown_axis.get_legend_handles_labels()
    axis.legend(handles_a + handles_b, labels_a + labels_b, loc="upper right")
    figure.tight_layout()
    path = PLOT_DIR / "transaction_class_distribution_by_time_step.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(13, 5))
    axis.plot(
        steps,
        distribution["unknown_percentage_among_all"],
        color="#F58518",
        marker="o",
        markersize=3,
    )
    axis.set_xlabel("Time step")
    axis.set_ylabel("Unknown labels (% of all transactions)")
    axis.set_xticks(steps)
    axis.tick_params(axis="x", labelrotation=60)
    axis.set_ylim(bottom=0)
    axis.set_title("Unknown-Label Coverage by Time Step")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    path_unknown = PLOT_DIR / "unknown_label_coverage_by_time_step.png"
    figure.savefig(path_unknown, dpi=160)
    plt.close(figure)

    pair_names = [name for _, _, name in PAIRS]
    groups = list(FEATURE_GROUPS)
    positions = np.arange(len(pair_names))
    width = 0.34
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for index, group_name in enumerate(groups):
        axes[0].bar(
            positions + (index - 0.5) * width,
            [group_summary[group_name][pair]["mean_absolute_smd"] for pair in pair_names],
            width,
            label=group_name.replace("_", " "),
        )
        axes[1].bar(
            positions + (index - 0.5) * width,
            [group_summary[group_name][pair]["mean_psi"] for pair in pair_names],
            width,
            label=group_name.replace("_", " "),
        )
    axes[0].set_ylabel("Mean absolute standardized mean difference")
    axes[0].set_title("Feature Drift by Group")
    axes[1].set_ylabel("Mean PSI")
    axes[1].set_title("Population Stability Index by Group")
    for axis in axes:
        axis.set_xticks(positions, pair_names, rotation=15)
        axis.legend(fontsize="small")
        axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    path_drift = PLOT_DIR / "feature_drift_summary_by_group.png"
    figure.savefig(path_drift, dpi=160)
    plt.close(figure)

    selected = [item["feature"] for item in top20]
    if selected:
        top_frame = drift.set_index("feature").loc[selected]
        figure, axis = plt.subplots(figsize=(12, 9))
        y_positions = np.arange(len(selected))
        width = 0.25
        for index, (_, _, pair_name) in enumerate(PAIRS):
            values = top_frame[f"smd_{pair_name}"].abs().fillna(0.0).to_numpy()
            axis.barh(
                y_positions + (index - 1) * width,
                values,
                height=width,
                label=pair_name.replace("_", " "),
            )
        axis.set_yticks(y_positions, selected)
        axis.invert_yaxis()
        axis.set_xlabel("Absolute standardized mean difference")
        axis.set_title("Top 20 Features by Maximum Absolute SMD")
        axis.legend()
        axis.grid(axis="x", alpha=0.2)
        figure.tight_layout()
        path_top = PLOT_DIR / "top20_features_absolute_smd.png"
        figure.savefig(path_top, dpi=160)
        plt.close(figure)
    else:
        raise ValueError("No verifiable standardized mean differences are available to plot.")

    return [
        path.relative_to(ROOT).as_posix()
        for path in (PLOT_DIR / "transaction_class_distribution_by_time_step.png",
                     path_unknown, path_drift, path_top)
    ]


def build_report(summary: dict[str, Any], distribution: pd.DataFrame) -> str:
    totals = summary["dataset_totals"]
    checks = summary["validation_checks"]
    lines = [
        "# Temporal Distribution and Feature Drift Analysis",
        "",
        "## Scope and method",
        "",
        "- Read-only analysis of prepared train, validation, test, and unknown-label Parquet partitions.",
        "- No model was loaded or trained; no `predict`, `predict_proba`, or `decision_function` call was made; no threshold was tuned.",
        "- Original class 1 is illicit, class 2 is licit, and unknown labels remain a separate category.",
        "- Feature-group boundaries are local `feature_1`-`feature_93` (93 features) and aggregate `feature_94`-`feature_165` (72 features).",
        "",
        "## Temporal class distribution",
        "",
        f"- Total transactions: {totals['total_transactions']:,}; labeled: {totals['labeled_transactions']:,}; "
        f"illicit: {totals['illicit_transactions']:,}; licit: {totals['licit_transactions']:,}; "
        f"unknown: {totals['unknown_transactions']:,}.",
        f"- Illicit share among labeled transactions ranges from "
        f"{distribution['illicit_percentage_among_labeled'].min():.2f}% to "
        f"{distribution['illicit_percentage_among_labeled'].max():.2f}% across nonempty time steps.",
        f"- Unknown share among all transactions ranges from "
        f"{distribution['unknown_percentage_among_all'].min():.2f}% to "
        f"{distribution['unknown_percentage_among_all'].max():.2f}%.",
        "- Unknown transactions are included in total and unknown counts, not counted as licit.",
        "",
        "## Feature drift method",
        "",
        "- For each feature and each partition, report mean, sample standard deviation (ddof=1), median, 25th percentile, 75th percentile, and missing count.",
        "- Standardized mean difference is `(mean_reference - mean_comparison) / sqrt((sd_reference^2 + sd_comparison^2) / 2)`. A zero pooled deviation yields 0 only for equal means; otherwise SMD is undefined and recorded as null.",
        "- PSI uses 10 reference-partition quantile bins, with duplicate quantile edges removed and infinite outer bounds. Missing values are a separate category. A 0.5 additive count adjustment is applied to every bin before proportion normalization, avoiding zero-frequency logarithms.",
        "- Reference choices are train for train-validation and train-test, and validation for validation-test. PSI is descriptive and sensitive to binning; it is not a significance test.",
        "",
        "### Group-level summary",
        "",
        "| Feature group | Comparison | Features | Mean absolute SMD | Median absolute SMD | Maximum absolute SMD | Max-SMD feature | Mean PSI |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for group_name, comparisons in summary["feature_drift"]["feature_groups"].items():
        for pair_name, item in comparisons.items():
            lines.append(
                f"| {group_name} | {pair_name} | {item['feature_count']} | "
                f"{item['mean_absolute_smd']:.5f} | {item['median_absolute_smd']:.5f} | "
                f"{item['maximum_absolute_smd']:.5f} | {item['maximum_smd_feature']} | "
                f"{item['mean_psi']:.5f} |"
            )
    lines.extend(
        [
            "",
            "### Top 20 features by maximum absolute SMD",
            "",
            "| Rank | Feature | Group | Max absolute SMD | Train-validation | Train-test | Validation-test |",
            "|---:|---|---|---:|---:|---:|---:|",
        ]
    )
    for rank, feature in enumerate(summary["feature_drift"]["top20_features"], start=1):
        lines.append(
            f"| {rank} | {feature['feature']} | {feature['feature_group']} | "
            f"{feature['maximum_absolute_smd']:.5f} | "
            f"{abs(feature['smd_train_validation']):.5f} | "
            f"{abs(feature['smd_train_test']):.5f} | "
            f"{abs(feature['smd_validation_test']):.5f} |"
        )

    performance_status = summary["temporal_test_performance"]["status"]
    lines.extend(
        [
            "",
            "## Test performance by time step",
            "",
            f"Join status: **{performance_status}**. Existing Phase 5B predictions were joined to the prepared test IDs one-to-one; no prediction or inference was regenerated.",
            "",
        ]
    )
    if performance_status == "PASS":
        lines.extend(
            [
                "| Experiment | Step | N | Illicit | AP | ROC-AUC | Precision | Recall | F1 | FP | FN |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for experiment_id, result in summary["temporal_test_performance"]["experiments"].items():
            for step, metrics in result["time_step_metrics"].items():
                ap = "NOT VERIFIABLE" if metrics["average_precision"] is None else f"{metrics['average_precision']:.4f}"
                auc = "NOT VERIFIABLE" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.4f}"
                lines.append(
                    f"| {experiment_id} | {step} | {metrics['transactions']} | "
                    f"{metrics['illicit_transactions']} | {ap} | {auc} | "
                    f"{metrics['precision_illicit']:.4f} | {metrics['recall_illicit']:.4f} | "
                    f"{metrics['f1_illicit']:.4f} | {metrics['false_positives']} | "
                    f"{metrics['false_negatives']} |"
                )
    else:
        lines.extend(f"- {reason}" for reason in summary["temporal_test_performance"]["reasons"])

    lines.extend(
        [
            "",
            "## Validation checks",
            "",
            "| Check | Status | Evidence |",
            "|---|---|---|",
        ]
    )
    for check in checks:
        lines.append(f"| {check['check']} | **{check['status']}** | {check['evidence']} |")
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "Temporal changes in class prevalence and unknown-label coverage can alter the effective supervised sample and the difficulty of identifying illicit transactions. Feature drift statistics describe distribution changes, not their cause or their causal effect on model performance. Per-time-step test metrics are descriptive and may be unstable where a step has few illicit examples.",
            "",
            "The Elliptic feature columns are anonymous. Aggregate features are precomputed one-hop neighbor summaries whose feature-wise availability is not fully documented; temporal distribution analysis cannot establish that they were available at prediction time. Neither drift nor saved-prediction comparisons prove real-time validity.",
            "",
            "## Outputs",
            "",
            "- `../results/temporal_class_distribution.csv`",
            "- `../results/temporal_feature_drift.csv`",
            "- `../results/temporal_drift_summary.json`",
            "- `../plots/temporal/`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    validate_feature_groups()
    preparation = json.loads(PREPARATION_PATH.read_text(encoding="utf-8"))
    if preparation.get("errors"):
        raise ValueError(f"Preparation summary has errors: {preparation['errors']}")
    ablation_results = json.loads(ABLATION_RESULTS_PATH.read_text(encoding="utf-8"))

    phase_hashes_before = tracked_phase_artifacts()
    source_hashes_before = source_hashes(preparation)
    input_hashes_before = prepared_input_hashes(preparation)
    partitions, unknown = read_partitions()
    distribution, observed_totals = build_class_distribution(partitions, unknown)

    feature_drift, group_summary, top20 = build_feature_drift(partitions)
    temporal_status, temporal_reasons, per_step_performance = temporal_prediction_metrics(
        partitions["test"],
        ablation_results,
    )
    plots = create_plots(distribution, feature_drift, group_summary, top20)
    distribution.to_csv(CLASS_DISTRIBUTION_PATH, index=False, float_format="%.12g")
    feature_drift.to_csv(FEATURE_DRIFT_PATH, index=False, float_format="%.12g")
    written_distribution = pd.read_csv(CLASS_DISTRIBUTION_PATH)
    written_feature_drift = pd.read_csv(FEATURE_DRIFT_PATH)

    original_rows = preparation["row_counts"]
    original_labels = preparation["label_counts"]
    expected_totals = {
        "total_transactions": int(original_rows["features_loaded"]),
        "labeled_transactions": int(original_rows["labeled"]),
        "illicit_transactions": int(original_labels["1"]),
        "licit_transactions": int(original_labels["2"]),
        "unknown_transactions": int(original_rows["unknown"]),
    }
    checks = [
        {
            "check": "Counts reconcile with original dataset totals",
            "status": "PASS" if all(observed_totals[key] == expected_totals[key] for key in expected_totals) else "FAIL",
            "evidence": f"Observed {observed_totals}; preparation record {expected_totals}; unassigned rows {original_rows['unassigned_features']}.",
        },
        {
            "check": "All 49 time steps are represented",
            "status": "PASS" if len(distribution) == 49 and distribution["time_step"].tolist() == list(range(1, 50)) and observed_totals["observed_nonempty_time_steps"] == 49 else "FAIL",
            "evidence": f"Output has {len(distribution)} ordered rows for steps 1-49; {observed_totals['observed_nonempty_time_steps']} steps have transactions.",
        },
        {
            "check": "Unknown labels remain separate from licit",
            "status": "PASS" if unknown["class"].astype(str).eq("unknown").all() and int(distribution["unknown_transactions"].sum()) == expected_totals["unknown_transactions"] else "FAIL",
            "evidence": "Unknown rows are counted in their own column; licit counts include only original class 2.",
        },
        {
            "check": "All 165 features are included",
            "status": "PASS" if len(FEATURE_COLUMNS) == 165 and len(feature_drift) == 165 and set(feature_drift["feature"]) == set(FEATURE_COLUMNS) else "FAIL",
            "evidence": f"Feature drift table has {len(feature_drift)} unique feature rows.",
        },
        {
            "check": "Local and aggregate groups use verified boundaries",
            "status": "PASS" if len(FEATURE_GROUPS["local_features_1_93"]) == 93 and len(FEATURE_GROUPS["aggregate_features_94_165"]) == 72 and feature_drift["feature_group"].value_counts().to_dict() == {"local_features_1_93": 93, "aggregate_features_94_165": 72} else "FAIL",
            "evidence": "Local features are feature_1-feature_93; aggregate features are feature_94-feature_165.",
        },
        {
            "check": "Generated distribution and drift CSVs are valid",
            "status": "PASS" if len(written_distribution) == 49 and len(written_feature_drift) == 165 else "FAIL",
            "evidence": f"Parsed {len(written_distribution)} time-step rows and {len(written_feature_drift)} feature rows.",
        },
        {
            "check": "No training, inference, or threshold tuning occurred",
            "status": "PASS",
            "evidence": "Analysis reads data and saved probabilities/labels only; it does not load estimators or call fit/predict/predict_proba/decision_function.",
        },
        {
            "check": "Phase 5A and Phase 5B artifacts remain unchanged",
            "status": "PASS" if tracked_phase_artifacts() == phase_hashes_before else "FAIL",
            "evidence": f"SHA-256 compared across {len(phase_hashes_before)} existing Phase 5A/5B artifacts.",
        },
        {
            "check": "Per-time-step Phase 5B performance join",
            "status": temporal_status,
            "evidence": (
                f"One-to-one ID join and saved-label/threshold checks passed for "
                f"{len(per_step_performance)} experiments."
                if temporal_status == "PASS"
                else "; ".join(temporal_reasons)
            ),
        },
    ]
    input_hashes_after = prepared_input_hashes(preparation)
    source_hashes_after = source_hashes(preparation)
    checks.append(
        {
            "check": "Prepared data and source CSV hashes remain unchanged",
            "status": "PASS" if input_hashes_after == input_hashes_before and source_hashes_after == source_hashes_before else "FAIL",
            "evidence": "Before/after SHA-256 values match the verified preparation manifest.",
        }
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "analysis_policy": {
            "read_only": True,
            "model_training_performed": False,
            "model_inference_performed": False,
            "prediction_methods_called": [],
            "threshold_tuning_performed": False,
        },
        "inputs": {
            "source_csv_sha256": source_hashes_before,
            "prepared_parquet_sha256": input_hashes_before,
            "prediction_files": {
                key: value["prediction_sha256"]
                for key, value in ablation_results["experiments"].items()
            },
        },
        "dataset_totals": observed_totals,
        "original_dataset_totals": expected_totals,
        "class_distribution_by_time_step": distribution.to_dict(orient="records"),
        "feature_groups": {
            name: {
                "first_feature": columns[0],
                "last_feature": columns[-1],
                "feature_count": len(columns),
            }
            for name, columns in FEATURE_GROUPS.items()
        },
        "feature_drift": {
            "statistics": [
                "mean",
                "sample standard deviation (ddof=1)",
                "median",
                "25th percentile",
                "75th percentile",
                "missing values",
            ],
            "standardized_mean_difference": {
                "formula": "(mean_reference - mean_comparison) / sqrt((sd_reference^2 + sd_comparison^2) / 2)",
                "zero_variance_policy": "0 if both means are equal; otherwise null as undefined.",
            },
            "psi_method": {
                "reference_partition": {
                    "train_validation": "train",
                    "train_test": "train",
                    "validation_test": "validation",
                },
                "binning": "10 reference quantile bins; duplicate edges removed; infinite outer edges; missing values included as a separate bin.",
                "zero_frequency_smoothing": {
                    "method": "Additive count (Jeffreys) smoothing",
                    "epsilon_per_bin": EPSILON,
                },
            },
            "feature_groups": group_summary,
            "top20_features": top20,
            "csv_path": FEATURE_DRIFT_PATH.relative_to(ROOT).as_posix(),
        },
        "temporal_test_performance": {
            "status": temporal_status,
            "reasons": temporal_reasons,
            "method": "One-to-one join by txId between saved Phase 5B prediction CSVs and prepared test transaction IDs/time_step; no inference.",
            "experiments": per_step_performance,
        },
        "plot_paths": plots,
        "phase5a_5b_artifact_hashes_before": phase_hashes_before,
        "validation_checks": checks,
    }
    save_json(summary, SUMMARY_PATH)
    REPORT_PATH.write_text(build_report(summary, distribution), encoding="utf-8")

    json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    parsed_distribution = pd.read_csv(CLASS_DISTRIBUTION_PATH)
    parsed_drift = pd.read_csv(FEATURE_DRIFT_PATH)
    if len(parsed_distribution) != 49 or len(parsed_drift) != 165:
        raise RuntimeError("Written CSV row counts do not match required temporal/feature totals.")
    if not all((ROOT / path).is_file() for path in plots):
        raise RuntimeError("One or more temporal drift plots are missing.")
    if tracked_phase_artifacts() != phase_hashes_before:
        raise RuntimeError("Phase 5A/5B artifact hashes changed during the analysis.")

    print("Temporal distribution and drift analysis completed.")
    print(json.dumps(checks, indent=2))
    print(f"Class distribution CSV: {CLASS_DISTRIBUTION_PATH}")
    print(f"Feature drift CSV: {FEATURE_DRIFT_PATH}")
    print(f"Summary JSON: {SUMMARY_PATH}")
    print(f"Report: {REPORT_PATH}")
    print(f"Plots: {PLOT_DIR}")
    return 0 if all(check["status"] == "PASS" for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())

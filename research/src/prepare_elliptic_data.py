"""Prepare Elliptic data and design chronological splits without model training."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


RESEARCH_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = RESEARCH_ROOT / "data" / "elliptic_bitcoin_dataset"
PROCESSED_DIR = RESEARCH_ROOT / "data" / "processed"
RESULTS_DIR = RESEARCH_ROOT / "results"
DOCS_DIR = RESEARCH_ROOT / "docs"
SUMMARY_PATH = RESULTS_DIR / "preparation_summary.json"
SPLIT_ANALYSIS_PATH = RESULTS_DIR / "temporal_split_analysis.json"
DESIGN_REPORT_PATH = DOCS_DIR / "DATA_PREPARATION_AND_SPLIT_DESIGN.md"

SOURCE_FILES = {
    "features": "elliptic_txs_features.csv",
    "classes": "elliptic_txs_classes.csv",
    "edges": "elliptic_txs_edgelist.csv",
}
CHRONOLOGICAL_PROPORTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}
CORRELATION_THRESHOLD = 0.95
FUTURE_EXPERIMENT_RANDOM_SEED = 42


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while block := file_handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def read_source_files() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    feature_columns = ["txId", "time_step"] + [
        f"feature_{index}" for index in range(1, 166)
    ]
    feature_dtypes: dict[str, Any] = {"txId": "string", "time_step": "Int64"}
    feature_dtypes.update({column: "float64" for column in feature_columns[2:]})

    features = pd.read_csv(
        SOURCE_DIR / SOURCE_FILES["features"],
        header=None,
        names=feature_columns,
        dtype=feature_dtypes,
        keep_default_na=True,
        encoding="utf-8-sig",
        low_memory=False,
    )
    classes = pd.read_csv(
        SOURCE_DIR / SOURCE_FILES["classes"],
        dtype={"txId": "string", "class": "string"},
        keep_default_na=False,
        encoding="utf-8-sig",
        low_memory=False,
    )
    edges = pd.read_csv(
        SOURCE_DIR / SOURCE_FILES["edges"],
        dtype={"txId1": "string", "txId2": "string"},
        keep_default_na=False,
        encoding="utf-8-sig",
        low_memory=False,
    )
    return features, classes, edges, feature_columns[2:]


def validate_source_tables(
    features: pd.DataFrame,
    classes: pd.DataFrame,
    edges: pd.DataFrame,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not features.columns[:2].tolist() == ["txId", "time_step"]:
        errors.append("Feature table does not begin with txId and time_step.")
    if not {"txId", "class"}.issubset(classes.columns):
        errors.append("Class table must contain txId and class columns.")
    if not {"txId1", "txId2"}.issubset(edges.columns):
        errors.append("Edge table must contain txId1 and txId2 columns.")

    feature_id_empty = int(features["txId"].isna().sum() + features["txId"].eq("").sum())
    class_id_empty = int(classes["txId"].isna().sum() + classes["txId"].eq("").sum())
    feature_duplicates = int(features["txId"].duplicated(keep=False).sum())
    class_duplicates = int(classes["txId"].duplicated(keep=False).sum())
    if feature_id_empty:
        errors.append(f"Feature table has {feature_id_empty} empty transaction IDs.")
    if class_id_empty:
        errors.append(f"Class table has {class_id_empty} empty transaction IDs.")
    if feature_duplicates:
        errors.append(f"Feature table has {feature_duplicates} rows with duplicate transaction IDs.")
    if class_duplicates:
        errors.append(f"Class table has {class_duplicates} rows with duplicate transaction IDs.")

    unexpected_labels = sorted(set(classes["class"].dropna().astype(str)) - {"1", "2", "unknown"})
    if unexpected_labels:
        warnings.append(
            "Unrecognized class values are retained as unassigned, not relabeled: "
            + ", ".join(unexpected_labels)
        )

    missing_features = int(features.drop(columns=["txId"]).isna().sum().sum())
    infinite_features = int(
        np.isinf(features.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)).sum()
    )
    if missing_features:
        warnings.append(f"Feature data contains {missing_features} missing numeric cells.")
    if infinite_features:
        warnings.append(f"Feature data contains {infinite_features} infinite numeric values.")

    invalid_time_rows = int(
        features["time_step"].isna().sum()
        + (~features["time_step"].between(1, 49)).fillna(True).sum()
    )
    if invalid_time_rows:
        warnings.append(f"Feature data contains {invalid_time_rows} rows with invalid time_step values.")

    return errors, {
        "feature_empty_id_rows": feature_id_empty,
        "class_empty_id_rows": class_id_empty,
        "feature_duplicate_id_rows": feature_duplicates,
        "class_duplicate_id_rows": class_duplicates,
        "unexpected_label_values": unexpected_labels,
        "missing_feature_cells": missing_features,
        "infinite_feature_values": infinite_features,
        "invalid_time_step_rows": invalid_time_rows,
        "warnings": warnings,
    }


def choose_chronological_splits(time_steps: list[int]) -> dict[str, Any]:
    if not time_steps:
        raise ValueError("No valid time steps are available to construct chronological splits.")

    train_count = max(1, int(np.floor(len(time_steps) * CHRONOLOGICAL_PROPORTIONS["train"] + 0.5)))
    validation_count = max(
        1, int(np.floor(len(time_steps) * CHRONOLOGICAL_PROPORTIONS["validation"] + 0.5))
    )
    if train_count + validation_count >= len(time_steps):
        raise ValueError("Not enough distinct time steps for non-empty train/validation/test splits.")

    train_steps = time_steps[:train_count]
    validation_steps = time_steps[train_count : train_count + validation_count]
    test_steps = time_steps[train_count + validation_count :]
    return {
        "selection_rule": (
            "Sort observed distinct time steps and allocate contiguous steps using "
            "70% train, 15% validation, and the remaining steps for test. Counts are "
            "rounded to the nearest whole step (half up). Boundaries are not selected "
            "to optimize model performance or class proportions."
        ),
        "chronological_proportions_by_time_step_count": CHRONOLOGICAL_PROPORTIONS,
        "distinct_time_step_count": len(time_steps),
        "rounding_rule": "floor(proportion * number_of_steps + 0.5)",
        "splits": {
            "train": {"time_steps": train_steps, "first": train_steps[0], "last": train_steps[-1]},
            "validation": {
                "time_steps": validation_steps,
                "first": validation_steps[0],
                "last": validation_steps[-1],
            },
            "test": {"time_steps": test_steps, "first": test_steps[0], "last": test_steps[-1]},
        },
    }


def distribution_by_time_step(joined: pd.DataFrame, time_steps: list[int]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for step in time_steps:
        group = joined.loc[joined["time_step"].eq(step), "class"]
        output[str(step)] = {
            "all_feature_rows": int(len(group)),
            "class_1_illicit": int(group.eq("1").sum()),
            "class_2_licit": int(group.eq("2").sum()),
            "unknown": int(group.eq("unknown").sum()),
            "unassigned_or_unmatched": int((~group.isin(["1", "2", "unknown"])).sum()),
        }
    return output


def feature_diagnostics(
    features: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, Any]:
    feature_frame = features[feature_columns]
    missing_by_feature = feature_frame.isna().sum()
    infinite_by_feature = pd.Series(
        np.isinf(feature_frame.to_numpy(dtype=np.float64)).sum(axis=0),
        index=feature_columns,
    )
    constant_features = [
        column
        for column in feature_columns
        if feature_frame[column].nunique(dropna=False) <= 1
    ]
    correlation = feature_frame.corr(method="pearson", min_periods=2)
    high_correlation_pairs: list[dict[str, Any]] = []
    for row_index, left in enumerate(feature_columns):
        for right in feature_columns[row_index + 1 :]:
            coefficient = correlation.at[left, right]
            if pd.notna(coefficient) and abs(float(coefficient)) >= CORRELATION_THRESHOLD:
                high_correlation_pairs.append(
                    {"feature_a": left, "feature_b": right, "pearson_r": float(coefficient)}
                )
    high_correlation_pairs.sort(key=lambda pair: abs(pair["pearson_r"]), reverse=True)

    distribution = feature_frame.describe(percentiles=[0.25, 0.5, 0.75]).T
    feature_distribution = {
        column: {
            "count": int(distribution.at[column, "count"]),
            "mean": float(distribution.at[column, "mean"]),
            "std": float(distribution.at[column, "std"]),
            "min": float(distribution.at[column, "min"]),
            "25%": float(distribution.at[column, "25%"]),
            "50%": float(distribution.at[column, "50%"]),
            "75%": float(distribution.at[column, "75%"]),
            "max": float(distribution.at[column, "max"]),
        }
        for column in feature_columns
    }
    return {
        "model_feature_columns": feature_columns,
        "model_feature_count": len(feature_columns),
        "excluded_from_model_feature_matrix": {
            "txId": "Identifier only; retained in every prepared row for traceability.",
            "time_step": "Retained as split/time metadata; excluded from model features.",
        },
        "constant_feature_columns": constant_features,
        "constant_feature_count": len(constant_features),
        "high_correlation_threshold_absolute_pearson_r": CORRELATION_THRESHOLD,
        "high_correlation_pair_count": len(high_correlation_pairs),
        "high_correlation_pairs": high_correlation_pairs,
        "feature_distribution_statistics": feature_distribution,
        "missing_values_by_feature": {
            column: int(count) for column, count in missing_by_feature.items() if count
        },
        "infinite_values_by_feature": {
            column: int(count) for column, count in infinite_by_feature.items() if count
        },
        "diagnostic_scope_warning": (
            "Constant/correlation/distribution diagnostics above are descriptive over the "
            "complete supplied feature table. Do not use full-dataset statistics to select "
            "features or fit transformations in a predictive experiment."
        ),
    }


def class_distribution(frame: pd.DataFrame) -> dict[str, Any]:
    labels = frame["class"]
    count_1 = int(labels.eq("1").sum())
    count_2 = int(labels.eq("2").sum())
    count_unknown = int(labels.eq("unknown").sum())
    count_unassigned = int((~labels.isin(["1", "2", "unknown"])).sum())
    known_count = count_1 + count_2
    return {
        "all_rows": int(len(frame)),
        "class_1_illicit": count_1,
        "class_2_licit": count_2,
        "unknown": count_unknown,
        "unassigned_or_unmatched": count_unassigned,
        "known_label_rows": known_count,
        "class_1_percent_of_known_labels": count_1 * 100.0 / known_count if known_count else None,
        "class_2_percent_of_known_labels": count_2 * 100.0 / known_count if known_count else None,
    }


def assign_split(step: Any, split_specs: dict[str, Any]) -> str | None:
    if pd.isna(step):
        return None
    step = int(step)
    for split_name, spec in split_specs.items():
        if step in spec["time_steps"]:
            return split_name
    return None


def build_edge_analysis(
    edges: pd.DataFrame,
    feature_steps: pd.Series,
    split_specs: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    prepared_edges = edges.copy()
    prepared_edges["source_time_step"] = prepared_edges["txId1"].map(feature_steps)
    prepared_edges["destination_time_step"] = prepared_edges["txId2"].map(feature_steps)
    prepared_edges["source_split"] = prepared_edges["source_time_step"].map(
        lambda value: assign_split(value, split_specs)
    )
    prepared_edges["destination_split"] = prepared_edges["destination_time_step"].map(
        lambda value: assign_split(value, split_specs)
    )

    missing_source = prepared_edges["source_time_step"].isna()
    missing_destination = prepared_edges["destination_time_step"].isna()
    both_mapped = ~missing_source & ~missing_destination
    cross_time_step = both_mapped & prepared_edges["source_time_step"].ne(
        prepared_edges["destination_time_step"]
    )
    cross_split = both_mapped & prepared_edges["source_split"].ne(
        prepared_edges["destination_split"]
    )
    within_split = both_mapped & ~cross_split
    prepared_edges["split_relation"] = np.select(
        [missing_source | missing_destination, cross_split],
        ["unmatched_endpoint", "cross_split"],
        default="within_split",
    )

    cross_pairs = prepared_edges.loc[cross_split].groupby(
        ["source_split", "destination_split"], dropna=False
    ).size()
    analysis = {
        "edge_rows_before_analysis": int(len(edges)),
        "edge_rows_after_endpoint_annotation": int(len(prepared_edges)),
        "edge_rows_preserved": int(len(prepared_edges)),
        "duplicate_directed_edge_rows": int(edges.duplicated(["txId1", "txId2"]).sum()),
        "self_loop_rows": int(edges["txId1"].eq(edges["txId2"]).sum()),
        "missing_source_id_rows": int(edges["txId1"].isna().sum() + edges["txId1"].eq("").sum()),
        "missing_destination_id_rows": int(edges["txId2"].isna().sum() + edges["txId2"].eq("").sum()),
        "source_ids_absent_from_features": int(missing_source.sum()),
        "destination_ids_absent_from_features": int(missing_destination.sum()),
        "edges_within_same_time_step": int((both_mapped & ~cross_time_step).sum()),
        "edges_across_time_steps": int(cross_time_step.sum()),
        "edges_within_one_split": int(within_split.sum()),
        "edges_crossing_split_boundaries": int(cross_split.sum()),
        "edges_with_unmatched_endpoint": int((~both_mapped).sum()),
        "cross_split_source_destination_counts": {
            f"{source}->{destination}": int(count)
            for (source, destination), count in cross_pairs.items()
        },
        "edge_rows_preserved_with_relation_annotation": int(len(prepared_edges)),
    }
    return prepared_edges, analysis


def package_versions() -> dict[str, str | None]:
    packages = ["pandas", "numpy", "scikit-learn", "pyarrow", "matplotlib", "seaborn", "tensorflow", "keras"]
    return {package: package_version(package) for package in packages}


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary_path, engine="pyarrow", compression="zstd", index=False)
    temporary_path.replace(path)


def save_json(data: dict[str, Any], path: Path) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_design_report(
    preparation: dict[str, Any],
    split_analysis: dict[str, Any],
) -> None:
    feature = preparation["feature_diagnostics"]
    split_data = split_analysis["splits"]
    edge_data = split_analysis["edge_analysis"]
    lines = [
        "# CryptoShield Data Preparation and Temporal Split Design",
        "",
        f"Generated (UTC): {preparation['generated_at_utc']}",
        "",
        "## Scope and Guarantees",
        "",
        "This phase prepares the supplied Elliptic CSVs and reports a chronological split design. "
        "It does not train models or calculate predictive performance metrics. Source CSVs are "
        "read-only. Transaction IDs are preserved as strings, and unknown labels remain separate.",
        "",
        "## Dataset and Join Validation",
        "",
        f"- Feature rows loaded: {preparation['row_counts']['features_loaded']:,}",
        f"- Class rows loaded: {preparation['row_counts']['classes_loaded']:,}",
        f"- Edge rows loaded: {preparation['row_counts']['edges_loaded']:,}",
        f"- Rows after feature-to-class left join: {preparation['row_counts']['after_left_join']:,}",
        f"- Labeled rows (class 1 or 2): {preparation['row_counts']['labeled']:,}",
        f"- Unknown rows: {preparation['row_counts']['unknown']:,}",
        f"- Unassigned feature rows retained separately: {preparation['row_counts']['unassigned_features']:,}",
        f"- Class rows unmatched to features: {preparation['row_counts']['unmatched_class_labels']:,}",
        f"- Feature IDs absent from class file: {preparation['validation']['feature_ids_without_class']:,}",
        f"- Class IDs absent from feature file: {preparation['validation']['class_ids_without_feature']:,}",
        "",
        "## Row-Count Ledger",
        "",
        "| Operation | Input rows | Output rows | Rows dropped |",
        "|---|---|---|---:|",
    ]
    for operation in preparation.get("row_count_ledger", []):
        lines.append(
            f"| {operation['operation']} | `{json.dumps(operation.get('input_rows'), sort_keys=True)}` | "
            f"`{json.dumps(operation.get('output_rows'), sort_keys=True)}` | "
            f"{operation.get('rows_dropped', 'not applicable')} |"
        )
    lines.extend(
        [
            "",
            "### Label Counts",
            "",
            f"- Class 1 (illicit): {preparation['label_counts']['1']:,}",
            f"- Class 2 (licit): {preparation['label_counts']['2']:,}",
            f"- Unknown: {preparation['label_counts']['unknown']:,}",
            f"- Other/unassigned values: {preparation['label_counts']['other_or_missing']:,}",
            "",
            "## Split Boundary Selection",
            "",
            split_analysis["boundary_selection_rule"],
            "",
            "Boundaries use contiguous ordered time steps, not row-level random splitting. "
            "The observed per-step class counts were inspected before selecting these boundaries. "
            "The allocation rule uses time-step counts only; labels were not used to tune the cuts.",
            "",
            "| Split | Time steps | All transactions | Class 1 | Class 2 | Unknown | Labeled rows |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for split_name in ("train", "validation", "test"):
        entry = split_data[split_name]
        dist = entry["all_transaction_label_distribution"]
        lines.append(
            f"| {split_name} | {entry['first_time_step']}-{entry['last_time_step']} "
            f"({len(entry['time_steps'])} steps) | {entry['all_transactions']:,} | "
            f"{dist['class_1_illicit']:,} | {dist['class_2_licit']:,} | "
            f"{dist['unknown']:,} | {entry['labeled_transactions']:,} |"
        )
    lines.extend(["", "### Class Counts Per Time Step", ""])
    lines.append("| Step | Class 1 | Class 2 | Unknown | All rows |")
    lines.append("|---:|---:|---:|---:|---:|")
    for step, counts in split_analysis["per_time_step_label_distribution"].items():
        lines.append(
            f"| {step} | {counts['class_1_illicit']:,} | {counts['class_2_licit']:,} | "
            f"{counts['unknown']:,} | {counts['all_feature_rows']:,} |"
        )

    lines.extend(
        [
            "",
            "## Edge Boundary Analysis",
            "",
            f"- Edge rows preserved: {edge_data['edge_rows_preserved']:,}",
            f"- Within one split: {edge_data['edges_within_one_split']:,}",
            f"- Across split boundaries: {edge_data['edges_crossing_split_boundaries']:,}",
            f"- Across time steps: {edge_data['edges_across_time_steps']:,}",
            f"- Endpoints absent from features: source={edge_data['source_ids_absent_from_features']:,}, "
            f"destination={edge_data['destination_ids_absent_from_features']:,}",
            "",
            "All observed edge endpoints belong to one feature time step in this dataset. "
            "A zero cross-boundary edge count does not prove that every derived feature is "
            "causally available at prediction time.",
            "",
            "## Features and Preprocessing Decisions",
            "",
            f"- Model feature count: {feature['model_feature_count']}",
            "- `txId` is excluded from a model feature matrix but preserved in all prepared rows.",
            "- `time_step` is retained for temporal analysis/splitting and excluded from model features.",
            f"- Constant feature columns: {feature['constant_feature_count']} "
            f"({feature['constant_feature_columns']})",
            f"- Pairs with absolute Pearson correlation >= {CORRELATION_THRESHOLD}: "
            f"{feature['high_correlation_pair_count']}",
            "- No features are removed. Full pair details and distribution summaries are in `preparation_summary.json`.",
            f"- Missing numeric feature cells: {preparation['validation']['missing_feature_cells']:,}",
            f"- Infinite numeric feature values: {preparation['validation']['infinite_feature_values']:,}",
            "- No imputer or scaler is fitted in this phase. For a future experiment, fit any "
            "imputer/scaler on training rows only, freeze those parameters, then transform "
            "validation/test rows. Unknown rows should not be treated as licit training examples.",
            "- Correlation and distribution summaries are descriptive over the complete feature "
            "table. They must not be used as full-dataset feature selection or transformation "
            "parameters in a predictive evaluation.",
            "",
            "## Leakage Risks and Limitations",
            "",
            "- The Elliptic feature table includes precomputed aggregated neighbor features. "
            "The published documentation does not provide complete per-column semantics or "
            "enough detail to establish a causal availability time for every aggregate.",
            "- The supplied edge list has no cross-time-step edges, but same-step neighbor "
            "aggregation may still expose information from transactions that would not be "
            "available at an intended live decision point. A chronological row split alone "
            "does not resolve this.",
            "- For a live/causal claim, reconstruct features from raw transactions using only "
            "information available at the prediction cutoff, or provide a feature-level "
            "provenance audit. Treat current aggregates as a potential leakage risk until verified.",
            "- Label distribution shifts over time. Later steps have fewer labeled illicit "
            "transactions in some intervals; no model performance is inferred here.",
            "- Unknown labels remain excluded from the labeled train/validation/test Parquet "
            "files and are retained in a separate file. They are not relabeled.",
            "",
            "## Reproducibility",
            "",
            f"- Random seed reserved for future experiments (not used here): {preparation['random_seed_reserved']}",
            f"- Python: {preparation['environment']['python']}",
            "- Package versions, source SHA-256 hashes, complete column names, and all preprocessing "
            "decisions are recorded in `preparation_summary.json`.",
            "- Prepared Parquet datasets are written under `research/data/processed/` only.",
            "",
            "## Validation Errors and Warnings",
            "",
        ]
    )
    lines.extend([f"- ERROR: {item}" for item in preparation["errors"]] or ["- Errors: none."])
    lines.extend([f"- WARNING: {item}" for item in preparation["warnings"]] or ["- Warnings: none."])
    lines.append("")
    return "\n".join(lines)


def print_terminal_summary(
    preparation: dict[str, Any],
    split_analysis: dict[str, Any],
) -> None:
    print("CryptoShield Elliptic preparation and temporal split analysis")
    print("No model training or predictive performance metrics are performed.")
    print(f"Source directory: {SOURCE_DIR}")
    print(f"Prepared directory: {PROCESSED_DIR}")
    print("\nSource row counts:")
    for source_name, count in preparation["row_counts"]["source_rows"].items():
        print(f"- {source_name}: {count:,}")
    print("\nJoin and label counts:")
    print(f"- Feature rows before join: {preparation['row_counts']['features_loaded']:,}")
    print(f"- Rows after left join: {preparation['row_counts']['after_left_join']:,}")
    print(f"- Labeled (class 1 or 2): {preparation['row_counts']['labeled']:,}")
    print(f"- Unknown: {preparation['row_counts']['unknown']:,}")
    print(f"- Unassigned feature rows retained: {preparation['row_counts']['unassigned_features']:,}")
    print(f"- Class rows without a feature row: {preparation['row_counts']['unmatched_class_labels']:,}")
    print(f"- Source label counts: {preparation['label_counts']}")
    print("\nRow-count ledger:")
    for operation in preparation.get("row_count_ledger", []):
        print(
            f"- {operation['operation']}: input={json.dumps(operation.get('input_rows'), sort_keys=True)}; "
            f"output={json.dumps(operation.get('output_rows'), sort_keys=True)}; "
            f"rows_dropped={operation.get('rows_dropped', 'not applicable')}"
        )

    print("\nChronological split boundaries:")
    print(f"- Rule: {split_analysis['boundary_selection_rule']}")
    for split_name in ("train", "validation", "test"):
        split = split_analysis["splits"][split_name]
        distribution = split["all_transaction_label_distribution"]
        print(
            f"- {split_name}: steps {split['first_time_step']}-{split['last_time_step']}; "
            f"steps={len(split['time_steps'])}; all_rows={split['all_transactions']:,}; "
            f"labeled_rows={split['labeled_transactions']:,}; class1={distribution['class_1_illicit']:,}; "
            f"class2={distribution['class_2_licit']:,}; unknown={distribution['unknown']:,}"
        )

    print("\nFeature inspection:")
    diagnostics = preparation["feature_diagnostics"]
    print(f"- Model features: {diagnostics['model_feature_count']}")
    print(f"- Constant features: {diagnostics['constant_feature_count']} {diagnostics['constant_feature_columns']}")
    print(
        f"- Highly correlated pairs (|Pearson r| >= {CORRELATION_THRESHOLD}): "
        f"{diagnostics['high_correlation_pair_count']}"
    )
    for pair in diagnostics["high_correlation_pairs"][:10]:
        print(f"  {pair['feature_a']} / {pair['feature_b']}: r={pair['pearson_r']:.9f}")
    print(f"- Missing values: {preparation['validation']['missing_feature_cells']:,}")
    print(f"- Infinite values: {preparation['validation']['infinite_feature_values']:,}")

    edges = split_analysis["edge_analysis"]
    print("\nEdge boundary validation:")
    print(f"- Edges: {edges['edge_rows_preserved']:,}")
    print(f"- Within splits: {edges['edges_within_one_split']:,}")
    print(f"- Across split boundaries: {edges['edges_crossing_split_boundaries']:,}")
    print(f"- Across time steps: {edges['edges_across_time_steps']:,}")
    print(f"- Unmatched endpoints: {edges['edges_with_unmatched_endpoint']:,}")

    print("\nSource SHA-256:")
    for name, details in preparation["source_files"].items():
        print(f"- {name}: {details['sha256']}")
    print("\nEnvironment:")
    print(f"- Python: {preparation['environment']['python']}")
    for name, version in preparation["environment"]["packages"].items():
        print(f"- {name}: {version or 'not installed'}")
    print("\nPreprocessing decisions:")
    for decision in preparation["preprocessing_decisions"]:
        print(f"- {decision}")
    print("\nPotential leakage risks:")
    for risk in split_analysis["potential_leakage_risks"]:
        print(f"- {risk}")
    print("\nValidation warnings:")
    for warning in preparation["warnings"]:
        print(f"- {warning}")
    if not preparation["warnings"]:
        print("- None.")
    print("\nValidation errors:")
    for error in preparation["errors"]:
        print(f"- {error}")
    if not preparation["errors"]:
        print("- None.")
    print("\nPrepared datasets:")
    for name, info in preparation["prepared_files"].items():
        print(f"- {name}: {info['rows']:,} rows, {info['columns']} columns")
    print(f"\nPreparation summary: {SUMMARY_PATH}")
    print(f"Temporal split analysis: {SPLIT_ANALYSIS_PATH}")
    print(f"Design report: {DESIGN_REPORT_PATH}")


def main() -> int:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    source_paths = {name: SOURCE_DIR / filename for name, filename in SOURCE_FILES.items()}
    missing_files = [str(path) for path in source_paths.values() if not path.is_file()]

    preparation: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(SOURCE_DIR),
        "prepared_directory": str(PROCESSED_DIR),
        "random_seed_reserved": FUTURE_EXPERIMENT_RANDOM_SEED,
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "packages": package_versions(),
        },
        "source_files": {},
        "row_counts": {"source_rows": {}},
        "label_mapping": {
            "1": "illicit",
            "2": "licit",
            "unknown": "unlabeled; retained as a separate group",
        },
        "feature_columns": [],
        "feature_diagnostics": {},
        "preprocessing_decisions": [
            "Transaction IDs are read and written as strings; no numeric conversion is applied to IDs.",
            "Unknown labels remain unknown and are written separately from known labeled transactions.",
            "The feature CSV is joined to classes with a validated one-to-one left join; no feature row is dropped.",
            "All 165 anonymous non-ID, non-time_step feature columns are retained; no feature selection is applied.",
            "time_step is preserved in each prepared transaction table and used for chronological split assignment.",
            "No scaler, imputer, encoder, or other learned preprocessing parameter is fitted in this phase.",
            "Parquet output uses Zstandard compression and is written only under research/data/processed/.",
        ],
        "warnings": [],
        "errors": [],
        "prepared_files": {},
    }
    if missing_files:
        preparation["errors"].append("Required source file(s) not found: " + ", ".join(missing_files))
        save_json(preparation, SUMMARY_PATH)
        return 1

    for name, path in source_paths.items():
        preparation["source_files"][path.name] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    try:
        features, classes, edges, feature_columns = read_source_files()
        preparation["row_counts"]["source_rows"] = {
            "features": int(len(features)),
            "classes": int(len(classes)),
            "edges": int(len(edges)),
        }
        preparation["row_counts"].update(
            {
                "features_loaded": int(len(features)),
                "classes_loaded": int(len(classes)),
                "edges_loaded": int(len(edges)),
            }
        )
        preparation["feature_columns"] = feature_columns
        validation_errors, validation = validate_source_tables(features, classes, edges)
        preparation["validation"] = validation
        preparation["errors"].extend(validation_errors)

        if validation_errors:
            preparation["errors"].append(
                "Preparation stopped before joining because IDs or source schemas are ambiguous."
            )
            save_json(preparation, SUMMARY_PATH)
            return 1

        joined = features.merge(
            classes[["txId", "class"]],
            on="txId",
            how="left",
            validate="one_to_one",
            indicator="_class_join_status",
            sort=False,
        )
        preparation["row_counts"]["after_left_join"] = int(len(joined))
        preparation["validation"]["feature_ids_without_class"] = int(
            joined["_class_join_status"].eq("left_only").sum()
        )
        feature_id_set = set(features["txId"].astype(str))
        class_id_set = set(classes["txId"].astype(str))
        unmatched_class_mask = ~classes["txId"].astype(str).isin(feature_id_set)
        unmatched_classes = classes.loc[unmatched_class_mask].copy()
        preparation["validation"]["class_ids_without_feature"] = int(unmatched_class_mask.sum())
        preparation["row_counts"]["unmatched_class_labels"] = int(len(unmatched_classes))

        joined["class"] = joined["class"].astype("string")
        unknown_mask = joined["class"].eq("unknown").fillna(False)
        known_mask = joined["class"].isin(["1", "2"]).fillna(False)
        valid_time_mask = joined["time_step"].between(1, 49).fillna(False)
        labeled_mask = known_mask & valid_time_mask
        unassigned_mask = ~unknown_mask & ~labeled_mask

        unknown_rows = joined.loc[unknown_mask].drop(columns=["_class_join_status"]).copy()
        unassigned_rows = joined.loc[unassigned_mask].drop(columns=["_class_join_status"]).copy()
        unassigned_rows["_unassigned_reason"] = np.where(
            unassigned_rows["class"].isin(["1", "2"]),
            "known_label_but_invalid_time_step",
            np.where(unassigned_rows["class"].isna(), "no_matching_class_row", "unrecognized_or_empty_label"),
        )
        labeled_rows = joined.loc[labeled_mask].drop(columns=["_class_join_status"]).copy()
        preparation["label_counts"] = {
            "1": int(joined["class"].eq("1").sum()),
            "2": int(joined["class"].eq("2").sum()),
            "unknown": int(unknown_mask.sum()),
            "other_or_missing": int(unassigned_mask.sum()),
        }
        preparation["row_counts"].update(
            {
                "labeled": int(len(labeled_rows)),
                "unknown": int(len(unknown_rows)),
                "unassigned_features": int(len(unassigned_rows)),
            }
        )
        if len(unknown_rows) + len(labeled_rows) + len(unassigned_rows) != len(joined):
            preparation["errors"].append("Label partition row counts do not sum to the joined feature rows.")

        if classes["class"].eq("").any():
            preparation["warnings"].append("Empty class labels were retained as unassigned, not relabeled.")
        preparation["warnings"].extend(validation["warnings"])

        feature_info = feature_diagnostics(features, feature_columns)
        preparation["feature_diagnostics"] = feature_info
        preparation["row_counts"]["feature_columns_loaded"] = int(len(feature_columns))

        observed_time_steps = sorted(
            int(step) for step in features["time_step"].dropna().unique()
        )
        split_design = choose_chronological_splits(observed_time_steps)
        split_specs = split_design["splits"]
        per_step = distribution_by_time_step(joined, observed_time_steps)

        joined["split"] = joined["time_step"].map(
            lambda value: assign_split(value, split_specs)
        ).astype("string")
        labeled_rows["split"] = labeled_rows["time_step"].map(
            lambda value: assign_split(value, split_specs)
        ).astype("string")
        unknown_rows["split"] = unknown_rows["time_step"].map(
            lambda value: assign_split(value, split_specs)
        ).astype("string")
        unassigned_rows["split"] = unassigned_rows["time_step"].map(
            lambda value: assign_split(value, split_specs)
        ).astype("string")
        split_summary: dict[str, Any] = {}
        split_frames: dict[str, pd.DataFrame] = {}
        for split_name, spec in split_specs.items():
            all_rows_mask = joined["time_step"].isin(spec["time_steps"])
            all_rows = joined.loc[all_rows_mask]
            labeled_split = labeled_rows.loc[labeled_rows["time_step"].isin(spec["time_steps"])].copy()
            split_frames[split_name] = labeled_split
            split_summary[split_name] = {
                "time_steps": spec["time_steps"],
                "first_time_step": spec["first"],
                "last_time_step": spec["last"],
                "all_transactions": int(len(all_rows)),
                "labeled_transactions": int(len(labeled_split)),
                "all_transaction_label_distribution": class_distribution(all_rows),
                "labeled_transaction_label_distribution": class_distribution(labeled_split),
            }

        feature_steps = features.set_index("txId")["time_step"]
        prepared_edges, edge_analysis = build_edge_analysis(edges, feature_steps, split_specs)
        split_analysis = {
            "generated_at_utc": preparation["generated_at_utc"],
            "source_feature_sha256": preparation["source_files"][SOURCE_FILES["features"]]["sha256"],
            "source_class_sha256": preparation["source_files"][SOURCE_FILES["classes"]]["sha256"],
            "source_edge_sha256": preparation["source_files"][SOURCE_FILES["edges"]]["sha256"],
            "boundary_selection_rule": split_design["selection_rule"],
            "chronological_proportions_by_time_step_count": split_design[
                "chronological_proportions_by_time_step_count"
            ],
            "splits": split_summary,
            "per_time_step_label_distribution": per_step,
            "edge_analysis": edge_analysis,
            "potential_leakage_risks": [
                "The Elliptic feature matrix contains precomputed aggregated neighbor features; exact feature-level availability times are not fully documented.",
                "No cross-time-step edges were found in this dataset, but same-step neighbor aggregates may use co-timed/future-within-step activity.",
                "Chronological partitioning alone cannot establish causal feature availability; reconstruct or audit neighbor features before claiming live prediction.",
                "Time-varying class prevalence and unknown-label coverage may affect generalization; split selection was not tuned to equalize labels.",
            ],
        }

        if edge_analysis["edges_crossing_split_boundaries"]:
            preparation["warnings"].append(
                f"{edge_analysis['edges_crossing_split_boundaries']} edge rows connect different split partitions."
            )
        if edge_analysis["edges_with_unmatched_endpoint"]:
            preparation["warnings"].append(
                f"{edge_analysis['edges_with_unmatched_endpoint']} edge rows have endpoints absent from features."
            )
        if feature_info["constant_feature_count"]:
            preparation["warnings"].append("One or more constant feature columns were found; none were removed.")
        if feature_info["high_correlation_pair_count"]:
            preparation["warnings"].append(
                f"{feature_info['high_correlation_pair_count']} highly correlated feature pairs were found; none were removed."
            )

        output_frames = {
            "train_labeled.parquet": split_frames["train"],
            "validation_labeled.parquet": split_frames["validation"],
            "test_labeled.parquet": split_frames["test"],
            "unknown_transactions.parquet": unknown_rows,
            "unassigned_feature_transactions.parquet": unassigned_rows,
            "unmatched_class_labels.parquet": unmatched_classes,
            "edges.parquet": prepared_edges,
        }
        for filename, frame in output_frames.items():
            output_path = PROCESSED_DIR / filename
            atomic_parquet(frame, output_path)
            preparation["prepared_files"][filename] = {
                "path": str(output_path),
                "rows": int(len(frame)),
                "columns": int(len(frame.columns)),
                "size_bytes": int(output_path.stat().st_size),
                "sha256": sha256_file(output_path),
            }

        preparation["row_counts"]["prepared_labeled_train"] = int(len(split_frames["train"]))
        preparation["row_counts"]["prepared_labeled_validation"] = int(len(split_frames["validation"]))
        preparation["row_counts"]["prepared_labeled_test"] = int(len(split_frames["test"]))
        preparation["row_counts"]["prepared_unknown"] = int(len(unknown_rows))
        preparation["row_counts"]["prepared_unassigned_features"] = int(len(unassigned_rows))
        preparation["row_counts"]["prepared_edges"] = int(len(prepared_edges))
        preparation["row_count_ledger"] = [
            {
                "operation": "Load source tables",
                "input_rows": None,
                "output_rows": preparation["row_counts"]["source_rows"],
                "note": "Counts observed directly in the three supplied CSV files.",
            },
            {
                "operation": "Validated left join of features to classes by txId",
                "input_rows": {
                    "feature_rows": preparation["row_counts"]["features_loaded"],
                    "class_rows": preparation["row_counts"]["classes_loaded"],
                },
                "output_rows": preparation["row_counts"]["after_left_join"],
                "feature_rows_without_class": preparation["validation"]["feature_ids_without_class"],
                "class_rows_without_feature_preserved_separately": preparation["row_counts"]["unmatched_class_labels"],
                "note": "Feature side is retained by left join; unmatched class rows are written separately.",
            },
            {
                "operation": "Partition joined feature rows by label status",
                "input_rows": preparation["row_counts"]["after_left_join"],
                "output_rows": {
                    "labeled": preparation["row_counts"]["labeled"],
                    "unknown": preparation["row_counts"]["unknown"],
                    "unassigned": preparation["row_counts"]["unassigned_features"],
                    "total": preparation["row_counts"]["labeled"]
                    + preparation["row_counts"]["unknown"]
                    + preparation["row_counts"]["unassigned_features"],
                },
                "rows_dropped": 0,
                "note": "Unknown labels and unassigned rows remain separate, not recoded.",
            },
            {
                "operation": "Chronologically split known-labeled rows",
                "input_rows": preparation["row_counts"]["labeled"],
                "output_rows": {
                    "train": preparation["row_counts"]["prepared_labeled_train"],
                    "validation": preparation["row_counts"]["prepared_labeled_validation"],
                    "test": preparation["row_counts"]["prepared_labeled_test"],
                    "total": preparation["row_counts"]["prepared_labeled_train"]
                    + preparation["row_counts"]["prepared_labeled_validation"]
                    + preparation["row_counts"]["prepared_labeled_test"],
                },
                "rows_dropped": 0,
                "note": "Whole ordered time steps are assigned; rows retain their split column.",
            },
            {
                "operation": "Annotate source edges with endpoint time steps and split relation",
                "input_rows": preparation["row_counts"]["edges_loaded"],
                "output_rows": preparation["row_counts"]["prepared_edges"],
                "rows_dropped": 0,
            },
        ]

        if sum(len(frame) for frame in split_frames.values()) != len(labeled_rows):
            preparation["errors"].append("Chronological labeled split row counts do not sum to eligible labeled rows.")
        if len(unknown_rows) != preparation["label_counts"]["unknown"]:
            preparation["errors"].append("Unknown-label output count does not match the joined source count.")
        if len(prepared_edges) != len(edges):
            preparation["errors"].append("Prepared edge row count differs from source edge row count.")

        preparation["preprocessing_decisions"].extend(
            [
                "Unknown transactions are saved separately and are not included in the labeled chronological split files.",
                "Rows with no matched class, an unrecognized/missing label, or a known label with invalid time_step are retained in unassigned_feature_transactions.parquet with a reason.",
                "Class rows whose transaction IDs are absent from features are retained in unmatched_class_labels.parquet.",
                "All edge rows are retained in edges.parquet with derived endpoint time steps, split names, and a split_relation annotation.",
                f"Chronological boundaries use steps {split_specs['train']['first']}-{split_specs['train']['last']} / {split_specs['validation']['first']}-{split_specs['validation']['last']} / {split_specs['test']['first']}-{split_specs['test']['last']}.",
                f"No scaler or imputer is fitted. Any future transform must fit parameters on training data only and then apply unchanged to validation/test.",
            ]
        )

        save_json(preparation, SUMMARY_PATH)
        save_json(split_analysis, SPLIT_ANALYSIS_PATH)
        DESIGN_REPORT_PATH.write_text(
            write_design_report(preparation, split_analysis), encoding="utf-8"
        )
        print_terminal_summary(preparation, split_analysis)
        return 1 if preparation["errors"] else 0

    except Exception as error:
        preparation["errors"].append(f"{type(error).__name__}: {error}")
        save_json(preparation, SUMMARY_PATH)
        print(f"Preparation failed: {type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
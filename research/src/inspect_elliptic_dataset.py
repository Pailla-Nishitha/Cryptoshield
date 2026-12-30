"""Read-only inspection of the supplied Elliptic Bitcoin Transaction CSV files."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd


RESEARCH_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = RESEARCH_ROOT / "data" / "elliptic_bitcoin_dataset"
RESULTS_PATH = RESEARCH_ROOT / "results" / "elliptic_dataset_inspection.json"
REPORT_PATH = RESEARCH_ROOT / "docs" / "ELLIPTIC_DATASET_INSPECTION_REPORT.md"
CHUNK_SIZE = 20_000
HASH_BLOCK_SIZE = 8 * 1024 * 1024

DATA_FILES = {
    "features": "elliptic_txs_features.csv",
    "classes": "elliptic_txs_classes.csv",
    "edges": "elliptic_txs_edgelist.csv",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while block := file_handle.read(HASH_BLOCK_SIZE):
            digest.update(block)
    return digest.hexdigest()


def inspect_csv_layout(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig", newline="") as file_handle:
        reader = csv.reader(file_handle)
        first_row = next(reader, None)

    if not first_row:
        return {"has_header": False, "first_row_columns": 0, "header_names": []}

    try:
        float(first_row[0])
        has_header = False
    except (ValueError, TypeError):
        has_header = True

    return {
        "has_header": has_header,
        "first_row_columns": len(first_row),
        "header_names": first_row if has_header else [],
    }


def feature_column_names(column_count: int) -> list[str]:
    if column_count < 2:
        return ["txId"] if column_count == 1 else []
    return ["txId", "time_step"] + [
        f"feature_{index}" for index in range(1, column_count - 1)
    ]


def read_csv_chunks(
    path: Path,
    has_header: bool,
    names: list[str] | None = None,
) -> Iterator[pd.DataFrame]:
    yield from pd.read_csv(
        path,
        header=0 if has_header else None,
        names=None if has_header else names,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        chunksize=CHUNK_SIZE,
        on_bad_lines="error",
    )


def empty_table_summary(layout: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    return {
        "has_header": layout["has_header"],
        "row_count": 0,
        "column_count": len(columns),
        "column_names": columns,
        "read_storage_types": {column: "string (IDs preserved)" for column in columns},
        "missing_values_by_column": Counter(),
    }


def inspect_features(path: Path, layout: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    columns = layout["header_names"] if layout["has_header"] else feature_column_names(
        layout["first_row_columns"]
    )
    if layout["has_header"]:
        columns = [str(column).strip() for column in columns]
        if columns:
            columns[0] = "txId"
        if len(columns) > 1:
            columns[1] = "time_step"

    summary = empty_table_summary(layout, columns)
    summary.update(
        {
            "feature_column_count_excluding_txId_and_time_step": max(0, len(columns) - 2),
            "feature_column_count_including_time_step": max(0, len(columns) - 1),
            "time_step_distribution": Counter(),
            "time_step_out_of_expected_range_rows": 0,
            "numeric_parse_failures_by_column": Counter(),
            "infinite_values_by_column": Counter(),
            "empty_transaction_id_rows": 0,
            "duplicate_transaction_id_rows": 0,
            "duplicate_transaction_id_values": set(),
        }
    )
    transaction_ids: set[str] = set()

    if "txId" not in columns:
        raise ValueError(f"Feature CSV has no transaction ID column: {path}")

    for chunk in read_csv_chunks(path, layout["has_header"], columns):
        summary["row_count"] += len(chunk)
        for column in chunk.columns:
            missing_count = int(chunk[column].eq("").sum())
            if missing_count:
                summary["missing_values_by_column"][column] += missing_count

        ids = chunk["txId"].astype(str)
        summary["empty_transaction_id_rows"] += int(ids.eq("").sum())
        for transaction_id in ids:
            if not transaction_id:
                continue
            if transaction_id in transaction_ids:
                summary["duplicate_transaction_id_rows"] += 1
                summary["duplicate_transaction_id_values"].add(transaction_id)
            else:
                transaction_ids.add(transaction_id)

        numeric_columns = [column for column in chunk.columns if column != "txId"]
        for column in numeric_columns:
            raw_values = chunk[column]
            parsed_values = pd.to_numeric(raw_values, errors="coerce")
            parse_failures = int((raw_values.ne("") & parsed_values.isna()).sum())
            if parse_failures:
                summary["numeric_parse_failures_by_column"][column] += parse_failures

            numeric_array = parsed_values.to_numpy(dtype=np.float64, na_value=np.nan)
            infinite_count = int(np.isinf(numeric_array).sum())
            if infinite_count:
                summary["infinite_values_by_column"][column] += infinite_count

        if "time_step" in chunk.columns:
            raw_steps = chunk["time_step"]
            for value, count in raw_steps[raw_steps.ne("")].value_counts().items():
                summary["time_step_distribution"][str(value)] += int(count)
            parsed_steps = pd.to_numeric(raw_steps, errors="coerce")
            out_of_range = parsed_steps.notna() & ~parsed_steps.between(1, 49)
            summary["time_step_out_of_expected_range_rows"] += int(out_of_range.sum())

    summary["missing_value_count"] = int(sum(summary["missing_values_by_column"].values()))
    summary["numeric_parse_failure_count"] = int(
        sum(summary["numeric_parse_failures_by_column"].values())
    )
    summary["infinite_value_count"] = int(sum(summary["infinite_values_by_column"].values()))
    summary["unique_transaction_id_count"] = len(transaction_ids)
    summary["duplicate_transaction_id_values"] = sorted(
        summary["duplicate_transaction_id_values"]
    )
    summary["missing_values_by_column"] = dict(summary["missing_values_by_column"])
    summary["numeric_parse_failures_by_column"] = dict(
        summary["numeric_parse_failures_by_column"]
    )
    summary["infinite_values_by_column"] = dict(summary["infinite_values_by_column"])
    summary["time_step_distribution"] = dict(summary["time_step_distribution"])
    summary["id_policy"] = "Transaction IDs are retained and compared as strings."
    summary["data_type_validation"] = {
        "txId": "string, retained exactly for ID comparisons",
        "time_step_and_feature_columns": "numeric parsing checked row by row",
    }
    summary["headerless_feature_name_policy"] = (
        "Positional names txId, time_step, feature_1... are assigned only because the "
        "first row is data and the dataset layout documents ID/time-step/features; "
        "feature_N names are positional placeholders, not semantic feature definitions."
        if not layout["has_header"]
        else None
    )
    return summary, transaction_ids


def inspect_classes(path: Path, layout: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    columns = layout["header_names"] if layout["has_header"] else [
        "txId" if index == 0 else "class" if index == 1 else f"extra_{index}"
        for index in range(layout["first_row_columns"])
    ]
    if columns:
        columns[0] = "txId"
    if len(columns) > 1:
        columns[1] = "class"
    summary = empty_table_summary(layout, columns)
    summary.update(
        {
            "label_counts": Counter(),
            "empty_transaction_id_rows": 0,
            "empty_label_rows": 0,
            "duplicate_transaction_id_rows": 0,
            "duplicate_transaction_id_values": set(),
        }
    )
    transaction_ids: set[str] = set()

    if "txId" not in columns or "class" not in columns:
        raise ValueError(f"Class CSV must contain transaction ID and class columns: {path}")

    for chunk in read_csv_chunks(path, layout["has_header"], columns):
        summary["row_count"] += len(chunk)
        for column in chunk.columns:
            missing_count = int(chunk[column].eq("").sum())
            if missing_count:
                summary["missing_values_by_column"][column] += missing_count

        ids = chunk["txId"].astype(str)
        labels = chunk["class"].astype(str)
        summary["empty_transaction_id_rows"] += int(ids.eq("").sum())
        summary["empty_label_rows"] += int(labels.eq("").sum())
        summary["label_counts"].update(labels.tolist())

        for transaction_id in ids:
            if not transaction_id:
                continue
            if transaction_id in transaction_ids:
                summary["duplicate_transaction_id_rows"] += 1
                summary["duplicate_transaction_id_values"].add(transaction_id)
            else:
                transaction_ids.add(transaction_id)

    total_labels = summary["row_count"]
    summary["missing_value_count"] = int(sum(summary["missing_values_by_column"].values()))
    summary["unique_transaction_id_count"] = len(transaction_ids)
    summary["duplicate_transaction_id_values"] = sorted(
        summary["duplicate_transaction_id_values"]
    )
    summary["label_counts"] = dict(summary["label_counts"])
    summary["label_percentages_of_class_rows"] = {
        label: (count * 100.0 / total_labels if total_labels else 0.0)
        for label, count in summary["label_counts"].items()
    }
    summary["recognized_label_counts"] = {
        "class_1_illicit": int(summary["label_counts"].get("1", 0)),
        "class_2_licit": int(summary["label_counts"].get("2", 0)),
        "unknown": int(summary["label_counts"].get("unknown", 0)),
    }
    labeled_row_count = (
        summary["recognized_label_counts"]["class_1_illicit"]
        + summary["recognized_label_counts"]["class_2_licit"]
    )
    summary["labeled_row_count"] = labeled_row_count
    summary["label_percentages_of_labeled_rows"] = {
        "1": (
            summary["recognized_label_counts"]["class_1_illicit"] * 100.0 / labeled_row_count
            if labeled_row_count
            else 0.0
        ),
        "2": (
            summary["recognized_label_counts"]["class_2_licit"] * 100.0 / labeled_row_count
            if labeled_row_count
            else 0.0
        ),
        "unknown": None,
    }
    summary["unexpected_label_counts"] = {
        label: count
        for label, count in summary["label_counts"].items()
        if label not in {"1", "2", "unknown", ""}
    }
    summary["unknown_label_policy"] = (
        "Unknown labels remain unknown and are not converted to licit or another class."
    )
    summary["id_policy"] = "Transaction IDs are retained and compared as strings."
    summary["data_type_validation"] = {
        "txId": "string, retained exactly for ID comparisons",
        "class": "categorical string; values counted without relabeling",
    }
    return summary, transaction_ids


def inspect_edges(
    path: Path,
    layout: dict[str, Any],
    feature_ids: set[str],
) -> dict[str, Any]:
    columns = layout["header_names"] if layout["has_header"] else [
        "txId1" if index == 0 else "txId2" if index == 1 else f"extra_{index}"
        for index in range(layout["first_row_columns"])
    ]
    if columns:
        columns[0] = "txId1"
    if len(columns) > 1:
        columns[1] = "txId2"
    summary = empty_table_summary(layout, columns)
    summary.update(
        {
            "duplicate_edge_rows": 0,
            "duplicate_edge_values": set(),
            "self_loop_rows": 0,
            "missing_source_id_rows": 0,
            "missing_destination_id_rows": 0,
            "rows_with_source_not_in_features": 0,
            "rows_with_destination_not_in_features": 0,
            "source_ids_not_in_features": set(),
            "destination_ids_not_in_features": set(),
        }
    )
    edge_pairs: set[tuple[str, str]] = set()

    if "txId1" not in columns or "txId2" not in columns:
        raise ValueError(f"Edge CSV must contain two transaction ID columns: {path}")

    for chunk in read_csv_chunks(path, layout["has_header"], columns):
        summary["row_count"] += len(chunk)
        for column in chunk.columns:
            missing_count = int(chunk[column].eq("").sum())
            if missing_count:
                summary["missing_values_by_column"][column] += missing_count

        sources = chunk["txId1"].astype(str)
        destinations = chunk["txId2"].astype(str)
        summary["missing_source_id_rows"] += int(sources.eq("").sum())
        summary["missing_destination_id_rows"] += int(destinations.eq("").sum())
        summary["self_loop_rows"] += int(
            (sources.ne("") & destinations.ne("") & sources.eq(destinations)).sum()
        )

        for source, destination in zip(sources, destinations):
            pair = (source, destination)
            if pair in edge_pairs:
                summary["duplicate_edge_rows"] += 1
                summary["duplicate_edge_values"].add(pair)
            else:
                edge_pairs.add(pair)

        for source in sources[sources.ne("")].unique():
            if source not in feature_ids:
                summary["source_ids_not_in_features"].add(source)
        for destination in destinations[destinations.ne("")].unique():
            if destination not in feature_ids:
                summary["destination_ids_not_in_features"].add(destination)
        summary["rows_with_source_not_in_features"] += int(
            (sources.ne("") & ~sources.isin(feature_ids)).sum()
        )
        summary["rows_with_destination_not_in_features"] += int(
            (destinations.ne("") & ~destinations.isin(feature_ids)).sum()
        )

    summary["missing_value_count"] = int(sum(summary["missing_values_by_column"].values()))
    summary["unique_edge_count"] = len(edge_pairs)
    summary["duplicate_edge_values"] = [
        {"source": source, "destination": destination}
        for source, destination in sorted(summary["duplicate_edge_values"])
    ]
    summary["source_ids_not_in_features"] = sorted(summary["source_ids_not_in_features"])
    summary["destination_ids_not_in_features"] = sorted(
        summary["destination_ids_not_in_features"]
    )
    summary["unique_source_ids_not_in_features_count"] = len(
        summary["source_ids_not_in_features"]
    )
    summary["unique_destination_ids_not_in_features_count"] = len(
        summary["destination_ids_not_in_features"]
    )
    summary["id_policy"] = "Edge transaction IDs are retained and compared as strings."
    summary["data_type_validation"] = {
        "txId1": "string, retained exactly for ID comparisons",
        "txId2": "string, retained exactly for ID comparisons",
    }
    return summary


def json_safe(value: Any) -> Any:
    if isinstance(value, Counter):
        return dict(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, set):
        return sorted(json_safe(item) for item in value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def build_report(result: dict[str, Any]) -> str:
    files = result["files"]
    features = result.get("features", {})
    classes = result.get("classes", {})
    edges = result.get("edges", {})
    relationships = result.get("relationships", {})
    warnings = result["warnings"]
    errors = result["errors"]

    lines = [
        "# Elliptic Dataset Inspection Report",
        "",
        f"Inspection time (UTC): {result['inspected_at_utc']}",
        "",
        "This is a read-only structural and data-quality inspection. No records were "
        "intentionally filtered or rewritten; IDs were retained as strings. Unknown "
        "labels were counted separately and were not treated as licit. No model was trained.",
        "",
        "## Source Files",
        "",
        "| File | Size (bytes) | Header | Rows | Columns | SHA-256 |",
        "|---|---:|---|---:|---:|---|",
    ]
    for key, file_result in files.items():
        table = result.get(key, {})
        lines.append(
            f"| `{file_result['name']}` | {file_result['size_bytes']} | "
            f"{'yes' if table.get('has_header') else 'no'} | "
            f"{table.get('row_count', 'not read')} | {table.get('column_count', 'not read')} | "
            f"`{file_result['sha256']}` |"
        )

    lines.extend(
        [
            "",
            "## Features",
            "",
            f"- Transaction rows: {features.get('row_count', 'not read')}",
            f"- Columns including transaction ID: {features.get('column_count', 'not read')}",
            f"- Feature columns excluding ID and time_step: "
            f"{features.get('feature_column_count_excluding_txId_and_time_step', 'not read')}",
            f"- Feature columns including time_step: "
            f"{features.get('feature_column_count_including_time_step', 'not read')}",
            f"- Unique transaction IDs: {features.get('unique_transaction_id_count', 'not read')}",
            f"- Duplicate transaction ID rows: {features.get('duplicate_transaction_id_rows', 'not read')}",
            f"- Missing values: {features.get('missing_value_count', 'not read')}",
            f"- Numeric parse failures: {features.get('numeric_parse_failure_count', 'not read')}",
            f"- Infinite numeric values: {features.get('infinite_value_count', 'not read')}",
            f"- Time-step values outside 1-49: "
            f"{features.get('time_step_out_of_expected_range_rows', 'not read')}",
            "",
            "### Time-Step Distribution",
            "",
            "| Time step | Rows |",
            "|---:|---:|",
        ]
    )
    steps = features.get("time_step_distribution", {})
    for step in sorted(steps, key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value)):
        lines.append(f"| {step} | {steps[step]} |")

    label_counts = classes.get("recognized_label_counts", {})
    label_percentages = classes.get("label_percentages_of_class_rows", {})
    lines.extend(
        [
            "",
            "## Labels",
            "",
            f"- Class 1 (illicit): {label_counts.get('class_1_illicit', 0)} "
            f"({label_percentages.get('1', 0.0):.6f}% of class rows)",
            f"- Class 2 (licit): {label_counts.get('class_2_licit', 0)} "
            f"({label_percentages.get('2', 0.0):.6f}% of class rows)",
            f"- Unknown: {label_counts.get('unknown', 0)} "
            f"({label_percentages.get('unknown', 0.0):.6f}% of class rows)",
            f"- Labeled subset size (classes 1 and 2 only): {classes.get('labeled_row_count', 0)}",
            f"- Class 1/2 percentages among labeled rows: "
            f"{classes.get('label_percentages_of_labeled_rows', {})}",
            f"- Total class rows: {classes.get('row_count', 'not read')}",
            f"- Duplicate class transaction ID rows: "
            f"{classes.get('duplicate_transaction_id_rows', 'not read')}",
            f"- Missing class values: {classes.get('empty_label_rows', 'not read')}",
            f"- Unrecognized label values: {classes.get('unexpected_label_counts', {})}",
            "",
            "Raw class counts:",
            "",
        ]
    )
    for label, count in sorted(classes.get("label_counts", {}).items()):
        lines.append(f"- `{label}`: {count}")

    lines.extend(
        [
            "",
            "## Feature/Class ID Relationships",
            "",
            f"- Unique feature IDs absent from class file: "
            f"{relationships.get('feature_ids_without_class_count', 'not checked')}",
            f"- Unique class IDs absent from feature file: "
            f"{relationships.get('class_ids_without_feature_count', 'not checked')}",
            "- Full unmatched ID lists are in the JSON report fields "
            "`feature_ids_without_class` and `class_ids_without_feature`.",
            "",
            "## Edges",
            "",
            f"- Edge rows: {edges.get('row_count', 'not read')}",
            f"- Unique directed edges: {edges.get('unique_edge_count', 'not read')}",
            f"- Duplicate edge rows: {edges.get('duplicate_edge_rows', 'not read')}",
            f"- Self-loop rows: {edges.get('self_loop_rows', 'not read')}",
            f"- Missing source IDs: {edges.get('missing_source_id_rows', 'not read')}",
            f"- Missing destination IDs: {edges.get('missing_destination_id_rows', 'not read')}",
            f"- Rows with source ID absent from features: "
            f"{edges.get('rows_with_source_not_in_features', 'not checked')}",
            f"- Rows with destination ID absent from features: "
            f"{edges.get('rows_with_destination_not_in_features', 'not checked')}",
            "- Full unmatched source/destination ID lists are in the JSON report.",
            "",
            "## Missing Values and Parsing",
            "",
        ]
    )
    for key in ("features", "classes", "edges"):
        table = result.get(key, {})
        lines.append(
            f"- {key}: {table.get('missing_values_by_column', {})}; "
            f"storage uses strings to preserve IDs"
        )
    lines.append(
        "- Feature numeric parse failures by column: "
        f"{features.get('numeric_parse_failures_by_column', {})}"
    )
    lines.append(
        "- Infinite feature values by column: "
        f"{features.get('infinite_values_by_column', {})}"
    )

    lines.extend(["", "## Warnings", ""])
    lines.extend([f"- {warning}" for warning in warnings] or ["- None."])
    lines.extend(["", "## Errors", ""])
    lines.extend([f"- {error}" for error in errors] or ["- None."])
    lines.append("")
    return "\n".join(lines)


def print_terminal_summary(result: dict[str, Any]) -> None:
    print("Elliptic dataset inspection (read-only)")
    print(f"Data directory: {DATA_DIR}")
    print("\nFiles:")
    for key, file_result in result["files"].items():
        table = result.get(key, {})
        row_count = table.get("row_count", "not read")
        row_count_text = f"{row_count:,}" if isinstance(row_count, int) else str(row_count)
        print(
            f"- {file_result['name']}: {file_result['size_bytes']:,} bytes; "
            f"header={'yes' if table.get('has_header') else 'no'}; "
            f"rows={row_count_text}; "
            f"columns={table.get('column_count', 'not read')}"
        )
    if "features" in result:
        features = result["features"]
        print("\nTransactions and features:")
        print(f"- Transactions: {features['row_count']:,}")
        print(f"- Feature columns excluding ID/time_step: {features['feature_column_count_excluding_txId_and_time_step']}")
        print(f"- Feature columns including time_step: {features['feature_column_count_including_time_step']}")
        print(f"- Time-step distribution: {features['time_step_distribution']}")
        print(f"- Out-of-range time-step rows: {features['time_step_out_of_expected_range_rows']:,}")
        print(f"- Missing cells: {features['missing_value_count']:,}; by column: {features['missing_values_by_column']}")
        print(f"- Numeric parse failures: {features['numeric_parse_failure_count']:,}; by column: {features['numeric_parse_failures_by_column']}")
        print(f"- Infinite values: {features['infinite_value_count']:,}; by column: {features['infinite_values_by_column']}")
        print(f"- Duplicate transaction ID rows: {features['duplicate_transaction_id_rows']:,}; unique duplicate IDs: {len(features['duplicate_transaction_id_values']):,}")

    if "classes" in result:
        classes = result["classes"]
        print("\nLabels (unknown remains a separate label):")
        for label in ("1", "2", "unknown"):
            count = classes["label_counts"].get(label, 0)
            percentage = classes["label_percentages_of_class_rows"].get(label, 0.0)
            label_name = {"1": "class 1 (illicit)", "2": "class 2 (licit)", "unknown": "unknown"}[label]
            print(f"- {label_name}: {count:,} ({percentage:.6f}%)")
        print(f"- All raw label counts: {classes['label_counts']}")
        print(f"- Labeled subset size (classes 1 and 2 only): {classes['labeled_row_count']:,}")
        print(f"- Class 1/2 percentages among labeled rows: {classes['label_percentages_of_labeled_rows']}")
        print(f"- Duplicate class transaction ID rows: {classes['duplicate_transaction_id_rows']:,}")

    if "relationships" in result:
        relationships = result["relationships"]
        print("\nFeature/class ID relationship:")
        print(f"- Feature IDs without class rows: {relationships['feature_ids_without_class_count']:,}")
        print(f"- Class IDs without feature rows: {relationships['class_ids_without_feature_count']:,}")
        print(f"- Feature IDs without class (sample up to 20): {relationships['feature_ids_without_class'][:20]}")
        print(f"- Class IDs without features (sample up to 20): {relationships['class_ids_without_feature'][:20]}")

    if "edges" in result:
        edges = result["edges"]
        print("\nEdges:")
        print(f"- Rows: {edges['row_count']:,}; unique directed edges: {edges['unique_edge_count']:,}")
        print(f"- Duplicate edge rows: {edges['duplicate_edge_rows']:,}; unique duplicate pairs: {len(edges['duplicate_edge_values']):,}")
        print(f"- Self-loop rows: {edges['self_loop_rows']:,}")
        print(f"- Missing source/destination IDs: {edges['missing_source_id_rows']:,}/{edges['missing_destination_id_rows']:,}")
        print(f"- Rows with source/destination absent from features: {edges['rows_with_source_not_in_features']:,}/{edges['rows_with_destination_not_in_features']:,}")
        print(f"- Unique unmatched source/destination IDs: {edges['unique_source_ids_not_in_features_count']:,}/{edges['unique_destination_ids_not_in_features_count']:,}")

    print("\nSHA-256:")
    for file_result in result["files"].values():
        print(f"- {file_result['name']}: {file_result['sha256']}")

    print("\nWarnings:")
    for warning in result["warnings"]:
        print(f"- {warning}")
    if not result["warnings"]:
        print("- None.")

    print("\nErrors:")
    for error in result["errors"]:
        print(f"- {error}")
    if not result["errors"]:
        print("- None.")

    print(f"\nJSON report: {RESULTS_PATH}")
    print(f"Markdown report: {REPORT_PATH}")


def main() -> int:
    result: dict[str, Any] = {
        "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_directory": str(DATA_DIR),
        "chunk_size": CHUNK_SIZE,
        "files": {},
        "warnings": [],
        "errors": [],
    }
    missing_files = [name for name in DATA_FILES.values() if not (DATA_DIR / name).is_file()]
    if missing_files:
        result["errors"].append(
            "Required CSV file(s) not found: " + ", ".join(missing_files)
        )
        print_terminal_summary(result)
        return 1

    layouts: dict[str, dict[str, Any]] = {}
    for key, filename in DATA_FILES.items():
        path = DATA_DIR / filename
        try:
            layout = inspect_csv_layout(path)
            layouts[key] = layout
            result["files"][key] = {
                "name": filename,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "has_header": layout["has_header"],
                "first_row_column_count": layout["first_row_columns"],
                "header_names": layout["header_names"],
            }
            if not layout["has_header"]:
                result["warnings"].append(
                    f"{filename} has no header; column names are assigned from the "
                    "documented positional layout where applicable."
                )
        except Exception as error:  # Keep a file-level failure visible in both reports.
            result["errors"].append(f"Could not inspect {filename}: {type(error).__name__}: {error}")

    try:
        if "features" in layouts:
            result["features"], feature_ids = inspect_features(
                DATA_DIR / DATA_FILES["features"], layouts["features"]
            )
        else:
            feature_ids = set()

        if "classes" in layouts:
            result["classes"], class_ids = inspect_classes(
                DATA_DIR / DATA_FILES["classes"], layouts["classes"]
            )
        else:
            class_ids = set()

        if "features" in result and "classes" in result:
            feature_ids_without_class = sorted(feature_ids - class_ids)
            class_ids_without_feature = sorted(class_ids - feature_ids)
            result["relationships"] = {
                "feature_unique_ids": len(feature_ids),
                "class_unique_ids": len(class_ids),
                "feature_ids_without_class_count": len(feature_ids_without_class),
                "class_ids_without_feature_count": len(class_ids_without_feature),
                "feature_ids_without_class": feature_ids_without_class,
                "class_ids_without_feature": class_ids_without_feature,
                "feature_rows_without_matching_class_including_duplicate_rows": (
                    result["features"]["duplicate_transaction_id_rows"]
                    + len(feature_ids_without_class)
                ),
                "class_rows_without_matching_feature_including_duplicate_rows": (
                    result["classes"]["duplicate_transaction_id_rows"]
                    + len(class_ids_without_feature)
                ),
            }

        if "edges" in layouts and "features" in result:
            result["edges"] = inspect_edges(
                DATA_DIR / DATA_FILES["edges"], layouts["edges"], feature_ids
            )

    except Exception as error:
        result["errors"].append(f"Inspection failed: {type(error).__name__}: {error}")

    if "features" in result:
        feature_summary = result["features"]
        if feature_summary["time_step_out_of_expected_range_rows"]:
            result["warnings"].append("Some feature rows have time_step values outside 1-49.")
        if feature_summary["missing_value_count"]:
            result["warnings"].append("Feature CSV contains missing/empty values.")
        if feature_summary["numeric_parse_failure_count"]:
            result["warnings"].append("Some feature values could not be parsed as numeric values.")
        if feature_summary["infinite_value_count"]:
            result["warnings"].append("Feature CSV contains infinite numeric values.")
        if feature_summary["duplicate_transaction_id_rows"]:
            result["warnings"].append("Feature CSV contains duplicate transaction IDs.")

    if "classes" in result:
        class_summary = result["classes"]
        if class_summary["duplicate_transaction_id_rows"]:
            result["warnings"].append("Class CSV contains duplicate transaction IDs.")
        if class_summary["unexpected_label_counts"]:
            result["warnings"].append("Class CSV contains labels outside 1, 2, and unknown.")
        if class_summary["empty_label_rows"]:
            result["warnings"].append("Class CSV contains empty labels; they remain unassigned.")

    if "relationships" in result:
        if result["relationships"]["feature_ids_without_class_count"]:
            result["warnings"].append("Some feature transaction IDs have no class row.")
        if result["relationships"]["class_ids_without_feature_count"]:
            result["warnings"].append("Some class transaction IDs have no feature row.")

    if "edges" in result:
        edge_summary = result["edges"]
        if edge_summary["duplicate_edge_rows"]:
            result["warnings"].append("Edge CSV contains duplicate directed edges.")
        if edge_summary["self_loop_rows"]:
            result["warnings"].append("Edge CSV contains self-loops.")
        if edge_summary["missing_source_id_rows"] or edge_summary["missing_destination_id_rows"]:
            result["warnings"].append("Edge CSV contains missing source or destination IDs.")
        if (
            edge_summary["rows_with_source_not_in_features"]
            or edge_summary["rows_with_destination_not_in_features"]
        ):
            result["warnings"].append("Some edge endpoint IDs do not occur in the feature file.")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    safe_result = json_safe(result)
    RESULTS_PATH.write_text(
        json.dumps(safe_result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    REPORT_PATH.write_text(build_report(safe_result), encoding="utf-8")
    print_terminal_summary(safe_result)
    return 1 if safe_result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Independently validate Phase 4 prepared Elliptic data without modifying it."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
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
JSON_PATH = RESULTS_DIR / "phase4_independent_validation.json"
REPORT_PATH = DOCS_DIR / "PHASE4_VALIDATION_REPORT.md"
CHUNK_SIZE = 20_000
CORRELATION_THRESHOLD = 0.95

FEATURE_FILE = "elliptic_txs_features.csv"
CLASS_FILE = "elliptic_txs_classes.csv"
EDGE_FILE = "elliptic_txs_edgelist.csv"
PARTITION_FILES = {
    "train": "train_labeled.parquet",
    "validation": "validation_labeled.parquet",
    "test": "test_labeled.parquet",
    "unknown": "unknown_transactions.parquet",
    "unassigned": "unassigned_feature_transactions.parquet",
    "unmatched_class_labels": "unmatched_class_labels.parquet",
    "edges": "edges.parquet",
}
EXPECTED_ROWS = {
    "train": 29_894,
    "validation": 7_829,
    "test": 8_841,
    "unknown": 157_205,
    "unassigned": 0,
    "unmatched_class_labels": 0,
    "edges": 234_355,
}
SPLIT_RANGES = {
    "train": (1, 34),
    "validation": (35, 41),
    "test": (42, 49),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while block := file_handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_record(
    checks: list[dict[str, Any]],
    name: str,
    passed: bool,
    details: Any,
) -> None:
    checks.append({"check": name, "passed": bool(passed), "details": details})


def split_from_step(step: Any) -> str | None:
    if pd.isna(step):
        return None
    step = int(step)
    for split_name, (first, last) in SPLIT_RANGES.items():
        if first <= step <= last:
            return split_name
    return None


def read_original_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    feature_columns = ["txId", "time_step"] + [
        f"feature_{index}" for index in range(1, 166)
    ]
    feature_dtypes: dict[str, Any] = {"txId": "string", "time_step": "Int64"}
    feature_dtypes.update({column: "float64" for column in feature_columns[2:]})
    features = pd.read_csv(
        SOURCE_DIR / FEATURE_FILE,
        header=None,
        names=feature_columns,
        dtype=feature_dtypes,
        keep_default_na=True,
        encoding="utf-8-sig",
        low_memory=False,
    )
    classes = pd.read_csv(
        SOURCE_DIR / CLASS_FILE,
        dtype={"txId": "string", "class": "string"},
        keep_default_na=False,
        encoding="utf-8-sig",
        low_memory=False,
    )
    edges = pd.read_csv(
        SOURCE_DIR / EDGE_FILE,
        dtype={"txId1": "string", "txId2": "string"},
        keep_default_na=False,
        encoding="utf-8-sig",
        low_memory=False,
    )
    return features, classes, edges, feature_columns[2:]


def read_prepared_partitions(feature_columns: list[str]) -> dict[str, pd.DataFrame]:
    required_columns = ["txId", "time_step", *feature_columns, "class", "split"]
    partitions: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "validation", "test", "unknown", "unassigned"):
        path = PROCESSED_DIR / PARTITION_FILES[split_name]
        partitions[split_name] = pd.read_parquet(path, columns=required_columns)
    partitions["unmatched_class_labels"] = pd.read_parquet(
        PROCESSED_DIR / PARTITION_FILES["unmatched_class_labels"],
        columns=["txId", "class"],
    )
    partitions["edges"] = pd.read_parquet(
        PROCESSED_DIR / PARTITION_FILES["edges"]
    )
    return partitions


def calculate_correlations(
    features: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    values = features[feature_columns].to_numpy(dtype=np.float64, copy=True)
    correlation = np.corrcoef(values, rowvar=False)
    correlated_pairs: list[dict[str, Any]] = []
    identical_pairs: list[dict[str, str]] = []
    for left_index, left_name in enumerate(feature_columns):
        for right_index in range(left_index + 1, len(feature_columns)):
            right_name = feature_columns[right_index]
            coefficient = float(correlation[left_index, right_index])
            if np.isfinite(coefficient) and abs(coefficient) >= CORRELATION_THRESHOLD:
                correlated_pairs.append(
                    {
                        "feature_a": left_name,
                        "feature_b": right_name,
                        "pearson_r": coefficient,
                    }
                )
            if np.array_equal(values[:, left_index], values[:, right_index]):
                identical_pairs.append(
                    {"feature_a": left_name, "feature_b": right_name}
                )
    correlated_pairs.sort(key=lambda pair: abs(pair["pearson_r"]), reverse=True)
    return correlated_pairs, identical_pairs


def label_distribution(frame: pd.DataFrame) -> dict[str, int]:
    labels = frame["class"].astype("string")
    return {
        "class_1_illicit": int(labels.eq("1").sum()),
        "class_2_licit": int(labels.eq("2").sum()),
        "unknown": int(labels.eq("unknown").sum()),
        "other_or_missing": int((~labels.isin(["1", "2", "unknown"])).sum()),
    }


def report_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 4 Independent Validation Report",
        "",
        f"Generated (UTC): {report['generated_at_utc']}",
        "",
        "This validator independently reads the original CSVs and prepared Parquet files. "
        "It does not rely on the split annotations to derive edge relations, and it does "
        "not modify source or prepared data. No model is trained and no predictive "
        "performance metric is computed.",
        "",
        "## Overall Status",
        "",
        f"- Status: **{'PASS' if report['validation_errors'] == 0 else 'FAIL'}**",
        f"- Passed checks: {report['checks_passed']}",
        f"- Failed checks: {report['checks_failed']}",
        f"- Validation errors: {report['validation_errors']}",
        "",
        "## Prepared File Row Counts",
        "",
        "| File | Rows | Expected rows | Pass |",
        "|---|---:|---:|---|",
    ]
    for name in PARTITION_FILES:
        item = report["prepared_files"][name]
        lines.append(
            f"| `{item['file']}` | {item['rows']:,} | {item['expected_rows']:,} | "
            f"{'yes' if item['row_count_matches_expected'] else 'no'} |"
        )

    lines.extend(
        [
            "",
            "## ID, Label, Feature, and Time-Step Integrity",
            "",
        ]
    )
    for check in report["integrity_checks"]:
        lines.append(
            f"- **{'PASS' if check['passed'] else 'FAIL'}** {check['check']}: "
            f"{json.dumps(check['details'], ensure_ascii=False, sort_keys=True)}"
        )

    edge = report["edge_validation"]
    lines.extend(
        [
            "",
            "## Independent Edge Validation",
            "",
            f"- Source edge rows: {edge['source_edge_rows']:,}",
            f"- Prepared edge rows: {edge['prepared_edge_rows']:,}",
            f"- Duplicate directed edges: {edge['duplicate_directed_edge_rows']:,}",
            f"- Self-loops: {edge['self_loop_rows']:,}",
            f"- Missing source/destination IDs: {edge['missing_source_ids']:,} / {edge['missing_destination_ids']:,}",
            f"- Endpoints absent from original feature IDs: {edge['source_ids_absent_from_features']:,} / {edge['destination_ids_absent_from_features']:,}",
            f"- Same-time-step edges: {edge['same_time_step_edges']:,}",
            f"- Cross-time-step edges: {edge['cross_time_step_edges']:,}",
            f"- Same-split edges (recalculated): {edge['same_split_edges']:,}",
            f"- Cross-split edges (recalculated): {edge['cross_split_edges']:,}",
            f"- Prepared endpoint/relation annotations match independent recomputation: {edge['annotations_match_recomputation']}",
            "",
            "## Correlated Features",
            "",
            f"Recomputed with NumPy Pearson correlation from the original feature CSV. "
            f"Threshold: absolute correlation >= {CORRELATION_THRESHOLD}; "
            f"pairs found: {len(report['correlated_feature_pairs'])}.",
            "",
            "| Feature A | Feature B | Pearson r |",
            "|---|---|---:|",
        ]
    )
    for pair in report["correlated_feature_pairs"]:
        lines.append(
            f"| `{pair['feature_a']}` | `{pair['feature_b']}` | {pair['pearson_r']:.17g} |"
        )
    lines.extend(["", "### Identical Feature Columns", ""])
    if report["identical_feature_pairs"]:
        lines.extend(
            [f"- `{pair['feature_a']}` and `{pair['feature_b']}` are exactly equal across all rows." for pair in report["identical_feature_pairs"]]
        )
    else:
        lines.append("No feature pairs are exactly identical across all rows.")
    lines.extend(
        [
            "",
            "No feature was removed or altered during this validation.",
            "",
            "## Temporal Leakage Notes",
            "",
            "The dataset documentation says the first 94 features include local transaction "
            "information (including the time step) and the remaining 72 are aggregated "
            "one-hop backward/forward neighbor features. The documentation does not give "
            "complete per-column definitions or enough availability-time detail to prove "
            "that every aggregate would be known at a real-time prediction cutoff.",
            "",
            "The independently recalculated edge list contains no cross-time-step edges. "
            "This structural fact does not prove that precomputed same-step or neighbor "
            "aggregates are causal. Time-based splits alone do not establish leakage-free "
            "or real-time prediction validity. Feature reconstruction/provenance auditing "
            "would be required before making such a claim.",
            "",
            "## Warnings",
            "",
        ]
    )
    lines.extend([f"- {warning}" for warning in report["warnings"]] or ["- None."])
    lines.extend(["", "## Errors", ""])
    lines.extend([f"- {error}" for error in report["errors"]] or ["- None."])
    lines.append("")
    return "\n".join(lines)


def print_results(report: dict[str, Any]) -> None:
    print("Phase 4 independent validation (read-only)")
    print(f"Overall status: {'PASS' if report['checks_failed'] == 0 else 'FAIL'}")
    print(f"Checks passed/failed: {report['checks_passed']}/{report['checks_failed']}")
    print("\nParquet row counts:")
    for name, item in report["prepared_files"].items():
        print(
            f"- {item['file']}: {item['rows']:,} rows; expected={item['expected_rows']:,}; "
            f"{'PASS' if item['row_count_matches_expected'] else 'FAIL'}"
        )
    print("\nIntegrity checks:")
    for check in report["integrity_checks"]:
        print(f"- {'PASS' if check['passed'] else 'FAIL'}: {check['check']}: {check['details']}")

    edge = report["edge_validation"]
    print("\nIndependent edge checks:")
    for key in (
        "source_edge_rows",
        "prepared_edge_rows",
        "duplicate_directed_edge_rows",
        "self_loop_rows",
        "missing_source_ids",
        "missing_destination_ids",
        "source_ids_absent_from_features",
        "destination_ids_absent_from_features",
        "same_time_step_edges",
        "cross_time_step_edges",
        "same_split_edges",
        "cross_split_edges",
    ):
        print(f"- {key}: {edge[key]:,}")
    print(f"- prepared annotation match: {edge['annotations_match_recomputation']}")

    print("\nRecomputed correlated feature pairs (NumPy Pearson r):")
    print(f"- threshold: |r| >= {CORRELATION_THRESHOLD}; count: {len(report['correlated_feature_pairs'])}")
    for pair in report["correlated_feature_pairs"]:
        print(f"- {pair['feature_a']} / {pair['feature_b']}: r={pair['pearson_r']:.17g}")
    print("\nExactly identical feature columns:")
    if report["identical_feature_pairs"]:
        for pair in report["identical_feature_pairs"]:
            print(f"- {pair['feature_a']} / {pair['feature_b']}")
    else:
        print("- None.")

    print("\nLeakage note:")
    print("- 94 local and 72 one-hop neighbor-aggregated features are described in dataset docs;")
    print("  per-column availability is incomplete, so causal/real-time validity is not established.")
    print("- No cross-time-step edges were found; this does not prove neighbor aggregates are causal.")
    print("\nWarnings:")
    for warning in report["warnings"]:
        print(f"- {warning}")
    if not report["warnings"]:
        print("- None.")
    print("\nErrors:")
    for error in report["errors"]:
        print(f"- {error}")
    if not report["errors"]:
        print("- None.")
    print(f"\nJSON report: {JSON_PATH}")
    print(f"Markdown report: {REPORT_PATH}")


def main() -> int:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    required_paths = [
        SOURCE_DIR / FEATURE_FILE,
        SOURCE_DIR / CLASS_FILE,
        SOURCE_DIR / EDGE_FILE,
        *(PROCESSED_DIR / filename for filename in PARTITION_FILES.values()),
    ]
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        errors.append("Missing required source/prepared files: " + ", ".join(missing_paths))
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "errors": errors,
            "warnings": warnings,
            "checks_passed": 0,
            "checks_failed": 1,
            "validation_errors": len(errors),
            "checks": checks,
            "prepared_files": {},
            "integrity_checks": [],
            "edge_validation": {},
            "correlated_feature_pairs": [],
            "identical_feature_pairs": [],
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        REPORT_PATH.write_text(report_markdown(report), encoding="utf-8")
        print_results(report)
        return 1

    features, classes, source_edges, feature_columns = read_original_tables()
    partitions = read_prepared_partitions(feature_columns)
    source_ids = features["txId"].astype(str)
    source_id_set = set(source_ids)
    source_time_by_id = dict(zip(source_ids, features["time_step"].astype("Int64")))
    class_by_id = dict(zip(classes["txId"].astype(str), classes["class"].astype(str)))

    prepared_files: dict[str, Any] = {}
    for name, filename in PARTITION_FILES.items():
        prepared = partitions[name]
        rows = int(len(prepared))
        expected = EXPECTED_ROWS[name]
        prepared_files[name] = {
            "file": filename,
            "path": str(PROCESSED_DIR / filename),
            "rows": rows,
            "expected_rows": expected,
            "row_count_matches_expected": rows == expected,
            "columns": list(prepared.columns),
        }
        check_record(
            checks,
            f"{filename} row count is {expected}",
            rows == expected,
            {"actual": rows, "expected": expected},
        )

    transaction_partition_names = ["train", "validation", "test", "unknown", "unassigned"]
    transaction_ids_by_partition: dict[str, list[str]] = {
        name: partitions[name]["txId"].astype(str).tolist()
        for name in transaction_partition_names
    }
    partition_sets = {name: set(ids) for name, ids in transaction_ids_by_partition.items()}
    union_ids: set[str] = set()
    duplicate_id_counts: dict[str, int] = {}
    overlap_pairs: dict[str, int] = {}
    for name, ids in transaction_ids_by_partition.items():
        duplicate_id_counts[name] = len(ids) - len(set(ids))
        check_record(
            checks,
            f"{name} partition transaction IDs are unique",
            duplicate_id_counts[name] == 0,
            {"duplicate_rows": duplicate_id_counts[name]},
        )
        union_ids |= partition_sets[name]
    for left_index, left in enumerate(transaction_partition_names):
        for right in transaction_partition_names[left_index + 1 :]:
            count = len(partition_sets[left] & partition_sets[right])
            overlap_pairs[f"{left}/{right}"] = count
    check_record(
        checks,
        "No transaction ID appears in multiple partitions",
        all(count == 0 for count in overlap_pairs.values()),
        overlap_pairs,
    )
    check_record(
        checks,
        "Partition transaction IDs exactly cover source feature IDs",
        union_ids == source_id_set,
        {
            "source_unique_ids": len(source_id_set),
            "prepared_unique_ids": len(union_ids),
            "source_ids_missing_from_prepared": len(source_id_set - union_ids),
            "prepared_ids_absent_from_source": len(union_ids - source_id_set),
        },
    )

    expected_feature_columns = ["txId", "time_step", *feature_columns]
    feature_column_checks: dict[str, Any] = {}
    for name in transaction_partition_names:
        columns = list(partitions[name].columns)
        missing_columns = [column for column in expected_feature_columns if column not in columns]
        feature_column_checks[name] = {
            "expected_feature_count": len(feature_columns),
            "present_feature_count": sum(column in columns for column in feature_columns),
            "missing_columns": missing_columns,
        }
        check_record(
            checks,
            f"{name} partition preserves all original feature columns",
            not missing_columns,
            feature_column_checks[name],
        )

    prepared_transactions = pd.concat(
        [partitions[name] for name in transaction_partition_names],
        ignore_index=True,
    )
    prepared_by_id = prepared_transactions.set_index("txId", drop=False)
    value_match = True
    mismatch_details: dict[str, Any] = {"mismatched_rows": 0, "mismatched_feature_cells": 0}
    source_values = features[["time_step", *feature_columns]]
    for start in range(0, len(features), CHUNK_SIZE):
        source_chunk = features.iloc[start : start + CHUNK_SIZE]
        transaction_chunk_ids = source_chunk["txId"].astype(str).tolist()
        prepared_chunk = prepared_by_id.loc[transaction_chunk_ids]
        source_matrix = source_chunk[feature_columns].to_numpy(dtype=np.float64, copy=False)
        prepared_matrix = prepared_chunk[feature_columns].to_numpy(dtype=np.float64, copy=False)
        equality = np.isclose(source_matrix, prepared_matrix, rtol=0.0, atol=0.0, equal_nan=True)
        mismatch_cells = int((~equality).sum())
        mismatch_details["mismatched_feature_cells"] += mismatch_cells
        mismatch_details["mismatched_rows"] += int((~equality).any(axis=1).sum())
        source_steps = source_chunk["time_step"].to_numpy(dtype=np.int64, na_value=-1)
        prepared_steps = prepared_chunk["time_step"].to_numpy(dtype=np.int64, na_value=-1)
        mismatch_details.setdefault("mismatched_time_step_rows", 0)
        mismatch_details["mismatched_time_step_rows"] += int((source_steps != prepared_steps).sum())
    value_match = (
        mismatch_details["mismatched_feature_cells"] == 0
        and mismatch_details["mismatched_time_step_rows"] == 0
    )
    check_record(
        checks,
        "Prepared feature values and time_step exactly match source rows by txId",
        value_match,
        mismatch_details,
    )

    prepared_class_by_id = dict(
        zip(prepared_transactions["txId"].astype(str), prepared_transactions["class"].astype("string"))
    )
    class_label_mismatches = [
        transaction_id
        for transaction_id in source_id_set
        if str(class_by_id.get(transaction_id, "<missing>"))
        != str(prepared_class_by_id.get(transaction_id, "<missing>"))
    ]
    check_record(
        checks,
        "Class labels match original class CSV by transaction ID",
        not class_label_mismatches,
        {"mismatch_count": len(class_label_mismatches), "sample_ids": class_label_mismatches[:20]},
    )

    unknown_ids = partition_sets["unknown"]
    labeled_ids = partition_sets["train"] | partition_sets["validation"] | partition_sets["test"]
    unknown_overlap = unknown_ids & labeled_ids
    check_record(
        checks,
        "No unknown transaction appears in a labeled split",
        not unknown_overlap,
        {"overlap_count": len(unknown_overlap), "sample_ids": sorted(unknown_overlap)[:20]},
    )
    unknown_labels = set(partitions["unknown"]["class"].astype(str))
    check_record(
        checks,
        "Unknown partition contains only the unknown label",
        unknown_labels <= {"unknown"},
        {"labels": sorted(unknown_labels)},
    )
    split_label_checks = {}
    for split_name in ("train", "validation", "test"):
        frame = partitions[split_name]
        labels = set(frame["class"].astype(str))
        expected_range = SPLIT_RANGES[split_name]
        actual_range = (
            int(frame["time_step"].min()) if len(frame) else None,
            int(frame["time_step"].max()) if len(frame) else None,
        )
        expected_split_labels = set(frame["time_step"].map(split_from_step).dropna())
        split_label_checks[split_name] = {
            "labels": sorted(labels),
            "time_step_range": actual_range,
            "expected_time_step_range": expected_range,
            "split_values": sorted(set(frame["split"].astype(str))),
        }
        passed = (
            labels <= {"1", "2"}
            and actual_range == expected_range
            and set(frame["split"].astype(str)) == {split_name}
            and expected_split_labels <= {split_name}
        )
        check_record(
            checks,
            f"{split_name} labels and time steps match assigned split",
            passed,
            split_label_checks[split_name],
        )
    labeled_class_values = set().union(
        *(set(partitions[name]["class"].astype(str)) for name in ("train", "validation", "test"))
    )
    check_record(
        checks,
        "Class 1 and class 2 labels are both preserved in labeled partitions",
        labeled_class_values == {"1", "2"},
        {
            "labels_in_labeled_partitions": sorted(labeled_class_values),
            "distribution_by_partition": {
                name: label_distribution(partitions[name])
                for name in ("train", "validation", "test")
            },
        },
    )

    correlation_pairs, identical_pairs = calculate_correlations(features, feature_columns)
    reported_summary_path = RESULTS_DIR / "preparation_summary.json"
    phase4_summary = json.loads(reported_summary_path.read_text(encoding="utf-8"))
    phase4_pairs = phase4_summary.get("feature_diagnostics", {}).get("high_correlation_pairs", [])
    independent_pair_keys = {
        (pair["feature_a"], pair["feature_b"]): pair["pearson_r"]
        for pair in correlation_pairs
    }
    phase4_pair_keys = {
        (pair["feature_a"], pair["feature_b"]): pair["pearson_r"]
        for pair in phase4_pairs
    }
    pair_names_match = set(independent_pair_keys) == set(phase4_pair_keys)
    max_pair_correlation_difference = max(
        (
            abs(independent_pair_keys[key] - phase4_pair_keys[key])
            for key in set(independent_pair_keys) & set(phase4_pair_keys)
        ),
        default=0.0,
    )
    check_record(
        checks,
        "Independent NumPy correlation recomputation matches the 96 Phase 4 pairs",
        len(correlation_pairs) == 96 and pair_names_match and max_pair_correlation_difference < 1e-8,
        {
            "independent_pair_count": len(correlation_pairs),
            "phase4_pair_count": len(phase4_pairs),
            "pair_names_match": pair_names_match,
            "max_abs_coefficient_difference": max_pair_correlation_difference,
            "threshold": CORRELATION_THRESHOLD,
        },
    )

    source_id_to_step = dict(zip(source_ids, features["time_step"].astype(int)))
    source_pairs = list(zip(source_edges["txId1"].astype(str), source_edges["txId2"].astype(str)))
    prepared_edges = partitions["edges"]
    prepared_pairs = list(zip(prepared_edges["txId1"].astype(str), prepared_edges["txId2"].astype(str)))
    source_pair_set = set(source_pairs)
    prepared_pair_set = set(prepared_pairs)
    source_missing_from_features = [
        source for source, _ in source_pairs if source not in source_id_set
    ]
    destination_missing_from_features = [
        destination for _, destination in source_pairs if destination not in source_id_set
    ]
    duplicate_edge_rows = len(source_pairs) - len(source_pair_set)
    self_loop_rows = sum(source == destination for source, destination in source_pairs)

    edge_same_time_step = 0
    edge_cross_time_step = 0
    edge_same_split = 0
    edge_cross_split = 0
    edge_unmatched = 0
    relation_mismatches = 0
    endpoint_annotation_mismatches = 0
    for row in prepared_edges.itertuples(index=False):
        source = str(row.txId1)
        destination = str(row.txId2)
        source_step = source_id_to_step.get(source)
        destination_step = source_id_to_step.get(destination)
        source_split = split_from_step(source_step)
        destination_split = split_from_step(destination_step)
        if source_step is None or destination_step is None:
            edge_unmatched += 1
            expected_relation = "unmatched_endpoint"
        else:
            if source_step == destination_step:
                edge_same_time_step += 1
            else:
                edge_cross_time_step += 1
            if source_split == destination_split:
                edge_same_split += 1
                expected_relation = "within_split"
            else:
                edge_cross_split += 1
                expected_relation = "cross_split"
        if str(row.split_relation) != expected_relation:
            relation_mismatches += 1
        if (
            (None if pd.isna(row.source_time_step) else int(row.source_time_step)) != source_step
            or (None if pd.isna(row.destination_time_step) else int(row.destination_time_step)) != destination_step
            or (None if pd.isna(row.source_split) else str(row.source_split)) != source_split
            or (None if pd.isna(row.destination_split) else str(row.destination_split)) != destination_split
        ):
            endpoint_annotation_mismatches += 1

    edge_validation = {
        "source_edge_rows": len(source_edges),
        "prepared_edge_rows": len(prepared_edges),
        "source_and_prepared_edge_pairs_match": source_pairs == prepared_pairs,
        "source_and_prepared_edge_pair_sets_match": source_pair_set == prepared_pair_set,
        "duplicate_directed_edge_rows": duplicate_edge_rows,
        "self_loop_rows": self_loop_rows,
        "missing_source_ids": int(source_edges["txId1"].isna().sum() + source_edges["txId1"].eq("").sum()),
        "missing_destination_ids": int(source_edges["txId2"].isna().sum() + source_edges["txId2"].eq("").sum()),
        "source_ids_absent_from_features": len(set(source_missing_from_features)),
        "destination_ids_absent_from_features": len(set(destination_missing_from_features)),
        "same_time_step_edges": edge_same_time_step,
        "cross_time_step_edges": edge_cross_time_step,
        "same_split_edges": edge_same_split,
        "cross_split_edges": edge_cross_split,
        "edges_with_unmatched_endpoint": edge_unmatched,
        "independent_relation_mismatches": relation_mismatches,
        "endpoint_annotation_mismatches": endpoint_annotation_mismatches,
        "annotations_match_recomputation": relation_mismatches == 0 and endpoint_annotation_mismatches == 0,
    }
    check_record(
        checks,
        "Prepared edges preserve the original source/destination edge rows",
        len(source_pairs) == len(prepared_pairs) and source_pair_set == prepared_pair_set,
        {
            "source_rows": len(source_pairs),
            "prepared_rows": len(prepared_pairs),
            "row_order_matches": source_pairs == prepared_pairs,
            "unique_pair_sets_match": source_pair_set == prepared_pair_set,
        },
    )
    check_record(
        checks,
        "Independent edge time-step/split relations match stored annotations",
        edge_validation["annotations_match_recomputation"],
        {
            "relation_mismatches": relation_mismatches,
            "endpoint_annotation_mismatches": endpoint_annotation_mismatches,
            "same_split_edges": edge_same_split,
            "cross_split_edges": edge_cross_split,
        },
    )
    check_record(
        checks,
        "No duplicate edges, self-loops, missing endpoints, or unmatched endpoints",
        duplicate_edge_rows == 0
        and self_loop_rows == 0
        and not source_missing_from_features
        and not destination_missing_from_features
        and edge_unmatched == 0,
        edge_validation,
    )

    source_hashes = {
        FEATURE_FILE: sha256_file(SOURCE_DIR / FEATURE_FILE),
        CLASS_FILE: sha256_file(SOURCE_DIR / CLASS_FILE),
        EDGE_FILE: sha256_file(SOURCE_DIR / EDGE_FILE),
    }
    phase3_path = RESULTS_DIR / "elliptic_dataset_inspection.json"
    phase3_files = json.loads(phase3_path.read_text(encoding="utf-8"))["files"]
    hashes_match_phase3 = all(
        source_hashes[filename] == phase3_files[key]["sha256"]
        for key, filename in (("features", FEATURE_FILE), ("classes", CLASS_FILE), ("edges", EDGE_FILE))
    )
    check_record(
        checks,
        "Original source hashes match Phase 3 inspection hashes",
        hashes_match_phase3,
        source_hashes,
    )

    errors = [check["check"] + ": " + str(check["details"]) for check in checks if not check["passed"]]
    if identical_pairs:
        warnings.append(
            f"{len(identical_pairs)} feature-column pair(s) are exactly identical across all transactions."
        )
    else:
        warnings.append("No feature columns are exactly identical across all transactions.")
    warnings.append(
        "Neighbor aggregate feature availability is not fully documented; temporal splitting does not prove causal or real-time validity."
    )
    warnings.append(
        "Correlation analysis is descriptive only; no correlated features were removed."
    )

    integrity_checks = checks.copy()
    for split_name in ("train", "validation", "test"):
        frame = partitions[split_name]
        integrity_checks.append(
            {
                "check": f"{split_name} class distribution",
                "passed": True,
                "details": label_distribution(frame),
            }
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validator": "Independent implementation; reads original CSVs and prepared Parquet files; does not import Phase 4 preparation code.",
        "environment": {
            "python": platform.python_version(),
            "pandas": package_version("pandas"),
            "numpy": package_version("numpy"),
            "pyarrow": package_version("pyarrow"),
        },
        "source_sha256": source_hashes,
        "expected_split_ranges": SPLIT_RANGES,
        "prepared_files": prepared_files,
        "integrity_checks": integrity_checks,
        "checks_passed": sum(check["passed"] for check in checks),
        "checks_failed": sum(not check["passed"] for check in checks),
        "validation_errors": len(errors),
        "errors": errors,
        "warnings": warnings,
        "edge_validation": edge_validation,
        "correlation_method": "NumPy corrcoef on original CSV feature values; Pearson correlation; no prepared-data annotations used.",
        "correlation_threshold_absolute": CORRELATION_THRESHOLD,
        "correlated_feature_pairs": correlation_pairs,
        "correlated_feature_pair_count": len(correlation_pairs),
        "identical_feature_pairs": identical_pairs,
        "identical_feature_pair_count": len(identical_pairs),
        "feature_documentation_review": {
            "source": "research/docs/DATASET_DOCUMENTATION.md",
            "documented_structure": "166 features including time_step; the first 94 include local information, the remaining 72 are one-hop backward/forward neighbor aggregates.",
            "limitation": "Exact semantic definitions and causal availability times for each aggregate are not disclosed.",
        },
        "temporal_leakage_assessment": [
            "The independently checked edge list contains no cross-time-step edges, but this alone does not establish causal feature availability.",
            "Precomputed one-hop neighbor aggregates may include same-step information unavailable at the intended decision time.",
            "Do not claim causal or real-time prediction validity without feature provenance or reconstructing features from cutoff-available raw transactions.",
        ],
        "source_and_prepared_data_modified": False,
        "models_trained": False,
        "predictive_performance_metrics_computed": False,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    REPORT_PATH.write_text(report_markdown(report), encoding="utf-8")
    print_results(report)
    return 1 if report["checks_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
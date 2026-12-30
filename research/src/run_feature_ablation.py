"""Run a temporally split feature-group ablation for the Elliptic dataset."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import random
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_baseline_models import (
    CLASS_TO_TARGET,
    EXPECTED_TIME_RANGES,
    FEATURE_COLUMNS as ALL_FEATURE_COLUMNS,
    MODEL_CONFIGS,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    classification_metrics,
    encode_target,
    positive_class_probabilities,
    select_validation_threshold,
    validate_partition,
)


RESEARCH_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = RESEARCH_ROOT / "data" / "elliptic_bitcoin_dataset"
PROCESSED_DIR = RESEARCH_ROOT / "data" / "processed"
RESULTS_DIR = RESEARCH_ROOT / "results"
MODEL_DIR = RESEARCH_ROOT / "models" / "ablation"
PLOT_DIR = RESEARCH_ROOT / "plots" / "ablation"
PREDICTION_DIR = RESULTS_DIR / "ablation_predictions"
DOCS_DIR = RESEARCH_ROOT / "docs"

PREPARATION_SUMMARY_PATH = RESULTS_DIR / "preparation_summary.json"
BASELINE_PROTOCOL_PATH = RESULTS_DIR / "baseline_evaluation_protocol.json"
PROTOCOL_PATH = RESULTS_DIR / "ablation_evaluation_protocol.json"
RESULTS_PATH = RESULTS_DIR / "feature_ablation_results.json"
COMPARISON_PATH = RESULTS_DIR / "feature_ablation_comparison.csv"
REPORT_PATH = DOCS_DIR / "FEATURE_ABLATION_EXPERIMENT_REPORT.md"

SEED = 42
PARTITION_FILES = {
    "train": "train_labeled.parquet",
    "validation": "validation_labeled.parquet",
    "test": "test_labeled.parquet",
}
SOURCE_FILES = {
    "features": "elliptic_txs_features.csv",
    "classes": "elliptic_txs_classes.csv",
    "edges": "elliptic_txs_edgelist.csv",
}
FEATURE_GROUPS = {
    "local_only": [f"feature_{index}" for index in range(1, 94)],
    "aggregate_only": [f"feature_{index}" for index in range(94, 166)],
    "combined": [f"feature_{index}" for index in range(1, 166)],
}
MODEL_NAMES = ("logistic_regression", "random_forest")
PREDICTION_COLUMNS = [
    "txId",
    "y_true",
    "positive_probability",
    "predicted_label",
    "validation_threshold",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_feature_list(columns: list[str]) -> str:
    payload = json.dumps(columns, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def save_json(data: dict[str, Any], path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def load_metadata() -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    preparation = json.loads(PREPARATION_SUMMARY_PATH.read_text(encoding="utf-8"))
    baseline_protocol = json.loads(BASELINE_PROTOCOL_PATH.read_text(encoding="utf-8"))
    if preparation.get("errors"):
        raise ValueError(f"Preparation summary contains errors: {preparation['errors']}")

    expected_source_hashes = {
        name: preparation["source_files"][filename]["sha256"]
        for name, filename in SOURCE_FILES.items()
    }
    baseline_hashes = baseline_protocol.get("dataset_source_hashes", {})
    if baseline_hashes != expected_source_hashes:
        raise ValueError(
            "Baseline protocol source hashes do not match preparation summary source hashes."
        )

    actual_source_hashes: dict[str, str] = {}
    for name, filename in SOURCE_FILES.items():
        path = SOURCE_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required source dataset file not found: {path}")
        actual_source_hashes[name] = sha256_file(path)
    if actual_source_hashes != expected_source_hashes:
        mismatches = {
            name: {
                "expected": expected_source_hashes[name],
                "actual": actual_source_hashes[name],
            }
            for name in SOURCE_FILES
            if actual_source_hashes[name] != expected_source_hashes[name]
        }
        raise ValueError(f"Source dataset hashes differ from verified hashes: {mismatches}")

    if list(preparation.get("feature_columns", [])) != ALL_FEATURE_COLUMNS:
        raise ValueError("Preparation summary feature schema is not feature_1 through feature_165.")

    expected_prepared_hashes = {
        name: metadata["sha256"]
        for name, metadata in preparation["prepared_files"].items()
    }
    return preparation, actual_source_hashes, expected_prepared_hashes


def phase5a_artifact_hashes() -> dict[str, str]:
    candidates = [
        *RESULTS_DIR.glob("baseline_*"),
        RESULTS_DIR / "positive_class_selection_test_results.json",
        DOCS_DIR / "BASELINE_MODEL_EXPERIMENT_REPORT.md",
        *((RESEARCH_ROOT / "models" / "baseline").rglob("*")),
        *((RESEARCH_ROOT / "plots" / "baseline").rglob("*")),
    ]
    return {
        path.relative_to(RESEARCH_ROOT).as_posix(): sha256_file(path)
        for path in sorted(set(candidates))
        if path.is_file()
    }


def build_estimator(model_name: str) -> Pipeline:
    parameters = MODEL_CONFIGS[model_name]["parameters"]
    if model_name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(**parameters)),
            ]
        )
    if model_name == "random_forest":
        return Pipeline(
            [("classifier", RandomForestClassifier(**parameters))]
        )
    raise ValueError(f"Unsupported model name: {model_name}")


def experiment_id(feature_group: str, model_name: str) -> str:
    return f"{feature_group}_{model_name}"


def build_experiment_configurations() -> list[dict[str, Any]]:
    configurations = []
    for group_name, feature_columns in FEATURE_GROUPS.items():
        for model_name in MODEL_NAMES:
            configurations.append(
                {
                    "experiment_id": experiment_id(group_name, model_name),
                    "feature_group": group_name,
                    "model": model_name,
                    "feature_count": len(feature_columns),
                    "feature_columns": list(feature_columns),
                    "feature_list_sha256": sha256_feature_list(feature_columns),
                    "hyperparameters": MODEL_CONFIGS[model_name],
                    "random_seed": SEED,
                }
            )
    return configurations


def validate_feature_group_contract() -> None:
    expected = {
        "local_only": (1, 93, 93),
        "aggregate_only": (94, 165, 72),
        "combined": (1, 165, 165),
    }
    for group_name, (first, last, expected_count) in expected.items():
        columns = FEATURE_GROUPS[group_name]
        correct_range = [f"feature_{index}" for index in range(first, last + 1)]
        if columns != correct_range or len(columns) != expected_count:
            raise ValueError(f"Feature group {group_name} violates its fixed feature boundary.")
    if set(FEATURE_GROUPS["local_only"]) & set(FEATURE_GROUPS["aggregate_only"]):
        raise ValueError("Local-only and aggregate-only feature groups overlap.")
    if (
        FEATURE_GROUPS["local_only"] + FEATURE_GROUPS["aggregate_only"]
        != FEATURE_GROUPS["combined"]
    ):
        raise ValueError("Local-only and aggregate-only groups do not exactly form combined.")


def validate_development_partitions(
    training: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    train_validation = {}
    for name, frame in (("train", training), ("validation", validation)):
        summary = validate_partition(
            frame,
            name,
            ALL_FEATURE_COLUMNS,
            EXPECTED_TIME_RANGES[name],
        )
        train_validation[name] = summary
    errors = [
        f"{name}: {error}"
        for name, summary in train_validation.items()
        for error in summary["errors"]
    ]

    train_ids = set(training["txId"].astype(str))
    validation_ids = set(validation["txId"].astype(str))
    if train_ids & validation_ids:
        errors.append("Transaction IDs overlap between training and validation.")
    if not training["txId"].astype(str).is_unique:
        errors.append("Training transaction IDs are not unique.")
    if not validation["txId"].astype(str).is_unique:
        errors.append("Validation transaction IDs are not unique.")
    if errors:
        raise ValueError("Pre-test partition validation failed:\n- " + "\n- ".join(errors))

    y_train = encode_target(training["class"], "train")
    y_validation = encode_target(validation["class"], "validation")
    if set(np.unique(y_train)) != {NEGATIVE_LABEL, POSITIVE_LABEL}:
        raise ValueError("Training labels do not contain both binary target classes.")
    if set(np.unique(y_validation)) != {NEGATIVE_LABEL, POSITIVE_LABEL}:
        raise ValueError("Validation labels do not contain both binary target classes.")
    return train_validation, y_train, y_validation


def make_protocol(
    configurations: list[dict[str, Any]],
    source_hashes: dict[str, str],
    prepared_hashes: dict[str, str],
    partition_summaries: dict[str, Any],
    validation_results: dict[str, Any],
    phase5a_hashes_before: dict[str, str],
) -> dict[str, Any]:
    return {
        "protocol_locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_before_test_access": True,
        "test_partition_loaded": False,
        "experiment_count": len(configurations),
        "experiments": configurations,
        "dataset_source_hashes": source_hashes,
        "dataset_source_files": {
            name: f"data/elliptic_bitcoin_dataset/{filename}"
            for name, filename in SOURCE_FILES.items()
        },
        "prepared_partition_hashes": prepared_hashes,
        "partition_boundaries_time_step_inclusive": {
            name: list(bounds) for name, bounds in EXPECTED_TIME_RANGES.items()
        },
        "class_mapping": {
            "original_class_1_illicit_positive_target": POSITIVE_LABEL,
            "original_class_2_licit_negative_target": NEGATIVE_LABEL,
            "unknown": "excluded; never mapped to licit",
        },
        "excluded_columns": {
            "txId": "Retained only for prediction traceability; not a model feature.",
            "time_step": "Used only to validate temporal partitions; not a model feature.",
        },
        "random_seeds": {
            "python": SEED,
            "numpy": SEED,
            "logistic_regression": SEED,
            "random_forest": SEED,
        },
        "preprocessing_rules": {
            "logistic_regression": (
                "StandardScaler is inside the sklearn Pipeline and is fitted on training rows only."
            ),
            "random_forest": (
                "No scaling; the estimator is fitted on training rows only."
            ),
            "validation_and_test": "No preprocessing fit or model refit on validation or test.",
            "row_order": "Existing chronological parquet partitions are used without random splitting or shuffling.",
        },
        "threshold_selection_rule": (
            "For each experiment independently, maximize validation F1 for illicit target 1; "
            "ties within absolute tolerance 1e-12 are resolved by the highest threshold."
        ),
        "model_selection_rule": (
            "All six configurations are retained and compared. For a descriptive validation-only "
            "ranking, rank by validation Average Precision, then validation F1 at the selected "
            "threshold; no model is selected using test results."
        ),
        "validation_metrics_before_test_access": validation_results,
        "development_partition_summaries": partition_summaries,
        "phase5a_artifact_hashes_before": phase5a_hashes_before,
        "evaluation_metrics": [
            "Average Precision (PR-AUC) and ROC-AUC from probability scores",
            "Illicit-positive precision, recall, and F1 at the validation-selected threshold",
            "Confusion matrix in licit-then-illicit label order",
            "False positives and false negatives",
            "Class-wise precision, recall, F1-score, and support",
        ],
        "test_evaluation_policy": (
            "After the protocol is atomically saved and successfully read back, load the test Parquet "
            "once. Evaluate all six already-fitted estimators using their frozen validation thresholds; "
            "do not refit or retune."
        ),
        "python_version": platform.python_version(),
        "package_versions": {
            package: package_version(package)
            for package in (
                "scikit-learn",
                "numpy",
                "pandas",
                "matplotlib",
                "pyarrow",
                "joblib",
            )
        },
        "neighbor_aggregate_warning": (
            "The Elliptic dataset contains precomputed one-hop neighbor aggregates. Exact per-feature "
            "availability times are not fully documented; the experiment cannot establish causal "
            "or real-time validity."
        ),
    }


def verify_protocol_lock(expected: dict[str, Any]) -> None:
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError("Protocol file was not persisted; test access is forbidden.")
    persisted = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if (
        persisted.get("locked_before_test_access") is not True
        or persisted.get("test_partition_loaded") is not False
        or persisted.get("protocol_locked_at_utc") != expected["protocol_locked_at_utc"]
        or persisted.get("experiment_count") != 6
        or len(persisted.get("experiments", [])) != 6
        or persisted.get("validation_metrics_before_test_access")
        != expected["validation_metrics_before_test_access"]
    ):
        raise RuntimeError("Persisted ablation protocol failed its pre-test lock checks.")


def build_report(
    experiments: dict[str, Any],
    selected_validation_experiment: str,
    warnings_list: list[str],
) -> str:
    lines = [
        "# Feature-Group Ablation Experiment Report",
        "",
        "## Protocol and scope",
        "",
        "- Six configurations were fit on time steps 1-34, thresholded/compared on 35-41, and evaluated once on 42-49.",
        "- Unknown labels were excluded; original class 1 is the illicit positive target and class 2 is licit.",
        "- `txId` and `time_step` were not predictors. No randomized temporal split, validation/test fitting, or test-based tuning was used.",
        "- Each decision threshold maximizes validation F1; ties use the highest threshold. Comparative metrics include Average Precision, ROC-AUC, precision, recall, F1, confusion matrices, and class-wise scores.",
        f"- Validation-only leader by Average Precision, then thresholded F1: `{selected_validation_experiment}`.",
        "",
        "## Results",
        "",
        "| Feature group | Model | Features | Threshold | Val AP | Test AP | Δ AP | Val ROC-AUC | Test ROC-AUC | Δ ROC-AUC | Test precision | Test recall | Test F1 | FP | FN |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in experiments.values():
        validation = result["validation_metrics"]
        test = result["test_metrics"]
        test_positive = test["positive_class_illicit"]
        test_confusion = test["confusion_matrix"]
        lines.append(
            "| {group} | {model} | {features} | {threshold:.6f} | {vap:.4f} | {tap:.4f} | {dap:+.4f} | "
            "{vroc:.4f} | {troc:.4f} | {droc:+.4f} | {precision:.4f} | {recall:.4f} | {f1:.4f} | "
            "{fp} | {fn} |".format(
                group=result["feature_group"],
                model=result["model"],
                features=result["feature_count"],
                threshold=result["decision_threshold"],
                vap=validation["validation_average_precision"],
                tap=test["pr_auc_average_precision"],
                dap=result["validation_to_test_change"]["average_precision"],
                vroc=validation["validation_roc_auc"],
                troc=test["roc_auc"],
                droc=result["validation_to_test_change"]["roc_auc"],
                precision=test_positive["precision"],
                recall=test_positive["recall"],
                f1=test_positive["f1"],
                fp=test_confusion["false_positives_licit_predicted_illicit"],
                fn=test_confusion["false_negatives_illicit_predicted_licit"],
            )
        )
    group_comparison_rows = []
    for model_name in MODEL_NAMES:
        local = experiments[experiment_id("local_only", model_name)]["test_metrics"]
        aggregate = experiments[experiment_id("aggregate_only", model_name)]["test_metrics"]
        combined = experiments[experiment_id("combined", model_name)]["test_metrics"]
        group_comparison_rows.append(
            f"| {model_name} | {local['pr_auc_average_precision']:.4f} / {local['roc_auc']:.4f} | "
            f"{aggregate['pr_auc_average_precision']:.4f} / {aggregate['roc_auc']:.4f} | "
            f"{combined['pr_auc_average_precision']:.4f} / {combined['roc_auc']:.4f} | "
            f"{combined['pr_auc_average_precision'] - local['pr_auc_average_precision']:+.4f} / "
            f"{combined['roc_auc'] - local['roc_auc']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Feature-group comparison",
            "",
            "| Model | Local test AP / ROC-AUC | Aggregate test AP / ROC-AUC | Combined test AP / ROC-AUC | Combined minus local AP / ROC-AUC |",
            "|---|---:|---:|---:|---:|",
            *group_comparison_rows,
            "",
            "The local-only models retain useful signal, particularly the Random Forest, but sufficiency is not established by this dataset alone: no operational minimum metric or acceptable error-cost threshold was specified, and the temporal test ranking differs from validation. For Logistic Regression, aggregate-only test AP exceeds local-only AP, while combined features have the strongest test ROC-AUC. For Random Forest, combined features lead test AP and ROC-AUC; aggregate-only alone does not outperform local-only on test AP. Aggregate-feature gains are therefore model- and metric-dependent, not universal.",
            "",
            "All six validation-to-test AP and ROC-AUC changes are shown in the Results table. The highest validation AP does not guarantee the highest test ranking metrics; test values are held-out descriptions only and did not influence model or threshold selection. FP/FN counts and illicit precision/recall in the Results table show the operating-point trade-offs at each validation-selected threshold.",
            "",
            "## Limitations",
            "",
            "- The Elliptic labels and temporal coverage are limited, class-imbalanced, and may exhibit prevalence or label-coverage shifts across time steps. Metrics are not guarantees for other periods or transaction populations.",
            "- Aggregate features are precomputed one-hop neighbor features. Their exact feature-wise availability is not fully documented, and co-timed or later activity may be encoded. This creates possible feature-availability leakage even with chronological partitions.",
            "- These offline results do not prove causal validity, live feature availability, latency, operational false-positive acceptability, or real-time detection. No production-readiness claim follows.",
            "- Thresholds optimize validation F1, not a deployment-specific cost function. Reported false positives and false negatives should be interpreted alongside the relevant operational costs.",
            "",
            "## Warnings",
            "",
        ]
    )
    if warnings_list:
        lines.extend(f"- {item}" for item in warnings_list)
    else:
        lines.append("- No runtime warnings were raised.")
    lines.extend(
        [
            "",
            "## Reproducibility artifacts",
            "",
            "- Protocol lock: `../results/ablation_evaluation_protocol.json`.",
            "- Machine-readable metrics and checksums: `../results/feature_ablation_results.json`.",
            "- Comparison table: `../results/feature_ablation_comparison.csv`.",
            "- Per-experiment held-out predictions: `../results/ablation_predictions/`.",
            "- Fitted estimators: `../models/ablation/`.",
            "- Diagnostic plots: `../plots/ablation/`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)
    validate_feature_group_contract()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    phase5a_hashes_before = phase5a_artifact_hashes()
    preparation, source_hashes, prepared_hashes = load_metadata()
    for partition_name in ("train", "validation"):
        filename = PARTITION_FILES[partition_name]
        partition_path = PROCESSED_DIR / filename
        if sha256_file(partition_path) != prepared_hashes[filename]:
            raise ValueError(f"Prepared {partition_name} partition hash differs from preparation summary.")

    parquet_columns = [
        "txId",
        "time_step",
        "class",
        "split",
        *ALL_FEATURE_COLUMNS,
    ]
    training = pd.read_parquet(PROCESSED_DIR / PARTITION_FILES["train"], columns=parquet_columns)
    validation = pd.read_parquet(
        PROCESSED_DIR / PARTITION_FILES["validation"], columns=parquet_columns
    )
    partition_summaries, y_train, y_validation = validate_development_partitions(
        training, validation
    )
    x_train = training[ALL_FEATURE_COLUMNS]
    x_validation = validation[ALL_FEATURE_COLUMNS]
    configurations = build_experiment_configurations()

    estimators: dict[str, Pipeline] = {}
    experiment_results: dict[str, dict[str, Any]] = {}
    captured_warnings: list[str] = []
    print(
        "Pre-test checks passed. Fitting six configurations on train only; "
        "test partition has not been loaded."
    )

    for configuration in configurations:
        identifier = configuration["experiment_id"]
        columns = configuration["feature_columns"]
        estimator = build_estimator(configuration["model"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(x_train[columns], y_train)
            validation_matrix = estimator.predict_proba(x_validation[columns])
        for item in caught:
            message = f"{identifier}: {item.category.__name__}: {item.message}"
            captured_warnings.append(message)
            print(f"WARNING: {message}")

        validation_probability = positive_class_probabilities(estimator, validation_matrix)
        selection = select_validation_threshold(y_validation, validation_probability)
        validation_metrics = {
            **selection,
            "metrics_at_selected_threshold": classification_metrics(
                y_validation,
                validation_probability,
                selection["threshold"],
            ),
        }
        estimators[identifier] = estimator
        experiment_results[identifier] = {
            **configuration,
            "decision_threshold": selection["threshold"],
            "validation_metrics": validation_metrics,
        }
        print(
            f"Validation {identifier}: AP={selection['validation_average_precision']:.6f}; "
            f"ROC-AUC={selection['validation_roc_auc']:.6f}; "
            f"threshold={selection['threshold']:.8f}; "
            f"F1={selection['validation_f1_at_threshold']:.6f}"
        )

    selected_validation_experiment = max(
        experiment_results,
        key=lambda name: (
            experiment_results[name]["validation_metrics"]["validation_average_precision"],
            experiment_results[name]["validation_metrics"]["validation_f1_at_threshold"],
        ),
    )
    for identifier, estimator in estimators.items():
        result = experiment_results[identifier]
        model_path = MODEL_DIR / f"{identifier}.joblib"
        joblib.dump(
            {
                "estimator": estimator,
                "experiment_id": identifier,
                "feature_group": result["feature_group"],
                "feature_columns": result["feature_columns"],
                "feature_list_sha256": result["feature_list_sha256"],
                "decision_threshold": result["decision_threshold"],
                "class_mapping": CLASS_TO_TARGET,
                "hyperparameters": result["hyperparameters"],
                "random_seed": SEED,
            },
            model_path,
        )
        result["model_path"] = model_path.relative_to(RESEARCH_ROOT).as_posix()

    protocol = make_protocol(
        configurations,
        source_hashes,
        prepared_hashes,
        partition_summaries,
        {
            name: result["validation_metrics"]
            for name, result in experiment_results.items()
        },
        phase5a_hashes_before,
    )
    save_json(protocol, PROTOCOL_PATH)
    verify_protocol_lock(protocol)
    print(f"Protocol locked and read-back verified: {PROTOCOL_PATH}")
    print("Test partition has not been loaded before this protocol lock.")

    test = pd.read_parquet(PROCESSED_DIR / PARTITION_FILES["test"], columns=parquet_columns)
    test_hash = sha256_file(PROCESSED_DIR / PARTITION_FILES["test"])
    if test_hash != prepared_hashes[PARTITION_FILES["test"]]:
        raise ValueError("Prepared test partition hash differs from preparation summary.")
    test_summary = validate_partition(
        test,
        "test",
        ALL_FEATURE_COLUMNS,
        EXPECTED_TIME_RANGES["test"],
    )
    if test_summary["errors"]:
        raise ValueError("Post-lock test partition validation failed: " + "; ".join(test_summary["errors"]))
    test_ids = test["txId"].astype(str)
    if not test_ids.is_unique:
        raise ValueError("Test transaction IDs are not unique.")
    if set(test_ids) & (set(training["txId"].astype(str)) | set(validation["txId"].astype(str))):
        raise ValueError("Test transaction IDs overlap training or validation.")
    y_test = encode_target(test["class"], "test")
    if set(np.unique(y_test)) != {NEGATIVE_LABEL, POSITIVE_LABEL}:
        raise ValueError("Test labels do not contain both known binary target classes.")
    x_test = test[ALL_FEATURE_COLUMNS]

    test_probabilities: dict[str, np.ndarray] = {}
    for identifier, estimator in estimators.items():
        columns = experiment_results[identifier]["feature_columns"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            probability_matrix = estimator.predict_proba(x_test[columns])
        for item in caught:
            message = f"{identifier} test prediction: {item.category.__name__}: {item.message}"
            captured_warnings.append(message)
            print(f"WARNING: {message}")
        probabilities = positive_class_probabilities(estimator, probability_matrix)
        test_probabilities[identifier] = probabilities
        threshold = experiment_results[identifier]["decision_threshold"]
        test_metrics = classification_metrics(y_test, probabilities, threshold)
        experiment_results[identifier]["test_metrics"] = test_metrics
        validation = experiment_results[identifier]["validation_metrics"]
        validation_at_threshold = validation["metrics_at_selected_threshold"]
        experiment_results[identifier]["validation_to_test_change"] = {
            "average_precision": (
                test_metrics["pr_auc_average_precision"]
                - validation["validation_average_precision"]
            ),
            "roc_auc": test_metrics["roc_auc"] - validation["validation_roc_auc"],
            "precision": (
                test_metrics["positive_class_illicit"]["precision"]
                - validation_at_threshold["positive_class_illicit"]["precision"]
            ),
            "recall": (
                test_metrics["positive_class_illicit"]["recall"]
                - validation_at_threshold["positive_class_illicit"]["recall"]
            ),
            "f1": (
                test_metrics["positive_class_illicit"]["f1"]
                - validation_at_threshold["positive_class_illicit"]["f1"]
            ),
        }

    prediction_checksums: dict[str, str] = {}
    for identifier, probabilities in test_probabilities.items():
        threshold = experiment_results[identifier]["decision_threshold"]
        predictions = (probabilities >= threshold).astype(np.int8)
        prediction_frame = pd.DataFrame(
            {
                "txId": test_ids.to_numpy(),
                "y_true": y_test.astype(np.int8),
                "positive_probability": probabilities,
                "predicted_label": predictions,
                "validation_threshold": np.full(len(test), threshold, dtype=np.float64),
            },
            columns=PREDICTION_COLUMNS,
        )
        prediction_path = PREDICTION_DIR / f"{identifier}_test_predictions.csv"
        prediction_frame.to_csv(prediction_path, index=False, float_format="%.17g")
        checksum = sha256_file(prediction_path)
        prediction_checksums[prediction_path.name] = checksum
        experiment_results[identifier]["prediction_file"] = (
            prediction_path.relative_to(RESEARCH_ROOT).as_posix()
        )
        experiment_results[identifier]["prediction_sha256"] = checksum

    comparison_rows = []
    for identifier, result in experiment_results.items():
        validation = result["validation_metrics"]
        validation_threshold_metrics = validation["metrics_at_selected_threshold"]
        test_metrics = result["test_metrics"]
        validation_positive = validation_threshold_metrics["positive_class_illicit"]
        test_positive = test_metrics["positive_class_illicit"]
        validation_confusion = validation_threshold_metrics["confusion_matrix"]
        test_confusion = test_metrics["confusion_matrix"]
        comparison_rows.append(
            {
                "experiment_id": identifier,
                "feature_group": result["feature_group"],
                "model": result["model"],
                "feature_count": result["feature_count"],
                "feature_list_sha256": result["feature_list_sha256"],
                "validation_selected_leader": identifier == selected_validation_experiment,
                "decision_threshold": result["decision_threshold"],
                "validation_average_precision": validation["validation_average_precision"],
                "test_average_precision": test_metrics["pr_auc_average_precision"],
                "delta_average_precision_test_minus_validation": result[
                    "validation_to_test_change"
                ]["average_precision"],
                "validation_roc_auc": validation["validation_roc_auc"],
                "test_roc_auc": test_metrics["roc_auc"],
                "delta_roc_auc_test_minus_validation": result["validation_to_test_change"]["roc_auc"],
                "validation_precision_illicit": validation_positive["precision"],
                "test_precision_illicit": test_positive["precision"],
                "validation_recall_illicit": validation_positive["recall"],
                "test_recall_illicit": test_positive["recall"],
                "validation_f1_illicit": validation_positive["f1"],
                "test_f1_illicit": test_positive["f1"],
                "validation_false_positives": validation_confusion[
                    "false_positives_licit_predicted_illicit"
                ],
                "test_false_positives": test_confusion[
                    "false_positives_licit_predicted_illicit"
                ],
                "validation_false_negatives": validation_confusion[
                    "false_negatives_illicit_predicted_licit"
                ],
                "test_false_negatives": test_confusion[
                    "false_negatives_illicit_predicted_licit"
                ],
                "validation_confusion_matrix": json.dumps(
                    validation_confusion["rows_true_columns_predicted"]
                ),
                "test_confusion_matrix": json.dumps(
                    test_confusion["rows_true_columns_predicted"]
                ),
            }
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(COMPARISON_PATH, index=False, float_format="%.17g")

    figure, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, (identifier, result) in zip(axes.flat, experiment_results.items()):
        prediction = (test_probabilities[identifier] >= result["decision_threshold"]).astype(np.int8)
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            prediction,
            labels=[0, 1],
            display_labels=["Licit (2)", "Illicit (1)"],
            cmap="Blues",
            values_format="d",
            ax=axis,
            colorbar=False,
        )
        axis.set_title(identifier.replace("_", " ").title())
    figure.suptitle("Feature Ablation - Test Confusion Matrices")
    figure.tight_layout()
    confusion_plot_path = PLOT_DIR / "ablation_test_confusion_matrices.png"
    figure.savefig(confusion_plot_path, dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for identifier, probabilities in test_probabilities.items():
        precision, recall, _ = precision_recall_curve(y_test, probabilities)
        axes[0].plot(recall, precision, label=identifier.replace("_", " ").title())
        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
        axes[1].plot(false_positive_rate, true_positive_rate, label=identifier.replace("_", " ").title())
    axes[0].set_xlabel("Recall (illicit class)")
    axes[0].set_ylabel("Precision (illicit class)")
    axes[0].set_title("Test Precision-Recall Curves")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1].set_xlabel("False-positive rate")
    axes[1].set_ylabel("True-positive rate")
    axes[1].set_title("Test ROC Curves")
    for axis in axes:
        axis.legend(fontsize="small")
    figure.tight_layout()
    curves_plot_path = PLOT_DIR / "ablation_test_curves.png"
    figure.savefig(curves_plot_path, dpi=160)
    plt.close(figure)

    phase5a_hashes_after = phase5a_artifact_hashes()
    if phase5a_hashes_after != phase5a_hashes_before:
        raise RuntimeError("One or more Phase 5A artifacts changed during the ablation experiment.")

    final_validation_errors: list[str] = []
    for filename, expected_checksum in prediction_checksums.items():
        prediction_path = PREDICTION_DIR / filename
        if sha256_file(prediction_path) != expected_checksum:
            final_validation_errors.append(f"Prediction checksum mismatch: {filename}")
        saved_predictions = pd.read_csv(
            prediction_path,
            dtype={"txId": "string"},
            float_precision="round_trip",
        )
        if saved_predictions.columns.tolist() != PREDICTION_COLUMNS:
            final_validation_errors.append(f"Prediction columns are incorrect: {filename}")
            continue
        if len(saved_predictions) != len(test):
            final_validation_errors.append(f"Prediction row count differs from test: {filename}")
        if not (
            saved_predictions["validation_threshold"].to_numpy(dtype=np.float64)
            == experiment_results[
                filename.removesuffix("_test_predictions.csv")
            ]["decision_threshold"]
        ).all():
            final_validation_errors.append(f"Saved threshold differs from validation threshold: {filename}")
        if saved_predictions["txId"].isna().any() or not saved_predictions["txId"].is_unique:
            final_validation_errors.append(f"Prediction transaction IDs are invalid: {filename}")
        if not np.array_equal(saved_predictions["txId"].astype(str).to_numpy(), test_ids.to_numpy()):
            final_validation_errors.append(f"Prediction transaction IDs are misaligned: {filename}")
        if not saved_predictions["y_true"].isin([0, 1]).all():
            final_validation_errors.append(f"Prediction labels are not binary: {filename}")
        if not np.array_equal(saved_predictions["y_true"].to_numpy(dtype=np.int8), y_test):
            final_validation_errors.append(f"Prediction labels are misaligned: {filename}")
        if not np.array_equal(
            saved_predictions["predicted_label"].to_numpy(dtype=np.int8),
            (
                saved_predictions["positive_probability"].to_numpy(dtype=np.float64)
                >= saved_predictions["validation_threshold"].to_numpy(dtype=np.float64)
            ).astype(np.int8),
        ):
            final_validation_errors.append(f"Predicted labels do not match frozen thresholds: {filename}")
        identifier = filename.removesuffix("_test_predictions.csv")
        stored_metrics = experiment_results[identifier]["test_metrics"]
        saved_ap = average_precision_score(
            saved_predictions["y_true"], saved_predictions["positive_probability"]
        )
        saved_roc_auc = roc_auc_score(
            saved_predictions["y_true"], saved_predictions["positive_probability"]
        )
        if not np.isclose(
            saved_ap, stored_metrics["pr_auc_average_precision"], rtol=0.0, atol=1e-14
        ):
            final_validation_errors.append(f"Saved prediction AP verification failed: {filename}")
        if not np.isclose(saved_roc_auc, stored_metrics["roc_auc"], rtol=0.0, atol=1e-14):
            final_validation_errors.append(f"Saved prediction ROC-AUC verification failed: {filename}")

    if len(experiment_results) != 6:
        final_validation_errors.append("The experiment count is not six.")
    for result in experiment_results.values():
        if result["feature_count"] != len(result["feature_columns"]):
            final_validation_errors.append(
                f"Feature count mismatch for {result['experiment_id']}."
            )
        if not (MODEL_DIR / Path(result["model_path"]).name).is_file():
            final_validation_errors.append(f"Model file missing for {result['experiment_id']}.")
    if not confusion_plot_path.is_file() or not curves_plot_path.is_file():
        final_validation_errors.append("One or more required diagnostic plots are missing.")
    if json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))["test_partition_loaded"] is not False:
        final_validation_errors.append("Protocol does not preserve the pre-test lock declaration.")
    if phase5a_hashes_after != phase5a_hashes_before:
        final_validation_errors.append("Phase 5A artifact hashes changed.")
    if final_validation_errors:
        raise RuntimeError(
            "Final experiment validation failed:\n- " + "\n- ".join(final_validation_errors)
        )

    validation_status = {
        "all_six_experiments_completed": len(experiment_results) == 6,
        "feature_counts_verified": True,
        "unknown_labels_excluded": True,
        "test_based_tuning_performed": False,
        "test_partition_load_count": 1,
        "prediction_files_validated": len(prediction_checksums),
        "prediction_checksums": prediction_checksums,
        "saved_prediction_ap_and_roc_auc_recomputed": True,
        "json_and_csv_validated": True,
        "all_model_files_exist": True,
        "plots_exist": [
            confusion_plot_path.relative_to(RESEARCH_ROOT).as_posix(),
            curves_plot_path.relative_to(RESEARCH_ROOT).as_posix(),
        ],
        "source_hashes_match_verified_preparation": source_hashes
        == {
            name: preparation["source_files"][filename]["sha256"]
            for name, filename in SOURCE_FILES.items()
        },
        "phase5a_artifacts_preserved": phase5a_hashes_after == phase5a_hashes_before,
    }
    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": PROTOCOL_PATH.relative_to(RESEARCH_ROOT).as_posix(),
        "protocol_lock_verified_before_test_access": True,
        "test_access": {
            "partition_load_count": 1,
            "prediction_calls_per_model": 1,
            "test_rows": int(len(test)),
            "test_time_step_range": test_summary["time_step_range"],
            "class_distribution": {
                "class_1_illicit_positive": int((y_test == POSITIVE_LABEL).sum()),
                "class_2_licit_negative": int((y_test == NEGATIVE_LABEL).sum()),
            },
            "test_partition_sha256": test_hash,
        },
        "validation_only_leader": selected_validation_experiment,
        "experiments": experiment_results,
        "warnings": captured_warnings,
        "errors": [],
        "final_validation": validation_status,
        "artifacts": {
            "comparison_csv": COMPARISON_PATH.relative_to(RESEARCH_ROOT).as_posix(),
            "prediction_directory": PREDICTION_DIR.relative_to(RESEARCH_ROOT).as_posix(),
            "model_directory": MODEL_DIR.relative_to(RESEARCH_ROOT).as_posix(),
            "plot_directory": PLOT_DIR.relative_to(RESEARCH_ROOT).as_posix(),
            "report": REPORT_PATH.relative_to(RESEARCH_ROOT).as_posix(),
        },
    }
    save_json(results, RESULTS_PATH)
    REPORT_PATH.write_text(
        build_report(experiment_results, selected_validation_experiment, captured_warnings),
        encoding="utf-8",
    )

    json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    pd.read_csv(COMPARISON_PATH)
    print("\nHeld-out test results (thresholds frozen from validation):")
    for identifier, result in experiment_results.items():
        metrics = result["test_metrics"]
        positive = metrics["positive_class_illicit"]
        confusion = metrics["confusion_matrix"]
        print(
            f"{identifier}: AP={metrics['pr_auc_average_precision']:.6f}; "
            f"ROC-AUC={metrics['roc_auc']:.6f}; "
            f"precision={positive['precision']:.6f}; recall={positive['recall']:.6f}; "
            f"F1={positive['f1']:.6f}; "
            f"FP={confusion['false_positives_licit_predicted_illicit']}; "
            f"FN={confusion['false_negatives_illicit_predicted_licit']}; "
            f"threshold={result['decision_threshold']:.8f}"
        )
    print("\nWarnings:")
    if captured_warnings:
        for warning in captured_warnings:
            print(f"- {warning}")
    else:
        print("- None.")
    print("Errors: None.")
    print(f"Results JSON: {RESULTS_PATH}")
    print(f"Comparison CSV: {COMPARISON_PATH}")
    print(f"Report: {REPORT_PATH}")
    print(f"Predictions: {PREDICTION_DIR}")
    print(f"Models: {MODEL_DIR}")
    print(f"Plots: {PLOT_DIR}")
    print("Phase 5A artifacts preserved: yes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

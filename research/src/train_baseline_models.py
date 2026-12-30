"""Train and evaluate Logistic Regression and Random Forest baselines.

The test Parquet is not loaded until models, thresholds, and the protocol manifest
have been finalized using training and validation data only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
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
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RESEARCH_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = RESEARCH_ROOT / "data" / "processed"
RESULTS_DIR = RESEARCH_ROOT / "results"
MODEL_DIR = RESEARCH_ROOT / "models" / "baseline"
PLOT_DIR = RESEARCH_ROOT / "plots" / "baseline"
DOCS_DIR = RESEARCH_ROOT / "docs"
PREPARATION_SUMMARY_PATH = RESULTS_DIR / "preparation_summary.json"
SPLIT_ANALYSIS_PATH = RESULTS_DIR / "temporal_split_analysis.json"
PROTOCOL_PATH = RESULTS_DIR / "baseline_evaluation_protocol.json"
RESULTS_PATH = RESULTS_DIR / "baseline_model_results.json"
COMPARISON_PATH = RESULTS_DIR / "baseline_model_comparison.csv"
REPORT_PATH = DOCS_DIR / "BASELINE_MODEL_EXPERIMENT_REPORT.md"

SEED = 42
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
CLASS_TO_TARGET = {"1": POSITIVE_LABEL, "2": NEGATIVE_LABEL}
TARGET_NAMES = {NEGATIVE_LABEL: "licit (class 2)", POSITIVE_LABEL: "illicit (class 1)"}
EXPECTED_TIME_RANGES = {
    "train": (1, 34),
    "validation": (35, 41),
    "test": (42, 49),
}
PARTITION_FILES = {
    "train": "train_labeled.parquet",
    "validation": "validation_labeled.parquet",
    "test": "test_labeled.parquet",
    "unknown": "unknown_transactions.parquet",
}
FEATURE_COLUMNS = [f"feature_{index}" for index in range(1, 166)]

MODEL_CONFIGS = {
    "logistic_regression": {
        "type": "sklearn.linear_model.LogisticRegression",
        "parameters": {
            "C": 1.0,
            "class_weight": "balanced",
            "max_iter": 2000,
            "solver": "lbfgs",
            "random_state": SEED,
        },
        "preprocessing": "StandardScaler fitted within Pipeline on training rows only.",
    },
    "random_forest": {
        "type": "sklearn.ensemble.RandomForestClassifier",
        "parameters": {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "random_state": SEED,
            "n_jobs": -1,
        },
        "preprocessing": "No scaler; tree splits are applied to the original numeric feature values.",
    },
}


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def save_json(data: dict[str, Any], path: Path) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def validate_partition(
    frame: pd.DataFrame,
    name: str,
    feature_columns: list[str],
    expected_range: tuple[int, int],
) -> dict[str, Any]:
    errors: list[str] = []
    required = {"txId", "time_step", "class", "split", *feature_columns}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        errors.append(f"{name} is missing required columns: {missing_columns}")
    if frame["txId"].isna().any() or frame["txId"].astype(str).eq("").any():
        errors.append(f"{name} contains empty transaction IDs.")
    duplicate_ids = int(frame["txId"].duplicated().sum())
    if duplicate_ids:
        errors.append(f"{name} contains {duplicate_ids} duplicate transaction IDs.")

    labels = set(frame["class"].astype(str))
    unexpected_labels = sorted(labels - {"1", "2"})
    if unexpected_labels:
        errors.append(f"{name} contains labels other than class 1 or 2: {unexpected_labels}")
    if set(frame["split"].astype(str)) != {name}:
        errors.append(f"{name} split column does not contain only {name!r}.")

    step_values = frame["time_step"]
    actual_range = (
        (int(step_values.min()), int(step_values.max())) if len(frame) else None
    )
    if actual_range != expected_range:
        errors.append(
            f"{name} time_step range {actual_range} differs from {expected_range}."
        )

    numeric = frame[feature_columns].to_numpy(dtype=np.float64, copy=False)
    missing_values = int(np.isnan(numeric).sum())
    infinite_values = int(np.isinf(numeric).sum())
    if missing_values:
        errors.append(f"{name} has {missing_values} missing feature values.")
    if infinite_values:
        errors.append(f"{name} has {infinite_values} infinite feature values.")

    return {
        "rows": int(len(frame)),
        "time_step_range": actual_range,
        "labels": {str(label): int((frame["class"].astype(str) == str(label)).sum()) for label in sorted(labels)},
        "duplicate_transaction_ids": duplicate_ids,
        "missing_feature_values": missing_values,
        "infinite_feature_values": infinite_values,
        "errors": errors,
    }


def encode_target(labels: pd.Series, partition_name: str) -> np.ndarray:
    label_values = labels.astype(str)
    unexpected = sorted(set(label_values) - set(CLASS_TO_TARGET))
    if unexpected:
        raise ValueError(
            f"{partition_name} contains non-labeled values {unexpected}; unknowns are not mapped."
        )
    return label_values.map(CLASS_TO_TARGET).to_numpy(dtype=np.int8)


def positive_class_probabilities(estimator: Any, probability_matrix: np.ndarray) -> np.ndarray:
    """Return probabilities for integer positive label 1 using estimator.classes_."""
    classes = np.asarray(estimator.classes_)
    if classes.ndim != 1:
        raise ValueError(f"Expected a one-dimensional estimator.classes_; got shape {classes.shape}.")

    positive_indices = np.flatnonzero(classes == POSITIVE_LABEL)
    if positive_indices.size != 1:
        raise ValueError(
            f"Positive class {POSITIVE_LABEL} is absent or ambiguous in estimator.classes_: "
            f"{classes.tolist()}"
        )

    probabilities = np.asarray(probability_matrix)
    if probabilities.ndim != 2 or probabilities.shape[1] != classes.size:
        raise ValueError(
            "Probability matrix columns must match estimator.classes_; "
            f"got shape {probabilities.shape} for classes {classes.tolist()}."
        )
    return probabilities[:, int(positive_indices[0])]


def select_validation_threshold(
    y_true: np.ndarray,
    y_probability: np.ndarray,
) -> dict[str, Any]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_probability)
    if thresholds.size == 0:
        raise ValueError("Validation predictions did not yield any threshold candidates.")
    precision_at_thresholds = precision[:-1]
    recall_at_thresholds = recall[:-1]
    f1_values = np.divide(
        2 * precision_at_thresholds * recall_at_thresholds,
        precision_at_thresholds + recall_at_thresholds,
        out=np.zeros_like(precision_at_thresholds),
        where=(precision_at_thresholds + recall_at_thresholds) != 0,
    )
    maximum_f1 = float(f1_values.max())
    tied_indices = np.flatnonzero(np.isclose(f1_values, maximum_f1, rtol=0.0, atol=1e-12))
    chosen_index = int(tied_indices[np.argmax(thresholds[tied_indices])])
    threshold = float(thresholds[chosen_index])
    validation_prediction = (y_probability >= threshold).astype(np.int8)
    return {
        "threshold": threshold,
        "selection_rule": "Maximize validation F1 for positive class 1; break exact/numerical ties by choosing the highest threshold.",
        "validation_f1_at_threshold": float(f1_score(y_true, validation_prediction, zero_division=0)),
        "validation_precision_at_threshold": float(precision_score(y_true, validation_prediction, zero_division=0)),
        "validation_recall_at_threshold": float(recall_score(y_true, validation_prediction, zero_division=0)),
        "validation_average_precision": float(average_precision_score(y_true, y_probability)),
        "validation_roc_auc": float(roc_auc_score(y_true, y_probability)),
    }


def classification_metrics(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_prediction = (y_probability >= threshold).astype(np.int8)
    matrix = confusion_matrix(y_true, y_prediction, labels=[0, 1])
    report = classification_report(
        y_true,
        y_prediction,
        labels=[0, 1],
        target_names=[TARGET_NAMES[0], TARGET_NAMES[1]],
        output_dict=True,
        zero_division=0,
    )
    report.pop("accuracy", None)
    return {
        "decision_threshold": threshold,
        "confusion_matrix": {
            "labels_order": ["licit (class 2)", "illicit (class 1)"],
            "rows_true_columns_predicted": matrix.tolist(),
            "true_licit_predicted_licit": int(matrix[0, 0]),
            "false_positives_licit_predicted_illicit": int(matrix[0, 1]),
            "false_negatives_illicit_predicted_licit": int(matrix[1, 0]),
            "true_positives_illicit_predicted_illicit": int(matrix[1, 1]),
        },
        "positive_class_illicit": {
            "precision": float(precision_score(y_true, y_prediction, pos_label=1, zero_division=0)),
            "recall": float(recall_score(y_true, y_prediction, pos_label=1, zero_division=0)),
            "f1": float(f1_score(y_true, y_prediction, pos_label=1, zero_division=0)),
        },
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "pr_auc_average_precision": float(average_precision_score(y_true, y_probability)),
        "classwise_classification_report": report,
    }


def build_report(results: dict[str, Any]) -> str:
    lines = [
        "# CryptoShield Baseline Model Experiment Report",
        "",
        f"Run time (UTC): {results['generated_at_utc']}",
        "",
        "## Scope and Protocol",
        "",
        "This experiment compares Logistic Regression and Random Forest baselines on the "
        "verified prepared Elliptic partitions. It does not modify the Node.js application, "
        "source CSVs, or prepared Parquet files. Unknown transactions are excluded and are "
        "never treated as licit.",
        "",
        f"- Protocol locked before test load: {results['protocol']['locked_before_test_access']}",
        f"- Test partition loaded once: {results['test_access']['partition_load_count'] == 1}",
        f"- Test prediction calls per model: {results['test_access']['prediction_calls_per_model']}",
        f"- Model selection rule: {results['protocol']['model_selection_rule']}",
        f"- Validation threshold rule: {results['protocol']['threshold_selection_rule']}",
        "- The test set was used only after hyperparameters and validation thresholds were frozen.",
        "",
        "## Feature and Label Policy",
        "",
        f"- Predictive features: {len(results['feature_columns'])} numeric features, `feature_1` through `feature_165`.",
        "- `txId` is retained in predictions/artifacts for traceability and excluded from model input.",
        "- `time_step` is retained for split analysis and excluded from model input. It is a temporal index and could act as a period shortcut under changing class prevalence.",
        "- Mapping: original class 1 (illicit) -> positive target 1; original class 2 (licit) -> negative target 0.",
        "- Unknown rows were not loaded into training, validation, or test model matrices.",
        "- Logistic Regression uses StandardScaler in a Pipeline fit on training rows only. Random Forest receives original numeric values without scaling.",
        "- Both estimators use class weighting to account for imbalance. No feature selection or imputation is performed.",
        "",
        "## Chronological Partitions",
        "",
        "| Partition | Time steps | Class 1 illicit | Class 2 licit | Rows |",
        "|---|---|---:|---:|---:|",
    ]
    for partition, counts in results["class_distribution"].items():
        low, high = EXPECTED_TIME_RANGES[partition]
        lines.append(
            f"| {partition} | {low}-{high} | {counts['class_1_illicit']:,} | "
            f"{counts['class_2_licit']:,} | {counts['rows']:,} |"
        )

    lines.extend(["", "## Validation Selection", ""])
    lines.append(
        f"Selected baseline by validation Average Precision: **{results['selected_model_by_validation']}**. "
        "Both models are still reported on the held-out test partition."
    )
    lines.append("")
    for model_name, validation in results["validation_results"].items():
        lines.append(
            f"- {model_name}: AP={validation['validation_average_precision']:.6f}; "
            f"ROC-AUC={validation['validation_roc_auc']:.6f}; "
            f"threshold={validation['threshold']:.8f}; "
            f"F1={validation['validation_f1_at_threshold']:.6f}; "
            f"precision={validation['validation_precision_at_threshold']:.6f}; "
            f"recall={validation['validation_recall_at_threshold']:.6f}"
        )

    lines.extend(["", "## Held-Out Test Results", ""])
    for model_name, metrics in results["test_results"].items():
        confusion = metrics["confusion_matrix"]
        positive = metrics["positive_class_illicit"]
        lines.extend(
            [
                f"### {model_name.replace('_', ' ').title()}",
                "",
                f"- Validation-selected threshold: {metrics['decision_threshold']:.8f}",
                f"- Confusion matrix (rows=true, columns=predicted; licit, illicit): `{confusion['rows_true_columns_predicted']}`",
                f"- Illicit positive-class precision: {positive['precision']:.6f}",
                f"- Illicit positive-class recall: {positive['recall']:.6f}",
                f"- Illicit positive-class F1: {positive['f1']:.6f}",
                f"- ROC-AUC: {metrics['roc_auc']:.6f}",
                f"- PR-AUC (Average Precision): {metrics['pr_auc_average_precision']:.6f}",
                f"- False positives (licit predicted illicit): {confusion['false_positives_licit_predicted_illicit']:,}",
                f"- False negatives (illicit predicted licit): {confusion['false_negatives_illicit_predicted_licit']:,}",
                "",
                "Class-wise report (precision, recall, F1, support):",
                "",
                "| Class | Precision | Recall | F1 | Support |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        class_report = metrics["classwise_classification_report"]
        for class_name in (TARGET_NAMES[0], TARGET_NAMES[1]):
            item = class_report[class_name]
            lines.append(
                f"| {class_name} | {item['precision']:.6f} | {item['recall']:.6f} | "
                f"{item['f1-score']:.6f} | {int(item['support']):,} |"
            )
        lines.extend(
            [
                f"| macro avg | {class_report['macro avg']['precision']:.6f} | "
                f"{class_report['macro avg']['recall']:.6f} | {class_report['macro avg']['f1-score']:.6f} | "
                f"{int(class_report['macro avg']['support']):,} |",
                f"| weighted avg | {class_report['weighted avg']['precision']:.6f} | "
                f"{class_report['weighted avg']['recall']:.6f} | {class_report['weighted avg']['f1-score']:.6f} | "
                f"{int(class_report['weighted avg']['support']):,} |",
                "",
            ]
        )

    lines.extend(
        [
            "## Interpretation and Limitations",
            "",
            "False positives are licit transactions flagged as illicit and can create unnecessary "
            "investigation or transaction friction. False negatives are illicit transactions "
            "predicted licit and represent missed illicit activity. The threshold was selected on "
            "validation F1 only; operational costs may favor a different threshold, which would "
            "require a new, predeclared validation protocol.",
            "",
            "The Elliptic dataset includes precomputed one-hop backward/forward neighbor aggregates. "
            "Exact per-feature availability times are not fully documented. Although the temporal "
            "split has no cross-time-step edges, same-step aggregate leakage remains possible. "
            "These experiments do not establish causal or real-time prediction validity and do "
            "not establish generalization beyond this historical Bitcoin dataset.",
            "",
            "## Reproducibility and Artifacts",
            "",
            f"- Python: {results['environment']['python']}",
            f"- Package versions: `{json.dumps(results['environment']['packages'], sort_keys=True)}`",
            f"- Random seeds: `{json.dumps(results['random_seeds'], sort_keys=True)}`",
            f"- Source SHA-256: `{json.dumps(results['dataset_hashes'], sort_keys=True)}`",
            f"- Model pipelines: `{MODEL_DIR}`",
            f"- Plots: `{PLOT_DIR}`",
            f"- Validation/protocol/results JSON: `{PROTOCOL_PATH}`, `{RESULTS_PATH}`",
            "",
            "No test-based feature selection or model selection was performed. No accuracy-only conclusion is used.",
            "",
            "## Warnings and Errors",
            "",
        ]
    )
    lines.extend([f"- WARNING: {warning}" for warning in results["warnings"]] or ["- Warnings: none."])
    lines.extend([f"- ERROR: {error}" for error in results["errors"]] or ["- Errors: none."])
    lines.append("")
    return "\n".join(lines)


def render_existing_results() -> int:
    if not RESULTS_PATH.is_file():
        print(f"Saved baseline results not found: {RESULTS_PATH}")
        return 1

    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    train_validation = results["protocol"]["training_and_validation_class_distribution"]
    test_distribution = results["test_class_distribution"]
    results["class_distribution"] = {
        "train": {
            "rows": train_validation["train"]["rows"],
            "class_1_illicit": train_validation["train"]["class_1_illicit_positive"],
            "class_2_licit": train_validation["train"]["class_2_licit_negative"],
        },
        "validation": {
            "rows": train_validation["validation"]["rows"],
            "class_1_illicit": train_validation["validation"]["class_1_illicit_positive"],
            "class_2_licit": train_validation["validation"]["class_2_licit_negative"],
        },
        "test": {
            "rows": test_distribution["rows"],
            "class_1_illicit": test_distribution["1"],
            "class_2_licit": test_distribution["2"],
        },
    }
    save_json(results, RESULTS_PATH)
    REPORT_PATH.write_text(build_report(results), encoding="utf-8")

    print("Rendered baseline report from saved results; test data was not reopened or reevaluated.")
    print(f"Protocol locked before test access: {results['protocol']['locked_before_test_access']}")
    print(f"Features used: {len(results['feature_columns'])}; time_step included as feature: {results['protocol']['feature_inclusion_policy']['excluded_time_step']}")
    print("\nPartition class counts (unknown excluded from model splits):")
    for partition, counts in results["class_distribution"].items():
        low, high = EXPECTED_TIME_RANGES[partition]
        print(
            f"- {partition} steps {low}-{high}: rows={counts['rows']:,}; "
            f"class1_illicit={counts['class_1_illicit']:,}; class2_licit={counts['class_2_licit']:,}"
        )
    print(f"Validation-only selected model: {results['selected_model_by_validation']}")
    print("\nValidation model selection and threshold decisions:")
    for model_name, validation in results["validation_results"].items():
        print(
            f"- {model_name}: AP={validation['validation_average_precision']:.6f}; "
            f"ROC-AUC={validation['validation_roc_auc']:.6f}; "
            f"threshold={validation['threshold']:.8f}; "
            f"F1={validation['validation_f1_at_threshold']:.6f}; "
            f"precision={validation['validation_precision_at_threshold']:.6f}; "
            f"recall={validation['validation_recall_at_threshold']:.6f}"
        )
    for model_name, metrics in results["test_results"].items():
        positive = metrics["positive_class_illicit"]
        confusion = metrics["confusion_matrix"]
        print(f"\n{model_name} (threshold={metrics['decision_threshold']:.8f})")
        print(f"- Confusion matrix (true rows, licit/illicit; predicted columns): {confusion['rows_true_columns_predicted']}")
        print(f"- Illicit precision={positive['precision']:.6f}; recall={positive['recall']:.6f}; F1={positive['f1']:.6f}")
        print(f"- ROC-AUC={metrics['roc_auc']:.6f}; PR-AUC/AP={metrics['pr_auc_average_precision']:.6f}")
        print(f"- False positives={confusion['false_positives_licit_predicted_illicit']:,}; false negatives={confusion['false_negatives_illicit_predicted_licit']:,}")
        print("- Class-wise report:")
        for class_name in (TARGET_NAMES[0], TARGET_NAMES[1]):
            item = metrics["classwise_classification_report"][class_name]
            print(
                f"  {class_name}: precision={item['precision']:.6f}, "
                f"recall={item['recall']:.6f}, F1={item['f1-score']:.6f}, "
                f"support={int(item['support']):,}"
            )
        for average_name in ("macro avg", "weighted avg"):
            item = metrics["classwise_classification_report"][average_name]
            print(
                f"  {average_name}: precision={item['precision']:.6f}, "
                f"recall={item['recall']:.6f}, F1={item['f1-score']:.6f}"
            )
    print("\nWarnings:")
    for warning in results["warnings"]:
        print(f"- {warning}")
    print("Errors:")
    for error in results["errors"]:
        print(f"- {error}")
    if not results["errors"]:
        print("- None.")
    print(f"\nResults JSON: {RESULTS_PATH}")
    print(f"Comparison CSV: {COMPARISON_PATH}")
    print(f"Experiment report: {REPORT_PATH}")
    print(f"Protocol manifest: {PROTOCOL_PATH}")
    return 0


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    preparation = json.loads(PREPARATION_SUMMARY_PATH.read_text(encoding="utf-8"))
    split_analysis = json.loads(SPLIT_ANALYSIS_PATH.read_text(encoding="utf-8"))
    source_hashes = {
        filename: metadata["sha256"]
        for filename, metadata in preparation["source_files"].items()
    }
    prepared_hashes = {
        filename: metadata["sha256"]
        for filename, metadata in preparation["prepared_files"].items()
    }
    feature_columns = list(preparation["feature_columns"])
    if feature_columns != FEATURE_COLUMNS:
        raise ValueError("Preparation summary feature schema is not the expected feature_1..feature_165 order.")

    training = pd.read_parquet(
        PROCESSED_DIR / PARTITION_FILES["train"],
        columns=["txId", "time_step", "class", "split", *feature_columns],
    )
    validation = pd.read_parquet(
        PROCESSED_DIR / PARTITION_FILES["validation"],
        columns=["txId", "time_step", "class", "split", *feature_columns],
    )
    unknown_ids = pd.read_parquet(
        PROCESSED_DIR / PARTITION_FILES["unknown"], columns=["txId", "class"]
    )

    validation_summaries = {
        "train": validate_partition(training, "train", feature_columns, EXPECTED_TIME_RANGES["train"]),
        "validation": validate_partition(
            validation, "validation", feature_columns, EXPECTED_TIME_RANGES["validation"]
        ),
    }
    pre_test_errors = [
        error
        for summary in validation_summaries.values()
        for error in summary["errors"]
    ]
    if len(set(training["txId"].astype(str)) & set(validation["txId"].astype(str))):
        pre_test_errors.append("Transaction IDs overlap between training and validation.")
    if set(unknown_ids["class"].astype(str)) != {"unknown"}:
        pre_test_errors.append("Unknown partition contains labels other than unknown.")
    train_validation_ids = set(training["txId"].astype(str)) | set(validation["txId"].astype(str))
    if train_validation_ids & set(unknown_ids["txId"].astype(str)):
        pre_test_errors.append("Unknown transaction IDs overlap train or validation.")
    if pre_test_errors:
        print("Baseline pre-test validation failed:")
        for error in pre_test_errors:
            print(f"- {error}")
        return 1

    y_train = encode_target(training["class"], "train")
    y_validation = encode_target(validation["class"], "validation")
    x_train = training[feature_columns]
    x_validation = validation[feature_columns]

    training_ids = training["txId"].astype(str).tolist()
    validation_ids = validation["txId"].astype(str).tolist()
    class_distribution = {
        "train": {
            "rows": int(len(training)),
            "class_1_illicit_positive": int((y_train == POSITIVE_LABEL).sum()),
            "class_2_licit_negative": int((y_train == NEGATIVE_LABEL).sum()),
            "time_step_range": list(EXPECTED_TIME_RANGES["train"]),
        },
        "validation": {
            "rows": int(len(validation)),
            "class_1_illicit_positive": int((y_validation == POSITIVE_LABEL).sum()),
            "class_2_licit_negative": int((y_validation == NEGATIVE_LABEL).sum()),
            "time_step_range": list(EXPECTED_TIME_RANGES["validation"]),
        },
    }

    estimators: dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(**MODEL_CONFIGS["logistic_regression"]["parameters"]),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "classifier",
                    RandomForestClassifier(**MODEL_CONFIGS["random_forest"]["parameters"]),
                )
            ]
        ),
    }

    print("CryptoShield Phase 5A baseline development")
    print("Test data has not been loaded or evaluated.")
    print(f"Training rows={len(training):,}; validation rows={len(validation):,}; features={len(feature_columns)}")
    print("Fitting preprocessing and models on training data only...")
    validation_probabilities: dict[str, np.ndarray] = {}
    validation_results: dict[str, dict[str, Any]] = {}
    fitted_artifacts: dict[str, dict[str, Any]] = {}
    for model_name, estimator in estimators.items():
        estimator.fit(x_train, y_train)
        y_probability = positive_class_probabilities(
            estimator, estimator.predict_proba(x_validation)
        )
        validation_probabilities[model_name] = y_probability
        selection = select_validation_threshold(y_validation, y_probability)
        validation_results[model_name] = selection
        fitted_artifacts[model_name] = {
            "pipeline": estimator,
            "decision_threshold": selection["threshold"],
            "positive_label": POSITIVE_LABEL,
            "negative_label": NEGATIVE_LABEL,
            "class_mapping": CLASS_TO_TARGET,
            "feature_columns": feature_columns,
            "time_step_included_as_predictive_feature": False,
            "random_seed": SEED,
            "hyperparameters": MODEL_CONFIGS[model_name],
        }
        joblib.dump(fitted_artifacts[model_name], MODEL_DIR / f"{model_name}.joblib")
        print(
            f"Validation {model_name}: AP={selection['validation_average_precision']:.6f}; "
            f"ROC-AUC={selection['validation_roc_auc']:.6f}; "
            f"threshold={selection['threshold']:.8f}; "
            f"F1={selection['validation_f1_at_threshold']:.6f}"
        )

    selected_model = max(
        validation_results,
        key=lambda name: (
            validation_results[name]["validation_average_precision"],
            validation_results[name]["validation_f1_at_threshold"],
        ),
    )
    source_hashes_from_preparation = {
        "features": source_hashes.get("elliptic_txs_features.csv"),
        "classes": source_hashes.get("elliptic_txs_classes.csv"),
        "edges": source_hashes.get("elliptic_txs_edgelist.csv"),
    }
    protocol = {
        "protocol_locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_before_test_access": True,
        "test_partition_loaded": False,
        "feature_inclusion_policy": {
            "included_features": feature_columns,
            "excluded_txId": "Identifier retained only for traceability.",
            "excluded_time_step": "Retained for split analysis; excluded as a temporal index that may proxy period-specific label prevalence and harm future-period generalization.",
            "unknown_labels": "Excluded from all supervised partitions; never mapped to licit.",
        },
        "class_mapping": {"original_class_1_illicit": 1, "original_class_2_licit": 0},
        "split_time_step_ranges": EXPECTED_TIME_RANGES,
        "random_seeds": {"python": SEED, "numpy": SEED, "logistic_regression": SEED, "random_forest": SEED},
        "model_hyperparameters": MODEL_CONFIGS,
        "model_selection_rule": "Highest validation Average Precision (average_precision_score); tie-break by validation F1 at the validation-selected threshold.",
        "threshold_selection_rule": "For each model independently, maximize validation F1 for illicit class 1; tie-break by the highest probability threshold.",
        "evaluation_metrics": [
            "confusion matrix (true rows, predicted columns; licit then illicit)",
            "positive-class precision, recall, and F1 at the frozen validation threshold",
            "ROC-AUC from test probabilities",
            "PR-AUC reported as Average Precision from test probabilities",
            "class-wise precision, recall, F1, and support",
        ],
        "test_evaluation_policy": "After this protocol file is persisted, read the test partition once and call predict_proba once for each finalized model. All test metrics and plots are derived from those stored probability vectors.",
        "training_and_validation_class_distribution": class_distribution,
        "validation_results_for_model_selection_and_thresholds": validation_results,
        "selected_model_by_validation_only": selected_model,
        "dataset_source_hashes": source_hashes_from_preparation,
        "prepared_partition_hashes": prepared_hashes,
        "python_version": platform.python_version(),
        "package_versions": {
            package: package_version(package)
            for package in ["scikit-learn", "numpy", "pandas", "matplotlib", "pyarrow", "joblib"]
        },
        "neighbor_aggregate_warning": (
            "Elliptic includes precomputed one-hop neighbor aggregates. Exact per-feature "
            "availability is not fully documented; this experiment does not prove causal or real-time validity."
        ),
    }
    save_json(protocol, PROTOCOL_PATH)
    print(f"Protocol locked and saved before test access: {PROTOCOL_PATH}")
    print(f"Validation-only selected model: {selected_model}")

    test = pd.read_parquet(
        PROCESSED_DIR / PARTITION_FILES["test"],
        columns=["txId", "time_step", "class", "split", *feature_columns],
    )
    test_validation = validate_partition(
        test, "test", feature_columns, EXPECTED_TIME_RANGES["test"]
    )
    test_ids = set(test["txId"].astype(str))
    if test_validation["errors"]:
        raise ValueError("Test partition validation failed after protocol lock: " + "; ".join(test_validation["errors"]))
    if test_ids & (set(training_ids) | set(validation_ids)):
        raise ValueError("Test transaction IDs overlap training or validation after protocol lock.")
    y_test = encode_target(test["class"], "test")
    x_test = test[feature_columns]
    test_probabilities: dict[str, np.ndarray] = {}
    for model_name, estimator in estimators.items():
        test_probabilities[model_name] = positive_class_probabilities(
            estimator, estimator.predict_proba(x_test)
        )
    test_access = {
        "partition_load_count": 1,
        "test_rows": int(len(test)),
        "prediction_calls_per_model": 1,
        "test_read_after_protocol_lock": True,
        "test_time_step_range": test_validation["time_step_range"],
        "class_distribution": {
            "class_1_illicit_positive": int((y_test == POSITIVE_LABEL).sum()),
            "class_2_licit_negative": int((y_test == NEGATIVE_LABEL).sum()),
        },
    }

    test_results = {
        model_name: classification_metrics(
            y_test,
            test_probabilities[model_name],
            validation_results[model_name]["threshold"],
        )
        for model_name in estimators
    }

    for model_name in estimators:
        prediction = (test_probabilities[model_name] >= validation_results[model_name]["threshold"]).astype(np.int8)
        display = ConfusionMatrixDisplay.from_predictions(
            y_test,
            prediction,
            labels=[0, 1],
            display_labels=["Licit (2)", "Illicit (1)"],
            cmap="Blues",
            values_format="d",
        )
        display.ax_.set_title(f"{model_name.replace('_', ' ').title()} - Test Confusion Matrix")
        display.figure_.tight_layout()
        display.figure_.savefig(PLOT_DIR / f"{model_name}_test_confusion_matrix.png", dpi=160)
        plt.close(display.figure_)

    figure, axis = plt.subplots(figsize=(7, 6))
    for model_name, probabilities in test_probabilities.items():
        precision, recall, _ = precision_recall_curve(y_test, probabilities)
        axis.plot(recall, precision, label=model_name.replace("_", " ").title())
    axis.set_xlabel("Recall (illicit class)")
    axis.set_ylabel("Precision (illicit class)")
    axis.set_title("Baseline Test Precision-Recall Curves")
    axis.legend()
    figure.tight_layout()
    figure.savefig(PLOT_DIR / "baseline_test_precision_recall_curves.png", dpi=160)
    plt.close(figure)

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol,
        "test_access": test_access,
        "test_class_distribution": {
            "rows": int(len(test)),
            **test_validation["labels"],
        },
        "class_distribution": {
            "train": {
                "rows": class_distribution["train"]["rows"],
                "class_1_illicit": class_distribution["train"]["class_1_illicit_positive"],
                "class_2_licit": class_distribution["train"]["class_2_licit_negative"],
            },
            "validation": {
                "rows": class_distribution["validation"]["rows"],
                "class_1_illicit": class_distribution["validation"]["class_1_illicit_positive"],
                "class_2_licit": class_distribution["validation"]["class_2_licit_negative"],
            },
            "test": {
                "rows": int(len(test)),
                "class_1_illicit": int((y_test == POSITIVE_LABEL).sum()),
                "class_2_licit": int((y_test == NEGATIVE_LABEL).sum()),
            },
        },
        "validation_results": validation_results,
        "selected_model_by_validation": selected_model,
        "test_results": test_results,
        "feature_columns": feature_columns,
        "dataset_hashes": source_hashes_from_preparation,
        "environment": {
            "python": platform.python_version(),
            "packages": protocol["package_versions"],
        },
        "random_seeds": protocol["random_seeds"],
        "errors": [],
        "warnings": [
            "The data contain precomputed neighbor aggregates with incomplete per-feature availability documentation; results do not prove causal or real-time prediction validity.",
            "Decision thresholds were selected to maximize validation F1 and may not reflect real operational false-positive/false-negative costs.",
            "The test set has 408 illicit transactions; test estimates may be sensitive to this limited positive count and temporal label distribution shift.",
            "Both models were fit on train only; validation was used for model selection and threshold choice; no refit on train plus validation was done.",
        ],
        "artifacts": {
            "models": {
                model_name: str(MODEL_DIR / f"{model_name}.joblib")
                for model_name in estimators
            },
            "plots": [
                str(PLOT_DIR / "logistic_regression_test_confusion_matrix.png"),
                str(PLOT_DIR / "random_forest_test_confusion_matrix.png"),
                str(PLOT_DIR / "baseline_test_precision_recall_curves.png"),
            ],
        },
    }
    save_json(results, RESULTS_PATH)
    comparison_rows = []
    for model_name, metrics in test_results.items():
        positive = metrics["positive_class_illicit"]
        confusion = metrics["confusion_matrix"]
        validation = validation_results[model_name]
        comparison_rows.append(
            {
                "model": model_name,
                "selected_by_validation": model_name == selected_model,
                "validation_average_precision": validation["validation_average_precision"],
                "validation_f1_at_threshold": validation["validation_f1_at_threshold"],
                "decision_threshold": metrics["decision_threshold"],
                "test_precision_illicit": positive["precision"],
                "test_recall_illicit": positive["recall"],
                "test_f1_illicit": positive["f1"],
                "test_roc_auc": metrics["roc_auc"],
                "test_average_precision": metrics["pr_auc_average_precision"],
                "test_false_positives": confusion["false_positives_licit_predicted_illicit"],
                "test_false_negatives": confusion["false_negatives_illicit_predicted_licit"],
            }
        )
    pd.DataFrame(comparison_rows).to_csv(COMPARISON_PATH, index=False)
    REPORT_PATH.write_text(build_report(results), encoding="utf-8")

    print("\nHeld-out test results (thresholds frozen from validation):")
    for model_name, metrics in test_results.items():
        confusion = metrics["confusion_matrix"]
        positive = metrics["positive_class_illicit"]
        print(f"\n{model_name} (threshold={metrics['decision_threshold']:.8f})")
        print(f"- Confusion matrix (true rows, licit/illicit; predicted columns): {confusion['rows_true_columns_predicted']}")
        print(f"- Illicit precision={positive['precision']:.6f}; recall={positive['recall']:.6f}; F1={positive['f1']:.6f}")
        print(f"- ROC-AUC={metrics['roc_auc']:.6f}; PR-AUC/AP={metrics['pr_auc_average_precision']:.6f}")
        print(f"- False positives={confusion['false_positives_licit_predicted_illicit']:,}; false negatives={confusion['false_negatives_illicit_predicted_licit']:,}")
        print("- Class-wise report:")
        for class_name in (TARGET_NAMES[0], TARGET_NAMES[1]):
            item = metrics["classwise_classification_report"][class_name]
            print(
                f"  {class_name}: precision={item['precision']:.6f}, "
                f"recall={item['recall']:.6f}, F1={item['f1-score']:.6f}, "
                f"support={int(item['support']):,}"
            )
        macro = metrics["classwise_classification_report"]["macro avg"]
        weighted = metrics["classwise_classification_report"]["weighted avg"]
        print(
            f"  macro avg: precision={macro['precision']:.6f}, recall={macro['recall']:.6f}, "
            f"F1={macro['f1-score']:.6f}"
        )
        print(
            f"  weighted avg: precision={weighted['precision']:.6f}, recall={weighted['recall']:.6f}, "
            f"F1={weighted['f1-score']:.6f}"
        )

    print(f"\nValidation-only model selection: {selected_model}")
    print("Test access: one Parquet load; one predict_proba call per finalized model.")
    print("Warnings:")
    for warning in results["warnings"]:
        print(f"- {warning}")
    print("Errors:")
    if results["errors"]:
        for error in results["errors"]:
            print(f"- {error}")
    else:
        print("- None.")
    print(f"\nResults JSON: {RESULTS_PATH}")
    print(f"Comparison CSV: {COMPARISON_PATH}")
    print(f"Experiment report: {REPORT_PATH}")
    print(f"Protocol locked before test access: {PROTOCOL_PATH}")
    print(f"Models: {MODEL_DIR}")
    print(f"Plots: {PLOT_DIR}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--render-existing",
        action="store_true",
        help="Regenerate the Markdown report from saved metrics without loading test data.",
    )
    arguments = parser.parse_args()
    raise SystemExit(render_existing_results() if arguments.render_existing else main())
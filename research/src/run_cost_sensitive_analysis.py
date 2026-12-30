"""Reproducible cost-sensitive Phase 5D analysis for CryptoShield RP1."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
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
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "ablation"
DATA = ROOT / "data" / "processed"
PLOTS = ROOT / "plots" / "cost_sensitive"
DOCS = ROOT / "docs"

PREPARATION = RESULTS / "preparation_summary.json"
ABLATION_PROTOCOL = RESULTS / "ablation_evaluation_protocol.json"
ABLATION_RESULTS = RESULTS / "feature_ablation_results.json"
EDGE_AUDIT = RESULTS / "edge_temporal_audit.json"
AVAILABILITY_AUDIT = RESULTS / "feature_availability_audit.json"

THRESHOLD_RESULTS_JSON = RESULTS / "cost_sensitive_threshold_results.json"
THRESHOLD_RESULTS_CSV = RESULTS / "cost_sensitive_threshold_results.csv"
PROTOCOL_LOCK = RESULTS / "cost_sensitive_protocol_lock.json"
TEST_METRICS_JSON = RESULTS / "cost_sensitive_test_metrics.json"
TEST_METRICS_CSV = RESULTS / "cost_sensitive_test_metrics.csv"
PREDICTIONS_CSV = RESULTS / "cost_sensitive_predictions.csv"
CHECKSUMS = RESULTS / "cost_sensitive_checksums.json"
REPORT = DOCS / "COST_SENSITIVE_THRESHOLD_ANALYSIS_REPORT.md"

CONFIGS = [
    ("local_only_logistic_regression", "local_only", "logistic_regression", 93),
    ("local_only_random_forest", "local_only", "random_forest", 93),
    ("aggregate_only_logistic_regression", "aggregate_only", "logistic_regression", 72),
    ("aggregate_only_random_forest", "aggregate_only", "random_forest", 72),
    ("combined_logistic_regression", "combined", "logistic_regression", 165),
    ("combined_random_forest", "combined", "random_forest", 165),
]
FEATURE_GROUPS = {
    "local_only": [f"feature_{i}" for i in range(1, 94)],
    "aggregate_only": [f"feature_{i}" for i in range(94, 166)],
    "combined": [f"feature_{i}" for i in range(1, 166)],
}
RATIOS = [
    (1, 1, "1:1"),
    (2, 1, "2:1"),
    (5, 1, "5:1"),
    (10, 1, "10:1"),
    (20, 1, "20:1"),
]
THRESHOLDS = [i / 100 for i in range(1, 100)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def safe_metrics(y: np.ndarray, prob: np.ndarray, threshold: float, fn_cost: int, fp_cost: int) -> dict[str, Any]:
    pred = (prob >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = precision_score(y, pred, pos_label=1, zero_division=0)
    recall = recall_score(y, pred, pos_label=1, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) else None
    cost = int(fn) * fn_cost + int(fp) * fp_cost
    return {
        "threshold": threshold,
        "false_negative_cost": fn_cost,
        "false_positive_cost": fp_cost,
        "cost_ratio": f"{fn_cost}:{fp_cost}",
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "specificity": None if specificity is None else float(specificity),
        "cost": cost,
        "roc_auc": float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else None,
        "pr_auc": float(average_precision_score(y, prob)) if len(np.unique(y)) == 2 else None,
    }


def verify_positive_probabilities(model: Any, x: pd.DataFrame, features: list[str], name: str) -> np.ndarray:
    classes = np.asarray(model.classes_)
    if classes.ndim != 1 or set(classes.tolist()) != {0, 1} or np.count_nonzero(classes == 1) != 1:
        raise RuntimeError(f"Invalid class alignment for {name}: {classes.tolist()}")
    if int(model.n_features_in_) != len(features):
        raise RuntimeError(f"Feature dimension mismatch for {name}")
    prob = model.predict_proba(x[features])
    positive_index = int(np.flatnonzero(classes == 1)[0])
    result = np.asarray(prob[:, positive_index], dtype=np.float64)
    if result.shape != (len(x),) or not np.isfinite(result).all():
        raise RuntimeError(f"Invalid probability array for {name}")
    if np.any((result < 0) | (result > 1)):
        raise RuntimeError(f"Probability outside [0,1] for {name}")
    return result


def main() -> None:
    new_outputs = [
        THRESHOLD_RESULTS_JSON, THRESHOLD_RESULTS_CSV, PROTOCOL_LOCK,
        TEST_METRICS_JSON, TEST_METRICS_CSV, PREDICTIONS_CSV, CHECKSUMS,
    ]
    existing = [str(path) for path in new_outputs if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite requested Phase 5D outputs: " + ", ".join(existing))

    preparation = load_json(PREPARATION)
    ablation_protocol = load_json(ABLATION_PROTOCOL)
    ablation_results = load_json(ABLATION_RESULTS)
    edge_audit = load_json(EDGE_AUDIT)
    load_json(AVAILABILITY_AUDIT)
    if ablation_protocol.get("locked_before_test_access") is not True:
        raise RuntimeError("Phase 5B protocol was not locked before test access")
    if ablation_results.get("protocol_lock_verified_before_test_access") is not True:
        raise RuntimeError("Phase 5B protocol verification is missing")

    input_hashes: dict[str, str] = {}
    for name, metadata in preparation["source_files"].items():
        path = Path(metadata["path"])
        if sha256(path) != metadata["sha256"]:
            raise RuntimeError(f"Source hash mismatch: {name}")
        input_hashes[f"source/{name}"] = sha256(path)
    for name, metadata in preparation["prepared_files"].items():
        path = Path(metadata["path"])
        if name == "test_labeled.parquet":
            continue
        if sha256(path) != metadata["sha256"]:
            raise RuntimeError(f"Prepared hash mismatch: {name}")
        input_hashes[f"prepared/{name}"] = sha256(path)
    for path in [ABLATION_PROTOCOL, ABLATION_RESULTS, EDGE_AUDIT, AVAILABILITY_AUDIT]:
        input_hashes[f"prior/{path.relative_to(ROOT).as_posix()}"] = sha256(path)
    input_hashes[f"script/{Path(__file__).relative_to(ROOT).as_posix()}"] = sha256(Path(__file__))

    validation_path = DATA / "validation_labeled.parquet"
    validation = pd.read_parquet(validation_path)
    if "time_step" not in validation or "class" not in validation or "split" not in validation:
        raise RuntimeError("Validation schema is incomplete")
    if not validation["split"].eq("validation").all():
        raise RuntimeError("Validation partition contains rows outside validation")
    if not validation["time_step"].between(35, 41).all():
        raise RuntimeError("Validation time-step range is not 35-41")
    if set(validation["class"].astype(str).unique()) - {"1", "2"}:
        raise RuntimeError("Unexpected validation class labels")
    y_validation = validation["class"].astype(str).map({"1": 1, "2": 0}).to_numpy(dtype=np.int8)
    if validation["txId"].duplicated().any():
        raise RuntimeError("Validation transaction IDs are not unique")
    if len(validation) != 7829:
        raise RuntimeError(f"Unexpected validation row count: {len(validation)}")

    threshold_rows: list[dict[str, Any]] = []
    selected: dict[str, dict[str, int | float]] = {}
    models: dict[str, dict[str, Any]] = {}
    validation_probabilities: dict[str, np.ndarray] = {}
    protocol_experiments = ablation_protocol["experiments"]
    protocol_by_id = {item["experiment_id"]: item for item in protocol_experiments}
    result_by_id = ablation_results["experiments"]

    for experiment_id, group, model_name, feature_count in CONFIGS:
        features = FEATURE_GROUPS[group]
        if len(features) != feature_count:
            raise RuntimeError(f"Feature count mismatch for {experiment_id}")
        protocol_record = protocol_by_id[experiment_id]
        result_record = result_by_id[experiment_id]
        if protocol_record["feature_columns"] != features or result_record["feature_columns"] != features:
            raise RuntimeError(f"Feature order mismatch for {experiment_id}")
        model_path = MODELS / f"{experiment_id}.joblib"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        payload = joblib.load(model_path)
        model = payload["estimator"]
        if payload["feature_columns"] != features or payload["experiment_id"] != experiment_id:
            raise RuntimeError(f"Model metadata mismatch for {experiment_id}")
        if int(model.n_features_in_) != feature_count:
            raise RuntimeError(f"Estimator width mismatch for {experiment_id}")
        input_hashes[f"model/{experiment_id}"] = sha256(model_path)

        prob = verify_positive_probabilities(model, validation, features, experiment_id)
        validation_probabilities[experiment_id] = prob
        selected[experiment_id] = {}
        for fn_cost, fp_cost, ratio in RATIOS:
            candidates = [safe_metrics(y_validation, prob, t, fn_cost, fp_cost) for t in THRESHOLDS]
            minimum_cost = min(row["cost"] for row in candidates)
            tied = [row for row in candidates if row["cost"] == minimum_cost]
            winner = max(tied, key=lambda row: (row["precision"], row["threshold"]))
            selected[experiment_id][ratio] = {"threshold": winner["threshold"], "fn_cost": fn_cost, "fp_cost": fp_cost}
            winner.update({"experiment_id": experiment_id, "feature_group": group, "model": model_name, "feature_count": feature_count})
            winner["tie_count"] = len(tied)
            threshold_rows.append(winner)
        models[experiment_id] = {"model": model, "features": features, "payload": payload}

    protocol = {
        "protocol_name": "CryptoShield RP1 Phase 5D cost-sensitive threshold analysis",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_before_test_evaluation": True,
        "test_labels_or_test_outcomes_used_for_threshold_selection": False,
        "data_split": {"train": "time_steps_1-34", "validation": "time_steps_35-41", "test": "time_steps_42-49"},
        "threshold_selection": {
            "partition": "validation",
            "threshold_grid": "0.01 through 0.99 in increments of 0.01",
            "cost_formula": "(FN * false_negative_cost) + (FP * false_positive_cost)",
            "cost_ratios": ["1:1", "2:1", "5:1", "10:1", "20:1"],
            "tie_breaking": "minimum cost, then higher precision, then higher threshold",
        },
        "selected_thresholds": selected,
        "positive_class": {"original_label": 1, "binary_target": 1, "negative_binary_target": 0},
        "input_hashes": input_hashes,
        "phase5c2_warning": edge_audit.get("warnings", []),
        "test_access": "Stored Phase 5B test prediction probabilities and labels; test Parquet was not loaded during threshold selection.",
    }
    save_json(PROTOCOL_LOCK, protocol)
    if not PROTOCOL_LOCK.is_file():
        raise RuntimeError("Protocol lock was not persisted")
    locked_readback = load_json(PROTOCOL_LOCK)
    if locked_readback["locked_before_test_evaluation"] is not True:
        raise RuntimeError("Protocol lock read-back failed")

    # Test evaluation starts here, after lock read-back, using existing stored probabilities.
    test_results: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_lock": str(PROTOCOL_LOCK),
        "positive_probability_source": "stored Phase 5B ablation test prediction CSVs",
        "experiments": {},
    }
    prediction_rows: list[dict[str, Any]] = []
    test_prediction_ids: dict[str, pd.Series] = {}

    for experiment_id, group, model_name, feature_count in CONFIGS:
        reference_path = RESULTS / "ablation_predictions" / f"{experiment_id}_test_predictions.csv"
        if not reference_path.is_file():
            raise FileNotFoundError(reference_path)
        test_prediction_ids[experiment_id] = pd.read_csv(reference_path, dtype={"txId": "string"})
        frame = test_prediction_ids[experiment_id]
        if list(frame.columns) != ["txId", "y_true", "positive_probability", "predicted_label", "validation_threshold"]:
            raise RuntimeError(f"Unexpected test prediction schema: {reference_path}")
        if len(frame) != 8841 or frame["txId"].duplicated().any():
            raise RuntimeError(f"Invalid test prediction dimensions or IDs: {reference_path}")
        y_test = frame["y_true"].to_numpy(dtype=np.int8)
        prob = frame["positive_probability"].to_numpy(dtype=np.float64)
        if set(np.unique(y_test)) - {0, 1} or not np.isfinite(prob).all():
            raise RuntimeError(f"Invalid test labels or probabilities: {reference_path}")
        if np.any((prob < 0) | (prob > 1)):
            raise RuntimeError(f"Test probabilities outside [0,1]: {reference_path}")
        input_hashes[f"test_prediction/{experiment_id}"] = sha256(reference_path)
        test_results["experiments"][experiment_id] = {"feature_group": group, "model": model_name, "feature_count": feature_count, "ratios": {}}

        for fn_cost, fp_cost, ratio in RATIOS:
            threshold = float(selected[experiment_id][ratio]["threshold"])
            metrics = safe_metrics(y_test, prob, threshold, fn_cost, fp_cost)
            metrics["experiment_id"] = experiment_id
            metrics["feature_group"] = group
            metrics["model"] = model_name
            metrics["feature_count"] = feature_count
            test_results["experiments"][experiment_id]["ratios"][ratio] = metrics
            pred = (prob >= threshold).astype(np.int8)
            for tx_id, truth, probability, label in zip(frame["txId"], y_test, prob, pred):
                prediction_rows.append({
                    "experiment_id": experiment_id, "feature_group": group, "model": model_name,
                    "feature_count": feature_count, "cost_ratio": ratio,
                    "false_negative_cost": fn_cost, "false_positive_cost": fp_cost,
                    "txId": str(tx_id), "y_true": int(truth), "positive_probability": float(probability),
                    "threshold": threshold, "predicted_label": int(label),
                })

    # Verify test prediction provenance is aligned across all six configurations.
    reference_ids = test_prediction_ids[CONFIGS[0][0]]
    for experiment_id, _, _, _ in CONFIGS:
        frame = test_prediction_ids[experiment_id]
        if not frame["txId"].equals(reference_ids["txId"]) or not np.array_equal(frame["y_true"], reference_ids["y_true"]):
            raise RuntimeError(f"Test IDs or labels do not align across configurations: {experiment_id}")

    pd.DataFrame(threshold_rows).to_csv(THRESHOLD_RESULTS_CSV, index=False)
    save_json(THRESHOLD_RESULTS_JSON, {"threshold_results": threshold_rows, "protocol_lock": str(PROTOCOL_LOCK)})

    test_rows: list[dict[str, Any]] = []
    for experiment_id, group, model_name, feature_count in CONFIGS:
        for ratio in ["1:1", "2:1", "5:1", "10:1", "20:1"]:
            row = {"experiment_id": experiment_id, "feature_group": group, "model": model_name, "feature_count": feature_count}
            row.update(test_results["experiments"][experiment_id]["ratios"][ratio])
            test_rows.append(row)
    pd.DataFrame(test_rows).to_csv(TEST_METRICS_CSV, index=False)
    save_json(TEST_METRICS_JSON, test_results)
    pd.DataFrame(prediction_rows).to_csv(PREDICTIONS_CSV, index=False)

    # Independent reconciliation pass from the saved combined prediction CSV.
    saved_predictions = pd.read_csv(PREDICTIONS_CSV)
    for row in test_rows:
        subset = saved_predictions[
            (saved_predictions["experiment_id"] == row["experiment_id"])
            & (saved_predictions["cost_ratio"] == row["cost_ratio"])
        ]
        if len(subset) != 8841:
            raise RuntimeError("Saved prediction reconciliation row count mismatch")
        y_saved = subset["y_true"].to_numpy(dtype=np.int8)
        predicted = subset["predicted_label"].to_numpy(dtype=np.int8)
        tn, fp, fn, tp = confusion_matrix(y_saved, predicted, labels=[0, 1]).ravel()
        if (int(tp), int(tn), int(fp), int(fn)) != (row["tp"], row["tn"], row["fp"], row["fn"]):
            raise RuntimeError("Saved prediction confusion-matrix reconciliation failed")
        recomputed_cost = int(fn) * int(row["false_negative_cost"]) + int(fp) * int(row["false_positive_cost"])
        if recomputed_cost != row["cost"]:
            raise RuntimeError("Saved prediction cost reconciliation failed")

    PLOTS.mkdir(parents=True, exist_ok=True)
    # Validation cost by threshold
    fig, ax = plt.subplots(figsize=(11, 6))
    for experiment_id, group, model_name, feature_count in CONFIGS:
        for ratio in ["1:1", "2:1", "5:1", "10:1", "20:1"]:
            fn_cost = int(ratio.split(":")[0])
            fp_cost = int(ratio.split(":")[1])
            curve = [
                safe_metrics(y_validation, validation_probabilities[experiment_id], threshold, fn_cost, fp_cost)["cost"]
                for threshold in THRESHOLDS
            ]
            ax.plot(THRESHOLDS, curve, label=f"{experiment_id} {ratio}")
    ax.set_title("Validation cost by threshold")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Validation cost")
    ax.legend(fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(PLOTS / "validation_cost_against_threshold.png", dpi=160)
    plt.close(fig)

    # Selected thresholds
    fig, ax = plt.subplots(figsize=(11, 6))
    for experiment_id, _, _, _ in CONFIGS:
        ax.plot(["1:1", "2:1", "5:1", "10:1", "20:1"],
                [selected[experiment_id][r]["threshold"] for r in ["1:1", "2:1", "5:1", "10:1", "20:1"]],
                marker="o", label=experiment_id)
    ax.set_title("Selected thresholds across cost ratios")
    ax.set_xlabel("False-negative: false-positive cost")
    ax.set_ylabel("Validation-selected threshold")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "selected_thresholds_across_cost_ratios.png", dpi=160)
    plt.close(fig)

    test_df = pd.DataFrame(test_rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric in zip(axes, ["precision", "recall", "f1"]):
        pivot = test_df.pivot(index="experiment_id", columns="cost_ratio", values=metric)
        pivot.plot(kind="bar", ax=ax)
        ax.set_title(f"Test {metric}")
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    fig.savefig(PLOTS / "test_precision_recall_f1_across_configurations.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    fp_pivot = test_df.pivot(index="experiment_id", columns="cost_ratio", values="fp")
    fn_pivot = test_df.pivot(index="experiment_id", columns="cost_ratio", values="fn")
    x = np.arange(len(fp_pivot.index))
    ax.plot(x, fp_pivot.mean(axis=1), marker="o", label="Mean false positives")
    ax.plot(x, fn_pivot.mean(axis=1), marker="o", label="Mean false negatives")
    ax.set_xticks(x, fp_pivot.index, rotation=45, ha="right")
    ax.set_title("False-positive and false-negative counts across configurations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "false_positive_false_negative_counts_across_configurations.png", dpi=160)
    plt.close(fig)

    output_paths = [THRESHOLD_RESULTS_JSON, THRESHOLD_RESULTS_CSV, PROTOCOL_LOCK, TEST_METRICS_JSON, TEST_METRICS_CSV, PREDICTIONS_CSV]
    output_hashes = {path.relative_to(ROOT).as_posix(): sha256(path) for path in output_paths}
    output_hashes.update({f"plot/{path.relative_to(ROOT).as_posix()}": sha256(path) for path in PLOTS.glob("*") if path.is_file()})
    checksums = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "inputs": input_hashes, "outputs": output_hashes}
    save_json(CHECKSUMS, checksums)

    report_lines = [
        "# Cost-Sensitive Threshold Analysis (Phase 5D)",
        "",
        f"- Protocol lock: `{PROTOCOL_LOCK}`",
        "- Threshold selection used validation probabilities only.",
        "- Test evaluation used stored Phase 5B test probabilities only.",
        "",
        "## Selected thresholds",
        "",
        "| Configuration | 1:1 | 2:1 | 5:1 | 10:1 | 20:1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for experiment_id, _, _, _ in CONFIGS:
        vals = [f"{selected[experiment_id][r]['threshold']:.2f}" for r in ["1:1", "2:1", "5:1", "10:1", "20:1"]]
        report_lines.append("| " + experiment_id + " | " + " | ".join(vals) + " |")
    report_lines.extend([
        "",
        "## Limitations",
        "",
        "- The analysis is a repeated offline evaluation on the historical test partition.",
        "- Cost ratios are hypothetical sensitivity assumptions, not measured operational losses.",
        "- Phase 5C.2 aggregate-feature availability and temporal-leakage evidence remains limited.",
        "- The test Parquet was not loaded; test metrics are reconciled from the six stored Phase 5B test prediction CSVs.",
        "",
        "## Generated artifacts",
        "",
        f"- `{THRESHOLD_RESULTS_JSON}`",
        f"- `{THRESHOLD_RESULTS_CSV}`",
        f"- `{PROTOCOL_LOCK}`",
        f"- `{TEST_METRICS_JSON}`",
        f"- `{TEST_METRICS_CSV}`",
        f"- `{PREDICTIONS_CSV}`",
        f"- `{CHECKSUMS}`",
    ])
    REPORT.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    checksums["outputs"][REPORT.relative_to(ROOT).as_posix()] = sha256(REPORT)
    checksums["outputs"][CHECKSUMS.relative_to(ROOT).as_posix()] = "<self-hash-not-recorded>"
    save_json(CHECKSUMS, checksums)
    print(json.dumps({"status": "complete", "configurations": 6, "threshold_rows": len(threshold_rows), "test_rows": len(test_rows)}))


if __name__ == "__main__":
    main()

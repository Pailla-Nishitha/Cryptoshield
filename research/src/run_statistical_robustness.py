"""Statistical robustness and computational-overhead analysis for the multi-factor
cryptocurrency scam transaction risk framework (CryptoShield research programme).

This script derives all results from artifacts that already exist in the repository:
    * frozen test-set predictions produced in Phase 5A/5B
        results/ablation_predictions/<config>_test_predictions.csv
    * persisted fitted estimators
        models/ablation/<config>.joblib
    * the prepared test partition
        data/processed/test_labeled.parquet

It performs NO training, NO threshold tuning and NO new model selection. It reports:
    1. Non-parametric bootstrap 95% confidence intervals for ROC-AUC, PR-AUC (Average
       Precision) and the operating-point precision / recall / F1 / specificity.
    2. Paired bootstrap tests and DeLong tests of ROC-AUC differences against the
       validation-selected leader.
    3. Probability calibration diagnostics (Brier score, ECE, MCE, reliability data).
    4. Precision at fixed recall operating points derived from the ranking.
    5. Measured inference latency, throughput and fitted-model size on the stated host.

All randomness is seeded. The output is written to results/ and a human-readable
report to docs/.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "ablation"
DATA = ROOT / "data" / "processed"
PREDICTIONS = RESULTS / "ablation_predictions"
DOCS = ROOT / "docs"

OUT_JSON = RESULTS / "statistical_robustness_results.json"
OUT_CI_CSV = RESULTS / "bootstrap_confidence_intervals.csv"
OUT_PAIRED_CSV = RESULTS / "pairwise_auc_tests.csv"
OUT_CAL_CSV = RESULTS / "calibration_metrics.csv"
OUT_RELIABILITY_CSV = RESULTS / "calibration_reliability.csv"
OUT_PAR_CSV = RESULTS / "precision_at_recall.csv"
OUT_COST_CSV = RESULTS / "computational_overhead.csv"
OUT_REPORT = DOCS / "STATISTICAL_ROBUSTNESS_REPORT.md"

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
LEADER = "combined_random_forest"
N_BOOTSTRAP = 2000
SEED = 42
RECALL_POINTS = [0.30, 0.50, 0.70, 0.90]
N_CAL_BINS = 10


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# DeLong test (fast implementation, Sun & Xu 2014, doi:10.1109/ICPR.2014.388)
# --------------------------------------------------------------------------------------
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive = predictions_sorted_transposed[:, :m]
    negative = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]
    tx = np.empty([k, m])
    ty = np.empty([k, n])
    tz = np.empty([k, m + n])
    for r in range(k):
        tx[r, :] = _compute_midrank(positive[r, :])
        ty[r, :] = _compute_midrank(negative[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01) if k > 1 else np.array([[np.var(v01, ddof=1)]])
    sy = np.cov(v10) if k > 1 else np.array([[np.var(v10, ddof=1)]])
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray):
    """Two-sided DeLong test for the difference of two correlated ROC-AUCs."""
    order = np.argsort(-y_true)
    label_1_count = int(np.sum(y_true))
    preds = np.vstack((scores_a, scores_b))[:, order]
    aucs, cov = _fast_delong(preds, label_1_count)
    aucs = np.atleast_1d(aucs)
    cov = np.atleast_2d(cov)
    l = np.array([[1.0, -1.0]])
    var = float(np.asarray(l @ cov @ l.T).reshape(-1)[0])
    if var <= 0:
        z = 0.0
        p = 1.0
    else:
        z = float(abs(aucs[0] - aucs[1]) / np.sqrt(var))
        p = float(2.0 * (1.0 - stats.norm.cdf(z)))
    return float(aucs[0]), float(aucs[1]), z, p


# --------------------------------------------------------------------------------------
# Metric helpers
# --------------------------------------------------------------------------------------
def point_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    yhat = (p >= thr).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "specificity": float(
            (yhat[y == 0] == 0).mean() if (y == 0).any() else float("nan")
        ),
        "false_positives": int(((yhat == 1) & (y == 0)).sum()),
        "false_negatives": int(((yhat == 0) & (y == 1)).sum()),
    }


def bootstrap_ci(y: np.ndarray, p: np.ndarray, thr: float,
                 n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Percentile bootstrap CIs. If either class is absent in a resample the draw is
    skipped (recorded) rather than imputed, so no metric is fabricated."""
    rng = np.random.default_rng(seed)
    n = len(y)
    keys = ["roc_auc", "average_precision", "precision", "recall", "f1", "specificity"]
    samples = {k: [] for k in keys}
    skipped = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            skipped += 1
            continue
        m = point_metrics(yb, p[idx], thr)
        for k in keys:
            samples[k].append(m[k])
    out = {}
    for k in keys:
        arr = np.asarray(samples[k], dtype=float)
        arr = arr[np.isfinite(arr)]
        out[k] = {
            "point": None,  # filled by caller
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
            "bootstrap_std": float(np.std(arr, ddof=1)),
        }
    out["_n_valid_resamples"] = int(len(samples["roc_auc"]))
    out["_n_skipped_resamples"] = int(skipped)
    return out


def paired_bootstrap(y: np.ndarray, pa: np.ndarray, pb: np.ndarray,
                     n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Paired bootstrap on the SAME resampled indices for AP and ROC-AUC differences."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d_ap = []
    d_auc = []
    skipped = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            skipped += 1
            continue
        ap_a = average_precision_score(yb, pa[idx])
        ap_b = average_precision_score(yb, pb[idx])
        auc_a = roc_auc_score(yb, pa[idx])
        auc_b = roc_auc_score(yb, pb[idx])
        d_ap.append(ap_a - ap_b)
        d_auc.append(auc_a - auc_b)
    d_ap = np.asarray(d_ap)
    d_auc = np.asarray(d_auc)

    def summarize(d):
        lo, hi = np.percentile(d, [2.5, 97.5])
        # two-sided bootstrap p-value: proportion of resamples on the opposite side of 0
        p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
        return {
            "mean_difference": float(d.mean()),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "bootstrap_p_two_sided": float(min(1.0, p)),
        }

    return {
        "delta_average_precision": summarize(d_ap),
        "delta_roc_auc": summarize(d_auc),
        "n_valid_resamples": int(len(d_ap)),
        "n_skipped_resamples": int(skipped),
    }


def calibration_diagnostics(y: np.ndarray, p: np.ndarray, n_bins: int = N_CAL_BINS):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    ece = 0.0
    mce = 0.0
    for b in range(n_bins):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            rows.append({
                "bin": b,
                "bin_low": float(edges[b]),
                "bin_high": float(edges[b + 1]),
                "count": 0,
                "mean_predicted": None,
                "fraction_positive": None,
                "abs_gap": None,
            })
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        gap = abs(acc - conf)
        ece += (count / len(y)) * gap
        mce = max(mce, gap)
        rows.append({
            "bin": b,
            "bin_low": float(edges[b]),
            "bin_high": float(edges[b + 1]),
            "count": count,
            "mean_predicted": conf,
            "fraction_positive": acc,
            "abs_gap": gap,
        })
    return {
        "brier_score": float(brier_score_loss(y, p)),
        "expected_calibration_error": float(ece),
        "maximum_calibration_error": float(mce),
        "n_bins": n_bins,
    }, rows


def precision_at_recall(y: np.ndarray, p: np.ndarray, recalls) -> dict:
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    total_pos = int(ys.sum())
    rec = tp / total_pos
    prec = tp / np.maximum(tp + fp, 1)
    out = {}
    for r in recalls:
        idx = int(np.searchsorted(rec, r, side="left"))
        if idx >= len(rec):
            out[str(r)] = {"precision": None, "achievable": False}
        else:
            out[str(r)] = {"precision": float(prec[idx]), "achievable": True}
    return out


def load_predictions(config: str) -> pd.DataFrame:
    path = PREDICTIONS / f"{config}_test_predictions.csv"
    df = pd.read_csv(path)
    df = df.sort_values("txId").reset_index(drop=True)
    return df


def load_feature_matrix(feature_columns) -> pd.DataFrame:
    df = pd.read_parquet(DATA / "test_labeled.parquet")
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise RuntimeError(f"missing feature columns: {missing[:5]} ...")
    return df[list(feature_columns)].copy()


def main() -> int:
    t_start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    preds = {cfg: load_predictions(cfg) for cfg, _, _, _ in CONFIGS}

    # reference ordering: identical txId order across configs is asserted
    ref_ids = preds[LEADER]["txId"].to_numpy()
    for cfg, df in preds.items():
        if not np.array_equal(df["txId"].to_numpy(), ref_ids):
            raise RuntimeError(f"txId order mismatch for {cfg}")

    y = preds[LEADER]["y_true"].to_numpy(dtype=int)

    ci_rows = []
    cal_rows = []
    reliability_rows = []
    par_rows = []
    ci_summary = {}
    cal_summary = {}
    par_summary = {}

    for cfg, group, model, nfeat in CONFIGS:
        df = preds[cfg]
        p = df["positive_probability"].to_numpy(dtype=float)
        thr = float(df["validation_threshold"].iloc[0])
        pm = point_metrics(y, p, thr)

        ci = bootstrap_ci(y, p, thr)
        for k in ["roc_auc", "average_precision", "precision", "recall", "f1", "specificity"]:
            ci[k]["point"] = pm[k]
            ci_rows.append({
                "config": cfg,
                "metric": k,
                "point": pm[k],
                "ci95_low": ci[k]["ci95_low"],
                "ci95_high": ci[k]["ci95_high"],
                "bootstrap_std": ci[k]["bootstrap_std"],
            })
        ci_summary[cfg] = {
            "feature_group": group,
            "model": model,
            "feature_count": nfeat,
            "threshold": thr,
            "metrics": {k: ci[k] for k in ci if not k.startswith("_")},
            "n_valid_resamples": ci["_n_valid_resamples"],
            "n_skipped_resamples": ci["_n_skipped_resamples"],
        }

        cal, rel = calibration_diagnostics(y, p)
        cal["config"] = cfg
        cal_summary[cfg] = {**cal}
        cal_rows.append(cal)
        for r in rel:
            reliability_rows.append({"config": cfg, **r})

        par = precision_at_recall(y, p, RECALL_POINTS)
        par_summary[cfg] = par
        for r in RECALL_POINTS:
            par_rows.append({
                "config": cfg,
                "recall_target": r,
                "precision": par[str(r)]["precision"],
                "achievable": par[str(r)]["achievable"],
            })

    # ---- pairwise comparisons against the leader ------------------------------------
    p_leader = preds[LEADER]["positive_probability"].to_numpy(dtype=float)
    paired_rows = []
    paired_summary = {}
    for cfg, _, _, _ in CONFIGS:
        if cfg == LEADER:
            continue
        p_other = preds[cfg]["positive_probability"].to_numpy(dtype=float)
        auc_a, auc_b, z, pval = delong_roc_test(y, p_leader, p_other)
        pb = paired_bootstrap(y, p_leader, p_other)
        paired_summary[f"{LEADER}_vs_{cfg}"] = {
            "auc_leader": auc_a,
            "auc_comparator": auc_b,
            "delong_z": z,
            "delong_p_two_sided": pval,
            **pb,
        }
        paired_rows.append({
            "comparison": f"{LEADER}_vs_{cfg}",
            "auc_leader": auc_a,
            "auc_comparator": auc_b,
            "auc_difference": auc_a - auc_b,
            "delong_z": z,
            "delong_p_two_sided": pval,
            "delta_ap_mean": pb["delta_average_precision"]["mean_difference"],
            "delta_ap_ci95_low": pb["delta_average_precision"]["ci95_low"],
            "delta_ap_ci95_high": pb["delta_average_precision"]["ci95_high"],
            "delta_ap_bootstrap_p": pb["delta_average_precision"]["bootstrap_p_two_sided"],
            "delta_auc_ci95_low": pb["delta_roc_auc"]["ci95_low"],
            "delta_auc_ci95_high": pb["delta_roc_auc"]["ci95_high"],
            "delta_auc_bootstrap_p": pb["delta_roc_auc"]["bootstrap_p_two_sided"],
        })

    # ---- computational overhead (measured) ------------------------------------------
    machine = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scikit_learn_version": __import__("sklearn").__version__,
        "joblib_version": joblib.__version__,
    }

    overhead_rows = []
    overhead_summary = {}
    for cfg, group, model, nfeat in CONFIGS:
        model_path = MODELS / f"{cfg}.joblib"
        bundle = joblib.load(model_path)
        estate = bundle["estimator"]
        feature_columns = bundle["feature_columns"]
        X = load_feature_matrix(feature_columns)
        Xv = X.to_numpy(dtype=float)
        size_mb = model_path.stat().st_size / (1024 * 1024)

        # warm-up
        estate.predict_proba(Xv[:100])
        # batch timing (median of 5)
        batch_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            estate.predict_proba(Xv)
            batch_times.append(time.perf_counter() - t0)
        batch_s = float(statistics.median(batch_times))
        # single-transaction timing (median of 200)
        single_times = []
        one = Xv[:1]
        for _ in range(200):
            t0 = time.perf_counter()
            estate.predict_proba(one)
            single_times.append(time.perf_counter() - t0)
        single_s = float(statistics.median(single_times))

        rec = {
            "config": cfg,
            "feature_group": group,
            "model": model,
            "feature_count": nfeat,
            "model_size_mb": round(size_mb, 4),
            "test_rows": int(len(Xv)),
            "batch_inference_seconds": round(batch_s, 4),
            "throughput_tx_per_second": round(len(Xv) / batch_s, 1),
            "per_transaction_latency_ms_batch": round(batch_s / len(Xv) * 1000.0, 6),
            "per_transaction_latency_ms_single": round(single_s * 1000.0, 4),
        }
        overhead_rows.append(rec)
        overhead_summary[cfg] = rec

    # ---- write outputs ---------------------------------------------------------------
    pd.DataFrame(ci_rows).to_csv(OUT_CI_CSV, index=False)
    pd.DataFrame(paired_rows).to_csv(OUT_PAIRED_CSV, index=False)
    pd.DataFrame(cal_rows).to_csv(OUT_CAL_CSV, index=False)
    pd.DataFrame(reliability_rows).to_csv(OUT_RELIABILITY_CSV, index=False)
    pd.DataFrame(par_rows).to_csv(OUT_PAR_CSV, index=False)
    pd.DataFrame(overhead_rows).to_csv(OUT_COST_CSV, index=False)

    artifacts = {
        "test_predictions": {c: sha256(PREDICTIONS / f"{c}_test_predictions.csv")
                             for c, _, _, _ in CONFIGS},
        "models": {c: sha256(MODELS / f"{c}.joblib") for c, _, _, _ in CONFIGS},
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "analysis_policy": {
            "training_performed": False,
            "threshold_tuning_performed": False,
            "model_selection_performed": False,
            "inference_latency_measured": True,
        },
        "n_bootstrap_resamples": N_BOOTSTRAP,
        "random_seed": SEED,
        "leader_selected_by_validation": LEADER,
        "test_rows": int(len(y)),
        "test_illicit": int(y.sum()),
        "test_licit": int((y == 0).sum()),
        "machine": machine,
        "confidence_intervals": ci_summary,
        "calibration": cal_summary,
        "precision_at_recall": par_summary,
        "pairwise_auc_tests": paired_summary,
        "computational_overhead": overhead_summary,
        "artifact_hashes": artifacts,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    write_report(payload)
    print(json.dumps({
        "status": "ok",
        "elapsed_seconds": payload["elapsed_seconds"],
        "outputs": [str(p) for p in [
            OUT_JSON, OUT_CI_CSV, OUT_PAIRED_CSV, OUT_CAL_CSV,
            OUT_RELIABILITY_CSV, OUT_PAR_CSV, OUT_COST_CSV, OUT_REPORT,
        ]],
    }, indent=2))
    return 0


def json_safe(obj):
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def write_report(payload: dict) -> None:
    ci = payload["confidence_intervals"]
    cal = payload["calibration"]
    par = payload["precision_at_recall"]
    pw = payload["pairwise_auc_tests"]
    ov = payload["computational_overhead"]
    m = payload["machine"]

    def fmt(x, nd=4):
        return "n/a" if x is None else f"{x:.{nd}f}"

    lines = []
    lines.append("# Statistical Robustness and Computational-Overhead Analysis\n")
    lines.append(f"Generated: {payload['generated_at_utc']}\n")
    lines.append("## 1. Scope and provenance\n")
    lines.append(
        "This analysis re-uses the frozen test-set probability vectors produced in the "
        "baseline and feature-ablation experiments and the persisted fitted estimators. "
        "No model was retrained, no threshold was re-tuned and no model selection was "
        "repeated. Only the fitted estimators were invoked, and only to measure inference "
        "latency. All reported statistics are therefore reproducible from the hashed "
        "artifacts listed at the end of this report.\n")
    lines.append(
        f"Test partition: {payload['test_rows']} labelled transactions "
        f"({payload['test_illicit']} illicit / {payload['test_licit']} licit), time steps "
        "42-49. Leader selected on validation only: "
        f"`{payload['leader_selected_by_validation']}`.\n")
    lines.append(f"Bootstrap resamples: {payload['n_bootstrap_resamples']} "
                 f"(seed {payload['random_seed']}), percentile method.\n")

    lines.append("## 2. Bootstrap 95% confidence intervals\n")
    lines.append("| Configuration | ROC-AUC (95% CI) | PR-AUC (95% CI) | Recall (95% CI) | Precision (95% CI) | F1 (95% CI) |")
    lines.append("|---|---|---|---|---|---|")
    for cfg, _, _, _ in CONFIGS:
        d = ci[cfg]["metrics"]
        lines.append(
            f"| {cfg} | {fmt(d['roc_auc']['point'])} "
            f"({fmt(d['roc_auc']['ci95_low'])}, {fmt(d['roc_auc']['ci95_high'])}) "
            f"| {fmt(d['average_precision']['point'])} "
            f"({fmt(d['average_precision']['ci95_low'])}, {fmt(d['average_precision']['ci95_high'])}) "
            f"| {fmt(d['recall']['point'])} "
            f"({fmt(d['recall']['ci95_low'])}, {fmt(d['recall']['ci95_high'])}) "
            f"| {fmt(d['precision']['point'])} "
            f"({fmt(d['precision']['ci95_low'])}, {fmt(d['precision']['ci95_high'])}) "
            f"| {fmt(d['f1']['point'])} "
            f"({fmt(d['f1']['ci95_low'])}, {fmt(d['f1']['ci95_high'])}) |")
    lines.append("")
    lines.append(
        "Wide operating-point intervals are expected: the illicit class contains only "
        f"{payload['test_illicit']} positives, so a few hundred reclassifications move "
        "precision and F1 substantially.\n")

    lines.append("## 3. Pairwise ROC-AUC tests against the validation-selected leader\n")
    lines.append("| Comparison | Delta AP (95% CI) | Delta ROC-AUC (95% CI) | DeLong z | DeLong p |")
    lines.append("|---|---|---|---|---|")
    for key, v in pw.items():
        dap = v["delta_average_precision"]
        dauc = v["delta_roc_auc"]
        lines.append(
            f"| {key} | {fmt(dap['mean_difference'])} "
            f"({fmt(dap['ci95_low'])}, {fmt(dap['ci95_high'])}) "
            f"| {fmt(dauc['mean_difference'])} "
            f"({fmt(dauc['ci95_low'])}, {fmt(dauc['ci95_high'])}) "
            f"| {fmt(v['delong_z'], 3)} | {fmt(v['delong_p_two_sided'], 4)} |")
    lines.append("")

    lines.append("## 4. Probability calibration\n")
    lines.append("| Configuration | Brier score | ECE | MCE |")
    lines.append("|---|---|---|---|")
    for cfg, _, _, _ in CONFIGS:
        c = cal[cfg]
        lines.append(f"| {cfg} | {fmt(c['brier_score'])} | "
                     f"{fmt(c['expected_calibration_error'])} | "
                     f"{fmt(c['maximum_calibration_error'])} |")
    lines.append("")

    lines.append("## 5. Precision at fixed recall (ranking operating points)\n")
    lines.append("| Configuration | P@R=0.30 | P@R=0.50 | P@R=0.70 | P@R=0.90 |")
    lines.append("|---|---|---|---|---|")
    for cfg, _, _, _ in CONFIGS:
        vals = []
        for r in RECALL_POINTS:
            e = par[cfg][str(r)]
            vals.append("n/a" if not e["achievable"] or e["precision"] is None
                        else fmt(e["precision"]))
        lines.append(f"| {cfg} | " + " | ".join(vals) + " |")
    lines.append("")

    lines.append("## 6. Measured inference latency and model size\n")
    lines.append("| Configuration | Model size (MB) | Batch (s) | Throughput (tx/s) | Latency batch (ms/tx) | Latency single (ms) |")
    lines.append("|---|---|---|---|---|---|")
    for cfg, _, _, _ in CONFIGS:
        o = ov[cfg]
        lines.append(f"| {cfg} | {o['model_size_mb']} | {o['batch_inference_seconds']} "
                     f"| {o['throughput_tx_per_second']} "
                     f"| {o['per_transaction_latency_ms_batch']} "
                     f"| {o['per_transaction_latency_ms_single']} |")
    lines.append("")
    lines.append("## 7. Measurement host\n")
    lines.append(f"- Platform: {m['platform']}")
    lines.append(f"- Processor: {m['processor']}")
    lines.append(f"- Logical CPUs: {m['cpu_count_logical']}")
    lines.append(f"- Python {m['python_version']}, NumPy {m['numpy_version']}, "
                 f"scikit-learn {m['scikit_learn_version']}, joblib {m['joblib_version']}")
    lines.append("")
    lines.append("## 8. Artifact hashes\n")
    for group, hashes in payload["artifact_hashes"].items():
        lines.append(f"### {group}")
        for name, h in hashes.items():
            lines.append(f"- `{name}`: `{h}`")
        lines.append("")
    lines.append("## 9. Interpretation limits\n")
    lines.append(
        "- The confidence intervals describe sampling variability over the frozen test "
        "transaction set only; they are not estimates of performance on future, unseen "
        "transaction streams.\n"
        "- The DeLong and paired-bootstrap tests compare two fixed fitted models on the "
        "same test rows; they do not account for variability introduced by model fitting.\n"
        "- Latency figures are wall-clock measurements from a single host and include "
        "Python and joblib overhead; they are upper bounds on the algorithmic cost of a "
        "single forward pass and are not end-to-end system latencies.\n"
        "- Precision-at-recall values are interpolation-free step values read from the "
        "empirical ranking, so coincident ties can shift them by one rank.\n")

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

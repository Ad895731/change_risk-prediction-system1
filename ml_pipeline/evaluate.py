"""Day 3+: Reusable evaluation metrics for imbalanced ApacheJIT risk models."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
)

HIGH_RISK_THRESHOLD = 0.45
MEDIUM_RISK_THRESHOLD = 0.20


def assign_risk_tier(prob: float) -> str:
    """Map calibrated failure probability to ITIL governance risk tier."""
    if prob >= HIGH_RISK_THRESHOLD:
        return "High"
    if prob >= MEDIUM_RISK_THRESHOLD:
        return "Medium"
    return "Low"


def recall_at_precision(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_precision: float = 0.80,
    min_predicted_positives: int = 10,
) -> dict[str, float | int | None]:
    """Return max recall achievable while maintaining precision >= min_precision.

    Excludes sklearn's synthetic trailing (precision=1.0, recall=0.0) endpoint and
    requires at least `min_predicted_positives` flagged samples to avoid single-point noise.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns len(thresholds) + 1 entries; last is (1.0, 0.0)
    prec = precisions[:-1]
    rec = recalls[:-1]

    # Count predicted positives at each threshold cleanly
    valid_indices: list[int] = []
    for idx, thresh in enumerate(thresholds):
        if prec[idx] >= min_precision and int((y_prob >= thresh).sum()) >= min_predicted_positives:
            valid_indices.append(idx)

    if not valid_indices:
        return {
            "target_precision": min_precision,
            "recall": 0.0,
            "achieved_precision": None,
            "threshold": None,
            "flagged_count": 0,
        }

    best_idx = max(valid_indices, key=lambda i: rec[i])
    best_thresh = float(thresholds[best_idx])
    return {
        "target_precision": min_precision,
        "recall": float(rec[best_idx]),
        "achieved_precision": float(prec[best_idx]),
        "threshold": best_thresh,
        "flagged_count": int((y_prob >= best_thresh).sum()),
    }


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = HIGH_RISK_THRESHOLD,
) -> dict[str, Any]:
    """Compute confusion matrix and thresholded classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "flagged_rate": float(y_pred.mean()),
    }


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    decision_threshold: float = HIGH_RISK_THRESHOLD,
) -> dict[str, Any]:
    """Compute full ranking, calibration, and thresholded metrics for binary risk."""
    baseline_rate = float(np.mean(y_true))
    pr_auc = float(average_precision_score(y_true, y_prob))
    lift = float(pr_auc / baseline_rate) if baseline_rate > 0 else 0.0

    return {
        "n_samples": int(len(y_true)),
        "positive_count": int(np.sum(y_true)),
        "positive_rate_baseline": baseline_rate,
        "pr_auc": pr_auc,
        "pr_auc_lift": lift,
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "recall_at_80_precision": recall_at_precision(y_true, y_prob, min_precision=0.80),
        "recall_at_50_precision": recall_at_precision(y_true, y_prob, min_precision=0.50),
        "threshold_high_risk": evaluate_at_threshold(y_true, y_prob, threshold=decision_threshold),
        "threshold_0_50": evaluate_at_threshold(y_true, y_prob, threshold=0.50),
    }


def print_evaluation_report(model_name: str, metrics: dict[str, Any]) -> None:
    """Pretty-print an interview-ready evaluation summary."""
    print(f"\n================ {model_name} EVALUATION ================")
    print(
        f"Samples: {metrics['n_samples']:,} | Positives: {metrics['positive_count']:,} "
        f"| Baseline (Pos Rate): {metrics['positive_rate_baseline']:.4f}"
    )
    print(
        f"PR-AUC: {metrics['pr_auc']:.4f} "
        f"({metrics['pr_auc_lift']:.2f}x lift over {metrics['positive_rate_baseline']:.4f} baseline)"
    )
    print(f"Log Loss: {metrics['log_loss']:.4f} | Brier Score: {metrics['brier_score']:.4f}")

    for key, label in [
        ("recall_at_80_precision", "Recall @ 80% Precision"),
        ("recall_at_50_precision", "Recall @ 50% Precision"),
    ]:
        r = metrics[key]
        if r["threshold"] is None:
            print(f"{label}: 0.0000 (not reached with >=10 flagged commits)")
        else:
            print(
                f"{label}: {r['recall']:.4f} "
                f"(precision={r['achieved_precision']:.4f}, thresh={r['threshold']:.3f}, "
                f"flagged={r['flagged_count']:,})"
            )

    for key, label in [
        ("threshold_high_risk", f"High-Risk Threshold (>= {metrics['threshold_high_risk']['threshold']:.2f})"),
        ("threshold_0_50", "Default Threshold (>= 0.50)"),
    ]:
        cm = metrics[key]
        print(
            f"{label}: Precision={cm['precision']:.4f}, Recall={cm['recall']:.4f}, "
            f"F1={cm['f1']:.4f}, Flagged={cm['flagged_rate'] * 100:.1f}% "
            f"| CM [TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}]"
        )

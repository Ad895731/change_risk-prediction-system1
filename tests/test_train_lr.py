"""Unit tests for Logistic Regression baseline and evaluation helpers."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from ml_pipeline.evaluate import assign_risk_tier, compute_binary_metrics, recall_at_precision
from ml_pipeline.features import ALL_KAMEI_FEATURES
from ml_pipeline.train import train_and_evaluate_lr


def _make_synthetic_split(n_rows: int = 80, seed: int = 7) -> pd.DataFrame:
    """Create tiny synthetic commits for fast unit tests (never for reported ML metrics)."""
    rng = np.random.default_rng(seed)
    la = rng.integers(1, 500, size=n_rows)
    ent = rng.uniform(0.0, 3.0, size=n_rows)
    # Weak monotonic synthetic signal so LR converges cleanly in tests
    buggy = (la + ent * 80 + rng.normal(0, 40, size=n_rows)) > 260
    return pd.DataFrame(
        {
            "commit_id": [f"sha_{seed}_{i}" for i in range(n_rows)],
            "project": ["apache/kafka"] * n_rows,
            "buggy": buggy,
            "year": [2015] * n_rows,
            "author_date": [1450000000 + i * 100 for i in range(n_rows)],
            "fix": rng.integers(0, 2, size=n_rows).astype(bool),
            "la": la,
            "ld": rng.integers(0, 120, size=n_rows),
            "ns": rng.integers(1, 4, size=n_rows),
            "nd": rng.integers(1, 8, size=n_rows),
            "nf": rng.integers(1, 15, size=n_rows),
            "ent": ent,
            "ndev": rng.uniform(1.0, 6.0, size=n_rows),
            "age": rng.uniform(0.1, 90.0, size=n_rows),
            "nuc": rng.uniform(1.0, 40.0, size=n_rows),
            "aexp": rng.integers(1, 500, size=n_rows),
            "arexp": rng.uniform(1.0, 250.0, size=n_rows),
            "asexp": rng.uniform(0.0, 150.0, size=n_rows),
        }
    )


def test_assign_risk_tier_boundaries() -> None:
    assert assign_risk_tier(0.00) == "Low"
    assert assign_risk_tier(0.199) == "Low"
    assert assign_risk_tier(0.20) == "Medium"
    assert assign_risk_tier(0.449) == "Medium"
    assert assign_risk_tier(0.45) == "High"
    assert assign_risk_tier(0.95) == "High"


def test_recall_at_precision_handles_unreachable_precision() -> None:
    y_true = np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    y_prob = np.linspace(0.1, 0.9, len(y_true))
    res = recall_at_precision(y_true, y_prob, min_precision=0.95, min_predicted_positives=5)
    assert res["recall"] == 0.0
    assert res["threshold"] is None


def test_compute_binary_metrics_lift_calculation() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])  # 0.20 baseline
    y_prob = np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    metrics = compute_binary_metrics(y_true, y_prob)
    assert abs(metrics["positive_rate_baseline"] - 0.20) < 1e-9
    assert abs(metrics["pr_auc"] - 1.0) < 1e-9
    assert abs(metrics["pr_auc_lift"] - 5.0) < 1e-9


def test_train_and_evaluate_lr_roundtrip(tmp_path) -> None:
    train_df = _make_synthetic_split(80, seed=1)
    test_df = _make_synthetic_split(40, seed=2)

    pipeline, summary, odds_df = train_and_evaluate_lr(
        train_df, test_df, artifacts_dir=tmp_path
    )

    assert summary["converged"] is True
    assert len(odds_df) == len(ALL_KAMEI_FEATURES)
    assert set(odds_df["feature"]) == set(ALL_KAMEI_FEATURES)
    assert (tmp_path / "lr_baseline.joblib").is_file()
    assert (tmp_path / "lr_baseline_metrics.json").is_file()

    loaded = joblib.load(tmp_path / "lr_baseline.joblib")
    probs = loaded.predict_proba(test_df[ALL_KAMEI_FEATURES])[:, 1]
    assert ((probs >= 0.0) & (probs <= 1.0)).all()
    assert np.allclose(probs, pipeline.predict_proba(test_df[ALL_KAMEI_FEATURES])[:, 1])

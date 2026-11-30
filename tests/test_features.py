"""Unit tests for ml_pipeline/features.py (synthetic data only for unit tests)."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from ml_pipeline.features import (
    ALL_KAMEI_FEATURES,
    build_preprocessor,
    extract_target,
    prepare_feature_frame,
)


def _make_sample_df(rows: int = 6) -> pd.DataFrame:
    """Create a minimal deterministic DataFrame mimicking ApacheJIT columns."""
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "commit_id": [f"sha_{i}" for i in range(rows)],
            "project": ["apache/kafka"] * rows,
            "buggy": [bool(i % 2) for i in range(rows)],
            "year": [2015] * rows,
            "author_date": [1450000000 + i * 1000 for i in range(rows)],
            "fix": [i % 3 == 0 for i in range(rows)],
            "la": rng.integers(0, 200, size=rows),
            "ld": rng.integers(0, 80, size=rows),
            "ns": rng.integers(1, 4, size=rows),
            "nd": rng.integers(1, 6, size=rows),
            "nf": rng.integers(1, 10, size=rows),
            "ent": rng.uniform(0.0, 2.5, size=rows),
            "ndev": rng.uniform(0.5, 5.0, size=rows),
            "age": rng.uniform(0.0, 60.0, size=rows),
            "nuc": rng.uniform(0.0, 30.0, size=rows),
            "aexp": rng.integers(1, 500, size=rows),
            "arexp": rng.uniform(1.0, 250.0, size=rows),
            "asexp": rng.uniform(0.0, 150.0, size=rows),
        }
    )


def test_prepare_feature_frame_drops_metadata_and_orders_columns() -> None:
    df = _make_sample_df(4)
    # Shuffle columns to confirm deterministic ordering
    shuffled = df[list(reversed(df.columns))]

    clean = prepare_feature_frame(shuffled)
    assert list(clean.columns) == ALL_KAMEI_FEATURES
    assert clean.shape == (4, 13)
    assert "commit_id" not in clean.columns
    assert "buggy" not in clean.columns


def test_prepare_feature_frame_rejects_missing_negative_and_nan() -> None:
    df = _make_sample_df(3)

    with pytest.raises(ValueError, match="Missing required Kamei"):
        prepare_feature_frame(df.drop(columns=["ent"]))

    neg_df = df.copy()
    neg_df.loc[0, "la"] = -5
    with pytest.raises(ValueError, match="Negative values"):
        prepare_feature_frame(neg_df)

    nan_df = df.copy()
    nan_df.loc[1, "age"] = np.nan
    with pytest.raises(ValueError, match="NaN values"):
        prepare_feature_frame(nan_df)


def test_extract_target_handles_bool_and_int() -> None:
    df = pd.DataFrame({"buggy": [True, False, True]})
    y = extract_target(df)
    assert y.tolist() == [1, 0, 1]
    assert y.dtype == np.int64


def test_preprocessor_fit_transform_shapes_names_and_values() -> None:
    train_df = prepare_feature_frame(_make_sample_df(10))
    test_df = prepare_feature_frame(_make_sample_df(4))

    pre = build_preprocessor()
    X_train_t = pre.fit_transform(train_df)
    X_test_t = pre.transform(test_df)

    assert X_train_t.shape == (10, 13)
    assert X_test_t.shape == (4, 13)
    assert np.isfinite(X_train_t).all()
    assert np.isfinite(X_test_t).all()
    assert list(pre.get_feature_names_out()) == ALL_KAMEI_FEATURES
    # Last column ('fix') must remain unscaled binary 0.0 / 1.0
    assert set(np.unique(X_test_t[:, -1])).issubset({0.0, 1.0})


def test_no_test_leakage_during_transform() -> None:
    train_df = prepare_feature_frame(_make_sample_df(12))
    extreme_test = prepare_feature_frame(_make_sample_df(3))
    extreme_test["la"] = [999999.0, 500000.0, 100000.0]

    pre = build_preprocessor()
    pre.fit(train_df)

    skewed_scaler = pre.named_transformers_["skewed"].named_steps["scaler"]
    center_before = skewed_scaler.center_.copy()
    scale_before = skewed_scaler.scale_.copy()

    _ = pre.transform(extreme_test)

    assert np.array_equal(skewed_scaler.center_, center_before)
    assert np.array_equal(skewed_scaler.scale_, scale_before)


def test_preprocessor_joblib_roundtrip(tmp_path) -> None:
    train_df = prepare_feature_frame(_make_sample_df(8))
    test_df = prepare_feature_frame(_make_sample_df(4))

    pre = build_preprocessor()
    pre.fit(train_df)
    expected = pre.transform(test_df)

    artifact_path = tmp_path / "preprocessor.joblib"
    joblib.dump(pre, artifact_path)
    loaded = joblib.load(artifact_path)

    assert np.allclose(loaded.transform(test_df), expected)

"""Day 2: Leak-free Kamei feature validation & ColumnTransformer preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

# 11 heavy-tailed non-negative features (Day 1 EDA skew: 2.18 to 12.16)
SKEWED_NUMERIC_FEATURES: list[str] = [
    "la", "ld",
    "ns", "nd", "nf",
    "ndev", "age", "nuc",
    "aexp", "arexp", "asexp",
]

# Entropy is already logarithmic (-sum p*log2(p); Day 1 EDA skew: 0.84)
ENTROPY_FEATURES: list[str] = ["ent"]

# Binary commit purpose flag (bug-fix commit True/False -> 0/1)
BOOLEAN_FEATURES: list[str] = ["fix"]

NUMERIC_FEATURES: list[str] = SKEWED_NUMERIC_FEATURES + ENTROPY_FEATURES
ALL_KAMEI_FEATURES: list[str] = NUMERIC_FEATURES + BOOLEAN_FEATURES
TARGET_COL: str = "buggy"


def _coerce_binary_series(series: pd.Series, col_name: str) -> pd.Series:
    """Convert bool/int/string boolean values safely to {0, 1} integers."""
    if series.isna().any():
        raise ValueError(f"Column '{col_name}' contains missing values.")

    if pd.api.types.is_bool_dtype(series):
        return series.astype("int64")

    if pd.api.types.is_numeric_dtype(series):
        unique_vals = set(series.unique())
        if not unique_vals.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(f"Binary column '{col_name}' has non-binary values: {unique_vals}")
        return series.astype("int64")

    mapping = {"true": 1, "false": 0, "1": 1, "0": 0}
    normalized = series.astype(str).str.strip().str.lower()
    if not set(normalized.unique()).issubset(mapping):
        raise ValueError(f"Binary column '{col_name}' contains invalid values.")
    return normalized.map(mapping).astype("int64")


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required 13 Kamei columns, enforce dtypes/bounds, and drop metadata.

    Only submission-time Kamei metrics are retained in deterministic order so
    identifiers, timestamps, targets, or post-merge columns can never leak into X.
    """
    missing = sorted(set(ALL_KAMEI_FEATURES) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required Kamei feature columns: {missing}")

    clean = df[ALL_KAMEI_FEATURES].copy()

    for col in NUMERIC_FEATURES:
        clean[col] = pd.to_numeric(clean[col], errors="raise").astype("float64")

    for col in BOOLEAN_FEATURES:
        clean[col] = _coerce_binary_series(clean[col], col).astype("float64")

    nan_cols = [col for col in ALL_KAMEI_FEATURES if clean[col].isna().any()]
    if nan_cols:
        raise ValueError(f"NaN values found in feature columns: {nan_cols}")

    arr = clean.to_numpy(dtype="float64")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite (inf/-inf) values found in feature columns.")

    neg_cols = [col for col in NUMERIC_FEATURES if (clean[col] < 0).any()]
    if neg_cols:
        raise ValueError(f"Negative values are invalid for log1p/Kamei metrics: {neg_cols}")

    return clean


def extract_target(df: pd.DataFrame, target_col: str = TARGET_COL) -> np.ndarray:
    """Extract binary integer target array (0/1) from dataframe."""
    if target_col not in df.columns:
        raise ValueError(f"Missing target column '{target_col}'.")
    return _coerce_binary_series(df[target_col], target_col).to_numpy(dtype=np.int64)


def build_preprocessor() -> ColumnTransformer:
    """Build an unfitted CampusX-style ColumnTransformer for the 13 Kamei features."""
    skewed_pipeline = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", RobustScaler()),
        ]
    )

    entropy_pipeline = Pipeline(
        steps=[
            ("scaler", RobustScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("skewed", skewed_pipeline, SKEWED_NUMERIC_FEATURES),
            ("entropy", entropy_pipeline, ENTROPY_FEATURES),
            ("binary", "passthrough", BOOLEAN_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


if __name__ == "__main__":
    from pathlib import Path

    data_dir = Path(__file__).resolve().parents[1] / "data" / "apachejit"
    train_df = pd.read_csv(data_dir / "apachejit_train.csv")
    test_df = pd.read_csv(data_dir / "apachejit_test_large.csv")

    X_train = prepare_feature_frame(train_df)
    X_test = prepare_feature_frame(test_df)
    y_train = extract_target(train_df)
    y_test = extract_target(test_df)

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    print("X_train transformed shape:", X_train_t.shape, "| y_train pos rate:", y_train.mean().round(4))
    print("X_test  transformed shape:", X_test_t.shape, "| y_test  pos rate:", y_test.mean().round(4))
    print("Feature names out:", list(preprocessor.get_feature_names_out()))
    print("Train post-transform medians:", np.median(X_train_t, axis=0).round(3))

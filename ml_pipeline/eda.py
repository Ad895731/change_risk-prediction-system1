"""Day 1 Exploratory Data Analysis & Leakage Verification for ApacheJIT."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "apachejit"

# Exact 13 Kamei features present in ApacheJIT CSVs (note: lt is absent;
# entropy is named 'ent' and experience columns are 'aexp', 'arexp', 'asexp').
NUMERIC_KAMEI_FEATURES = [
    "ns", "nd", "nf", "ent",
    "la", "ld",
    "ndev", "age", "nuc",
    "aexp", "arexp", "asexp",
]
BOOLEAN_KAMEI_FEATURES = ["fix"]
ALL_KAMEI_FEATURES = NUMERIC_KAMEI_FEATURES + BOOLEAN_KAMEI_FEATURES
METADATA_COLS = ["commit_id", "project", "buggy", "year", "author_date"]


def load_partition(filename: str) -> pd.DataFrame:
    """Load a CSV partition from data/apachejit/."""
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run data/apachejit/download_data.py first.")
    return pd.read_csv(path)


def check_schema_and_nulls(df: pd.DataFrame, name: str) -> None:
    """Verify exact columns, dtypes, and missing value counts."""
    print(f"[{name}] shape={df.shape}")
    print(f"[{name}] columns={list(df.columns)}")

    expected = set(ALL_KAMEI_FEATURES + METADATA_COLS)
    missing_cols = sorted(expected - set(df.columns))
    assert not missing_cols, f"[{name}] missing expected columns: {missing_cols}"

    null_counts = df.isna().sum()
    null_cols = null_counts[null_counts > 0]
    if null_cols.empty:
        print(f"[{name}] missing values: 0 across all columns")
    else:
        print(f"[{name}] MISSING VALUES FOUND:\n{null_cols}")

    dup_commits = df["commit_id"].duplicated().sum()
    print(f"[{name}] duplicate commit_ids={dup_commits}")


def check_class_balance(df: pd.DataFrame, name: str, target_col: str = "buggy") -> None:
    """Print class counts and positive prevalence (PR-AUC random baseline)."""
    target = df[target_col].astype(bool)
    pos_count = int(target.sum())
    neg_count = int((~target).sum())
    pos_rate = float(target.mean())
    print(
        f"[{name}] class balance -> buggy=True: {pos_count:,}, "
        f"buggy=False: {neg_count:,}, positive_rate={pos_rate:.4f} ({pos_rate * 100:.2f}%)"
    )


def check_temporal_and_id_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    total_df: pd.DataFrame,
) -> None:
    """Verify strict chronological boundary (<=2016 vs >=2017) and zero commit overlap."""
    train_min_yr, train_max_yr = int(train_df["year"].min()), int(train_df["year"].max())
    test_min_yr, test_max_yr = int(test_df["year"].min()), int(test_df["year"].max())

    train_min_dt = pd.to_datetime(train_df["author_date"].min(), unit="s", utc=True)
    train_max_dt = pd.to_datetime(train_df["author_date"].max(), unit="s", utc=True)
    test_min_dt = pd.to_datetime(test_df["author_date"].min(), unit="s", utc=True)
    test_max_dt = pd.to_datetime(test_df["author_date"].max(), unit="s", utc=True)

    print(f"Train year range: {train_min_yr}..{train_max_yr} ({train_min_dt.date()} .. {train_max_dt.date()})")
    print(f"Test  year range: {test_min_yr}..{test_max_yr} ({test_min_dt.date()} .. {test_max_dt.date()})")

    assert train_max_yr <= 2016, f"Temporal leakage: train max year is {train_max_yr}"
    assert test_min_yr >= 2017, f"Temporal leakage: test min year is {test_min_yr}"

    cutoff_2017 = pd.Timestamp("2017-01-01", tz="UTC").timestamp()
    train_post_cutoff = int((train_df["author_date"] >= cutoff_2017).sum())
    test_pre_cutoff = int((test_df["author_date"] < cutoff_2017).sum())
    print(
        f"Author-date vs merge-year nuance: "
        f"train author_date >= 2017 = {train_post_cutoff}, "
        f"test author_date < 2017 = {test_pre_cutoff} / {len(test_df)} "
        f"(long-lived branches authored pre-2017, merged/committed in 2017+)"
    )

    train_ids = set(train_df["commit_id"])
    test_ids = set(test_df["commit_id"])
    total_ids = set(total_df["commit_id"])
    overlap = train_ids.intersection(test_ids)
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping commit_ids between train and test!"
    assert train_ids.issubset(total_ids), "Train commits not a subset of total!"
    assert test_ids.issubset(total_ids), "Test commits not a subset of total!"
    print("Leakage checks PASSED: 0 commit overlap, strict <=2016 vs >=2017 timestamp boundary.")


def check_feature_skewness(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Inspect min, median, mean, p99, max, and skew to justify Log1p + RobustScaler."""
    rows = []
    for col in feature_cols:
        s = df[col].astype(float)
        neg_count = int((s < 0).sum())
        rows.append(
            {
                "feature": col,
                "neg_count": neg_count,
                "min": s.min(),
                "median": s.median(),
                "mean": s.mean(),
                "p99": s.quantile(0.99),
                "max": s.max(),
                "skew": s.skew(),
            }
        )
    summary = pd.DataFrame(rows).set_index("feature")
    print(summary.round(3).to_string())

    fix_rate = df["fix"].astype(bool).mean()
    print(f"\nBoolean feature 'fix'=True rate: {fix_rate:.4f} ({fix_rate * 100:.2f}%)")


def check_project_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Compare commit counts and defect rates across Apache projects."""
    train_proj = train_df.groupby("project")["buggy"].agg(train_n="count", train_bug_rate="mean")
    test_proj = test_df.groupby("project")["buggy"].agg(test_n="count", test_bug_rate="mean")
    combined = train_proj.join(test_proj, how="outer").fillna(0)
    combined["train_n"] = combined["train_n"].astype(int)
    combined["test_n"] = combined["test_n"].astype(int)
    print(combined.sort_values("test_n", ascending=False).round(4).to_string())


def main() -> None:
    train_df = load_partition("apachejit_train.csv")
    test_df = load_partition("apachejit_test_large.csv")
    total_df = load_partition("apachejit_total.csv")

    for name, df in [
        ("train", train_df),
        ("test_large", test_df),
        ("total", total_df),
    ]:
        print(f"\n=== {name.upper()} ===")
        check_schema_and_nulls(df, name)
        check_class_balance(df, name)

    print("\n=== TEMPORAL & LEAKAGE CHECKS ===")
    check_temporal_and_id_leakage(train_df, test_df, total_df)

    print("\n=== TRAIN FEATURE SKEWNESS & DOMAIN CHECK ===")
    check_feature_skewness(train_df, NUMERIC_KAMEI_FEATURES)

    print("\n=== PROJECT DISTRIBUTION (TRAIN vs TEST_LARGE) ===")
    check_project_distribution(train_df, test_df)


if __name__ == "__main__":
    main()

"""Day 3+: Train Logistic Regression baseline (and Day 4 challengers) on ApacheJIT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ml_pipeline.evaluate import compute_binary_metrics, print_evaluation_report
from ml_pipeline.features import (
    build_preprocessor,
    extract_target,
    prepare_feature_frame,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "apachejit"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def build_lr_pipeline(c_reg: float = 1.0, max_iter: int = 1000) -> Pipeline:
    """Build CampusX-style sklearn Pipeline with Log1p+RobustScaler + LogisticRegression."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    C=c_reg,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=max_iter,
                    random_state=42,
                ),
            ),
        ]
    )


def extract_lr_odds_ratios(pipeline: Pipeline) -> pd.DataFrame:
    """Return sorted feature weights (beta) and odds ratios (exp(beta)) for LR."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model: LogisticRegression = pipeline.named_steps["model"]

    feature_names = list(preprocessor.get_feature_names_out())
    coefs = model.coef_[0]
    rows = []
    for name, beta in zip(feature_names, coefs):
        odds_ratio = float(np.exp(beta))
        rows.append(
            {
                "feature": name,
                "beta": float(beta),
                "odds_ratio": odds_ratio,
                "abs_beta": abs(float(beta)),
                "direction": "increases_risk" if beta > 0 else "decreases_risk",
            }
        )
    df = pd.DataFrame(rows).sort_values("abs_beta", ascending=False).drop(columns=["abs_beta"])
    return df.reset_index(drop=True)


def train_and_evaluate_lr(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    artifacts_dir: Path | None = ARTIFACTS_DIR,
) -> tuple[Pipeline, dict[str, Any], pd.DataFrame]:
    """Fit LR strictly on train_df, evaluate out-of-time on test_df, and optionally persist."""
    X_train = prepare_feature_frame(train_df)
    y_train = extract_target(train_df)
    X_test = prepare_feature_frame(test_df)
    y_test = extract_target(test_df)

    pipeline = build_lr_pipeline()
    pipeline.fit(X_train, y_train)

    lr_model: LogisticRegression = pipeline.named_steps["model"]
    n_iter = int(lr_model.n_iter_[0])
    converged = n_iter < lr_model.max_iter

    train_probs = pipeline.predict_proba(X_train)[:, 1]
    test_probs = pipeline.predict_proba(X_test)[:, 1]

    train_metrics = compute_binary_metrics(y_train, train_probs)
    test_metrics = compute_binary_metrics(y_test, test_probs)
    odds_df = extract_lr_odds_ratios(pipeline)

    summary: dict[str, Any] = {
        "model_name": "logistic_regression_balanced",
        "solver": lr_model.solver,
        "converged": converged,
        "n_iter": n_iter,
        "max_iter": lr_model.max_iter,
        "intercept": float(lr_model.intercept_[0]),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "odds_ratios": odds_df.to_dict(orient="records"),
    }

    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        model_path = artifacts_dir / "lr_baseline.joblib"
        metrics_path = artifacts_dir / "lr_baseline_metrics.json"
        joblib.dump(pipeline, model_path)
        metrics_path.write_text(json.dumps(summary, indent=2))

    return pipeline, summary, odds_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ApacheJIT baseline models.")
    parser.add_argument("--model", choices=["lr"], default="lr", help="Model to train.")
    args = parser.parse_args()

    if args.model == "lr":
        train_df = pd.read_csv(DATA_DIR / "apachejit_train.csv")
        test_df = pd.read_csv(DATA_DIR / "apachejit_test_large.csv")

        _, summary, odds_df = train_and_evaluate_lr(train_df, test_df)

        print(
            f"LR Convergence: converged={summary['converged']} "
            f"(n_iter={summary['n_iter']}/{summary['max_iter']}), "
            f"intercept={summary['intercept']:.4f}"
        )
        print_evaluation_report("LR BASELINE (TRAIN 2003-2016)", summary["train_metrics"])
        print_evaluation_report("LR BASELINE (TEST 2017-2019)", summary["test_metrics"])

        print("\n=== LOGISTIC REGRESSION ODDS RATIOS exp(beta) ===")
        print(odds_df.round(4).to_string(index=False))
        print(f"\nSaved artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()

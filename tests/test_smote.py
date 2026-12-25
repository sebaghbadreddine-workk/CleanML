"""
test_smote.py - Targeted Tests for Optional SMOTE / SMOTENC
Covers:
1. SMOTE off: existing sklearn.pipeline.Pipeline behavior unchanged.
2. SMOTE on (imbalanced binary, ratio 0.3): training completes, resampled
   minority/majority ratio ~ 0.3 in training data, validation/test folds unchanged.
3. Regression + SMOTE on: clear validation error.
4. Tiny minority (4 samples): adapts k_neighbors safely with warning, no raw crash.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SkPipeline

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from core.metrics import detect_problem_type
from core.sklearn_pipeline import build_full_ml_pipeline
from core.experiment_engine import run_experiment, evaluate_experiment_on_test


def _make_imbalanced_df(n_maj=180, n_min=20, seed=42):
    rng = np.random.RandomState(seed)
    n = n_maj + n_min
    df = pd.DataFrame({
        "amount": rng.exponential(scale=500.0, size=n),
        "risk": rng.normal(loc=5.0, scale=2.0, size=n),
        "channel": rng.choice(["web", "mobile", "atm"], size=n),
        "is_fraud": np.array([0] * n_maj + [1] * n_min),
    })
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _prep_cfg():
    return {
        "amount": {"imputation": "median", "scaling": "standard", "outliers": "none", "drop": False},
        "risk": {"imputation": "median", "scaling": "standard", "outliers": "none", "drop": False},
        "channel": {"imputation": "mode", "encoding": "onehot", "drop": False},
    }


def test_smote_off_unchanged():
    df = _make_imbalanced_df()
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["is_fraud"])
    p_info = detect_problem_type(train_df, target_col="is_fraud")

    pipe = build_full_ml_pipeline(
        expected_columns=["amount", "risk", "channel"],
        numeric_columns=["amount", "risk"],
        target_col="is_fraud",
        problem_type="classification",
        preprocessing_config=_prep_cfg(),
        algorithm_id="random_forest_classifier",
        smote_enabled=False,
    )
    assert type(pipe) is SkPipeline

    rec, _ = run_experiment(
        project_id="proj_smote_off",
        train_raw_df=train_df,
        test_raw_df=test_df,
        target_col="is_fraud",
        problem_info=p_info,
        preprocessing_config=_prep_cfg(),
        algorithm_id="decision_tree_classifier",
        tuning_config={"method": "none", "cv_folds": 3},
        smote_enabled=False,
    )
    assert rec.smote_enabled is False
    assert rec.smote_summary is None
    assert rec.test_metrics is None
    print("[PASS] test_smote_off_unchanged")


def test_smote_on_ratio_0_3_and_no_leakage():
    df = _make_imbalanced_df(n_maj=180, n_min=20)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["is_fraud"])
    test_counts_before = test_df["is_fraud"].value_counts().to_dict()
    p_info = detect_problem_type(train_df, target_col="is_fraud")

    rec, wrap = run_experiment(
        project_id="proj_smote_on",
        train_raw_df=train_df,
        test_raw_df=test_df,
        target_col="is_fraud",
        problem_info=p_info,
        preprocessing_config=_prep_cfg(),
        algorithm_id="random_forest_classifier",
        hyperparameters={"n_estimators": 30},
        tuning_config={"method": "none", "cv_folds": 3},
        smote_enabled=True,
        smote_ratio=0.3,
    )
    assert rec.smote_enabled is True
    assert rec.smote_ratio == 0.3
    assert rec.smote_summary is not None
    assert rec.smote_summary["sampler_used"] == "SMOTENC"

    before = rec.smote_summary["class_counts_before"]
    after = rec.smote_summary["class_counts_after"]
    assert before["0"] == 144 and before["1"] == 16
    ratio_after = after["1"] / after["0"]
    assert 0.28 <= ratio_after <= 0.32, f"Expected ratio ~0.30, got {ratio_after:.4f} ({after})"

    # Validation / test partition sizes and class counts untouched
    assert rec.test_metrics is None
    assert test_df["is_fraud"].value_counts().to_dict() == test_counts_before
    evaluated = evaluate_experiment_on_test(rec, wrap, test_df)
    assert sum(sum(r) for r in evaluated.test_metrics["confusion_matrix"]["matrix"]) == len(test_df)
    print(f"[PASS] test_smote_on_ratio_0_3_and_no_leakage (before={before}, after={after})")


def test_smote_regression_rejected():
    rng = np.random.RandomState(42)
    df = pd.DataFrame({"x": rng.randn(50), "y": rng.randn(50) * 10.0})
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    p_info = detect_problem_type(train_df, target_col="y")

    try:
        run_experiment(
            project_id="proj_smote_reg",
            train_raw_df=train_df,
            test_raw_df=test_df,
            target_col="y",
            problem_info=p_info,
            preprocessing_config={"x": {"imputation": "median", "scaling": "standard", "drop": False}},
            algorithm_id="linear_regression",
            tuning_config={"method": "none", "cv_folds": 3},
            smote_enabled=True,
            smote_ratio=0.3,
        )
        raise AssertionError("Expected ValueError for SMOTE on regression.")
    except ValueError as exc:
        assert "classification" in str(exc).lower()
    print("[PASS] test_smote_regression_rejected")


def test_smote_tiny_minority_adapts_neighbors():
    # 4 minority samples total in Train -> default k_neighbors=5 must auto-reduce cleanly (no crash)
    df = _make_imbalanced_df(n_maj=100, n_min=5, seed=7)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=7, stratify=df["is_fraud"])
    assert (train_df["is_fraud"] == 1).sum() == 4
    p_info = detect_problem_type(train_df, target_col="is_fraud")

    rec, _ = run_experiment(
        project_id="proj_smote_tiny",
        train_raw_df=train_df,
        test_raw_df=test_df,
        target_col="is_fraud",
        problem_info=p_info,
        preprocessing_config=_prep_cfg(),
        algorithm_id="decision_tree_classifier",
        tuning_config={"method": "none", "cv_folds": 2},
        smote_enabled=True,
        smote_ratio=0.3,
    )
    assert rec.smote_summary is not None
    assert rec.smote_summary["k_neighbors"] <= 3
    assert any("k_neighbors" in w for w in rec.warnings)
    print(f"[PASS] test_smote_tiny_minority_adapts_neighbors (k={rec.smote_summary['k_neighbors']}, after={rec.smote_summary['class_counts_after']})")


if __name__ == "__main__":
    test_smote_off_unchanged()
    test_smote_on_ratio_0_3_and_no_leakage()
    test_smote_regression_rejected()
    test_smote_tiny_minority_adapts_neighbors()
    print("=" * 60)
    print(">>> ALL TARGETED SMOTE TESTS PASSED!")
    print("=" * 60)

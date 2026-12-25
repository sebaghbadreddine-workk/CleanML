"""
test_xgb_f2_depth.py - Targeted Tests for XGBoost, F2 Metric, and Unlimited Depth
Covers:
1. XGBoost trains on an imbalanced binary dataset (SMOTE off and on), CV completes, experiment recorded.
2. F2 metric matches sklearn.metrics.fbeta_score(beta=2) and works as primary CV metric.
3. Unlimited max_depth=None accepted for Random Forest; numeric depth still works.
4. Existing algorithm regression check (Decision Tree).
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from core.metrics import detect_problem_type, compute_classification_metrics, get_sklearn_scorer
from core.experiment_engine import run_experiment, evaluate_experiment_on_test


def _make_imbalanced_df(n_maj=160, n_min=24, seed=42):
    rng = np.random.RandomState(seed)
    n = n_maj + n_min
    signal = rng.randn(n)
    y = np.array([0] * n_maj + [1] * n_min)
    signal[y == 1] += 1.4
    df = pd.DataFrame({
        "amount": rng.exponential(scale=400.0, size=n) + signal * 50.0,
        "risk": signal,
        "channel": rng.choice(["web", "mobile", "atm"], size=n),
        "is_fraud": y,
    })
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _prep_cfg():
    return {
        "amount": {"imputation": "median", "scaling": "standard", "outliers": "none", "drop": False},
        "risk": {"imputation": "median", "scaling": "standard", "outliers": "none", "drop": False},
        "channel": {"imputation": "mode", "encoding": "onehot", "drop": False},
    }


def test_xgboost_smote_off_and_on():
    df = _make_imbalanced_df()
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["is_fraud"])
    p_info = detect_problem_type(train_df, target_col="is_fraud")

    # SMOTE off + custom notebook-like params
    rec_off, wrap_off = run_experiment(
        project_id="proj_xgb_off",
        train_raw_df=train_df,
        test_raw_df=test_df,
        target_col="is_fraud",
        problem_info=p_info,
        preprocessing_config=_prep_cfg(),
        algorithm_id="xgboost_classifier",
        hyperparameters={
            "n_estimators": 80,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "scale_pos_weight": 6.0,
        },
        tuning_config={"method": "none", "cv_folds": 3},
        primary_metric="f2_pos",
        smote_enabled=False,
    )
    assert rec_off.status == "completed"
    assert rec_off.algorithm_id == "xgboost_classifier"
    assert rec_off.primary_metric == "f2_pos"
    assert "f2_pos" in rec_off.cv_metrics
    assert rec_off.smote_enabled is False
    eval_off = evaluate_experiment_on_test(rec_off, wrap_off, test_df)
    assert "f2_pos" in eval_off.test_metrics

    # SMOTE on (ratio 0.3)
    rec_on, _ = run_experiment(
        project_id="proj_xgb_on",
        train_raw_df=train_df,
        test_raw_df=test_df,
        target_col="is_fraud",
        problem_info=p_info,
        preprocessing_config=_prep_cfg(),
        algorithm_id="xgboost_classifier",
        hyperparameters={"n_estimators": 60, "learning_rate": 0.05, "max_depth": 4, "scale_pos_weight": 1.0},
        tuning_config={"method": "none", "cv_folds": 3},
        primary_metric="f2_pos",
        smote_enabled=True,
        smote_ratio=0.3,
    )
    assert rec_on.status == "completed"
    assert rec_on.smote_enabled is True
    assert rec_on.smote_summary is not None
    assert "f2_pos" in rec_on.cv_metrics
    print(f"[PASS] test_xgboost_smote_off_and_on (off f2={rec_off.cv_metrics['f2_pos']['mean']}, on f2={rec_on.cv_metrics['f2_pos']['mean']})")


def test_f2_metric_matches_sklearn_and_binary_only():
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    expected = round(float(fbeta_score(y_true, y_pred, beta=2, pos_label=1, zero_division=0)), 4)
    metrics = compute_classification_metrics(y_true, y_pred, classes=[0, 1], pos_label=1)
    assert metrics["f2_pos"] == expected, f"Expected {expected}, got {metrics['f2_pos']}"

    # Multiclass rejected cleanly
    try:
        get_sklearn_scorer("f2_pos", "classification", pos_label=1, is_binary=False)
        raise AssertionError("Expected ValueError for multiclass f2_pos")
    except ValueError as exc:
        assert "binary" in str(exc).lower()
    print(f"[PASS] test_f2_metric_matches_sklearn_and_binary_only (f2_pos={expected})")


def test_random_forest_unlimited_and_numeric_depth():
    df = _make_imbalanced_df()
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["is_fraud"])
    p_info = detect_problem_type(train_df, target_col="is_fraud")

    rec_none, _ = run_experiment(
        project_id="proj_rf_none",
        train_raw_df=train_df,
        test_raw_df=test_df,
        target_col="is_fraud",
        problem_info=p_info,
        preprocessing_config=_prep_cfg(),
        algorithm_id="random_forest_classifier",
        hyperparameters={"n_estimators": 30, "max_depth": None},
        tuning_config={"method": "none", "cv_folds": 3},
    )
    assert rec_none.status == "completed" and rec_none.hyperparameters["max_depth"] is None

    rec_num, _ = run_experiment(
        project_id="proj_rf_num",
        train_raw_df=train_df,
        test_raw_df=test_df,
        target_col="is_fraud",
        problem_info=p_info,
        preprocessing_config=_prep_cfg(),
        algorithm_id="random_forest_classifier",
        hyperparameters={"n_estimators": 30, "max_depth": 8},
        tuning_config={"method": "none", "cv_folds": 3},
    )
    assert rec_num.status == "completed" and rec_num.hyperparameters["max_depth"] == 8
    print("[PASS] test_random_forest_unlimited_and_numeric_depth")


def test_existing_decision_tree_regression_check():
    df = _make_imbalanced_df()
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["is_fraud"])
    p_info = detect_problem_type(train_df, target_col="is_fraud")

    rec, _ = run_experiment(
        project_id="proj_dt_regcheck",
        train_raw_df=train_df,
        test_raw_df=test_df,
        target_col="is_fraud",
        problem_info=p_info,
        preprocessing_config=_prep_cfg(),
        algorithm_id="decision_tree_classifier",
        tuning_config={"method": "none", "cv_folds": 3},
    )
    assert rec.status == "completed" and rec.tree_summary is not None
    print("[PASS] test_existing_decision_tree_regression_check")


if __name__ == "__main__":
    test_f2_metric_matches_sklearn_and_binary_only()
    test_xgboost_smote_off_and_on()
    test_random_forest_unlimited_and_numeric_depth()
    test_existing_decision_tree_regression_check()
    print("=" * 60)
    print(">>> ALL XGBOOST + F2 + UNLIMITED DEPTH TESTS PASSED!")
    print("=" * 60)

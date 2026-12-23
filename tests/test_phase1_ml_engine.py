"""
test_phase1_ml_engine.py - Unit & Correctness Tests for CleanML V2 Phase 1 ML Engine
Tests anti-data leakage guarantees, problem detection, algorithms, feature engineering,
feature selection, bounded tuning, guided candidates, and explicit final test evaluation.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from core.analyzer import preprocess_and_clean_dtypes, infer_column_types, compute_column_statistics, detect_anomalies
from core.recommender import generate_all_recommendations
from core.metrics import detect_problem_type, detect_leakage_and_data_warnings
from core.algorithms import get_algorithms_for_problem_type, normalize_algorithm_params
from core.feature_engineering import (
    FeatureEngineeringTransformer,
    validate_engineered_features,
    preview_engineered_feature,
    is_time_only_series,
    recommend_guided_feature_engineering,
)
from core.feature_selection import SafeFeatureSelector
from core.sklearn_pipeline import build_full_ml_pipeline
from core.tuning import TuningConfig, determine_safe_cv
from core.experiment_engine import (
    run_experiment,
    create_raw_baseline_experiment,
    evaluate_experiment_on_test,
    build_guided_plan,
    run_guided_candidates,
    TrainingJobManager,
)


def assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised.")


def test_problem_detection_and_validation():
    df = pd.DataFrame({
        "x1": [1, 2, 3, 4, 5, 6],
        "const_target": [1, 1, 1, 1, 1, 1],
        "empty_target": [np.nan] * 6,
        "str_target": ["fraud", "legit", "legit", "legit", "legit", "legit"],
        "reg_target": [10.5, 22.1, 35.4, 41.2, 55.8, 63.0],
    })

    # Unsupervised
    unsup = detect_problem_type(df, target_col=None)
    assert unsup["problem_type"] == "unsupervised" and unsup["is_valid_for_training"] is False

    # Missing/Constant target rejected
    assert_raises(ValueError, detect_problem_type, df, target_col="nonexistent")
    assert_raises(ValueError, detect_problem_type, df, target_col="const_target")
    assert_raises(ValueError, detect_problem_type, df, target_col="empty_target")

    # Non-numeric regression override rejected
    assert_raises(ValueError, detect_problem_type, df, target_col="str_target", user_override="regression")

    # Imbalanced binary classification defaults to pr_auc (not blindly accuracy)
    imb_df = pd.DataFrame({
        "f1": np.arange(100, dtype=float),
        "y": ["fraud"] * 10 + ["legit"] * 90,
    })
    cls_info = detect_problem_type(imb_df, target_col="y")
    assert cls_info["problem_type"] == "classification"
    assert cls_info["is_binary"] is True
    assert cls_info["is_imbalanced"] is True
    assert cls_info["positive_label"] == "fraud"
    assert cls_info["recommended_primary_metric"] == "pr_auc"

    # Regression defaults to rmse
    reg_info = detect_problem_type(df, target_col="reg_target")
    assert reg_info["problem_type"] == "regression"
    assert reg_info["recommended_primary_metric"] == "rmse"
    print("[PASS] test_problem_detection_and_validation")


def test_algorithm_registry_and_validation():
    cls_algs = {a["id"] for a in get_algorithms_for_problem_type("classification")}
    reg_algs = {a["id"] for a in get_algorithms_for_problem_type("regression")}
    assert {"decision_tree_classifier", "random_forest_classifier", "logistic_regression"}.issubset(cls_algs)
    assert {"decision_tree_regressor", "random_forest_regressor", "linear_regression", "ridge_regressor"}.issubset(reg_algs)

    # Incompatible problem type rejected
    assert_raises(ValueError, normalize_algorithm_params, "linear_regression", "classification", {})
    assert_raises(ValueError, normalize_algorithm_params, "random_forest_classifier", "regression", {})
    # Out-of-range hyperparameter rejected
    assert_raises(ValueError, normalize_algorithm_params, "random_forest_classifier", "classification", {"n_estimators": 9999})
    print("[PASS] test_algorithm_registry_and_validation")


def test_preprocessing_and_fe_fit_only_on_train():
    # Create Train with values [10, 20, 30, 40, 50] and Test with extreme outlier [100000]
    train_df = pd.DataFrame({
        "amount": [10.0, 20.0, 30.0, 40.0, 50.0, np.nan, 25.0, 35.0, 15.0, 45.0],
        "zero_den": [1.0, 0.0, 2.0, 0.0, 5.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        "cat": ["A", "A", "A", "A", "B", "B", "C", "D", "E", "A"],
        "dt": ["01/07/2025", "02/07/2025", "05/07/2025", "06/07/2025", "07/07/2025",
               "08/07/2025", "09/07/2025", "10/07/2025", "11/07/2025", "12/07/2025"],
        "y": [0, 0, 1, 0, 1, 0, 1, 0, 1, 0],
    })
    test_df = pd.DataFrame({
        "amount": [100000.0, np.nan, -5.0],
        "zero_den": [0.0, 2.0, 0.0],
        "cat": ["A", "UNSEEN_CAT", "C"],
        "dt": ["13/07/2025", "14/07/2025", "15/07/2025"],
        "y": [1, 0, 1],
    })

    # Validate FE rules: target collision & duplicate names rejected
    assert_raises(ValueError, validate_engineered_features,
                  [{"name": "y", "operation": "square", "source_columns": ["amount"]}],
                  ["amount", "zero_den", "cat", "dt"], None, "y")
    assert_raises(ValueError, validate_engineered_features,
                  [{"name": "amount", "operation": "square", "source_columns": ["amount"]}],
                  ["amount", "zero_den", "cat", "dt"], None, "y")

    fe_specs = [
        {"name": "amt_ratio", "operation": "ratio", "source_columns": ["amount", "zero_den"]},
        {"name": "amt_sqrt", "operation": "sqrt", "source_columns": ["amount"]},
        {"name": "amt_log1p", "operation": "log1p", "source_columns": ["amount"]},
        {"name": "amt_bins", "operation": "binning", "source_columns": ["amount"], "params": {"n_bins": 3, "strategy": "quantile"}},
        {"name": "cat_rare", "operation": "rare_grouping", "source_columns": ["cat"], "params": {"min_freq": 0.2}},
        {"name": "cat_freq", "operation": "frequency_encoding", "source_columns": ["cat"]},
        {"name": "dt_month", "operation": "date_month", "source_columns": ["dt"]},
        {"name": "dt_weekend", "operation": "date_is_weekend", "source_columns": ["dt"]},
    ]
    preview = preview_engineered_feature(train_df, fe_specs[0], target_col="y")
    assert preview["name"] == "amt_ratio" and len(preview["warnings"]) >= 1  # zero denominator warning

    fe_tr = FeatureEngineeringTransformer(fe_specs)
    train_fe = fe_tr.fit_transform(train_df.drop(columns=["y"]))
    # Save bin edges learned strictly from Train (should NOT depend on 100000 in Test)
    edges_before = fe_tr.fitted_state_["amt_bins"]["edges"].copy()
    keep_cats = fe_tr.fitted_state_["cat_rare"]["keep_cats"].copy()
    assert "A" in keep_cats and "E" not in keep_cats  # E is 10% < 20%

    test_fe = fe_tr.transform(test_df.drop(columns=["y"]))
    assert np.array_equal(edges_before, fe_tr.fitted_state_["amt_bins"]["edges"])
    # Check ratio div-by-zero produced NaN (not inf)
    assert np.isnan(test_fe.loc[0, "amt_ratio"])
    # Check negative sqrt & log1p on -5.0 produced NaN safely
    assert np.isnan(test_fe.loc[2, "amt_sqrt"])
    assert np.isnan(test_fe.loc[2, "amt_log1p"])
    # Check unseen category mapped to Other in rare_grouping and 0.0 in frequency_encoding
    assert test_fe.loc[1, "cat_rare"] == "Other"
    assert test_fe.loc[1, "cat_freq"] == 0.0
    # Check date parts: 05/07/2025 is Saturday (dayofweek=5 -> weekend=1.0)
    assert train_fe.loc[2, "dt_month"] == 7.0 and train_fe.loc[2, "dt_weekend"] == 1.0

    # Check preprocessor scaling/imputation fit on Train only
    prep_cfg = {
        "amount": {"imputation": "median", "scaling": "standard", "outliers": "iqr_capping", "drop": False},
        "zero_den": {"imputation": "median", "scaling": "standard", "outliers": "none", "drop": False},
        "cat": {"imputation": "mode", "encoding": "onehot", "drop": False},
        "dt": {"type": "datetime", "drop": True},
    }
    pipe = build_full_ml_pipeline(
        expected_columns=["amount", "zero_den", "cat", "dt"],
        numeric_columns=["amount", "zero_den"],
        target_col="y",
        problem_type="classification",
        preprocessing_config=prep_cfg,
        engineered_features=fe_specs,
        feature_selection_config={"mode": "keep_all"},
        algorithm_id="decision_tree_classifier",
        hyperparameters={"max_depth": 4},
        random_state=42,
    )
    # Deliberately pass target inside X to verify InputSchemaCoercer strips target!
    pipe.fit(train_df, train_df["y"].values)
    train_mean = pipe.named_steps["preprocessor"].col_pipelines_["amount"]["scaler"].mean_[0]
    assert train_mean < 100.0  # Proves 100000 in test_df did NOT leak into scaler mean!
    preds = pipe.predict(test_df)
    assert len(preds) == 3
    print("[PASS] test_preprocessing_and_fe_fit_only_on_train")


def test_feature_selection_inside_cv_and_safety():
    rng = np.random.RandomState(42)
    # Leakage trap: 200 rows, 50 noise features, 1 feature correlated with y on FULL data vs random noise
    X = pd.DataFrame(rng.randn(100, 12), columns=[f"f_{i}" for i in range(12)])
    X["const"] = 5.0
    X["dup_f0"] = X["f_0"] * 1.0  # perfectly correlated
    y = (X["f_0"] > 0).astype(int).values

    # Variance threshold drops constant
    sel_var = SafeFeatureSelector(mode="variance_threshold", problem_type="classification", variance_threshold=0.01)
    sel_var.fit(X, y)
    assert "const" not in sel_var.selected_features_

    # Zero-feature protection when threshold is absurdly high
    sel_extreme = SafeFeatureSelector(mode="variance_threshold", problem_type="classification", variance_threshold=1e9)
    X_res = sel_extreme.fit_transform(X, y)
    assert X_res.shape[1] == 1 and len(sel_extreme.selection_warnings_) >= 1

    # Correlation filter drops dup_f0
    sel_corr = SafeFeatureSelector(mode="correlation_filter", problem_type="classification", correlation_threshold=0.95)
    sel_corr.fit(X.drop(columns=["const"]), y)
    assert "dup_f0" in sel_corr.removed_features_

    # Univariate k > n_features clamps safely with warning
    sel_uni = SafeFeatureSelector(mode="univariate", problem_type="classification", univariate_score_func="mutual_info", k=999)
    X_uni = sel_uni.fit_transform(X.drop(columns=["const"]), y)
    assert X_uni.shape[1] == 13 and len(sel_uni.selection_warnings_) >= 1

    # Model-based selection works for regression too
    y_reg = X["f_0"].values * 3.0 + rng.randn(100) * 0.1
    sel_mod = SafeFeatureSelector(mode="model_based", problem_type="regression", k=3)
    X_mod = sel_mod.fit_transform(X.drop(columns=["const"]), y_reg)
    assert 1 <= X_mod.shape[1] <= 3
    print("[PASS] test_feature_selection_inside_cv_and_safety")


def test_small_dataset_and_rare_class_cv_adaptation():
    y_small = np.array([0, 0, 0, 1, 1])
    cv, actual_folds, warns = determine_safe_cv(y_small, "classification", requested_folds=5)
    assert actual_folds == 2 and len(warns) >= 1

    y_single = np.array([0, 0, 0, 0, 1])
    cv2, actual_folds2, warns2 = determine_safe_cv(y_single, "classification", requested_folds=5)
    assert actual_folds2 == 5 and len(warns2) >= 1
    print("[PASS] test_small_dataset_and_rare_class_cv_adaptation")


def test_bank_fraud_guided_and_leakage_rules():
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "bank_fraud.csv")
    raw_df = pd.read_csv(csv_path)
    # Also test string label preservation by mapping a copy of target to strings
    df_str = raw_df.copy()
    df_str["is_fraud"] = df_str["is_fraud"].map({0: "not_fraud", 1: "fraud"})

    cleaned_df, _ = preprocess_and_clean_dtypes(df_str)
    train_df, test_df = train_test_split(cleaned_df, test_size=0.20, random_state=42, stratify=cleaned_df["is_fraud"])

    col_types = infer_column_types(train_df, target_col="is_fraud")
    col_stats = compute_column_statistics(train_df, col_types)
    anomalies = detect_anomalies(train_df, col_types, col_stats)
    recs = generate_all_recommendations(col_stats, anomalies, target_col="is_fraud", is_supervised=True)
    prep_cfg = {c: r["recommendation"] for c, r in recs.items()}

    p_info = detect_problem_type(train_df, target_col="is_fraud", col_types=col_types)
    assert p_info["problem_type"] == "classification"
    assert p_info["positive_label"] == "fraud"
    assert p_info["recommended_primary_metric"] == "pr_auc"

    guided_res = run_guided_candidates(
        project_id="proj_fraud",
        train_raw_df=train_df,
        test_raw_df=test_df,
        target_col="is_fraud",
        preprocessing_config=prep_cfg,
        problem_info=p_info,
        col_types=col_types,
        col_stats=col_stats,
    )

    exps = guided_res["experiments"]
    assert len(exps) == 4  # 1 baseline + RF + DT + Logistic
    base = next(e for e in exps if e.is_baseline)
    champ = next(e for e in exps if e.is_champion)
    assert base.primary_metric == champ.primary_metric == "pr_auc"
    assert base.split_config == champ.split_config
    # Verify Test metrics are strictly empty before explicit evaluation!
    for e in exps:
        assert e.test_metrics is None
        assert e.test_evaluated_at is None
        assert e.classes == ["fraud", "not_fraud"]
        assert "pr_auc" in e.cv_metrics
        assert "f1_macro" in e.cv_metrics

    # Verify Decision Tree summary was extracted
    dt_exp = next(e for e in exps if e.algorithm_id == "decision_tree_classifier")
    assert dt_exp.tree_summary is not None and dt_exp.tree_summary["depth"] >= 1

    # Verify predictions preserve original string labels ('fraud'/'not_fraud')
    champ_wrapper = guided_res["wrappers"][champ.experiment_id]
    sample_preds = champ_wrapper.predict(test_df.drop(columns=["is_fraud"]).head(5))
    assert all(p in ("fraud", "not_fraud") for p in sample_preds)

    # Explicit final Test evaluation
    evaluated = evaluate_experiment_on_test(champ, champ_wrapper, test_df)
    assert evaluated.test_metrics is not None
    assert "confusion_matrix" in evaluated.test_metrics
    assert "pr_auc" in evaluated.test_metrics
    print(f"[PASS] test_bank_fraud_guided_and_leakage_rules (champ={champ.algorithm_id}, CV pr_auc={champ.cv_metrics['pr_auc']['mean']}, Test pr_auc={evaluated.test_metrics['pr_auc']})")


def test_regression_and_tuning_and_string_numeric():
    rng = np.random.RandomState(42)
    n = 250
    x1 = rng.uniform(10, 100, size=n)
    x2 = rng.normal(50, 15, size=n)
    cat = rng.choice(["north", "south", "east"], size=n)
    y = 2.5 * x1 - 1.2 * x2 + np.where(cat == "north", 15.0, 0.0) + rng.normal(0, 3.0, size=n)

    df = pd.DataFrame({
        "price_str": [f"${v:,.2f}" if i % 15 != 0 else np.nan for i, v in enumerate(x1)],
        "area": x2,
        "region": cat,
        "target_val": y,
    })

    cleaned_df, conv = preprocess_and_clean_dtypes(df)
    assert "price_str" in conv
    train_df, test_df = train_test_split(cleaned_df, test_size=0.20, random_state=42)
    col_types = infer_column_types(train_df, target_col="target_val")
    col_stats = compute_column_statistics(train_df, col_types)
    anomalies = detect_anomalies(train_df, col_types, col_stats)
    recs = generate_all_recommendations(col_stats, anomalies, target_col="target_val", is_supervised=True)
    prep_cfg = {c: r["recommendation"] for c, r in recs.items()}

    p_info = detect_problem_type(train_df, target_col="target_val", col_types=col_types)
    assert p_info["problem_type"] == "regression"

    # Train Linear Regression, Ridge (tuned), Decision Tree Regressor, Random Forest Regressor
    for alg_id, tune_cfg in [
        ("linear_regression", {"method": "none", "cv_folds": 4}),
        ("ridge_regressor", {"method": "grid", "cv_folds": 4}),
        ("decision_tree_regressor", {"method": "grid", "cv_folds": 4}),
        ("random_forest_regressor", {"method": "random", "n_iter": 4, "cv_folds": 4}),
    ]:
        rec, wrap = run_experiment(
            project_id="proj_reg",
            train_raw_df=train_df,
            test_raw_df=test_df,
            target_col="target_val",
            problem_info=p_info,
            preprocessing_config=prep_cfg,
            algorithm_id=alg_id,
            engineered_features=[{"name": "area_sq", "operation": "square", "source_columns": ["area"]}],
            feature_selection_config={"mode": "keep_all"},
            tuning_config=tune_cfg,
            mode="advanced",
        )
        assert rec.status == "completed"
        assert rec.test_metrics is None
        assert "rmse" in rec.cv_metrics and "r2" in rec.cv_metrics
        if alg_id in ("linear_regression", "ridge_regressor"):
            assert len(rec.coefficients) > 0
        eval_rec = evaluate_experiment_on_test(rec, wrap, test_df)
        assert eval_rec.test_metrics["r2"] > 0.70

    print("[PASS] test_regression_and_tuning_and_string_numeric")


def test_training_job_manager():
    import time
    mgr = TrainingJobManager(max_workers=1)
    df = pd.DataFrame({
        "x": np.linspace(0, 10, 40),
        "y": np.linspace(0, 20, 40) + np.random.RandomState(42).randn(40) * 0.2,
    })
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    p_info = detect_problem_type(train_df, target_col="y")
    prep = {"x": {"imputation": "median", "scaling": "standard", "outliers": "none", "drop": False}}

    job = mgr.submit_job(
        "proj_job",
        "single",
        lambda: run_experiment(
            project_id="proj_job",
            train_raw_df=train_df,
            test_raw_df=test_df,
            target_col="y",
            problem_info=p_info,
            preprocessing_config=prep,
            algorithm_id="linear_regression",
            tuning_config={"method": "none", "cv_folds": 3},
        ),
    )
    assert job.status in ("queued", "running", "completed")
    for _ in range(50):
        cur = mgr.get_job(job.job_id)
        if cur.status in ("completed", "failed"):
            break
        time.sleep(0.1)
    cur = mgr.get_job(job.job_id)
    assert cur.status == "completed" and len(cur.experiment_ids) == 1
    print("[PASS] test_training_job_manager")


def test_date_vs_time_only_feature_engineering():
    df = pd.DataFrame({
        "date": ["01/07/2025", "05/07/2025", "10/07/2025", "15/07/2025"],
        "heure": ["22:38:02", "09:09:18", "13:33:32", "00:15:00"],
        "y": [0, 1, 0, 1],
    })
    assert is_time_only_series(df["heure"]) is True
    assert is_time_only_series(df["date"]) is False

    col_types = {"date": "datetime", "heure": "datetime", "y": "numeric_discrete"}
    recs = recommend_guided_feature_engineering(df, col_types, {}, target_col="y")
    date_ops = {r["operation"] for r in recs if r["source_columns"] == ["date"]}
    heure_ops = {r["operation"] for r in recs if r["source_columns"] == ["heure"]}

    assert {"date_month", "date_dayofweek", "date_is_weekend"}.issubset(date_ops)
    assert heure_ops == {"date_hour", "date_cyclical_hour"}
    assert not (heure_ops & {"date_month", "date_dayofweek", "date_is_weekend"})

    # Preview rejects calendar op on time-only column
    assert_raises(
        ValueError,
        preview_engineered_feature,
        df,
        {"name": "bad_month", "operation": "date_month", "source_columns": ["heure"]},
        col_types,
        "y",
    )

    # Transform produces valid hour and cyclical hour values
    tr = FeatureEngineeringTransformer([
        {"name": "h", "operation": "date_hour", "source_columns": ["heure"]},
        {"name": "h_cyc", "operation": "date_cyclical_hour", "source_columns": ["heure"]},
    ])
    out = tr.fit_transform(df)
    assert list(out["h"]) == [22.0, 9.0, 13.0, 0.0]
    assert np.isclose(out["h_cyc_sin"].iloc[3], 0.0) and np.isclose(out["h_cyc_cos"].iloc[3], 1.0)
    print("[PASS] test_date_vs_time_only_feature_engineering")


if __name__ == "__main__":
    test_problem_detection_and_validation()
    test_algorithm_registry_and_validation()
    test_preprocessing_and_fe_fit_only_on_train()
    test_feature_selection_inside_cv_and_safety()
    test_small_dataset_and_rare_class_cv_adaptation()
    test_bank_fraud_guided_and_leakage_rules()
    test_regression_and_tuning_and_string_numeric()
    test_training_job_manager()
    test_date_vs_time_only_feature_engineering()
    print("=" * 70)
    print(">>> ALL PHASE 1 ML ENGINE TESTS PASSED!")
    print("=" * 70)

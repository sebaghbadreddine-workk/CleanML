"""
model_eval.py - Automated Before-vs-After Machine Learning Benchmark
Proves the concrete business and technical lift of data cleaning.
Includes graceful SimpleImputer + minimal encoder fallback for raw pre-cleaned baseline.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder


def determine_task_type(target_series: pd.Series) -> str:
    """
    Infers whether task is 'classification' or 'regression'.
    """
    clean_target = target_series.dropna()
    unique_count = clean_target.nunique()

    if not pd.api.types.is_numeric_dtype(clean_target):
        return "classification"

    if unique_count <= 15:
        return "classification"

    return "regression"


def prepare_raw_baseline_features(
    raw_train_df: pd.DataFrame,
    raw_test_df: pd.DataFrame,
    target_col: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Prepares raw dataset with minimal SimpleImputer fallback to allow training
    without applying advanced domain cleaning or scaling.
    """
    X_train_raw = raw_train_df.drop(columns=[target_col]).copy()
    X_test_raw = raw_test_df.drop(columns=[target_col]).copy()
    y_train = raw_train_df[target_col].copy()
    y_test = raw_test_df[target_col].copy()

    # Drop non-target rows with NaN in y
    train_valid_idx = y_train.dropna().index
    test_valid_idx = y_test.dropna().index
    X_train_raw = X_train_raw.loc[train_valid_idx]
    y_train = y_train.loc[train_valid_idx]
    X_test_raw = X_test_raw.loc[test_valid_idx]
    y_test = y_test.loc[test_valid_idx]

    num_cols = [c for c in X_train_raw.columns if pd.api.types.is_numeric_dtype(X_train_raw[c])]
    cat_cols = [c for c in X_train_raw.columns if c not in num_cols]

    processed_train_parts = []
    processed_test_parts = []
    feature_names = []

    # Numeric fallback: SimpleImputer with mean
    if num_cols:
        num_imputer = SimpleImputer(strategy="mean")
        num_tr = num_imputer.fit_transform(X_train_raw[num_cols])
        num_te = num_imputer.transform(X_test_raw[num_cols])
        processed_train_parts.append(num_tr)
        processed_test_parts.append(num_te)
        feature_names.extend(num_cols)

    # Categorical fallback: SimpleImputer with most_frequent + simple OrdinalEncoder
    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        cat_tr_imp = cat_imputer.fit_transform(X_train_raw[cat_cols].astype(str))
        cat_te_imp = cat_imputer.transform(X_test_raw[cat_cols].astype(str))

        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        cat_tr = encoder.fit_transform(cat_tr_imp)
        cat_te = encoder.transform(cat_te_imp)

        processed_train_parts.append(cat_tr)
        processed_test_parts.append(cat_te)
        feature_names.extend(cat_cols)

    X_train = np.hstack(processed_train_parts) if processed_train_parts else np.empty((len(X_train_raw), 0))
    X_test = np.hstack(processed_test_parts) if processed_test_parts else np.empty((len(X_test_raw), 0))

    return X_train, X_test, y_train.values, y_test.values, feature_names


def prepare_cleaned_features(
    clean_train_df: pd.DataFrame,
    clean_test_df: pd.DataFrame,
    target_col: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Extracts features from the already cleaned & transformed train/test sets.
    """
    X_train_df = clean_train_df.drop(columns=[target_col]).copy()
    X_test_df = clean_test_df.drop(columns=[target_col]).copy()
    y_train = clean_train_df[target_col].values
    y_test = clean_test_df[target_col].values
    feature_names = list(X_train_df.columns)

    return X_train_df.values.astype(float), X_test_df.values.astype(float), y_train, y_test, feature_names


def run_benchmark(
    raw_train_df: pd.DataFrame,
    raw_test_df: pd.DataFrame,
    clean_train_df: pd.DataFrame,
    clean_test_df: pd.DataFrame,
    target_col: str
) -> Dict[str, Any]:
    """
    Trains baseline models on raw vs. cleaned datasets and measures performance lift.
    """
    task_type = determine_task_type(raw_train_df[target_col])

    # 1. Prepare Features
    X_tr_raw, X_te_raw, y_tr_raw, y_te_raw, _ = prepare_raw_baseline_features(raw_train_df, raw_test_df, target_col)
    X_tr_clean, X_te_clean, y_tr_clean, y_te_clean, clean_feat_names = prepare_cleaned_features(clean_train_df, clean_test_df, target_col)

    results = {
        "task_type": task_type,
        "target_col": target_col,
        "train_samples": len(y_tr_clean),
        "test_samples": len(y_te_clean),
        "metrics": {},
        "feature_importances": [],
        "headline_improvement": ""
    }

    if task_type == "classification":
        # Encode target if object
        if not np.issubdtype(y_tr_clean.dtype, np.number):
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y_tr_raw = le.fit_transform(y_tr_raw.astype(str))
            y_te_raw = le.transform(y_te_raw.astype(str))
            y_tr_clean = le.fit_transform(y_tr_clean.astype(str))
            y_te_clean = le.transform(y_te_clean.astype(str))

        # Model: Random Forest Classifier
        model_raw = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        model_clean = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)

        model_raw.fit(X_tr_raw, y_tr_raw)
        preds_raw = model_raw.predict(X_te_raw)

        model_clean.fit(X_tr_clean, y_tr_clean)
        preds_clean = model_clean.predict(X_te_clean)

        acc_raw = float(accuracy_score(y_te_raw, preds_raw))
        acc_clean = float(accuracy_score(y_te_clean, preds_clean))
        acc_lift = round(((acc_clean - acc_raw) / max(0.001, acc_raw)) * 100, 2)

        f1_raw = float(f1_score(y_te_raw, preds_raw, average="weighted", zero_division=0))
        f1_clean = float(f1_score(y_te_clean, preds_clean, average="weighted", zero_division=0))
        f1_lift = round(((f1_clean - f1_raw) / max(0.001, f1_raw)) * 100, 2)

        roc_raw, roc_clean = None, None
        try:
            if len(np.unique(y_te_clean)) == 2:
                proba_raw = model_raw.predict_proba(X_te_raw)[:, 1]
                proba_clean = model_clean.predict_proba(X_te_clean)[:, 1]
                roc_raw = float(roc_auc_score(y_te_raw, proba_raw))
                roc_clean = float(roc_auc_score(y_te_clean, proba_clean))
        except Exception:
            pass

        metrics_data = {
            "Accuracy": {
                "raw": round(acc_raw * 100, 2),
                "cleaned": round(acc_clean * 100, 2),
                "unit": "%",
                "delta": round((acc_clean - acc_raw) * 100, 2),
                "lift_pct": acc_lift,
                "higher_is_better": True
            },
            "F1-Score": {
                "raw": round(f1_raw * 100, 2),
                "cleaned": round(f1_clean * 100, 2),
                "unit": "%",
                "delta": round((f1_clean - f1_raw) * 100, 2),
                "lift_pct": f1_lift,
                "higher_is_better": True
            }
        }
        if roc_raw is not None and roc_clean is not None:
            metrics_data["ROC-AUC"] = {
                "raw": round(roc_raw, 3),
                "cleaned": round(roc_clean, 3),
                "unit": "score",
                "delta": round(roc_clean - roc_raw, 3),
                "lift_pct": round(((roc_clean - roc_raw) / max(0.001, roc_raw)) * 100, 2),
                "higher_is_better": True
            }

        results["metrics"] = metrics_data
        results["headline_improvement"] = f"Model Accuracy shifted from {round(acc_raw*100, 1)}% → {round(acc_clean*100, 1)}% ({'+' if acc_lift >= 0 else ''}{acc_lift}% relative change)"

        # Feature importances
        if hasattr(model_clean, "feature_importances_") and len(clean_feat_names) == len(model_clean.feature_importances_):
            importances = sorted(
                [{"feature": name, "importance": round(float(imp), 4)} for name, imp in zip(clean_feat_names, model_clean.feature_importances_)],
                key=lambda x: x["importance"],
                reverse=True
            )[:12]
            results["feature_importances"] = importances

    else:
        # Task is Regression
        model_raw = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        model_clean = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)

        model_raw.fit(X_tr_raw, y_tr_raw)
        preds_raw = model_raw.predict(X_te_raw)

        model_clean.fit(X_tr_clean, y_tr_clean)
        preds_clean = model_clean.predict(X_te_clean)

        rmse_raw = float(np.sqrt(mean_squared_error(y_te_raw, preds_raw)))
        rmse_clean = float(np.sqrt(mean_squared_error(y_te_clean, preds_clean)))
        rmse_reduction = round(((rmse_raw - rmse_clean) / max(0.001, rmse_raw)) * 100, 2)

        r2_raw = float(r2_score(y_te_raw, preds_raw))
        r2_clean = float(r2_score(y_te_clean, preds_clean))
        r2_delta = round(r2_clean - r2_raw, 4)

        mae_raw = float(mean_absolute_error(y_te_raw, preds_raw))
        mae_clean = float(mean_absolute_error(y_te_clean, preds_clean))

        results["metrics"] = {
            "RMSE": {
                "raw": round(rmse_raw, 3),
                "cleaned": round(rmse_clean, 3),
                "unit": "error",
                "delta": round(rmse_clean - rmse_raw, 3),
                "lift_pct": rmse_reduction,
                "higher_is_better": False
            },
            "R2-Score": {
                "raw": round(r2_raw, 3),
                "cleaned": round(r2_clean, 3),
                "unit": "score",
                "delta": r2_delta,
                "lift_pct": round(r2_delta * 100, 2),
                "higher_is_better": True
            },
            "MAE": {
                "raw": round(mae_raw, 3),
                "cleaned": round(mae_clean, 3),
                "unit": "error",
                "delta": round(mae_clean - mae_raw, 3),
                "lift_pct": round(((mae_raw - mae_clean) / max(0.001, mae_raw)) * 100, 2),
                "higher_is_better": False
            }
        }
        results["headline_improvement"] = f"Prediction Error (RMSE) dropped from {round(rmse_raw, 2)} → {round(rmse_clean, 2)} ({rmse_reduction}% error reduction)"

        if hasattr(model_clean, "feature_importances_") and len(clean_feat_names) == len(model_clean.feature_importances_):
            importances = sorted(
                [{"feature": name, "importance": round(float(imp), 4)} for name, imp in zip(clean_feat_names, model_clean.feature_importances_)],
                key=lambda x: x["importance"],
                reverse=True
            )[:12]
            results["feature_importances"] = importances

    return results


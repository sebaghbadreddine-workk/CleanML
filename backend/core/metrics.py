"""
metrics.py - Problem-Type Detection, Leakage Warnings & ML Evaluation Metrics
Enforces honest metric defaults (F1/PR-AUC for imbalanced binary, RMSE for regression)
and provides scikit-learn compatible scorers for cross-validation.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
    make_scorer,
)


CLASSIFICATION_METRICS = [
    {"id": "f1_macro", "label": "F1 Macro", "higher_is_better": True},
    {"id": "f1_weighted", "label": "F1 Weighted", "higher_is_better": True},
    {"id": "f1_pos", "label": "F1 Positive Class", "higher_is_better": True},
    {"id": "f2_pos", "label": "F2 Positive Class", "higher_is_better": True},
    {"id": "pr_auc", "label": "PR-AUC (Average Precision)", "higher_is_better": True},
    {"id": "roc_auc", "label": "ROC-AUC", "higher_is_better": True},
    {"id": "balanced_accuracy", "label": "Balanced Accuracy", "higher_is_better": True},
    {"id": "accuracy", "label": "Accuracy", "higher_is_better": True},
    {"id": "precision_macro", "label": "Precision Macro", "higher_is_better": True},
    {"id": "recall_macro", "label": "Recall Macro", "higher_is_better": True},
    {"id": "log_loss", "label": "Log Loss", "higher_is_better": False},
]

REGRESSION_METRICS = [
    {"id": "rmse", "label": "RMSE (Root Mean Squared Error)", "higher_is_better": False},
    {"id": "mae", "label": "MAE (Mean Absolute Error)", "higher_is_better": False},
    {"id": "r2", "label": "R² Score", "higher_is_better": True},
    {"id": "median_ae", "label": "Median Absolute Error", "higher_is_better": False},
]


def detect_problem_type(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    user_override: Optional[str] = None,
    col_types: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Detects problem type ('classification', 'regression', or 'unsupervised')
    and checks for target validity and leakage/data warnings.
    """
    if not target_col:
        return {
            "problem_type": "unsupervised",
            "target_col": None,
            "is_valid_for_training": False,
            "reason": "No target variable selected. Supervised ML training is disabled until a target is chosen.",
            "is_binary": False,
            "n_classes": 0,
            "class_distribution": {},
            "imbalance_ratio": None,
            "is_imbalanced": False,
            "positive_label": None,
            "recommended_primary_metric": None,
            "primary_metric_reason": None,
            "supported_metrics": [],
            "warnings": [],
        }

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist in dataset.")

    target_series = df[target_col].dropna()
    if len(target_series) == 0:
        raise ValueError(f"Target column '{target_col}' contains only missing values.")

    unique_vals = target_series.unique()
    n_unique = len(unique_vals)
    if n_unique < 2:
        raise ValueError(
            f"Target column '{target_col}' is constant ({n_unique} unique value). "
            "At least 2 distinct target values are required for modeling."
        )

    is_numeric = pd.api.types.is_numeric_dtype(target_series)
    is_integer_like = False
    if is_numeric:
        vals = target_series.astype(float).values
        is_integer_like = bool(np.all(np.isclose(vals, np.round(vals))))

    # Automatic detection logic
    if not is_numeric:
        detected = "classification"
        reason = f"Target '{target_col}' is non-numeric with {n_unique} distinct classes."
    elif n_unique <= 15 and (is_integer_like or n_unique <= 5):
        detected = "classification"
        reason = f"Target '{target_col}' has {n_unique} discrete values; treated as classification."
    else:
        detected = "regression"
        reason = f"Target '{target_col}' is continuous numeric with {n_unique} distinct values."

    # Allow valid user override
    final_type = detected
    warnings: List[Dict[str, Any]] = []

    if user_override in ["classification", "regression"]:
        if user_override == "regression" and not is_numeric:
            raise ValueError(
                f"Cannot override problem type to regression: target '{target_col}' is non-numeric."
            )
        if user_override == "classification" and n_unique > 50:
            warnings.append({
                "code": "high_class_count",
                "severity": "high",
                "message": f"Target '{target_col}' has {n_unique} unique values; treating it as classification may fail or overfit."
            })
        final_type = user_override
        if user_override != detected:
            reason = f"User confirmed '{user_override}' (auto-detected '{detected}')."

    # Missing values in target warning
    missing_target = int(df[target_col].isnull().sum())
    if missing_target > 0:
        warnings.append({
            "code": "missing_target_rows",
            "severity": "medium",
            "message": f"{missing_target} rows have missing target '{target_col}' and will be excluded from supervised training/evaluation."
        })

    if final_type == "classification":
        vc = target_series.value_counts()
        total = int(len(target_series))
        class_dist = {str(k): int(v) for k, v in vc.items()}
        min_count = int(vc.min())
        max_count = int(vc.max())
        minority_ratio = float(min_count / max(1, total))
        imbalance_ratio = round(float(max_count / max(1, min_count)), 2)
        is_binary = n_unique == 2
        is_imbalanced = minority_ratio < 0.20 or imbalance_ratio >= 3.0

        # Choose positive label sensibly for binary classification
        positive_label = None
        if is_binary:
            # Prefer minority class, or 1 if balanced
            if min_count < max_count:
                positive_label = vc.idxmin()
            elif 1 in vc.index:
                positive_label = 1
            elif "1" in [str(x) for x in vc.index]:
                positive_label = next(x for x in vc.index if str(x) == "1")
            else:
                positive_label = sorted(vc.index, key=lambda x: str(x))[-1]
            if isinstance(positive_label, (np.integer,)):
                positive_label = int(positive_label)
            elif isinstance(positive_label, (np.floating,)):
                positive_label = float(positive_label)

        if is_binary and is_imbalanced:
            recommended_metric = "pr_auc"
            metric_reason = (
                f"Binary target is imbalanced (minority class '{positive_label}' is {minority_ratio*100:.1f}%). "
                "PR-AUC focuses on positive-class precision and recall instead of misleading overall Accuracy."
            )
            warnings.append({
                "code": "class_imbalance",
                "severity": "medium",
                "message": f"Class imbalance detected (ratio {imbalance_ratio}:1). Consider class_weight='balanced' and PR-AUC / F1 instead of Accuracy."
            })
        elif is_binary:
            recommended_metric = "f1_macro"
            metric_reason = "Balanced binary classification: F1 Macro balances precision and recall equally across both classes."
        else:
            recommended_metric = "f1_macro"
            metric_reason = f"Multiclass target ({n_unique} classes): F1 Macro weights all classes equally."

        if min_count < 5:
            warnings.append({
                "code": "rare_class",
                "severity": "high",
                "message": f"Smallest class '{vc.idxmin()}' has only {min_count} samples in this partition. Cross-validation folds will be reduced safely."
            })

        supported = [m for m in CLASSIFICATION_METRICS if is_binary or m["id"] not in ["f1_pos", "f2_pos", "pr_auc"]]
        return {
            "problem_type": "classification",
            "target_col": target_col,
            "is_valid_for_training": True,
            "reason": reason,
            "is_binary": is_binary,
            "n_classes": int(n_unique),
            "class_distribution": class_dist,
            "imbalance_ratio": imbalance_ratio,
            "is_imbalanced": is_imbalanced,
            "positive_label": positive_label,
            "recommended_primary_metric": recommended_metric,
            "primary_metric_reason": metric_reason,
            "supported_metrics": supported,
            "warnings": warnings,
        }

    # Regression
    if len(target_series) < 20:
        warnings.append({
            "code": "small_dataset",
            "severity": "medium",
            "message": f"Only {len(target_series)} labeled rows available; cross-validation estimates may have high variance."
        })

    return {
        "problem_type": "regression",
        "target_col": target_col,
        "is_valid_for_training": True,
        "reason": reason,
        "is_binary": False,
        "n_classes": 0,
        "class_distribution": {},
        "imbalance_ratio": None,
        "is_imbalanced": False,
        "positive_label": None,
        "recommended_primary_metric": "rmse",
        "primary_metric_reason": "RMSE penalizes large prediction errors directly in the target's units; MAE is also tracked alongside it.",
        "supported_metrics": REGRESSION_METRICS,
        "warnings": warnings,
    }


def detect_leakage_and_data_warnings(
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame],
    target_col: Optional[str],
    col_types: Dict[str, str],
    feature_cols: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Checks for potential leakage, ID columns, high cardinality, duplicates crossing Train/Test,
    constant columns, and near-perfect target correlation.
    """
    warnings: List[Dict[str, Any]] = []
    cols = feature_cols if feature_cols is not None else [c for c in train_df.columns if c != target_col]

    if target_col and target_col in cols:
        warnings.append({
            "code": "target_in_features",
            "severity": "critical",
            "message": f"Target column '{target_col}' cannot be used as an input feature and will be excluded automatically."
        })

    # Duplicate rows crossing train/test
    if test_df is not None and len(cols) > 0:
        try:
            train_hashes = set(pd.util.hash_pandas_object(train_df[cols].fillna("__NA__"), index=False).tolist())
            test_hashes = pd.util.hash_pandas_object(test_df[cols].fillna("__NA__"), index=False).tolist()
            overlap = sum(1 for h in test_hashes if h in train_hashes)
            if overlap > 0:
                warnings.append({
                    "code": "duplicate_train_test_overlap",
                    "severity": "high",
                    "message": f"{overlap} rows in Test appear identical (on feature columns) to rows in Train, which can inflate evaluation metrics."
                })
        except Exception:
            pass

    target_num = None
    if target_col and target_col in train_df.columns and pd.api.types.is_numeric_dtype(train_df[target_col]):
        target_num = pd.to_numeric(train_df[target_col], errors="coerce")

    for col in cols:
        if col == target_col or col not in train_df.columns:
            continue
        series = train_df[col]
        ctype = col_types.get(col, "unknown")
        n_unique = int(series.nunique(dropna=True))

        if n_unique <= 1:
            warnings.append({
                "code": "constant_feature",
                "severity": "medium",
                "feature": col,
                "message": f"Feature '{col}' is constant ({n_unique} unique value) and adds no predictive signal."
            })
        elif ctype == "id_column":
            warnings.append({
                "code": "id_feature_included",
                "severity": "high",
                "feature": col,
                "message": f"Feature '{col}' behaves like a unique identifier ({n_unique} unique values). Including IDs risks memorization and leakage."
            })
        elif ctype == "categorical_high_cardinality":
            warnings.append({
                "code": "high_cardinality_feature",
                "severity": "medium",
                "feature": col,
                "message": f"Feature '{col}' has high cardinality ({n_unique} distinct categories). Prefer Frequency/Target encoding or rare-category grouping."
            })

        # Near-perfect linear correlation check on Train only
        if target_num is not None and pd.api.types.is_numeric_dtype(series):
            valid = series.notnull() & target_num.notnull()
            if valid.sum() > 10 and series.loc[valid].nunique() > 1 and target_num.loc[valid].nunique() > 1:
                corr = abs(float(np.corrcoef(series.loc[valid].astype(float), target_num.loc[valid].astype(float))[0, 1]))
                if not np.isnan(corr) and corr >= 0.98:
                    warnings.append({
                        "code": "suspected_target_leakage",
                        "severity": "critical",
                        "feature": col,
                        "message": f"Feature '{col}' has {corr:.3f} correlation with '{target_col}'. Verify it is not a post-outcome / leakage column."
                    })

    return warnings


def is_metric_higher_better(metric_id: str) -> bool:
    for m in CLASSIFICATION_METRICS + REGRESSION_METRICS:
        if m["id"] == metric_id:
            return m["higher_is_better"]
    return True


def get_sklearn_scorer(metric_id: str, problem_type: str, pos_label: Any = 1, is_binary: bool = True):
    """
    Returns a scikit-learn scorer for cross_validate / GridSearchCV / RandomizedSearchCV.
    """
    if problem_type == "regression":
        mapping = {
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
            "median_ae": "neg_median_absolute_error",
        }
        if metric_id not in mapping:
            raise ValueError(f"Unsupported regression metric: '{metric_id}'.")
        return mapping[metric_id]

    if problem_type == "classification":
        if metric_id == "accuracy":
            return "accuracy"
        if metric_id == "balanced_accuracy":
            return "balanced_accuracy"
        if metric_id == "f1_macro":
            return "f1_macro"
        if metric_id == "f1_weighted":
            return "f1_weighted"
        if metric_id == "precision_macro":
            return make_scorer(precision_score, average="macro", zero_division=0)
        if metric_id == "recall_macro":
            return make_scorer(recall_score, average="macro", zero_division=0)
        if metric_id == "f1_pos":
            if not is_binary:
                raise ValueError("f1_pos is supported for binary classification only.")
            return make_scorer(f1_score, pos_label=pos_label, zero_division=0)
        if metric_id == "f2_pos":
            if not is_binary:
                raise ValueError("f2_pos is supported for binary classification only.")
            return make_scorer(fbeta_score, beta=2, pos_label=pos_label, zero_division=0)
        if metric_id == "pr_auc":
            return make_scorer(average_precision_score, response_method="predict_proba", pos_label=pos_label)
        if metric_id == "roc_auc":
            return "roc_auc" if is_binary else "roc_auc_ovr_weighted"
        if metric_id == "log_loss":
            return "neg_log_loss"
        raise ValueError(f"Unsupported classification metric: '{metric_id}'.")

    raise ValueError(f"Unsupported problem type for scoring: '{problem_type}'.")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    classes: Optional[List[Any]] = None,
    pos_label: Any = None,
) -> Dict[str, Any]:
    """
    Computes a full suite of honest classification metrics.
    """
    unique_labels = list(classes) if classes is not None else sorted(list(set(y_true) | set(y_pred)), key=str)
    is_binary = len(unique_labels) == 2

    if is_binary and pos_label is None:
        # Pick minority in y_true or last label
        vals, counts = np.unique(y_true, return_counts=True)
        pos_label = vals[np.argmin(counts)] if len(vals) == 2 else unique_labels[-1]

    metrics: Dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "averaging_strategy": "macro (unweighted across classes) & weighted; positive-class metrics for binary",
    }

    if is_binary and pos_label is not None:
        metrics["f1_pos"] = round(float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)), 4)
        metrics["f2_pos"] = round(float(fbeta_score(y_true, y_pred, beta=2, pos_label=pos_label, zero_division=0)), 4)
        metrics["precision_pos"] = round(float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)), 4)
        metrics["recall_pos"] = round(float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)), 4)
        metrics["positive_label"] = str(pos_label)

    if y_proba is not None:
        try:
            if is_binary and y_proba.shape[1] == 2:
                pos_idx = unique_labels.index(pos_label) if pos_label in unique_labels else 1
                pos_probs = y_proba[:, pos_idx]
                y_bin = (np.asarray(y_true) == pos_label).astype(int)
                if len(np.unique(y_bin)) == 2:
                    metrics["roc_auc"] = round(float(roc_auc_score(y_bin, pos_probs)), 4)
                    metrics["pr_auc"] = round(float(average_precision_score(y_bin, pos_probs)), 4)
            elif not is_binary and y_proba.shape[1] == len(unique_labels):
                metrics["roc_auc"] = round(
                    float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted", labels=unique_labels)), 4
                )
            metrics["log_loss"] = round(float(log_loss(y_true, y_proba, labels=unique_labels)), 4)
        except Exception:
            pass

    cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
    metrics["confusion_matrix"] = {
        "labels": [str(lbl) for lbl in unique_labels],
        "matrix": cm.tolist(),
    }
    vals, counts = np.unique(y_true, return_counts=True)
    metrics["class_distribution"] = {str(v): int(c) for v, c in zip(vals, counts)}

    return metrics


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Computes a full suite of regression metrics and residual summary.
    """
    y_true_f = np.asarray(y_true, dtype=float)
    y_pred_f = np.asarray(y_pred, dtype=float)
    residuals = y_true_f - y_pred_f

    rmse = float(np.sqrt(mean_squared_error(y_true_f, y_pred_f)))
    mae = float(mean_absolute_error(y_true_f, y_pred_f))
    r2 = float(r2_score(y_true_f, y_pred_f))
    med_ae = float(median_absolute_error(y_true_f, y_pred_f))

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "median_ae": round(med_ae, 4),
        "residual_summary": {
            "mean": round(float(np.mean(residuals)), 4),
            "std": round(float(np.std(residuals)), 4),
            "min": round(float(np.min(residuals)), 4),
            "q25": round(float(np.percentile(residuals, 25)), 4),
            "median": round(float(np.median(residuals)), 4),
            "q75": round(float(np.percentile(residuals, 75)), 4),
            "max": round(float(np.max(residuals)), 4),
            "sample_points": [
                {"actual": round(float(a), 4), "predicted": round(float(p), 4), "residual": round(float(r), 4)}
                for a, p, r in list(zip(y_true_f, y_pred_f, residuals))[:50]
            ],
        },
    }

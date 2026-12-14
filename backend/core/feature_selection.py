"""
feature_selection.py - Leakage-Free Feature Selection Layer
Supports: keep_all, manual, variance_threshold, correlation_filter, univariate, model_based.
All statistics/scores are fitted strictly inside training folds.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    SelectFromModel,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


FEATURE_SELECTION_MODES = [
    "keep_all",
    "manual",
    "variance_threshold",
    "correlation_filter",
    "univariate",
    "model_based",
]


class FeatureSelectionConfig(BaseModel):
    mode: str = "keep_all"
    included_features: Optional[List[str]] = None  # Original/engineered names for manual filtering
    variance_threshold: float = Field(default=0.01, ge=0.0, le=10.0)
    correlation_threshold: float = Field(default=0.90, ge=0.5, le=0.999)
    univariate_score_func: str = "mutual_info"  # "mutual_info" | "f_test"
    k: Optional[int] = Field(default=None, ge=1)
    model_threshold: str = "median"  # "median" | "mean" | "0.5*mean"


class SafeFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Leakage-safe feature selector intended to run after encoding/scaling inside a scikit-learn Pipeline.
    Always guarantees at least 1 feature remains selected.
    """

    def __init__(
        self,
        mode: str = "keep_all",
        problem_type: str = "classification",
        variance_threshold: float = 0.01,
        correlation_threshold: float = 0.90,
        univariate_score_func: str = "mutual_info",
        k: Optional[int] = None,
        model_threshold: str = "median",
        random_state: int = 42,
    ):
        self.mode = mode
        self.problem_type = problem_type
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.univariate_score_func = univariate_score_func
        self.k = k
        self.model_threshold = model_threshold
        self.random_state = random_state

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            feature_names = list(X.columns)
            X_arr = X.values.astype(float)
        else:
            X_arr = np.asarray(X, dtype=float)
            feature_names = [f"f_{i}" for i in range(X_arr.shape[1])]

        self.input_features_ = feature_names
        n_features = X_arr.shape[1]
        self.selection_warnings_: List[str] = []

        if n_features == 0:
            raise ValueError("Cannot run feature selection on 0 input features.")

        # Replace any residual NaN/Inf cleanly for selection scoring
        X_clean = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        mask = np.ones(n_features, dtype=bool)

        if self.mode in ("keep_all", "manual"):
            pass  # Manual inclusion is already applied on pre-encoded columns, or keep_all keeps everything

        elif self.mode == "variance_threshold":
            selector = VarianceThreshold(threshold=float(self.variance_threshold))
            try:
                selector.fit(X_clean)
                mask = selector.get_support()
            except ValueError:
                mask = np.zeros(n_features, dtype=bool)

            if not mask.any():
                variances = np.var(X_clean, axis=0)
                best_idx = int(np.argmax(variances))
                mask[best_idx] = True
                self.selection_warnings_.append(
                    f"VarianceThreshold ({self.variance_threshold}) dropped all features; kept highest-variance feature '{feature_names[best_idx]}'."
                )

        elif self.mode == "correlation_filter":
            if n_features > 1:
                df_tmp = pd.DataFrame(X_clean, columns=feature_names)
                corr_mat = df_tmp.corr().abs().fillna(0.0)
                upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
                to_drop = {
                    col for col in upper.columns
                    if any(upper[col] > float(self.correlation_threshold))
                }
                mask = np.array([f not in to_drop for f in feature_names], dtype=bool)
                if not mask.any():
                    mask[0] = True
                    self.selection_warnings_.append(
                        f"Correlation filter ({self.correlation_threshold}) dropped all features; kept '{feature_names[0]}'."
                    )

        elif self.mode == "univariate":
            if y is None:
                raise ValueError("Univariate feature selection requires target y.")
            req_k = int(self.k) if self.k is not None else min(10, n_features)
            if req_k > n_features:
                self.selection_warnings_.append(
                    f"Requested k={req_k} exceeds available {n_features} features; clamped k={n_features}."
                )
            eff_k = max(1, min(req_k, n_features))

            if self.problem_type == "classification":
                if self.univariate_score_func == "f_test":
                    score_fn = f_classif
                else:
                    def score_fn(X_in, y_in):
                        return mutual_info_classif(X_in, y_in, random_state=self.random_state)
            else:
                if self.univariate_score_func == "f_test":
                    score_fn = f_regression
                else:
                    def score_fn(X_in, y_in):
                        return mutual_info_regression(X_in, y_in, random_state=self.random_state)

            selector = SelectKBest(score_func=score_fn, k=eff_k)
            selector.fit(X_clean, y)
            mask = selector.get_support()

        elif self.mode == "model_based":
            if y is None:
                raise ValueError("Model-based feature selection requires target y.")
            if self.problem_type == "classification":
                base_est = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=self.random_state, n_jobs=-1)
            else:
                base_est = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=self.random_state, n_jobs=-1)

            max_feats = None
            if self.k is not None:
                if self.k > n_features:
                    self.selection_warnings_.append(
                        f"Requested max_features={self.k} exceeds available {n_features} features; clamped to {n_features}."
                    )
                max_feats = max(1, min(int(self.k), n_features))

            selector = SelectFromModel(estimator=base_est, threshold=self.model_threshold, max_features=max_feats)
            selector.fit(X_clean, y)
            mask = selector.get_support()
            if not mask.any():
                importances = selector.estimator_.feature_importances_
                best_idx = int(np.argmax(importances))
                mask[best_idx] = True
                self.selection_warnings_.append(
                    f"Model-based selection selected 0 features; kept top feature '{feature_names[best_idx]}'."
                )
        else:
            raise ValueError(f"Unknown feature selection mode: '{self.mode}'.")

        self.support_mask_ = mask
        self.selected_features_ = [f for f, keep in zip(feature_names, mask) if keep]
        self.removed_features_ = [f for f, keep in zip(feature_names, mask) if not keep]
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.loc[:, self.support_mask_].copy()
        X_arr = np.asarray(X, dtype=float)
        return X_arr[:, self.support_mask_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.selected_features_)

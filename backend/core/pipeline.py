"""
pipeline.py - Anti-Data Leakage Preprocessing Execution Core
Ensures all state (means, medians, scales, encoders, outlier fences) is strictly fitted on Train and applied to Test.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.impute import SimpleImputer


class LeakageFreePipeline:
    """
    Executes a complete, user-configured preprocessing pipeline safely without data leakage.
    """
    def __init__(self, config_by_feature: Dict[str, Dict[str, Any]], target_col: Optional[str] = None):
        self.config = config_by_feature
        self.target_col = target_col
        self.fitted_transformers: Dict[str, Any] = {}
        self.dropped_cols: List[str] = []
        self.encoded_feature_names: List[str] = []

    def fit_transform(
        self,
        train_df: pd.DataFrame,
        test_df: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Fits transformers on train_df, transforms train_df and test_df.
        Returns (transformed_train_df, transformed_test_df, execution_audit).
        """
        train_out = train_df.copy()
        test_out = test_df.copy() if test_df is not None else None
        audit_log = {}

        # Separate target if present
        train_target = None
        test_target = None
        if self.target_col and self.target_col in train_out.columns:
            train_target = train_out[self.target_col].copy()
            train_out = train_out.drop(columns=[self.target_col])
        if self.target_col and test_out is not None and self.target_col in test_out.columns:
            test_target = test_out[self.target_col].copy()
            test_out = test_out.drop(columns=[self.target_col])

        # Step 1: Drop Columns
        for col, cfg in self.config.items():
            if col == self.target_col:
                continue
            if cfg.get("drop", False) or cfg.get("imputation") == "drop_column" or cfg.get("action_type") == "drop":
                self.dropped_cols.append(col)
                if col in train_out.columns:
                    train_out = train_out.drop(columns=[col])
                if test_out is not None and col in test_out.columns:
                    test_out = test_out.drop(columns=[col])
                audit_log[col] = {"status": "dropped", "action": "Feature dropped from pipeline"}

        remaining_cols = [c for c in train_out.columns]

        # Step 2: Imputation & Outlier Capping (Univariate fit on Train)
        for col in remaining_cols:
            cfg = self.config.get(col, {})
            imp_method = cfg.get("imputation", "none")
            outlier_method = cfg.get("outliers", "none")
            actions_taken = []

            # A. Imputation
            if imp_method != "none" and imp_method != "drop_column":
                if pd.api.types.is_numeric_dtype(train_out[col]):
                    strategy = imp_method if imp_method in ["mean", "median"] else "median"
                    fill_val = float(train_out[col].median() if strategy == "median" else train_out[col].mean())
                    if np.isnan(fill_val):
                        fill_val = 0.0
                    train_out[col] = train_out[col].fillna(fill_val)
                    if test_out is not None and col in test_out.columns:
                        test_out[col] = test_out[col].fillna(fill_val)
                    self.fitted_transformers[f"{col}_imputer"] = {"strategy": strategy, "value": fill_val}
                    actions_taken.append(f"Imputed with train {strategy} ({fill_val:.3f})")
                else:
                    # Categorical imputation
                    mode_series = train_out[col].mode()
                    fill_val = str(mode_series.iloc[0]) if len(mode_series) > 0 else "Missing"
                    if imp_method == "constant":
                        fill_val = "Missing"
                    train_out[col] = train_out[col].fillna(fill_val).astype(str)
                    if test_out is not None and col in test_out.columns:
                        test_out[col] = test_out[col].fillna(fill_val).astype(str)
                    self.fitted_transformers[f"{col}_imputer"] = {"strategy": "mode/constant", "value": fill_val}
                    actions_taken.append(f"Imputed categorical with '{fill_val}'")

            # B. Outlier Capping (Strictly train-derived bounds)
            if outlier_method in ["iqr_capping", "zscore_capping"] and pd.api.types.is_numeric_dtype(train_out[col]):
                valid_train = train_out[col].dropna()
                if len(valid_train) > 5:
                    if outlier_method == "iqr_capping":
                        q1 = valid_train.quantile(0.25)
                        q3 = valid_train.quantile(0.75)
                        iqr = q3 - q1
                        low_bound = float(q1 - 1.5 * iqr)
                        high_bound = float(q3 + 1.5 * iqr)
                    else:
                        mean_val = valid_train.mean()
                        std_val = valid_train.std()
                        low_bound = float(mean_val - 3.0 * std_val)
                        high_bound = float(mean_val + 3.0 * std_val)

                    train_out[col] = train_out[col].clip(lower=low_bound, upper=high_bound)
                    if test_out is not None and col in test_out.columns:
                        test_out[col] = test_out[col].clip(lower=low_bound, upper=high_bound)
                    self.fitted_transformers[f"{col}_outlier_bounds"] = {"low": low_bound, "high": high_bound}
                    actions_taken.append(f"Capped bounds [{low_bound:.2f}, {high_bound:.2f}]")

            audit_log[col] = {"status": "transformed", "actions": actions_taken}

        # Step 3: Encoding & Scaling
        encoded_train_dfs = []
        encoded_test_dfs = []

        for col in remaining_cols:
            cfg = self.config.get(col, {})
            enc_method = cfg.get("encoding", "none")
            scale_method = cfg.get("scaling", "none")

            # Handle Encoding for Categorical
            if not pd.api.types.is_numeric_dtype(train_out[col]) or enc_method in ["onehot", "target", "ordinal"]:
                cat_train = train_out[col].astype(str).values.reshape(-1, 1)
                cat_test = test_out[col].astype(str).values.reshape(-1, 1) if test_out is not None else None

                if enc_method == "onehot":
                    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                    train_enc = encoder.fit_transform(cat_train)
                    feature_names = [f"{col}_{cat}" for cat in encoder.categories_[0]]
                    df_train_sub = pd.DataFrame(train_enc, columns=feature_names, index=train_out.index)
                    encoded_train_dfs.append(df_train_sub)

                    if test_out is not None:
                        test_enc = encoder.transform(cat_test)
                        df_test_sub = pd.DataFrame(test_enc, columns=feature_names, index=test_out.index)
                        encoded_test_dfs.append(df_test_sub)

                    self.fitted_transformers[f"{col}_encoder"] = encoder
                    audit_log[col]["encoding"] = f"OneHotEncoded into {len(feature_names)} features"
                    train_out = train_out.drop(columns=[col])
                    if test_out is not None:
                        test_out = test_out.drop(columns=[col])
                    continue

                elif enc_method == "target" and train_target is not None:
                    try:
                        encoder = TargetEncoder(smooth="auto", cv=5)
                        train_enc = encoder.fit_transform(cat_train, train_target.values)
                        train_out[col] = train_enc.ravel()
                        if test_out is not None:
                            test_enc = encoder.transform(cat_test)
                            test_out[col] = test_enc.ravel()
                        self.fitted_transformers[f"{col}_encoder"] = encoder
                        audit_log[col]["encoding"] = "TargetEncoded (smoothed)"
                    except Exception:
                        # Fallback to ordinal if target encoding fails
                        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                        train_out[col] = encoder.fit_transform(cat_train).ravel()
                        if test_out is not None:
                            test_out[col] = encoder.transform(cat_test).ravel()
                        audit_log[col]["encoding"] = "OrdinalEncoded (fallback)"

                elif enc_method in ["ordinal", "none"]:
                    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                    train_out[col] = encoder.fit_transform(cat_train).ravel()
                    if test_out is not None:
                        test_out[col] = encoder.transform(cat_test).ravel()
                    self.fitted_transformers[f"{col}_encoder"] = encoder
                    audit_log[col]["encoding"] = "OrdinalEncoded"

            # Handle Scaling for Numeric
            if col in train_out.columns and pd.api.types.is_numeric_dtype(train_out[col]):
                if scale_method in ["standard", "minmax", "robust"]:
                    scaler = (
                        StandardScaler() if scale_method == "standard"
                        else MinMaxScaler() if scale_method == "minmax"
                        else RobustScaler()
                    )
                    train_vals = train_out[col].values.reshape(-1, 1)
                    train_out[col] = scaler.fit_transform(train_vals).ravel()
                    if test_out is not None and col in test_out.columns:
                        test_vals = test_out[col].values.reshape(-1, 1)
                        test_out[col] = scaler.transform(test_vals).ravel()
                    self.fitted_transformers[f"{col}_scaler"] = scaler
                    audit_log[col]["scaling"] = f"Scaled with {scale_method.capitalize()}Scaler"

        # Combine any one-hot encoded sub-dataframes
        if encoded_train_dfs:
            train_out = pd.concat([train_out] + encoded_train_dfs, axis=1)
        if encoded_test_dfs and test_out is not None:
            test_out = pd.concat([test_out] + encoded_test_dfs, axis=1)

        # Re-attach target column
        if train_target is not None:
            train_out[self.target_col] = train_target
        if test_target is not None and test_out is not None:
            test_out[self.target_col] = test_target

        return train_out, test_out, audit_log


def preview_single_feature_transformation(series: pd.Series, action_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes a live, instant before vs after distribution comparison for a single feature.
    Used for the Tab 2 dynamic control card live preview.
    """
    clean_series = series.copy()
    initial_stats = {
        "missing_count": int(clean_series.isnull().sum()),
        "missing_pct": round(float(clean_series.isnull().mean()) * 100, 2),
        "count": int(clean_series.count())
    }

    imp = action_cfg.get("imputation", "none")
    outlier = action_cfg.get("outliers", "none")
    scale = action_cfg.get("scaling", "none")
    enc = action_cfg.get("encoding", "none")

    is_numeric = pd.api.types.is_numeric_dtype(clean_series)
    after_series = clean_series.copy()

    # Imputation
    if imp in ["mean", "median"] and is_numeric:
        val = float(clean_series.median() if imp == "median" else clean_series.mean())
        after_series = after_series.fillna(val)
    elif imp in ["mode", "constant"]:
        mode_val = "Missing" if imp == "constant" else str(clean_series.mode().iloc[0] if len(clean_series.mode()) > 0 else "Missing")
        after_series = after_series.fillna(mode_val)

    # Outliers
    if outlier in ["iqr_capping", "zscore_capping"] and is_numeric:
        valid_vals = after_series.dropna()
        if len(valid_vals) > 5:
            if outlier == "iqr_capping":
                q1 = valid_vals.quantile(0.25)
                q3 = valid_vals.quantile(0.75)
                iqr = q3 - q1
                low = q1 - 1.5 * iqr
                high = q3 + 1.5 * iqr
            else:
                m = valid_vals.mean()
                s = valid_vals.std()
                low = m - 3.0 * s
                high = m + 3.0 * s
            after_series = after_series.clip(lower=low, upper=high)

    # Scaling
    if scale in ["standard", "minmax", "robust"] and is_numeric:
        valid_vals = after_series.dropna().values.reshape(-1, 1)
        if len(valid_vals) > 0:
            scaler = StandardScaler() if scale == "standard" else MinMaxScaler() if scale == "minmax" else RobustScaler()
            scaled_vals = scaler.fit_transform(valid_vals).ravel()
            after_series = pd.Series(scaled_vals, index=after_series.dropna().index)

    # Compute Before & After Histograms
    if is_numeric:
        before_valid = clean_series.dropna().values
        after_valid = after_series.dropna().values
        
        # Bins for comparison
        all_vals = np.concatenate([before_valid, after_valid]) if len(after_valid) > 0 else before_valid
        if len(all_vals) > 0:
            bins = 12
            _, bin_edges = np.histogram(all_vals, bins=bins)
            b_counts, _ = np.histogram(before_valid, bins=bin_edges)
            a_counts, _ = np.histogram(after_valid, bins=bin_edges)

            comparison_chart = []
            for i in range(len(b_counts)):
                comparison_chart.append({
                    "range": f"{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}",
                    "before": int(b_counts[i]),
                    "after": int(a_counts[i])
                })
        else:
            comparison_chart = []

        after_stats = {
            "missing_count": int(after_series.isnull().sum()),
            "missing_pct": round(float(after_series.isnull().mean()) * 100, 2),
            "mean": round(float(after_series.mean()), 3) if len(after_series.dropna()) > 0 else 0,
            "std": round(float(after_series.std()), 3) if len(after_series.dropna()) > 1 else 0,
            "min": round(float(after_series.min()), 3) if len(after_series.dropna()) > 0 else 0,
            "max": round(float(after_series.max()), 3) if len(after_series.dropna()) > 0 else 0,
        }
    else:
        # Categorical comparison
        before_counts = clean_series.fillna("Missing").value_counts().head(8).to_dict()
        after_counts = after_series.fillna("Missing").value_counts().head(8).to_dict()
        all_cats = list(set(list(before_counts.keys()) + list(after_counts.keys())))[:8]
        comparison_chart = [
            {"category": str(c), "before": int(before_counts.get(c, 0)), "after": int(after_counts.get(c, 0))}
            for c in all_cats
        ]
        after_stats = {
            "missing_count": int(after_series.isnull().sum()),
            "missing_pct": round(float(after_series.isnull().mean()) * 100, 2),
            "unique_count": int(after_series.nunique())
        }

    return {
        "initial_stats": initial_stats,
        "after_stats": after_stats,
        "comparison_chart": comparison_chart
    }


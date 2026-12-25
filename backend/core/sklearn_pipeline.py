"""
sklearn_pipeline.py - Leakage-Free Scikit-Learn Pipeline Builder for CleanML V2
Composes InputSchemaCoercer -> FeatureEngineeringTransformer -> ColumnPreprocessorTransformer -> SafeFeatureSelector -> Estimator.
Every stateful parameter is learned strictly during fit() inside each CV fold.
"""

import re
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, OrdinalEncoder, TargetEncoder

from core.feature_engineering import FeatureEngineeringTransformer
from core.feature_selection import SafeFeatureSelector
from core.algorithms import build_estimator

CURRENCY_SYMBOLS_REGEX = re.compile(r"[\$,€,£,¥,₹,\s,%]")


def coerce_numeric_value_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    s_str = series.astype(str).str.strip()
    s_str = s_str.replace({"": np.nan, "nan": np.nan, "None": np.nan, "null": np.nan, "NaN": np.nan, "N/A": np.nan})
    cleaned = s_str.where(s_str.isna(), s_str.apply(lambda v: CURRENCY_SYMBOLS_REGEX.sub("", str(v)) if pd.notna(v) else np.nan))
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


class InputSchemaCoercer(BaseEstimator, TransformerMixin):
    """
    Validates and normalizes input DataFrame schema:
    - Excludes target column if accidentally present.
    - Coerces numeric columns (handling currency $, spaces, %).
    - Preserves expected columns and warns on extra/missing columns.
    """

    def __init__(
        self,
        expected_columns: Optional[List[str]] = None,
        numeric_columns: Optional[List[str]] = None,
        target_col: Optional[str] = None,
    ):
        self.expected_columns = expected_columns
        self.numeric_columns = numeric_columns
        self.target_col = target_col

    def fit(self, X: pd.DataFrame, y=None):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if self.expected_columns is not None:
            self.expected_columns_ = [c for c in self.expected_columns if c != self.target_col]
        else:
            self.expected_columns_ = [c for c in df.columns if c != self.target_col]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.warnings_: List[str] = []

        if self.target_col and self.target_col in df.columns:
            df = df.drop(columns=[self.target_col])
            self.warnings_.append(f"Removed target column '{self.target_col}' from input features.")

        extra_cols = [c for c in df.columns if c not in self.expected_columns_]
        if extra_cols:
            self.warnings_.append(f"Ignored unexpected input columns: {extra_cols}")

        missing_cols = [c for c in self.expected_columns_ if c not in df.columns]
        for mc in missing_cols:
            df[mc] = np.nan
            self.warnings_.append(f"Added missing input column '{mc}' as NaN for pipeline imputation.")

        df = df[self.expected_columns_].copy()

        for col in (self.numeric_columns or []):
            if col in df.columns:
                df[col] = coerce_numeric_value_series(df[col])

        return df


class ColumnPreprocessorTransformer(BaseEstimator, TransformerMixin):
    """
    Applies per-column preprocessing strictly fitted on Train data:
    - Manual feature inclusion/exclusion & dropped columns
    - Rare-category grouping
    - Numeric & categorical imputation (with model-safe fallback)
    - Outlier clipping (iqr_capping, zscore_capping, quantile_capping)
    - Encoding (onehot, ordinal, frequency, target)
    - Scaling (standard, robust, minmax)
    """

    def __init__(
        self,
        preprocessing_config: Optional[Dict[str, Dict[str, Any]]] = None,
        included_features: Optional[List[str]] = None,
        target_col: Optional[str] = None,
        requires_scaling: bool = False,
        default_rare_min_freq: float = 0.02,
        random_state: int = 42,
    ):
        self.preprocessing_config = preprocessing_config
        self.included_features = included_features
        self.target_col = target_col
        self.requires_scaling = requires_scaling
        self.default_rare_min_freq = default_rare_min_freq
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None):
        self._fit_internal(X, y=y, compute_train_cache=False)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None):
        train_cache = self._fit_internal(X, y=y, compute_train_cache=True)
        return self._transform_internal(X, train_cache=train_cache)

    def _fit_internal(self, X: pd.DataFrame, y=None, compute_train_cache: bool = False) -> Dict[str, pd.DataFrame]:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.warnings_: List[str] = []
        self.active_columns_: List[str] = []
        self.col_pipelines_: Dict[str, Dict[str, Any]] = {}
        self.origin_map_: Dict[str, str] = {}
        self.feature_names_out_: List[str] = []
        train_cache: Dict[str, pd.DataFrame] = {}

        include_set = set(self.included_features) if self.included_features is not None else None

        prep_cfg = self.preprocessing_config or {}
        for col in df.columns:
            if col == self.target_col:
                continue
            cfg = prep_cfg.get(col, {})
            if cfg.get("drop", False) or cfg.get("imputation") == "drop_column" or cfg.get("action_type") == "drop":
                continue
            if include_set is not None and col not in include_set:
                continue

            # Drop raw unparsed datetime strings if type is explicitly datetime and not converted
            if cfg.get("type") == "datetime" and not pd.api.types.is_numeric_dtype(df[col]):
                self.warnings_.append(f"Raw datetime string column '{col}' excluded from estimator inputs (use date-part features instead).")
                continue

            self.active_columns_.append(col)

        if not self.active_columns_:
            raise ValueError("No active features remain after preprocessing drop/inclusion rules.")

        for col in self.active_columns_:
            cfg = prep_cfg.get(col, {})
            series = df[col]
            is_numeric = pd.api.types.is_numeric_dtype(series)

            col_state: Dict[str, Any] = {"is_numeric": is_numeric}

            if is_numeric:
                s_num = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float)
                imp = cfg.get("imputation", "median")
                if imp == "none":
                    # Model-safe fallback so estimators never crash on NaNs
                    imp_strategy = "median"
                    if s_num.isna().any():
                        self.warnings_.append(f"Column '{col}' had imputation='none' with missing values; applied model-safe median fallback.")
                elif imp == "mean":
                    imp_strategy = "mean"
                elif imp == "constant":
                    imp_strategy = "constant"
                else:
                    imp_strategy = "median"

                if imp == "knn" and len(s_num.dropna()) >= 5:
                    imputer = KNNImputer(n_neighbors=min(5, len(s_num.dropna())))
                elif imp_strategy == "constant":
                    imputer = SimpleImputer(strategy="constant", fill_value=float(cfg.get("fill_value", 0.0)))
                else:
                    imputer = SimpleImputer(strategy=imp_strategy)

                vals_2d = s_num.values.reshape(-1, 1)
                if np.isnan(vals_2d).all():
                    vals_2d = np.zeros_like(vals_2d)
                    self.warnings_.append(f"Column '{col}' is all-NaN in this training fold; filled with 0.0.")
                imputed = imputer.fit_transform(vals_2d).ravel()
                col_state["imputer"] = imputer

                # Outlier bounds fitted on Train
                outlier_mode = cfg.get("outliers", "none")
                bounds = None
                if outlier_mode in ("iqr_capping", "zscore_capping", "quantile_capping") and len(imputed) > 5:
                    if outlier_mode == "iqr_capping":
                        q1, q3 = np.percentile(imputed, [25, 75])
                        iqr = q3 - q1
                        bounds = (float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr))
                    elif outlier_mode == "zscore_capping":
                        m = float(np.mean(imputed))
                        s = float(np.std(imputed))
                        bounds = (m - 3.0 * s, m + 3.0 * s)
                    elif outlier_mode == "quantile_capping":
                        low_q, high_q = np.percentile(imputed, [1, 99])
                        bounds = (float(low_q), float(high_q))
                    imputed = np.clip(imputed, bounds[0], bounds[1])
                col_state["outlier_bounds"] = bounds

                # Scaling
                scale_mode = cfg.get("scaling", "none")
                if scale_mode == "none" and self.requires_scaling:
                    scale_mode = "standard"
                scaler = None
                if scale_mode == "standard":
                    scaler = StandardScaler()
                elif scale_mode == "robust":
                    scaler = RobustScaler()
                elif scale_mode == "minmax":
                    scaler = MinMaxScaler()

                if scaler is not None:
                    if compute_train_cache:
                        imputed = scaler.fit_transform(imputed.reshape(-1, 1)).ravel()
                    else:
                        scaler.fit(imputed.reshape(-1, 1))
                col_state["scaler"] = scaler

                if compute_train_cache:
                    train_cache[col] = pd.DataFrame({col: imputed}, index=df.index)

                self.feature_names_out_.append(col)
                self.origin_map_[col] = col

            else:
                # Categorical column
                imp = cfg.get("imputation", "mode")
                if imp == "constant":
                    fill_val = str(cfg.get("fill_value", "Unknown"))
                    s_cat = series.fillna(fill_val).astype(str)
                    col_state["fill_value"] = fill_val
                else:
                    non_null = series.dropna().astype(str)
                    mode_val = str(non_null.mode().iloc[0]) if len(non_null) > 0 else "Unknown"
                    s_cat = series.fillna(mode_val).astype(str)
                    col_state["fill_value"] = mode_val

                # Rare-category grouping fitted on Train
                rare_enabled = bool(cfg.get("rare_grouping", False))
                keep_cats = None
                if rare_enabled:
                    min_freq = float(cfg.get("rare_min_freq", self.default_rare_min_freq))
                    freqs = s_cat.value_counts(normalize=True)
                    keep_cats = set(freqs[freqs >= min_freq].index.tolist())
                    s_cat = s_cat.where(s_cat.isin(keep_cats), "Other")
                col_state["keep_cats"] = keep_cats

                enc_mode = cfg.get("encoding", "onehot")
                if enc_mode == "none":
                    enc_mode = "ordinal"
                col_state["encoding"] = enc_mode

                cat_2d = s_cat.values.reshape(-1, 1)
                if enc_mode == "onehot":
                    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                    arr = encoder.fit_transform(cat_2d) if compute_train_cache else None
                    if not compute_train_cache:
                        encoder.fit(cat_2d)
                    col_state["encoder"] = encoder
                    out_names = [f"{col}_{cat}" for cat in encoder.categories_[0]]
                    col_state["out_names"] = out_names
                    for oname in out_names:
                        self.feature_names_out_.append(oname)
                        self.origin_map_[oname] = col
                    if compute_train_cache:
                        train_cache[col] = pd.DataFrame(arr, columns=out_names, index=df.index)

                elif enc_mode == "frequency":
                    freq_map = s_cat.value_counts(normalize=True).to_dict()
                    col_state["freq_map"] = freq_map
                    col_state["out_names"] = [col]
                    self.feature_names_out_.append(col)
                    self.origin_map_[col] = col
                    if compute_train_cache:
                        vals = s_cat.map(freq_map).fillna(0.0).astype(float).values
                        train_cache[col] = pd.DataFrame({col: vals}, index=df.index)

                elif enc_mode == "target" and y is not None:
                    try:
                        y_arr = np.asarray(y)
                        n_unique_y = len(np.unique(y_arr))
                        target_type = "continuous" if n_unique_y > 15 else ("binary" if n_unique_y == 2 else "multiclass")
                        if target_type in ("binary", "multiclass"):
                            _, counts = np.unique(y_arr, return_counts=True)
                            cv_splits = min(5, int(counts.min()))
                        else:
                            cv_splits = min(5, max(2, len(s_cat) // 5))
                        if cv_splits < 2:
                            raise ValueError("Insufficient samples per class for cross-fitted target encoding.")

                        encoder = TargetEncoder(
                            smooth="auto",
                            cv=cv_splits,
                            target_type=target_type,
                            random_state=self.random_state,
                        )
                        # Always use fit_transform so TargetEncoder performs out-of-fold cross-fitting
                        # for training data (never leaking row i's own target into row i's feature).
                        te_arr = encoder.fit_transform(cat_2d, y_arr)
                        col_state["encoder"] = encoder
                        if target_type == "multiclass":
                            out_names = [f"{col}_te_{i}" for i in range(te_arr.shape[1])]
                        else:
                            out_names = [col]
                            if te_arr.ndim == 1:
                                te_arr = te_arr.reshape(-1, 1)
                        col_state["out_names"] = out_names
                        for oname in out_names:
                            self.feature_names_out_.append(oname)
                            self.origin_map_[oname] = col
                        if compute_train_cache:
                            train_cache[col] = pd.DataFrame(te_arr, columns=out_names, index=df.index)
                    except Exception:
                        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                        arr = encoder.fit_transform(cat_2d)
                        col_state["encoding"] = "ordinal"
                        col_state["encoder"] = encoder
                        col_state["out_names"] = [col]
                        self.feature_names_out_.append(col)
                        self.origin_map_[col] = col
                        self.warnings_.append(f"Target encoding fallback to ordinal encoding for '{col}'.")
                        if compute_train_cache:
                            train_cache[col] = pd.DataFrame(arr, columns=[col], index=df.index)

                else:
                    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                    arr = encoder.fit_transform(cat_2d)
                    col_state["encoding"] = "ordinal"
                    col_state["encoder"] = encoder
                    col_state["out_names"] = [col]
                    self.feature_names_out_.append(col)
                    self.origin_map_[col] = col
                    if compute_train_cache:
                        train_cache[col] = pd.DataFrame(arr, columns=[col], index=df.index)

            self.col_pipelines_[col] = col_state

        return train_cache

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._transform_internal(X, train_cache=None)

    def _transform_internal(self, X: pd.DataFrame, train_cache: Optional[Dict[str, pd.DataFrame]] = None) -> pd.DataFrame:
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out_parts: List[pd.DataFrame] = []

        for col in self.active_columns_:
            if train_cache is not None and col in train_cache:
                out_parts.append(train_cache[col])
                continue

            state = self.col_pipelines_[col]
            series = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)

            if state["is_numeric"]:
                s_num = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float)
                vals = state["imputer"].transform(s_num.values.reshape(-1, 1)).ravel()
                if state["outlier_bounds"] is not None:
                    low, high = state["outlier_bounds"]
                    vals = np.clip(vals, low, high)
                if state["scaler"] is not None:
                    vals = state["scaler"].transform(vals.reshape(-1, 1)).ravel()
                out_parts.append(pd.DataFrame({col: vals}, index=df.index))
            else:
                s_cat = series.fillna(state["fill_value"]).astype(str)
                if state["keep_cats"] is not None:
                    s_cat = s_cat.where(s_cat.isin(state["keep_cats"]), "Other")
                enc_mode = state["encoding"]
                if enc_mode == "frequency":
                    vals = s_cat.map(state["freq_map"]).fillna(0.0).astype(float).values
                    out_parts.append(pd.DataFrame({col: vals}, index=df.index))
                else:
                    arr = state["encoder"].transform(s_cat.values.reshape(-1, 1))
                    out_names = state["out_names"]
                    if arr.ndim == 1:
                        arr = arr.reshape(-1, 1)
                    out_parts.append(pd.DataFrame(arr, columns=out_names, index=df.index))

        result = pd.concat(out_parts, axis=1)
        return result

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)


def build_full_ml_pipeline(
    expected_columns: List[str],
    numeric_columns: List[str],
    target_col: str,
    problem_type: str,
    preprocessing_config: Dict[str, Dict[str, Any]],
    engineered_features: Optional[List[Dict[str, Any]]] = None,
    feature_selection_config: Optional[Dict[str, Any]] = None,
    algorithm_id: str = "random_forest_classifier",
    hyperparameters: Optional[Dict[str, Any]] = None,
    requires_scaling: bool = False,
    random_state: int = 42,
    smote_enabled: bool = False,
    smote_ratio: float = 0.3,
) -> Pipeline:
    """
    Assembles a complete end-to-end pipeline:
      coercer -> feature_engineering -> preprocessor -> feature_selector -> [smote] -> estimator
    When smote_enabled is False (default), returns a standard sklearn.pipeline.Pipeline unchanged.
    """
    if smote_enabled:
        if problem_type != "classification":
            raise ValueError("SMOTE is only supported for classification problems.")
        if smote_ratio <= 0.0 or smote_ratio > 1.0:
            raise ValueError(f"smote_ratio must be greater than 0 and at most 1.0 (got {smote_ratio}).")

    fs_cfg = feature_selection_config or {"mode": "keep_all"}
    included_features = fs_cfg.get("included_features") if fs_cfg.get("mode") == "manual" or fs_cfg.get("included_features") else None

    coercer = InputSchemaCoercer(
        expected_columns=expected_columns,
        numeric_columns=numeric_columns,
        target_col=target_col,
    )
    fe = FeatureEngineeringTransformer(specs=engineered_features or [])
    preprocessor = ColumnPreprocessorTransformer(
        preprocessing_config=preprocessing_config,
        included_features=included_features,
        target_col=target_col,
        requires_scaling=requires_scaling,
        random_state=random_state,
    )
    selector = SafeFeatureSelector(
        mode=fs_cfg.get("mode", "keep_all"),
        problem_type=problem_type,
        variance_threshold=float(fs_cfg.get("variance_threshold", 0.01)),
        correlation_threshold=float(fs_cfg.get("correlation_threshold", 0.90)),
        univariate_score_func=fs_cfg.get("univariate_score_func", "mutual_info"),
        k=fs_cfg.get("k"),
        model_threshold=fs_cfg.get("model_threshold", "median"),
        random_state=random_state,
    )
    estimator = build_estimator(
        algorithm_id=algorithm_id,
        problem_type=problem_type,
        params=hyperparameters,
        random_state=random_state,
    )

    steps = [
        ("coercer", coercer),
        ("feature_engineering", fe),
        ("preprocessor", preprocessor),
        ("feature_selector", selector),
    ]

    if smote_enabled:
        from imblearn.pipeline import Pipeline as ImbPipeline
        from core.smote import SafeSMOTE
        steps.append(("smote", SafeSMOTE(sampling_strategy=float(smote_ratio), k_neighbors=5, random_state=random_state)))
        steps.append(("model", estimator))
        return ImbPipeline(steps)

    steps.append(("model", estimator))
    return Pipeline(steps)

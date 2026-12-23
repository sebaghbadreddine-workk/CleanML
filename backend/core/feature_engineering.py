"""
feature_engineering.py - Safe, Structured, Serializable Feature Engineering
No arbitrary eval/code execution. All stateful transforms (binning boundaries,
rare-category grouping, frequency encoding) fit strictly on Train data only.
"""

import re
import warnings
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from pydantic import BaseModel, Field


NUMERIC_UNARY_OPS = {"square", "sqrt", "log1p", "binning"}
NUMERIC_BINARY_OPS = {"ratio", "difference", "product"}
NUMERIC_MULTI_OPS = {"sum"}
CALENDAR_DATE_OPS = {
    "date_year",
    "date_month",
    "date_day",
    "date_dayofweek",
    "date_is_weekend",
    "date_cyclical_month",
    "date_cyclical_dayofweek",
}
TIME_OPS = {
    "date_hour",
    "date_cyclical_hour",
}
DATE_OPS = CALENDAR_DATE_OPS | TIME_OPS
TIME_ONLY_RE = re.compile(r"^\s*\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s*([APap][Mm])?\s*$")
DATETIME_TIME_RE = re.compile(r"\d{1,2}:\d{2}")
CATEGORICAL_TEXT_OPS = {
    "rare_grouping",
    "frequency_encoding",
    "text_length",
    "word_count",
    "contains_digit",
    "contains_symbol",
}
ANY_TYPE_OPS = {"missing_indicator"}

ALL_FE_OPERATIONS = (
    NUMERIC_UNARY_OPS
    | NUMERIC_BINARY_OPS
    | NUMERIC_MULTI_OPS
    | DATE_OPS
    | CATEGORICAL_TEXT_OPS
    | ANY_TYPE_OPS
)

VALID_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class EngineeredFeatureSpec(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    operation: str
    source_columns: List[str] = Field(..., min_length=1)
    params: Dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    reason: Optional[str] = None


def validate_engineered_features(
    specs: List[Dict[str, Any]],
    available_columns: List[str],
    col_types: Optional[Dict[str, str]] = None,
    target_col: Optional[str] = None,
) -> List[EngineeredFeatureSpec]:
    """
    Validates engineered feature definitions against schema, types, collisions, and operation constraints.
    """
    validated: List[EngineeredFeatureSpec] = []
    seen_names = set(available_columns)
    if target_col:
        seen_names.add(target_col)

    for raw in specs:
        spec = raw if isinstance(raw, EngineeredFeatureSpec) else EngineeredFeatureSpec(**raw)
        if not spec.enabled:
            continue

        clean_name = spec.name.strip()
        if not VALID_NAME_RE.match(clean_name):
            raise ValueError(
                f"Engineered feature name '{clean_name}' must start with a letter/underscore and contain only letters, digits, or underscores."
            )
        if target_col and clean_name == target_col:
            raise ValueError(f"Engineered feature name '{clean_name}' cannot collide with target column '{target_col}'.")
        if clean_name in seen_names:
            raise ValueError(f"Engineered feature name '{clean_name}' duplicates an existing or earlier feature name.")

        if spec.operation not in ALL_FE_OPERATIONS:
            raise ValueError(f"Unsupported feature-engineering operation: '{spec.operation}'.")

        for src in spec.source_columns:
            if src == target_col:
                raise ValueError(f"Cannot use target column '{target_col}' as source for engineered feature '{clean_name}'.")
            if src not in available_columns:
                raise ValueError(f"Source column '{src}' for engineered feature '{clean_name}' does not exist.")

        # Arity checks
        if spec.operation in NUMERIC_BINARY_OPS and len(spec.source_columns) != 2:
            raise ValueError(f"Operation '{spec.operation}' on '{clean_name}' requires exactly 2 source columns.")
        if spec.operation in NUMERIC_MULTI_OPS and len(spec.source_columns) < 2:
            raise ValueError(f"Operation 'sum' on '{clean_name}' requires at least 2 source columns.")
        if spec.operation in (NUMERIC_UNARY_OPS | DATE_OPS | CATEGORICAL_TEXT_OPS | ANY_TYPE_OPS) and len(spec.source_columns) != 1:
            raise ValueError(f"Operation '{spec.operation}' on '{clean_name}' requires exactly 1 source column.")

        # Type checks when col_types provided
        if col_types:
            is_num_op = spec.operation in (NUMERIC_UNARY_OPS | NUMERIC_BINARY_OPS | NUMERIC_MULTI_OPS)
            if is_num_op:
                for src in spec.source_columns:
                    ct = col_types.get(src, "")
                    if ct and not ct.startswith("numeric"):
                        raise ValueError(
                            f"Operation '{spec.operation}' requires numeric source columns, but '{src}' has type '{ct}'."
                        )

        spec.name = clean_name
        seen_names.add(clean_name)
        validated.append(spec)

    return validated


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def is_time_only_series(series: pd.Series) -> bool:
    """
    Returns True when >=85% of non-null values are time-only strings (e.g. '22:38:02', '09:15', '2:30 PM').
    """
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    sample = non_null.head(100).astype(str)
    matches = sample.apply(lambda v: bool(TIME_ONLY_RE.match(v)))
    return float(matches.mean()) >= 0.85


def has_time_component_series(series: pd.Series) -> bool:
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    sample = non_null.head(100).astype(str)
    return float(sample.apply(lambda v: bool(DATETIME_TIME_RE.search(v))).mean()) >= 0.50


def _extract_hour(series: pd.Series) -> pd.Series:
    """Fast hour extraction for time-only strings; falls back to pd.to_datetime for full datetimes."""
    if is_time_only_series(series):
        def _parse_hr(val):
            if pd.isna(val):
                return np.nan
            s = str(val).strip()
            m = re.match(r"^(\d{1,2}):\d{2}(?::\d{2}(?:\.\d+)?)?\s*([APap][Mm])?$", s)
            if not m:
                return np.nan
            hr = int(m.group(1))
            ampm = (m.group(2) or "").lower()
            if ampm == "pm" and hr < 12:
                hr += 12
            elif ampm == "am" and hr == 12:
                hr = 0
            return float(hr) if 0 <= hr <= 23 else np.nan
        return series.map(_parse_hr).astype(float)
    return _safe_datetime(series).dt.hour.astype(float)


def _safe_datetime(series: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, errors="coerce", dayfirst=True)


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer applying validated engineered feature definitions.
    Stateful parameters (quantile/uniform bin edges, rare category allowlists, frequency maps)
    are fitted strictly on Train data during fit().
    """

    def __init__(self, specs: Optional[List[Dict[str, Any]]] = None):
        self.specs = specs

    def fit(self, X: pd.DataFrame, y=None):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.input_columns_ = list(df.columns)
        self.fitted_state_: Dict[str, Any] = {}
        self.warnings_: List[str] = []
        self.generated_columns_: List[str] = []
        self.column_types_: Dict[str, str] = {}
        self.origin_map_: Dict[str, str] = {}

        parsed_specs: List[EngineeredFeatureSpec] = [
            s if isinstance(s, EngineeredFeatureSpec) else EngineeredFeatureSpec(**s)
            for s in (self.specs or [])
        ]
        self._parsed_specs = [s for s in parsed_specs if s.enabled]

        for spec in self._parsed_specs:
            op = spec.operation
            src = spec.source_columns[0]
            if src not in df.columns:
                continue

            if op == "binning":
                n_bins = max(2, min(20, int(spec.params.get("n_bins", 5))))
                strategy = spec.params.get("strategy", "quantile")
                vals = _safe_numeric(df[src]).replace([np.inf, -np.inf], np.nan).dropna()
                if len(vals) < 2 or vals.nunique() < 2:
                    edges = np.array([-np.inf, np.inf])
                    self.warnings_.append(f"Binning '{spec.name}': insufficient distinct values in '{src}'.")
                elif strategy == "uniform":
                    edges = np.linspace(float(vals.min()), float(vals.max()), n_bins + 1)
                else:
                    quantiles = np.linspace(0, 1, n_bins + 1)
                    edges = np.unique(np.quantile(vals, quantiles))
                    if len(edges) < 2:
                        edges = np.array([float(vals.min()), float(vals.max()) + 1e-6])
                # Ensure outer bounds capture unseen test extremes
                edges = np.array(edges, dtype=float)
                edges[0] = -np.inf
                edges[-1] = np.inf
                self.fitted_state_[spec.name] = {"edges": edges}
                self.generated_columns_.append(spec.name)
                self.column_types_[spec.name] = "numeric_discrete"
                self.origin_map_[spec.name] = spec.name

            elif op == "rare_grouping":
                min_freq = float(spec.params.get("min_freq", 0.02))
                s_cat = df[src].dropna().astype(str)
                freqs = s_cat.value_counts(normalize=True)
                keep_cats = set(freqs[freqs >= min_freq].index.tolist())
                self.fitted_state_[spec.name] = {"keep_cats": keep_cats}
                self.generated_columns_.append(spec.name)
                self.column_types_[spec.name] = "categorical_nominal"
                self.origin_map_[spec.name] = spec.name

            elif op == "frequency_encoding":
                s_cat = df[src].fillna("__MISSING__").astype(str)
                freq_map = s_cat.value_counts(normalize=True).to_dict()
                self.fitted_state_[spec.name] = {"freq_map": freq_map, "default": 0.0}
                self.generated_columns_.append(spec.name)
                self.column_types_[spec.name] = "numeric_continuous"
                self.origin_map_[spec.name] = spec.name

            elif op in ("date_cyclical_month", "date_cyclical_dayofweek", "date_cyclical_hour"):
                for suffix in ("_sin", "_cos"):
                    cname = f"{spec.name}{suffix}"
                    self.generated_columns_.append(cname)
                    self.column_types_[cname] = "numeric_continuous"
                    self.origin_map_[cname] = spec.name
            else:
                self.generated_columns_.append(spec.name)
                self.column_types_[spec.name] = (
                    "numeric_discrete" if op in ("missing_indicator", "date_is_weekend", "contains_digit", "contains_symbol")
                    else "numeric_continuous"
                )
                self.origin_map_[spec.name] = spec.name

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.transform_warnings_: List[str] = []

        for spec in getattr(self, "_parsed_specs", []):
            op = spec.operation
            srcs = spec.source_columns
            if any(s not in df.columns for s in srcs):
                continue

            if op == "ratio":
                num = _safe_numeric(df[srcs[0]])
                den = _safe_numeric(df[srcs[1]])
                zero_mask = (den == 0) | den.isna()
                if zero_mask.any():
                    self.transform_warnings_.append(
                        f"Ratio '{spec.name}': {int(zero_mask.sum())} zero/missing denominator values converted to NaN."
                    )
                res = np.where(den != 0, num / den, np.nan)
                series = pd.Series(res, index=df.index).replace([np.inf, -np.inf], np.nan)
                df[spec.name] = series

            elif op == "difference":
                df[spec.name] = (_safe_numeric(df[srcs[0]]) - _safe_numeric(df[srcs[1]])).replace([np.inf, -np.inf], np.nan)

            elif op == "product":
                df[spec.name] = (_safe_numeric(df[srcs[0]]) * _safe_numeric(df[srcs[1]])).replace([np.inf, -np.inf], np.nan)

            elif op == "sum":
                total = pd.Series(0.0, index=df.index)
                for s in srcs:
                    total = total + _safe_numeric(df[s]).fillna(0.0)
                # Preserve NaN if all inputs were NaN
                all_na = pd.concat([_safe_numeric(df[s]).isna() for s in srcs], axis=1).all(axis=1)
                total[all_na] = np.nan
                df[spec.name] = total.replace([np.inf, -np.inf], np.nan)

            elif op == "square":
                v = _safe_numeric(df[srcs[0]])
                df[spec.name] = (v ** 2).replace([np.inf, -np.inf], np.nan)

            elif op == "sqrt":
                v = _safe_numeric(df[srcs[0]])
                neg_mask = v < 0
                if neg_mask.any():
                    self.transform_warnings_.append(
                        f"Sqrt '{spec.name}': {int(neg_mask.sum())} negative values converted to NaN."
                    )
                res = np.where(v >= 0, np.sqrt(np.maximum(v, 0.0)), np.nan)
                df[spec.name] = pd.Series(res, index=df.index).replace([np.inf, -np.inf], np.nan)

            elif op == "log1p":
                v = _safe_numeric(df[srcs[0]])
                bad_mask = v <= -1.0
                if bad_mask.any():
                    self.transform_warnings_.append(
                        f"log1p '{spec.name}': {int(bad_mask.sum())} values <= -1 converted to NaN."
                    )
                res = np.where(v > -1.0, np.log1p(np.maximum(v, -0.999999999)), np.nan)
                df[spec.name] = pd.Series(res, index=df.index).replace([np.inf, -np.inf], np.nan)

            elif op == "binning":
                v = _safe_numeric(df[srcs[0]]).replace([np.inf, -np.inf], np.nan)
                edges = self.fitted_state_[spec.name]["edges"]
                binned = pd.cut(v, bins=edges, labels=False, include_lowest=True)
                df[spec.name] = binned.astype(float)

            elif op == "missing_indicator":
                df[spec.name] = df[srcs[0]].isna().astype(int)

            elif op in DATE_OPS:
                if op == "date_hour":
                    df[spec.name] = _extract_hour(df[srcs[0]])
                elif op == "date_cyclical_hour":
                    hr = _extract_hour(df[srcs[0]])
                    df[f"{spec.name}_sin"] = np.sin(2 * np.pi * hr / 24.0)
                    df[f"{spec.name}_cos"] = np.cos(2 * np.pi * hr / 24.0)
                elif is_time_only_series(df[srcs[0]]):
                    self.transform_warnings_.append(
                        f"Skipped calendar operation '{op}' on time-only column '{srcs[0]}'; produced NaN."
                    )
                    if op in ("date_cyclical_month", "date_cyclical_dayofweek"):
                        df[f"{spec.name}_sin"] = np.nan
                        df[f"{spec.name}_cos"] = np.nan
                    else:
                        df[spec.name] = np.nan
                else:
                    dt = _safe_datetime(df[srcs[0]])
                    if op == "date_year":
                        df[spec.name] = dt.dt.year.astype(float)
                    elif op == "date_month":
                        df[spec.name] = dt.dt.month.astype(float)
                    elif op == "date_day":
                        df[spec.name] = dt.dt.day.astype(float)
                    elif op == "date_dayofweek":
                        df[spec.name] = dt.dt.dayofweek.astype(float)
                    elif op == "date_is_weekend":
                        df[spec.name] = (dt.dt.dayofweek >= 5).astype(float).where(dt.notna(), np.nan)
                    elif op == "date_cyclical_month":
                        m = dt.dt.month.astype(float)
                        df[f"{spec.name}_sin"] = np.sin(2 * np.pi * m / 12.0)
                        df[f"{spec.name}_cos"] = np.cos(2 * np.pi * m / 12.0)
                    elif op == "date_cyclical_dayofweek":
                        d = dt.dt.dayofweek.astype(float)
                        df[f"{spec.name}_sin"] = np.sin(2 * np.pi * d / 7.0)
                        df[f"{spec.name}_cos"] = np.cos(2 * np.pi * d / 7.0)

            elif op == "rare_grouping":
                keep_cats = self.fitted_state_[spec.name]["keep_cats"]
                s_str = df[srcs[0]].astype(str)
                grouped = s_str.where(s_str.isin(keep_cats), "Other")
                grouped = grouped.where(df[srcs[0]].notna(), np.nan)
                df[spec.name] = grouped

            elif op == "frequency_encoding":
                freq_map = self.fitted_state_[spec.name]["freq_map"]
                s_str = df[srcs[0]].fillna("__MISSING__").astype(str)
                df[spec.name] = s_str.map(freq_map).fillna(0.0).astype(float)

            elif op == "text_length":
                s_str = df[srcs[0]].fillna("").astype(str)
                df[spec.name] = s_str.str.len().astype(float).where(df[srcs[0]].notna(), np.nan)

            elif op == "word_count":
                s_str = df[srcs[0]].fillna("").astype(str)
                df[spec.name] = s_str.str.split().str.len().astype(float).where(df[srcs[0]].notna(), np.nan)

            elif op == "contains_digit":
                s_str = df[srcs[0]].fillna("").astype(str)
                df[spec.name] = s_str.str.contains(r"\d", regex=True).astype(float).where(df[srcs[0]].notna(), np.nan)

            elif op == "contains_symbol":
                s_str = df[srcs[0]].fillna("").astype(str)
                df[spec.name] = s_str.str.contains(r"[^A-Za-z0-9\s]", regex=True).astype(float).where(df[srcs[0]].notna(), np.nan)

        return df


def preview_engineered_feature(
    train_df: pd.DataFrame,
    spec_dict: Dict[str, Any],
    col_types: Optional[Dict[str, str]] = None,
    target_col: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validates and previews an engineered feature strictly on train_df (zero Test leakage).
    """
    available_cols = [c for c in train_df.columns if c != target_col]
    validated = validate_engineered_features([spec_dict], available_cols, col_types, target_col)
    spec = validated[0]
    if spec.operation in CALENDAR_DATE_OPS and is_time_only_series(train_df[spec.source_columns[0]]):
        raise ValueError(
            f"Column '{spec.source_columns[0]}' contains time-only values; use 'date_hour' or 'date_cyclical_hour' instead of '{spec.operation}'."
        )

    transformer = FeatureEngineeringTransformer([spec.model_dump()])
    X_train_feats = train_df[available_cols]
    out_df = transformer.fit_transform(X_train_feats)

    created_cols = transformer.generated_columns_
    preview_samples = out_df[created_cols].head(8).replace({np.nan: None}).to_dict(orient="records")
    missing_counts = {c: int(out_df[c].isna().sum()) for c in created_cols}

    return {
        "name": spec.name,
        "generated_columns": created_cols,
        "column_types": {c: transformer.column_types_.get(c, "numeric_continuous") for c in created_cols},
        "missing_counts": missing_counts,
        "sample_rows": preview_samples,
        "warnings": transformer.warnings_ + getattr(transformer, "transform_warnings_", []),
    }


def recommend_guided_feature_engineering(
    train_df: pd.DataFrame,
    col_types: Dict[str, str],
    col_stats: Dict[str, Dict[str, Any]],
    target_col: Optional[str] = None,
    dropped_cols: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Generates defensible, domain-agnostic engineered features for Guided Mode.
    Does NOT invent arbitrary ratios without domain semantics.
    """
    dropped = set(dropped_cols or [])
    recommendations: List[Dict[str, Any]] = []
    existing_names = set(train_df.columns)

    for col, ctype in col_types.items():
        if col == target_col:
            continue
        stat = col_stats.get(col, {})

        # 1. Date / Time-only extraction (distinguish actual values, not just column names)
        if ctype == "datetime":
            if is_time_only_series(train_df[col]):
                for op, suffix, desc in [
                    ("date_hour", "hour", "Extract hour (0–23) from time-only column"),
                    ("date_cyclical_hour", "hour_cyc", "Encode cyclical hour (sin/cos) for 24-hour continuity"),
                ]:
                    fname = f"{col}_{suffix}"
                    if fname not in existing_names:
                        recommendations.append({
                            "name": fname,
                            "operation": op,
                            "source_columns": [col],
                            "params": {},
                            "enabled": True,
                            "reason": f"{desc} before dropping raw time string '{col}'."
                        })
                        existing_names.add(fname)
            else:
                date_items = [
                    ("date_month", "month", "Extract month from date column"),
                    ("date_dayofweek", "dayofweek", "Extract day of week (0=Mon..6=Sun)"),
                    ("date_is_weekend", "is_weekend", "Flag weekend observations"),
                ]
                if has_time_component_series(train_df[col]):
                    date_items.append(("date_hour", "hour", "Extract hour (0–23) from datetime column"))
                for op, suffix, desc in date_items:
                    fname = f"{col}_{suffix}"
                    if fname not in existing_names:
                        recommendations.append({
                            "name": fname,
                            "operation": op,
                            "source_columns": [col],
                            "params": {},
                            "enabled": True,
                            "reason": f"{desc} before dropping raw date string '{col}'."
                        })
                        existing_names.add(fname)
            continue

        if col in dropped or ctype == "id_column":
            continue

        # 2. Missing value indicator when missingness > 2% and <= 60%
        missing_pct = float(stat.get("missing_pct", 0.0))
        if 2.0 <= missing_pct <= 60.0:
            fname = f"{col}_is_missing"
            if fname not in existing_names:
                recommendations.append({
                    "name": fname,
                    "operation": "missing_indicator",
                    "source_columns": [col],
                    "params": {},
                    "enabled": True,
                    "reason": f"Missingness ({missing_pct}%) in '{col}' may carry predictive signal."
                })
                existing_names.add(fname)

        # 3. Log1p for strongly skewed non-negative continuous numeric columns
        if ctype == "numeric_continuous":
            skewness = float(stat.get("skewness", 0.0))
            min_val = float(stat.get("min", -1.0))
            if skewness > 1.5 and min_val >= 0.0:
                fname = f"{col}_log1p"
                if fname not in existing_names:
                    recommendations.append({
                        "name": fname,
                        "operation": "log1p",
                        "source_columns": [col],
                        "params": {},
                        "enabled": True,
                        "reason": f"'{col}' is strongly right-skewed (skew={skewness:.2f}) and non-negative; log1p stabilizes heavy tails."
                    })
                    existing_names.add(fname)

        # 4. Rare-category grouping for high-cardinality categorical features
        if ctype == "categorical_high_cardinality":
            fname = f"{col}_grouped"
            if fname not in existing_names:
                recommendations.append({
                    "name": fname,
                    "operation": "rare_grouping",
                    "source_columns": [col],
                    "params": {"min_freq": 0.02},
                    "enabled": True,
                    "reason": f"Groups rare categories (<2% in Train) of high-cardinality '{col}' into 'Other'."
                })
                existing_names.add(fname)

    return recommendations

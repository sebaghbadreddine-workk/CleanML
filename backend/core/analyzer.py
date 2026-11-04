"""
analyzer.py - Comprehensive Statistical Diagnostics & Anomaly Detection Core
Generic & Domain-Agnostic with smart string-numeric parsing.
"""

import re
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, List, Optional, Tuple

CURRENCY_SYMBOLS_REGEX = re.compile(r"[\$,€,£,¥,₹,\s,%]")


def clean_potential_numeric_string(series: pd.Series) -> Tuple[pd.Series, bool]:
    """
    Detects if a string/object column actually represents numeric values
    (e.g., '$1,250.50', ' 1 500 ', '25.4%') and safely converts it.
    Returns (cleaned_series, was_converted).
    """
    if series.dtype in [np.float64, np.int64, np.float32, np.int32]:
        return series, False

    non_nulls = series.dropna().astype(str).str.strip()
    if len(non_nulls) == 0:
        return series, False

    # Check a sample of values
    sample = non_nulls.head(200)
    cleaned_sample = sample.apply(lambda val: CURRENCY_SYMBOLS_REGEX.sub("", val))
    
    # Try converting to float
    converted = pd.to_numeric(cleaned_sample, errors="coerce")
    success_rate = converted.notnull().mean()

    # If >85% of non-null values can be parsed as numbers, convert the whole series
    if success_rate >= 0.85:
        cleaned_full = non_nulls.apply(lambda val: CURRENCY_SYMBOLS_REGEX.sub("", str(val)))
        converted_full = pd.to_numeric(cleaned_full, errors="coerce")
        # Preserve original indices
        result = series.copy()
        result.loc[converted_full.index] = converted_full
        return result.astype(float), True

    return series, False


def preprocess_and_clean_dtypes(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Iterates over all columns and cleans string-numeric values before inference.
    Returns modified DataFrame and a dict of conversions.
    """
    df_clean = df.copy()
    conversions = {}

    for col in df_clean.columns:
        if df_clean[col].dtype == object:
            cleaned_series, converted = clean_potential_numeric_string(df_clean[col])
            if converted:
                df_clean[col] = cleaned_series
                conversions[col] = "Converted formatted string/currency to numeric float"

    return df_clean, conversions


def infer_column_types(df: pd.DataFrame, target_col: Optional[str] = None) -> Dict[str, str]:
    """
    Infers domain-agnostic semantic types for each column:
    - 'numeric_continuous'
    - 'numeric_discrete'
    - 'categorical_nominal'
    - 'categorical_high_cardinality'
    - 'datetime'
    - 'id_column'
    """
    inferred = {}
    n_rows = len(df)

    for col in df.columns:
        series = df[col]
        non_null_count = series.count()
        unique_count = series.nunique(dropna=True)

        if non_null_count == 0:
            inferred[col] = "categorical_nominal"
            continue

        # ID detection: high cardinality string or sequential unique integers
        lower_col = col.lower()
        if (
            ("id" in lower_col or "uuid" in lower_col or "num" in lower_col or "code" in lower_col)
            and unique_count > 0.85 * n_rows
            and col != target_col
        ):
            inferred[col] = "id_column"
            continue

        # Check datetime
        if series.dtype == object:
            # Check if likely datetime
            sample = series.dropna().astype(str).head(50)
            try:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parsed = pd.to_datetime(sample, errors="coerce", dayfirst=True)
                if parsed.notnull().mean() > 0.90:
                    inferred[col] = "datetime"
                    continue
            except Exception:
                pass

        if pd.api.types.is_numeric_dtype(series):
            # Check discrete vs continuous
            if unique_count <= 10 and unique_count > 1:
                inferred[col] = "numeric_discrete"
            elif unique_count == 1:
                inferred[col] = "numeric_discrete"
            else:
                inferred[col] = "numeric_continuous"
        else:
            if unique_count > 25 and (unique_count / max(1, non_null_count) > 0.3):
                inferred[col] = "categorical_high_cardinality"
            else:
                inferred[col] = "categorical_nominal"

    return inferred


def compute_column_statistics(df: pd.DataFrame, col_types: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    """
    Computes comprehensive statistics for each column.
    """
    col_stats = {}
    n_rows = len(df)

    for col in df.columns:
        series = df[col]
        ctype = col_types.get(col, "unknown")
        missing_count = int(series.isnull().sum())
        missing_pct = round((missing_count / max(1, n_rows)) * 100, 2)
        unique_count = int(series.nunique(dropna=True))

        stat_record: Dict[str, Any] = {
            "name": col,
            "type": ctype,
            "dtype": str(series.dtype),
            "count": int(series.count()),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
        }

        if ctype in ["numeric_continuous", "numeric_discrete"]:
            valid_num = series.dropna().astype(float)
            if len(valid_num) > 0:
                mean_val = float(valid_num.mean())
                std_val = float(valid_num.std()) if len(valid_num) > 1 else 0.0
                min_val = float(valid_num.min())
                q1_val = float(valid_num.quantile(0.25))
                median_val = float(valid_num.median())
                q3_val = float(valid_num.quantile(0.75))
                max_val = float(valid_num.max())
                iqr_val = float(q3_val - q1_val)

                # Skewness & Kurtosis
                try:
                    skew_val = float(stats.skew(valid_num, nan_policy="omit"))
                    kurt_val = float(stats.kurtosis(valid_num, nan_policy="omit"))
                except Exception:
                    skew_val = 0.0
                    kurt_val = 0.0

                stat_record.update({
                    "mean": round(mean_val, 4),
                    "std": round(std_val, 4),
                    "min": round(min_val, 4),
                    "q1": round(q1_val, 4),
                    "median": round(median_val, 4),
                    "q3": round(q3_val, 4),
                    "max": round(max_val, 4),
                    "iqr": round(iqr_val, 4),
                    "skewness": round(skew_val, 4) if not np.isnan(skew_val) else 0.0,
                    "kurtosis": round(kurt_val, 4) if not np.isnan(kurt_val) else 0.0,
                })
        else:
            # Categorical statistics
            top_val = series.mode().iloc[0] if not series.empty and len(series.mode()) > 0 else "N/A"
            top_freq = int((series == top_val).sum()) if top_val != "N/A" else 0
            stat_record.update({
                "top": str(top_val),
                "frequency": top_freq,
                "frequency_pct": round((top_freq / max(1, n_rows)) * 100, 2)
            })

        col_stats[col] = stat_record

    return col_stats


def detect_anomalies(df: pd.DataFrame, col_types: Dict[str, str], col_stats: Dict[str, Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Detects statistical anomalies per feature:
    - Missing Values & severity (Low <5%, Medium 5-20%, High 20-60%, Severe >60%)
    - Outliers using IQR and Z-Score
    - Skewness anomalies (|skew| > 1.0)
    - High Cardinality
    - Zero/Near-zero variance
    - ID-like leak/noise
    """
    anomalies: Dict[str, List[Dict[str, Any]]] = {}

    for col, stat in col_stats.items():
        col_anomalies = []
        series = df[col]
        missing_pct = stat["missing_pct"]

        # Missing values
        if missing_pct > 0:
            severity = "low"
            if missing_pct > 60:
                severity = "critical"
            elif missing_pct > 20:
                severity = "high"
            elif missing_pct > 5:
                severity = "medium"

            col_anomalies.append({
                "type": "missing_values",
                "severity": severity,
                "metric": f"{missing_pct}% missing ({stat['missing_count']} rows)",
                "explanation": f"Contains {missing_pct}% missing values. "
                               + ("Severe loss of information; consider dropping." if severity == "critical" else "Requires imputation prior to modeling.")
            })

        # Constant column
        if stat["unique_count"] <= 1:
            col_anomalies.append({
                "type": "constant_feature",
                "severity": "critical",
                "metric": "Unique values = 1",
                "explanation": "Zero variance feature provides no discriminative signal to ML models."
            })

        # High cardinality for categorical
        if stat["type"] == "categorical_high_cardinality":
            col_anomalies.append({
                "type": "high_cardinality",
                "severity": "medium",
                "metric": f"Cardinality = {stat['unique_count']}",
                "explanation": "High cardinality categorical feature can cause combinatorial explosion if one-hot encoded; Target or Ordinal encoding recommended."
            })

        # ID Column
        if stat["type"] == "id_column":
            col_anomalies.append({
                "type": "id_column",
                "severity": "high",
                "metric": f"Unique ratio = {round(stat['unique_count']/max(1, len(df))*100, 1)}%",
                "explanation": "Feature behaves as an identifier or transaction code with high uniqueness. Prone to data leakage and overfitting."
            })

        # Numerical Outliers & Skewness
        if stat["type"] in ["numeric_continuous", "numeric_discrete"]:
            valid_num = series.dropna().astype(float)
            if len(valid_num) > 10:
                # IQR Outliers
                q1 = stat.get("q1", 0)
                q3 = stat.get("q3", 0)
                iqr = stat.get("iqr", 0)
                if iqr > 0:
                    lower_bound = q1 - 1.5 * iqr
                    upper_bound = q3 + 1.5 * iqr
                    iqr_outliers_count = int(((valid_num < lower_bound) | (valid_num > upper_bound)).sum())
                    iqr_outliers_pct = round((iqr_outliers_count / len(valid_num)) * 100, 2)

                    if iqr_outliers_count > 0:
                        col_anomalies.append({
                            "type": "iqr_outliers",
                            "severity": "high" if iqr_outliers_pct > 5 else "medium",
                            "metric": f"{iqr_outliers_count} IQR outliers ({iqr_outliers_pct}%)",
                            "lower_bound": round(lower_bound, 3),
                            "upper_bound": round(upper_bound, 3),
                            "explanation": f"{iqr_outliers_count} points fall outside Tukey fences [Q1 - 1.5*IQR, Q3 + 1.5*IQR]."
                        })

                # Z-Score Outliers (|Z| > 3)
                std = stat.get("std", 0)
                mean = stat.get("mean", 0)
                if std > 0:
                    z_scores = np.abs((valid_num - mean) / std)
                    z_outliers_count = int((z_scores > 3.0).sum())
                    z_outliers_pct = round((z_outliers_count / len(valid_num)) * 100, 2)

                    if z_outliers_count > 0:
                        col_anomalies.append({
                            "type": "zscore_outliers",
                            "severity": "high" if z_outliers_pct > 3 else "medium",
                            "metric": f"{z_outliers_count} extreme values (|Z| > 3)",
                            "explanation": f"{z_outliers_count} data points are located beyond 3 standard deviations from the mean."
                        })

                # Skewness
                skewness = stat.get("skewness", 0)
                if abs(skewness) > 1.0:
                    col_anomalies.append({
                        "type": "skewness",
                        "severity": "medium" if abs(skewness) < 2.0 else "high",
                        "metric": f"Skewness = {skewness}",
                        "explanation": f"Distribution is {'positively (right)' if skewness > 0 else 'negatively (left)'} skewed. Non-linear scaling or Power/Log transform is advised."
                    })

        anomalies[col] = col_anomalies

    return anomalies


def compute_correlations(df: pd.DataFrame, col_types: Dict[str, str], target_col: Optional[str] = None) -> Dict[str, Any]:
    """
    Computes Pearson and Spearman correlation matrices for numeric features,
    and calculates linear & rank correlation with the target variable if present.
    """
    numeric_cols = [c for c, t in col_types.items() if t in ["numeric_continuous", "numeric_discrete"]]
    if len(numeric_cols) < 2:
        return {"matrix": [], "columns": [], "target_correlations": []}

    num_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    
    # Pairwise Pearson
    corr_matrix = num_df.corr(method="pearson").round(3)
    corr_dict = []
    for r in numeric_cols:
        row_entry = {"feature": r}
        for c in numeric_cols:
            val = corr_matrix.loc[r, c] if r in corr_matrix.index and c in corr_matrix.columns else 0.0
            row_entry[c] = 0.0 if np.isnan(val) else float(val)
        corr_dict.append(row_entry)

    target_corrs = []
    if target_col and target_col in df.columns:
        target_series = pd.to_numeric(df[target_col], errors="coerce")
        if target_series.notnull().sum() > 5:
            for col in numeric_cols:
                if col == target_col:
                    continue
                valid_mask = num_df[col].notnull() & target_series.notnull()
                if valid_mask.sum() > 5:
                    p_corr, _ = stats.pearsonr(num_df.loc[valid_mask, col], target_series.loc[valid_mask])
                    s_corr, _ = stats.spearmanr(num_df.loc[valid_mask, col], target_series.loc[valid_mask])
                    target_corrs.append({
                        "feature": col,
                        "pearson": round(float(p_corr), 3) if not np.isnan(p_corr) else 0.0,
                        "spearman": round(float(s_corr), 3) if not np.isnan(s_corr) else 0.0,
                        "abs_pearson": round(abs(float(p_corr)), 3) if not np.isnan(p_corr) else 0.0
                    })
            target_corrs.sort(key=lambda x: x["abs_pearson"], reverse=True)

    return {
        "columns": numeric_cols,
        "matrix": corr_dict,
        "target_correlations": target_corrs
    }


def compute_distribution_chart_data(series: pd.Series, col_type: str, n_bins: int = 15) -> Dict[str, Any]:
    """
    Generates data ready for Recharts (binned histogram or categorical frequency).
    """
    cleaned = series.dropna()
    if len(cleaned) == 0:
        return {"type": "empty", "data": []}

    if col_type in ["numeric_continuous", "numeric_discrete"]:
        num_vals = cleaned.astype(float).values
        counts, bin_edges = np.histogram(num_vals, bins=min(n_bins, len(np.unique(num_vals))))
        chart_data = []
        for i in range(len(counts)):
            chart_data.append({
                "bin": f"{bin_edges[i]:.1f} - {bin_edges[i+1]:.1f}",
                "start": float(bin_edges[i]),
                "end": float(bin_edges[i+1]),
                "count": int(counts[i]),
                "frequency": int(counts[i])
            })
        
        # Five-number summary for boxplot
        q1 = float(np.percentile(num_vals, 25))
        median = float(np.median(num_vals))
        q3 = float(np.percentile(num_vals, 75))
        iqr = q3 - q1
        low_bound = q1 - 1.5 * iqr
        high_bound = q3 + 1.5 * iqr
        outliers = [float(x) for x in num_vals if x < low_bound or x > high_bound]
        
        boxplot = {
            "min": float(np.min(num_vals)),
            "q1": q1,
            "median": median,
            "q3": q3,
            "max": float(np.max(num_vals)),
            "outlier_count": len(outliers),
            "sample_outliers": outliers[:20]
        }

        return {"type": "numeric", "histogram": chart_data, "boxplot": boxplot}
    else:
        # Categorical top 10 categories
        val_counts = cleaned.astype(str).value_counts().head(10)
        chart_data = [{"category": str(k), "count": int(v)} for k, v in val_counts.items()]
        return {"type": "categorical", "bar": chart_data}


def full_eda_diagnostics(df: pd.DataFrame, target_col: Optional[str] = None) -> Dict[str, Any]:
    """
    Runs full domain-agnostic Exploratory Data Analysis diagnostics.
    """
    df_cleaned, conversions = preprocess_and_clean_dtypes(df)
    col_types = infer_column_types(df_cleaned, target_col)
    col_stats = compute_column_statistics(df_cleaned, col_types)
    anomalies = detect_anomalies(df_cleaned, col_types, col_stats)
    correlations = compute_correlations(df_cleaned, col_types, target_col)

    duplicate_rows_count = int(df.duplicated().sum())
    memory_usage_mb = round(float(df.memory_usage(deep=True).sum() / (1024 * 1024)), 2)

    # Global Anomaly Radar summary
    features_with_missing = sum(1 for c in col_stats.values() if c["missing_count"] > 0)
    features_with_outliers = sum(1 for a_list in anomalies.values() if any(a["type"] in ["iqr_outliers", "zscore_outliers"] for a in a_list))
    features_with_skew = sum(1 for a_list in anomalies.values() if any(a["type"] == "skewness" for a in a_list))

    radar_summary = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "duplicate_rows": duplicate_rows_count,
        "memory_usage_mb": memory_usage_mb,
        "features_with_missing": features_with_missing,
        "features_with_outliers": features_with_outliers,
        "features_with_skew": features_with_skew,
        "conversions_performed": conversions
    }

    return {
        "radar": radar_summary,
        "column_types": col_types,
        "column_stats": col_stats,
        "anomalies": anomalies,
        "correlations": correlations
    }

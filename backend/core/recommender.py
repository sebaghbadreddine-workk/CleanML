"""
recommender.py - Domain-Agnostic Preprocessing Recommendation Engine
Generates statistically grounded transformation strategies per feature.
"""

from typing import Dict, Any, List, Optional


def recommend_feature_pipeline(
    col_name: str,
    stat: Dict[str, Any],
    anomalies: List[Dict[str, Any]],
    target_col: Optional[str] = None,
    is_supervised: bool = True
) -> Dict[str, Any]:
    """
    Computes optimal preprocessing recommendations with statistical justifications.
    """
    ctype = stat.get("type", "unknown")
    missing_pct = stat.get("missing_pct", 0.0)
    unique_count = stat.get("unique_count", 0)
    skewness = abs(stat.get("skewness", 0.0))
    has_iqr_outliers = any(a["type"] == "iqr_outliers" for a in anomalies)
    has_z_outliers = any(a["type"] == "zscore_outliers" for a in anomalies)
    is_target = (col_name == target_col)

    # Defaults
    recommendation = {
        "feature": col_name,
        "type": ctype,
        "is_target": is_target,
        "imputation": "none",
        "scaling": "none",
        "encoding": "none",
        "outliers": "none",
        "drop": False,
        "justification": "Feature distribution is clean; no transformation required."
    }

    if is_target:
        recommendation["justification"] = "Target variable. Preserved without feature transformations."
        return {
            "recommendation": recommendation,
            "available_options": get_available_options(ctype, is_target=True)
        }

    # Case 1: ID Column or Constant Column
    if ctype == "id_column":
        recommendation.update({
            "drop": True,
            "imputation": "drop_column",
            "justification": f"High cardinality identifier ({unique_count} unique values). Dropping to eliminate artificial noise and prevent data leakage."
        })
        return {
            "recommendation": recommendation,
            "available_options": get_available_options(ctype)
        }

    if any(a["type"] == "constant_feature" for a in anomalies):
        recommendation.update({
            "drop": True,
            "imputation": "drop_column",
            "justification": "Constant feature with zero variance. Contains no discriminative information."
        })
        return {
            "recommendation": recommendation,
            "available_options": get_available_options(ctype)
        }

    # Case 2: Severe Missing Values (>60%)
    if missing_pct > 60.0:
        recommendation.update({
            "drop": True,
            "imputation": "drop_column",
            "justification": f"Critically high missing rate ({missing_pct}%). Imputation would introduce excessive synthetic bias. Dropping column recommended."
        })
        return {
            "recommendation": recommendation,
            "available_options": get_available_options(ctype)
        }

    justifications = []

    # Case 3: Numerical Features
    if ctype in ["numeric_continuous", "numeric_discrete"]:
        # Imputation
        if missing_pct > 0:
            if skewness > 1.0 or has_iqr_outliers:
                recommendation["imputation"] = "median"
                justifications.append(f"Median imputation selected for {missing_pct}% missing values because feature is skewed (skew={skewness:.2f}) or has outliers.")
            else:
                recommendation["imputation"] = "mean"
                justifications.append(f"Mean imputation selected for {missing_pct}% missing values in approximately normal distribution.")

        # Outliers
        if has_iqr_outliers or has_z_outliers:
            recommendation["outliers"] = "iqr_capping"
            justifications.append("Tukey IQR Capping (Winsorization) applied to bound extreme values within [Q1 - 1.5*IQR, Q3 + 1.5*IQR].")

        # Scaling
        if has_iqr_outliers or skewness > 1.0:
            recommendation["scaling"] = "robust"
            justifications.append("RobustScaler chosen: centers by median and scales by IQR to remain robust against skewness and extreme observations.")
        elif ctype == "numeric_continuous":
            recommendation["scaling"] = "standard"
            justifications.append("StandardScaler chosen: centers to zero mean and unit variance for optimal gradient convergence.")
        else:
            recommendation["scaling"] = "none"

    # Case 4: Categorical Features
    elif ctype in ["categorical_nominal", "categorical_high_cardinality"]:
        # Imputation
        if missing_pct > 0:
            if missing_pct > 15:
                recommendation["imputation"] = "constant"
                justifications.append(f"Constant imputation ('Missing') assigned because missingness ({missing_pct}%) may represent an informative missing category.")
            else:
                recommendation["imputation"] = "mode"
                justifications.append(f"Mode (most frequent value) imputation selected for {missing_pct}% missing categorical entries.")

        # Encoding
        if ctype == "categorical_high_cardinality":
            if is_supervised:
                recommendation["encoding"] = "target"
                justifications.append(f"Target Encoding chosen for high cardinality ({unique_count} categories) to prevent high-dimensional feature explosion.")
            else:
                recommendation["encoding"] = "ordinal"
                justifications.append(f"Ordinal Encoding chosen for high cardinality ({unique_count} categories) to preserve single-column representation.")
        else:
            if unique_count <= 10:
                recommendation["encoding"] = "onehot"
                justifications.append(f"One-Hot Encoding selected for nominal categorical feature with {unique_count} categories.")
            else:
                recommendation["encoding"] = "ordinal"
                justifications.append(f"Ordinal Encoding selected for moderate cardinality ({unique_count} categories).")

    # Case 5: Datetime
    elif ctype == "datetime":
        recommendation.update({
            "drop": True,
            "imputation": "drop_column",
            "justification": "Raw datetime feature. Recommendation: drop or extract cyclical components."
        })

    if justifications:
        recommendation["justification"] = " ".join(justifications)

    return {
        "recommendation": recommendation,
        "available_options": get_available_options(ctype)
    }


def get_available_options(ctype: str, is_target: bool = False) -> Dict[str, List[str]]:
    """
    Returns available dropdown choices per feature type.
    """
    if is_target:
        return {
            "imputation": ["none"],
            "scaling": ["none"],
            "encoding": ["none"],
            "outliers": ["none"]
        }

    if ctype in ["numeric_continuous", "numeric_discrete"]:
        return {
            "imputation": ["none", "median", "mean", "constant", "knn", "drop_column"],
            "scaling": ["none", "robust", "standard", "minmax"],
            "encoding": ["none"],
            "outliers": ["none", "iqr_capping", "zscore_capping"]
        }
    elif ctype in ["categorical_nominal", "categorical_high_cardinality"]:
        return {
            "imputation": ["none", "mode", "constant", "drop_column"],
            "scaling": ["none"],
            "encoding": ["none", "onehot", "target", "ordinal"],
            "outliers": ["none"]
        }
    else:
        return {
            "imputation": ["none", "drop_column"],
            "scaling": ["none"],
            "encoding": ["none"],
            "outliers": ["none"]
        }


def generate_all_recommendations(
    col_stats: Dict[str, Dict[str, Any]],
    anomalies: Dict[str, List[Dict[str, Any]]],
    target_col: Optional[str] = None,
    is_supervised: bool = True
) -> Dict[str, Any]:
    """
    Iterates over all features and produces recommendations dictionary.
    """
    results = {}
    for col_name, stat in col_stats.items():
        col_anom = anomalies.get(col_name, [])
        results[col_name] = recommend_feature_pipeline(
            col_name=col_name,
            stat=stat,
            anomalies=col_anom,
            target_col=target_col,
            is_supervised=is_supervised
        )
    return results


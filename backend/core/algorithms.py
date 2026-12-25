"""
algorithms.py - Algorithm Registry for CleanML V2
Defines supported algorithms (Decision Tree, Random Forest, Linear Regression/Ridge, Logistic Regression),
validated hyperparameter schemas, safe defaults, and bounded tuning spaces.
"""

from typing import Dict, Any, List, Optional
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression


ALGORITHM_REGISTRY: Dict[str, Dict[str, Any]] = {
    "decision_tree_classifier": {
        "id": "decision_tree_classifier",
        "display_name": "Decision Tree Classifier",
        "family": "decision_tree",
        "problem_types": ["classification"],
        "supports_proba": True,
        "supports_feature_importance": True,
        "supports_coefficients": False,
        "requires_scaling": False,
        "description": "Interpretable tree model that splits features into explicit decision rules.",
        "strengths": ["Highly interpretable rules", "Handles non-linear interactions", "No scaling required"],
        "limitations": ["Prone to overfitting if depth is unrestricted", "Sensitive to small data changes"],
        "default_params": {
            "max_depth": 6,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "criterion": "gini",
            "class_weight": "balanced",
        },
        "param_schema": [
            {
                "name": "max_depth",
                "label": "Max Tree Depth",
                "type": "int_or_none",
                "min": 1,
                "max": 30,
                "step": 1,
                "default": 6,
                "help": "Maximum depth of the tree. Lower values prevent overfitting.",
            },
            {
                "name": "min_samples_split",
                "label": "Min Samples Split",
                "type": "int",
                "min": 2,
                "max": 50,
                "step": 1,
                "default": 5,
                "help": "Minimum samples required to split an internal node.",
            },
            {
                "name": "min_samples_leaf",
                "label": "Min Samples Leaf",
                "type": "int",
                "min": 1,
                "max": 50,
                "step": 1,
                "default": 2,
                "help": "Minimum samples required at a leaf node.",
            },
            {
                "name": "criterion",
                "label": "Split Criterion",
                "type": "select",
                "options": ["gini", "entropy", "log_loss"],
                "default": "gini",
                "help": "Function to measure split quality.",
            },
            {
                "name": "class_weight",
                "label": "Class Weight",
                "type": "select",
                "options": ["none", "balanced"],
                "default": "balanced",
                "help": "'balanced' adjusts weights inversely proportional to class frequencies for imbalanced datasets.",
            },
        ],
        "guided_search_space": {
            "max_depth": [3, 6, 10],
            "min_samples_leaf": [2, 5],
        },
        "advanced_search_space": {
            "max_depth": [3, 5, 7, 10, 15, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 5, 10],
            "criterion": ["gini", "entropy"],
            "class_weight": [None, "balanced"],
        },
    },
    "random_forest_classifier": {
        "id": "random_forest_classifier",
        "display_name": "Random Forest Classifier",
        "family": "random_forest",
        "problem_types": ["classification"],
        "supports_proba": True,
        "supports_feature_importance": True,
        "supports_coefficients": False,
        "requires_scaling": False,
        "description": "Ensemble of decision trees trained on bootstrapped samples for strong tabular accuracy.",
        "strengths": ["Strong generalization on tabular data", "Resistant to overfitting vs single tree", "Provides feature importances"],
        "limitations": ["Less directly interpretable than a single tree", "Slower on very large datasets"],
        "default_params": {
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "bootstrap": True,
            "class_weight": "balanced",
        },
        "param_schema": [
            {
                "name": "n_estimators",
                "label": "Number of Trees",
                "type": "int",
                "min": 10,
                "max": 300,
                "step": 10,
                "default": 100,
                "help": "Number of trees in the forest. Capped at 300 for responsive local training.",
            },
            {
                "name": "max_depth",
                "label": "Max Tree Depth",
                "type": "int_or_none",
                "min": 2,
                "max": 30,
                "step": 1,
                "default": 10,
                "help": "Maximum depth per tree. Restricting depth controls variance.",
            },
            {
                "name": "min_samples_split",
                "label": "Min Samples Split",
                "type": "int",
                "min": 2,
                "max": 30,
                "step": 1,
                "default": 4,
                "help": "Minimum samples required to split an internal node.",
            },
            {
                "name": "min_samples_leaf",
                "label": "Min Samples Leaf",
                "type": "int",
                "min": 1,
                "max": 30,
                "step": 1,
                "default": 2,
                "help": "Minimum samples required at a leaf node.",
            },
            {
                "name": "max_features",
                "label": "Max Features per Split",
                "type": "select",
                "options": ["sqrt", "log2", "all"],
                "default": "sqrt",
                "help": "Subset of features considered when looking for the best split.",
            },
            {
                "name": "bootstrap",
                "label": "Bootstrap Sampling",
                "type": "bool",
                "default": True,
                "help": "Whether bootstrap samples are used when building trees.",
            },
            {
                "name": "class_weight",
                "label": "Class Weight",
                "type": "select",
                "options": ["none", "balanced", "balanced_subsample"],
                "default": "balanced",
                "help": "Handles imbalanced classes by weighting minority samples higher.",
            },
        ],
        "guided_search_space": {
            "n_estimators": [60],
            "max_depth": [6, 12],
            "min_samples_leaf": [2, 4],
        },
        "advanced_search_space": {
            "n_estimators": [50, 100, 180],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["sqrt", "log2"],
            "class_weight": [None, "balanced"],
        },
    },
    "xgboost_classifier": {
        "id": "xgboost_classifier",
        "display_name": "XGBoost Classifier",
        "family": "gradient_boosting",
        "problem_types": ["classification"],
        "supports_proba": True,
        "supports_feature_importance": True,
        "supports_coefficients": False,
        "requires_scaling": False,
        "description": "Gradient boosted decision trees offering strong performance on imbalanced tabular data.",
        "strengths": ["Top accuracy on tabular datasets", "Built-in positive-class weighting", "Handles non-linear interactions"],
        "limitations": ["More sensitive to hyperparameter tuning", "Less directly interpretable than a single tree"],
        "default_params": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "scale_pos_weight": 1.0,
        },
        "param_schema": [
            {
                "name": "n_estimators",
                "label": "Number of Trees",
                "type": "int",
                "min": 10,
                "max": 1000,
                "step": 10,
                "default": 300,
                "help": "Number of boosting rounds (trees).",
            },
            {
                "name": "learning_rate",
                "label": "Learning Rate",
                "type": "float",
                "min": 0.001,
                "max": 1.0,
                "step": 0.01,
                "default": 0.05,
                "help": "Step size shrinkage used to prevent overfitting.",
            },
            {
                "name": "max_depth",
                "label": "Max Tree Depth",
                "type": "int",
                "min": 1,
                "max": 15,
                "step": 1,
                "default": 6,
                "help": "Maximum depth of each boosted tree.",
            },
            {
                "name": "subsample",
                "label": "Row Subsample Ratio",
                "type": "float",
                "min": 0.1,
                "max": 1.0,
                "step": 0.05,
                "default": 0.9,
                "help": "Fraction of training rows sampled per tree.",
            },
            {
                "name": "colsample_bytree",
                "label": "Feature Subsample Ratio",
                "type": "float",
                "min": 0.1,
                "max": 1.0,
                "step": 0.05,
                "default": 0.9,
                "help": "Fraction of features sampled per tree.",
            },
            {
                "name": "scale_pos_weight",
                "label": "Scale Pos Weight",
                "type": "float",
                "min": 0.1,
                "max": 100.0,
                "step": 0.5,
                "default": 1.0,
                "help": "Weight of positive class. Do not combine high values with SMOTE (double correction).",
            },
        ],
        "guided_search_space": {},
        "advanced_search_space": {
            "n_estimators": [150, 300],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [4, 6],
            "subsample": [0.8, 1.0],
        },
    },
    "logistic_regression": {
        "id": "logistic_regression",
        "display_name": "Logistic Regression (Linear Classifier)",
        "family": "linear",
        "problem_types": ["classification"],
        "supports_proba": True,
        "supports_feature_importance": False,
        "supports_coefficients": True,
        "requires_scaling": True,
        "description": "Fast regularized linear classifier with interpretable feature coefficients and calibrated probabilities.",
        "strengths": ["Fast training & inference", "Interpretable directional coefficients", "Well-calibrated probabilities"],
        "limitations": ["Assumes linear decision boundary in transformed space", "Sensitive to unscaled features & multicollinearity"],
        "default_params": {
            "C": 1.0,
            "max_iter": 1000,
            "class_weight": "balanced",
        },
        "param_schema": [
            {
                "name": "C",
                "label": "Inverse Regularization (C)",
                "type": "float",
                "min": 0.01,
                "max": 100.0,
                "step": 0.1,
                "default": 1.0,
                "help": "Smaller values specify stronger L2 regularization.",
            },
            {
                "name": "max_iter",
                "label": "Max Iterations",
                "type": "int",
                "min": 100,
                "max": 3000,
                "step": 100,
                "default": 1000,
                "help": "Maximum solver iterations.",
            },
            {
                "name": "class_weight",
                "label": "Class Weight",
                "type": "select",
                "options": ["none", "balanced"],
                "default": "balanced",
                "help": "Adjusts class weights inversely to frequencies.",
            },
        ],
        "guided_search_space": {
            "C": [0.1, 1.0, 10.0],
        },
        "advanced_search_space": {
            "C": [0.01, 0.1, 1.0, 5.0, 20.0],
            "class_weight": [None, "balanced"],
        },
    },
    "decision_tree_regressor": {
        "id": "decision_tree_regressor",
        "display_name": "Decision Tree Regressor",
        "family": "decision_tree",
        "problem_types": ["regression"],
        "supports_proba": False,
        "supports_feature_importance": True,
        "supports_coefficients": False,
        "requires_scaling": False,
        "description": "Non-linear tree regressor producing piecewise-constant predictions from readable split rules.",
        "strengths": ["Captures non-linear thresholds", "Easy to inspect rules", "Invariant to monotonic feature scaling"],
        "limitations": ["Cannot extrapolate beyond training target range", "High variance if too deep"],
        "default_params": {
            "max_depth": 6,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "criterion": "squared_error",
        },
        "param_schema": [
            {
                "name": "max_depth",
                "label": "Max Tree Depth",
                "type": "int_or_none",
                "min": 1,
                "max": 30,
                "step": 1,
                "default": 6,
                "help": "Maximum depth of the tree.",
            },
            {
                "name": "min_samples_split",
                "label": "Min Samples Split",
                "type": "int",
                "min": 2,
                "max": 50,
                "step": 1,
                "default": 5,
                "help": "Minimum samples required to split an internal node.",
            },
            {
                "name": "min_samples_leaf",
                "label": "Min Samples Leaf",
                "type": "int",
                "min": 1,
                "max": 50,
                "step": 1,
                "default": 2,
                "help": "Minimum samples required at a leaf node.",
            },
            {
                "name": "criterion",
                "label": "Split Criterion",
                "type": "select",
                "options": ["squared_error", "friedman_mse", "absolute_error"],
                "default": "squared_error",
                "help": "Error criterion used to evaluate splits.",
            },
        ],
        "guided_search_space": {
            "max_depth": [3, 6, 10],
            "min_samples_leaf": [2, 5],
        },
        "advanced_search_space": {
            "max_depth": [3, 5, 8, 12, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 5, 10],
            "criterion": ["squared_error", "absolute_error"],
        },
    },
    "random_forest_regressor": {
        "id": "random_forest_regressor",
        "display_name": "Random Forest Regressor",
        "family": "random_forest",
        "problem_types": ["regression"],
        "supports_proba": False,
        "supports_feature_importance": True,
        "supports_coefficients": False,
        "requires_scaling": False,
        "description": "Ensemble of regression trees averaging predictions for smooth, accurate non-linear modeling.",
        "strengths": ["Handles non-linear patterns & interactions", "Strong out-of-the-box accuracy", "Robust to outliers"],
        "limitations": ["Cannot extrapolate outside min/max target range", "Less interpretable than linear regression"],
        "default_params": {
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "max_features": "all",
            "bootstrap": True,
        },
        "param_schema": [
            {
                "name": "n_estimators",
                "label": "Number of Trees",
                "type": "int",
                "min": 10,
                "max": 300,
                "step": 10,
                "default": 100,
                "help": "Number of trees in the forest.",
            },
            {
                "name": "max_depth",
                "label": "Max Tree Depth",
                "type": "int_or_none",
                "min": 2,
                "max": 30,
                "step": 1,
                "default": 10,
                "help": "Maximum depth per tree.",
            },
            {
                "name": "min_samples_split",
                "label": "Min Samples Split",
                "type": "int",
                "min": 2,
                "max": 30,
                "step": 1,
                "default": 4,
                "help": "Minimum samples required to split an internal node.",
            },
            {
                "name": "min_samples_leaf",
                "label": "Min Samples Leaf",
                "type": "int",
                "min": 1,
                "max": 30,
                "step": 1,
                "default": 2,
                "help": "Minimum samples required at a leaf node.",
            },
            {
                "name": "max_features",
                "label": "Max Features per Split",
                "type": "select",
                "options": ["all", "sqrt", "log2"],
                "default": "all",
                "help": "Number of features considered at each split ('all' = 1.0).",
            },
            {
                "name": "bootstrap",
                "label": "Bootstrap Sampling",
                "type": "bool",
                "default": True,
                "help": "Whether bootstrap samples are used.",
            },
        ],
        "guided_search_space": {
            "n_estimators": [60],
            "max_depth": [6, 12],
            "min_samples_leaf": [2, 4],
        },
        "advanced_search_space": {
            "n_estimators": [50, 100, 180],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["all", "sqrt", "log2"],
        },
    },
    "linear_regression": {
        "id": "linear_regression",
        "display_name": "Linear Regression",
        "family": "linear",
        "problem_types": ["regression"],
        "supports_proba": False,
        "supports_feature_importance": False,
        "supports_coefficients": True,
        "requires_scaling": True,
        "description": "Ordinary Least Squares linear model estimating direct additive feature effects.",
        "strengths": ["Fully transparent coefficients", "Fastest training", "Can extrapolate linear trends"],
        "limitations": ["Sensitive to multicollinearity & outliers", "No regularization tuning; consider Ridge when features are correlated"],
        "default_params": {
            "fit_intercept": True,
        },
        "param_schema": [
            {
                "name": "fit_intercept",
                "label": "Fit Intercept",
                "type": "bool",
                "default": True,
                "help": "Whether to calculate the intercept for this model.",
            },
        ],
        "guided_search_space": {},
        "advanced_search_space": {
            "fit_intercept": [True, False],
        },
    },
    "ridge_regressor": {
        "id": "ridge_regressor",
        "display_name": "Ridge Regression (Regularized Linear)",
        "family": "linear",
        "problem_types": ["regression"],
        "supports_proba": False,
        "supports_feature_importance": False,
        "supports_coefficients": True,
        "requires_scaling": True,
        "description": "L2-regularized linear regression that stabilizes coefficients under multicollinearity.",
        "strengths": ["Handles correlated features better than OLS", "Interpretable coefficients", "Tunable alpha regularization"],
        "limitations": ["Assumes linear relationship in transformed feature space", "Sensitive to unscaled features"],
        "default_params": {
            "alpha": 1.0,
            "fit_intercept": True,
        },
        "param_schema": [
            {
                "name": "alpha",
                "label": "L2 Regularization (alpha)",
                "type": "float",
                "min": 0.001,
                "max": 1000.0,
                "step": 0.5,
                "default": 1.0,
                "help": "Regularization strength; larger values shrink coefficients more aggressively.",
            },
            {
                "name": "fit_intercept",
                "label": "Fit Intercept",
                "type": "bool",
                "default": True,
                "help": "Whether to fit an intercept term.",
            },
        ],
        "guided_search_space": {
            "alpha": [0.1, 1.0, 10.0],
        },
        "advanced_search_space": {
            "alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0],
            "fit_intercept": [True, False],
        },
    },
}


def get_algorithms_for_problem_type(problem_type: str) -> List[Dict[str, Any]]:
    return [
        spec for spec in ALGORITHM_REGISTRY.values()
        if problem_type in spec["problem_types"]
    ]


def get_algorithm_spec(algorithm_id: str) -> Dict[str, Any]:
    if algorithm_id not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown algorithm ID: '{algorithm_id}'.")
    return ALGORITHM_REGISTRY[algorithm_id]


def normalize_algorithm_params(algorithm_id: str, problem_type: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Validates algorithm compatibility with problem_type and normalizes/bounds hyperparameters.
    """
    spec = get_algorithm_spec(algorithm_id)
    if problem_type not in spec["problem_types"]:
        raise ValueError(
            f"Algorithm '{spec['display_name']}' supports {spec['problem_types']}, not '{problem_type}'."
        )

    merged = dict(spec["default_params"])
    if params:
        for k, v in params.items():
            if k in merged or any(p["name"] == k for p in spec["param_schema"]):
                merged[k] = v

    schema_map = {p["name"]: p for p in spec["param_schema"]}
    cleaned: Dict[str, Any] = {}

    for key, val in merged.items():
        p_def = schema_map.get(key)
        if not p_def:
            continue
        ptype = p_def["type"]

        if ptype == "int":
            ival = int(val)
            if ival < p_def["min"] or ival > p_def["max"]:
                raise ValueError(f"Hyperparameter '{key}' must be between {p_def['min']} and {p_def['max']} (got {ival}).")
            cleaned[key] = ival
        elif ptype == "int_or_none":
            if val is None or str(val).lower() in ["none", "null", ""]:
                cleaned[key] = None
            else:
                ival = int(val)
                if ival < p_def["min"] or ival > p_def["max"]:
                    raise ValueError(f"Hyperparameter '{key}' must be between {p_def['min']} and {p_def['max']} or None (got {ival}).")
                cleaned[key] = ival
        elif ptype == "float":
            fval = float(val)
            if fval < p_def["min"] or fval > p_def["max"]:
                raise ValueError(f"Hyperparameter '{key}' must be between {p_def['min']} and {p_def['max']} (got {fval}).")
            cleaned[key] = fval
        elif ptype == "bool":
            if isinstance(val, str):
                cleaned[key] = val.lower() in ["true", "1", "yes"]
            else:
                cleaned[key] = bool(val)
        elif ptype == "select":
            if val is None and "none" in p_def["options"]:
                cleaned[key] = None
            else:
                if val not in p_def["options"] and not (val is None and "none" in p_def["options"]):
                    raise ValueError(f"Hyperparameter '{key}' must be one of {p_def['options']} (got {val}).")
                cleaned[key] = None if val == "none" else val

    return cleaned


def _sklearn_param_translate(algorithm_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(params)
    if out.get("max_features") == "all":
        out["max_features"] = 1.0
    if out.get("class_weight") == "none":
        out["class_weight"] = None
    return out


def build_estimator(
    algorithm_id: str,
    problem_type: str,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
    n_jobs: int = 1,
):
    cleaned = normalize_algorithm_params(algorithm_id, problem_type, params)
    sk_params = _sklearn_param_translate(algorithm_id, cleaned)

    if algorithm_id == "decision_tree_classifier":
        return DecisionTreeClassifier(random_state=random_state, **sk_params)
    if algorithm_id == "random_forest_classifier":
        return RandomForestClassifier(random_state=random_state, n_jobs=n_jobs, **sk_params)
    if algorithm_id == "logistic_regression":
        return LogisticRegression(random_state=random_state, **sk_params)
    if algorithm_id == "xgboost_classifier":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ValueError("XGBoost is not installed. Install it with: pip install xgboost") from exc
        return XGBClassifier(
            random_state=random_state,
            n_jobs=n_jobs,
            eval_metric="logloss",
            verbosity=0,
            **sk_params,
        )
    if algorithm_id == "decision_tree_regressor":
        return DecisionTreeRegressor(random_state=random_state, **sk_params)
    if algorithm_id == "random_forest_regressor":
        return RandomForestRegressor(random_state=random_state, n_jobs=n_jobs, **sk_params)
    if algorithm_id == "linear_regression":
        return LinearRegression(**sk_params)
    if algorithm_id == "ridge_regressor":
        return Ridge(random_state=random_state, **sk_params)

    raise ValueError(f"No estimator factory implemented for '{algorithm_id}'.")


def get_search_space(algorithm_id: str, guided: bool = True) -> Dict[str, List[Any]]:
    spec = get_algorithm_spec(algorithm_id)
    raw_space = spec["guided_search_space"] if guided else spec["advanced_search_space"]
    # Translate 'all' -> 1.0 for sklearn estimator parameter grid
    translated = {}
    for k, vals in raw_space.items():
        translated[k] = [1.0 if (k == "max_features" and v == "all") else v for v in vals]
    return translated

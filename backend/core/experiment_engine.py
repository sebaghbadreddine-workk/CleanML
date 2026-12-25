"""
experiment_engine.py - Core ML Experiment Engine for CleanML V2
Orchestrates immutable experiment snapshots, raw/minimal baselines,
Guided & Advanced training runs, cross-validation, model insights,
and explicit final Test evaluation.
"""

import uuid
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import export_text

from core.analyzer import preprocess_and_clean_dtypes, infer_column_types, compute_column_statistics
from core.metrics import (
    detect_problem_type,
    detect_leakage_and_data_warnings,
    compute_classification_metrics,
    compute_regression_metrics,
    is_metric_higher_better,
)
from core.algorithms import get_algorithm_spec, normalize_algorithm_params
from core.feature_engineering import (
    validate_engineered_features,
    recommend_guided_feature_engineering,
)
from core.feature_selection import FeatureSelectionConfig
from core.sklearn_pipeline import build_full_ml_pipeline
from core.tuning import TuningConfig, run_cv_and_tuning


class ExperimentRecord(BaseModel):
    experiment_id: str
    project_id: str
    name: str
    mode: str  # "guided" | "advanced" | "baseline"
    status: str  # "queued" | "running" | "completed" | "failed" | "cancelled"
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None

    dataset_fingerprint: str
    train_shape: Tuple[int, int]
    test_shape: Tuple[int, int]
    target_col: str
    problem_type: str
    primary_metric: str
    split_config: Dict[str, Any]

    preprocessing_config: Dict[str, Dict[str, Any]]
    engineered_features: List[Dict[str, Any]] = Field(default_factory=list)
    feature_selection_config: Dict[str, Any] = Field(default_factory=dict)

    input_feature_count: int = 0
    engineered_feature_count: int = 0
    selected_feature_count: int = 0
    selected_features: List[str] = Field(default_factory=list)
    removed_features: List[str] = Field(default_factory=list)

    algorithm_id: str
    algorithm_name: str
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    tuning_config: Dict[str, Any] = Field(default_factory=dict)
    tuning_result: Dict[str, Any] = Field(default_factory=dict)

    cv_folds: int = 5
    cv_metrics: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    test_metrics: Optional[Dict[str, Any]] = None
    test_evaluated_at: Optional[str] = None

    duration_seconds: float = 0.0
    feature_importances: List[Dict[str, Any]] = Field(default_factory=list)
    aggregated_importances: List[Dict[str, Any]] = Field(default_factory=list)
    coefficients: List[Dict[str, Any]] = Field(default_factory=list)
    tree_summary: Optional[Dict[str, Any]] = None

    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    artifact_id: Optional[str] = None
    input_schema: List[Dict[str, Any]] = Field(default_factory=list)
    classes: Optional[List[Any]] = None
    positive_label: Optional[Any] = None

    is_baseline: bool = False
    is_recommended: bool = False
    is_champion: bool = False
    is_deployed: bool = False

    smote_enabled: bool = False
    smote_ratio: float = 0.3
    smote_summary: Optional[Dict[str, Any]] = None


class TrainedPipelineWrapper:
    """
    Wraps the full fitted sklearn Pipeline plus optional LabelEncoder for classification
    so prediction outputs always restore original class labels (e.g. 'fraud'/'not_fraud' or 0/1).
    """

    def __init__(
        self,
        pipeline: Any,
        target_col: str,
        problem_type: str,
        expected_columns: List[str],
        label_encoder: Optional[LabelEncoder] = None,
        classes: Optional[List[Any]] = None,
    ):
        self.pipeline = pipeline
        self.target_col = target_col
        self.problem_type = problem_type
        self.expected_columns = expected_columns
        self.label_encoder = label_encoder
        self.classes = classes

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        preds = self.pipeline.predict(df)
        if self.label_encoder is not None:
            return self.label_encoder.inverse_transform(preds.astype(int))
        return preds

    def predict_proba(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        if hasattr(self.pipeline, "predict_proba"):
            return self.pipeline.predict_proba(df)
        return None


def compute_dataset_fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(f"{df.shape}|{list(df.columns)}".encode("utf-8"))
    head_csv = df.head(20).to_csv(index=False).encode("utf-8", errors="ignore")
    h.update(head_csv)
    return h.hexdigest()[:16]


def build_input_schema(
    train_raw_df: pd.DataFrame,
    col_types: Dict[str, str],
    col_stats: Dict[str, Dict[str, Any]],
    target_col: Optional[str] = None,
) -> List[Dict[str, Any]]:
    schema: List[Dict[str, Any]] = []
    for col in train_raw_df.columns:
        if col == target_col:
            continue
        stat = col_stats.get(col, {})
        ctype = col_types.get(col, "categorical_nominal")
        series = train_raw_df[col].dropna()
        example = None
        if len(series) > 0:
            val = series.iloc[0]
            example = float(val) if isinstance(val, (np.floating,)) else int(val) if isinstance(val, (np.integer,)) else str(val)

        field_info: Dict[str, Any] = {
            "name": col,
            "semantic_type": ctype,
            "input_kind": "number" if ctype.startswith("numeric") else "text",
            "required": False,  # Pipeline imputes missing values with a warning
            "missing_pct_in_train": stat.get("missing_pct", 0.0),
            "example": example,
        }
        if ctype.startswith("numeric"):
            field_info["min"] = stat.get("min")
            field_info["max"] = stat.get("max")
        else:
            unique_vals = [str(v) for v in series.unique()[:30]]
            field_info["allowed_categories"] = unique_vals
            field_info["total_categories"] = int(series.nunique())

        schema.append(field_info)
    return schema


def extract_model_insights(fitted_pipeline: Any, algorithm_id: str) -> Dict[str, Any]:
    """
    Extracts feature importances (expanded & aggregated back to origin features),
    linear coefficients, and Decision Tree structural summaries.
    """
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    selector = fitted_pipeline.named_steps["feature_selector"]
    estimator = fitted_pipeline.named_steps["model"]

    selected_names = list(getattr(selector, "selected_features_", []))
    origin_map = getattr(preprocessor, "origin_map_", {})

    expanded_importances: List[Dict[str, Any]] = []
    aggregated_importances: List[Dict[str, Any]] = []
    coefficients: List[Dict[str, Any]] = []
    tree_summary: Optional[Dict[str, Any]] = None

    if hasattr(estimator, "feature_importances_") and len(selected_names) == len(estimator.feature_importances_):
        raw_imps = estimator.feature_importances_
        expanded_importances = sorted(
            [{"feature": n, "importance": round(float(v), 5)} for n, v in zip(selected_names, raw_imps)],
            key=lambda x: x["importance"],
            reverse=True,
        )
        agg: Dict[str, float] = {}
        for n, v in zip(selected_names, raw_imps):
            orig = origin_map.get(n, n)
            agg[orig] = agg.get(orig, 0.0) + float(v)
        aggregated_importances = sorted(
            [{"feature": k, "importance": round(v, 5)} for k, v in agg.items()],
            key=lambda x: x["importance"],
            reverse=True,
        )

    if hasattr(estimator, "coef_"):
        coef_arr = np.asarray(estimator.coef_, dtype=float)
        if coef_arr.ndim == 2:
            # For binary logistic regression shape is (1, n_features), for multiclass (n_classes, n_features)
            weights = coef_arr[0] if coef_arr.shape[0] == 1 else np.mean(np.abs(coef_arr), axis=0)
        else:
            weights = coef_arr

        if len(selected_names) == len(weights):
            coefficients = sorted(
                [
                    {
                        "feature": n,
                        "origin_feature": origin_map.get(n, n),
                        "coefficient": round(float(w), 5),
                        "abs_coefficient": round(abs(float(w)), 5),
                    }
                    for n, w in zip(selected_names, weights)
                ],
                key=lambda x: x["abs_coefficient"],
                reverse=True,
            )
            agg: Dict[str, float] = {}
            for n, w in zip(selected_names, weights):
                orig = origin_map.get(n, n)
                agg[orig] = agg.get(orig, 0.0) + abs(float(w))
            total_w = sum(agg.values()) or 1.0
            aggregated_importances = sorted(
                [{"feature": k, "importance": round(v / total_w, 5)} for k, v in agg.items()],
                key=lambda x: x["importance"],
                reverse=True,
            )

    if algorithm_id in ("decision_tree_classifier", "decision_tree_regressor"):
        try:
            rules_text = export_text(estimator, feature_names=selected_names, max_depth=4)
            tree_summary = {
                "depth": int(estimator.get_depth()),
                "n_leaves": int(estimator.get_n_leaves()),
                "rules_preview": rules_text[:3000],
            }
        except Exception:
            tree_summary = {
                "depth": int(estimator.get_depth()),
                "n_leaves": int(estimator.get_n_leaves()),
                "rules_preview": None,
            }

    return {
        "feature_importances": expanded_importances[:30],
        "aggregated_importances": aggregated_importances[:25],
        "coefficients": coefficients[:30],
        "tree_summary": tree_summary,
    }


def _prepare_target(train_df: pd.DataFrame, target_col: str, problem_type: str):
    """
    Drops rows with missing target and encodes classification labels cleanly while preserving originals.
    """
    valid_mask = train_df[target_col].notna()
    clean_df = train_df.loc[valid_mask].copy()
    y_raw = clean_df[target_col].values
    X_df = clean_df.drop(columns=[target_col])

    if problem_type == "classification":
        le = LabelEncoder()
        y_enc = le.fit_transform(y_raw)
        # Convert numpy scalar classes to python native types for JSON serialization
        classes = [
            int(c) if isinstance(c, np.integer) else float(c) if isinstance(c, np.floating) else str(c)
            for c in le.classes_
        ]
        return X_df, y_enc, le, classes
    return X_df, y_raw.astype(float), None, None


def run_experiment(
    project_id: str,
    train_raw_df: pd.DataFrame,
    test_raw_df: pd.DataFrame,
    target_col: str,
    problem_info: Dict[str, Any],
    preprocessing_config: Dict[str, Dict[str, Any]],
    algorithm_id: str,
    hyperparameters: Optional[Dict[str, Any]] = None,
    engineered_features: Optional[List[Dict[str, Any]]] = None,
    feature_selection_config: Optional[Dict[str, Any]] = None,
    tuning_config: Optional[Dict[str, Any]] = None,
    primary_metric: Optional[str] = None,
    name: Optional[str] = None,
    mode: str = "advanced",
    split_config: Optional[Dict[str, Any]] = None,
    col_types: Optional[Dict[str, str]] = None,
    col_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    is_baseline: bool = False,
    is_recommended: bool = False,
    random_state: int = 42,
    smote_enabled: bool = False,
    smote_ratio: float = 0.3,
) -> Tuple[ExperimentRecord, TrainedPipelineWrapper]:
    """
    Executes a single immutable experiment strictly on train_raw_df (test_raw_df is NEVER fitted or evaluated here).
    """
    if not problem_info.get("is_valid_for_training", False):
        raise ValueError(problem_info.get("reason", "Dataset is not valid for supervised training."))

    problem_type = problem_info["problem_type"]
    eff_primary = primary_metric or problem_info["recommended_primary_metric"]
    alg_spec = get_algorithm_spec(algorithm_id)
    norm_params = normalize_algorithm_params(algorithm_id, problem_type, hyperparameters)

    # Validate engineered features against input columns
    expected_cols = [c for c in train_raw_df.columns if c != target_col]
    inferred_types = col_types or infer_column_types(train_raw_df, target_col=target_col)
    stats_map = col_stats or compute_column_statistics(train_raw_df, inferred_types)

    validated_fe = validate_engineered_features(
        engineered_features or [],
        available_columns=expected_cols,
        col_types=inferred_types,
        target_col=target_col,
    )
    fe_dicts = [s.model_dump() for s in validated_fe]

    fs_obj = FeatureSelectionConfig(**(feature_selection_config or {}))
    fs_dict = fs_obj.model_dump()
    tune_obj = TuningConfig(**(tuning_config or {}))
    tune_dict = tune_obj.model_dump()

    # Check leakage & data warnings
    included_for_warning = fs_obj.included_features if fs_obj.included_features else [
        c for c in expected_cols
        if not preprocessing_config.get(c, {}).get("drop", False)
        and preprocessing_config.get(c, {}).get("imputation") != "drop_column"
    ]
    data_warnings = detect_leakage_and_data_warnings(
        train_df=train_raw_df,
        test_df=test_raw_df,
        target_col=target_col,
        col_types=inferred_types,
        feature_cols=included_for_warning,
    )
    warning_msgs = [w["message"] for w in data_warnings]

    # Prepare numeric columns list for schema coercer
    numeric_cols = [
        c for c, t in inferred_types.items()
        if t.startswith("numeric") and c != target_col
    ]

    X_train, y_train, label_encoder, classes = _prepare_target(train_raw_df, target_col, problem_type)

    # Determine positive label index for binary classification scorers
    pos_label_idx = 1
    is_binary = bool(problem_info.get("is_binary", False))
    pos_label_orig = problem_info.get("positive_label")
    if problem_type == "classification" and is_binary and label_encoder is not None and pos_label_orig is not None:
        try:
            # Match original positive label in le.classes_
            for idx, cls_val in enumerate(label_encoder.classes_):
                if str(cls_val) == str(pos_label_orig):
                    pos_label_idx = idx
                    break
        except Exception:
            pos_label_idx = 1

    pipeline = build_full_ml_pipeline(
        expected_columns=expected_cols,
        numeric_columns=numeric_cols,
        target_col=target_col,
        problem_type=problem_type,
        preprocessing_config=preprocessing_config,
        engineered_features=fe_dicts,
        feature_selection_config=fs_dict,
        algorithm_id=algorithm_id,
        hyperparameters=norm_params,
        requires_scaling=alg_spec["requires_scaling"],
        random_state=random_state,
        smote_enabled=smote_enabled,
        smote_ratio=smote_ratio,
    )

    exp_id = f"exp_{uuid.uuid4().hex[:10]}"
    created_ts = datetime.now(timezone.utc).isoformat()
    started_ts = created_ts
    exp_name = name or f"{alg_spec['display_name']} ({mode})"

    cv_output = run_cv_and_tuning(
        pipeline=pipeline,
        X_train=X_train,
        y_train=y_train,
        algorithm_id=algorithm_id,
        problem_type=problem_type,
        primary_metric=eff_primary,
        tuning_config=tune_obj,
        is_binary=is_binary,
        pos_label_idx=pos_label_idx,
        guided=(mode == "guided"),
    )

    fitted_pipe = cv_output["fitted_pipeline"]
    finished_ts = datetime.now(timezone.utc).isoformat()

    # Collect runtime warnings from pipeline steps
    fe_step = fitted_pipe.named_steps["feature_engineering"]
    prep_step = fitted_pipe.named_steps["preprocessor"]
    sel_step = fitted_pipe.named_steps["feature_selector"]

    warning_msgs.extend(getattr(fe_step, "warnings_", []))
    warning_msgs.extend(getattr(fe_step, "transform_warnings_", []))
    warning_msgs.extend(getattr(prep_step, "warnings_", []))
    warning_msgs.extend(getattr(sel_step, "selection_warnings_", []))
    warning_msgs.extend(cv_output["warnings"])

    smote_summary = None
    if smote_enabled and "smote" in fitted_pipe.named_steps:
        smote_step = fitted_pipe.named_steps["smote"]
        warning_msgs.extend(getattr(smote_step, "warnings_", []))

        def _restore_keys(counts_dict):
            if not counts_dict:
                return {}
            out = {}
            for k, v in counts_dict.items():
                if label_encoder is not None:
                    try:
                        out[str(label_encoder.inverse_transform([int(k)])[0])] = int(v)
                        continue
                    except Exception:
                        pass
                out[str(k)] = int(v)
            return out

        smote_summary = {
            "sampler_used": getattr(smote_step, "sampler_used_", "SMOTE"),
            "k_neighbors": getattr(smote_step, "effective_k_neighbors_", None),
            "class_counts_before": _restore_keys(getattr(smote_step, "before_counts_", {})),
            "class_counts_after": _restore_keys(getattr(smote_step, "after_counts_", {})),
        }

    # Deduplicate warnings preserving order
    unique_warnings = list(dict.fromkeys(warning_msgs))

    insights = extract_model_insights(fitted_pipe, algorithm_id)
    input_schema = build_input_schema(train_raw_df, inferred_types, stats_map, target_col=target_col)

    final_params = dict(norm_params)
    if cv_output["tuning_summary"].get("best_params"):
        final_params.update(cv_output["tuning_summary"]["best_params"])

    selected_feats = list(getattr(sel_step, "selected_features_", []))
    removed_feats = list(getattr(sel_step, "removed_features_", []))

    record = ExperimentRecord(
        experiment_id=exp_id,
        project_id=project_id,
        name=exp_name,
        mode=mode,
        status="completed",
        created_at=created_ts,
        started_at=started_ts,
        finished_at=finished_ts,
        dataset_fingerprint=compute_dataset_fingerprint(train_raw_df),
        train_shape=(int(train_raw_df.shape[0]), int(train_raw_df.shape[1])),
        test_shape=(int(test_raw_df.shape[0]), int(test_raw_df.shape[1])),
        target_col=target_col,
        problem_type=problem_type,
        primary_metric=eff_primary,
        split_config=split_config or {"test_size": 0.20, "random_state": random_state, "stratified": problem_type == "classification"},
        preprocessing_config=preprocessing_config,
        engineered_features=fe_dicts,
        feature_selection_config=fs_dict,
        input_feature_count=len(expected_cols),
        engineered_feature_count=len(getattr(fe_step, "generated_columns_", [])),
        selected_feature_count=len(selected_feats),
        selected_features=selected_feats,
        removed_features=removed_feats,
        algorithm_id=algorithm_id,
        algorithm_name=alg_spec["display_name"],
        hyperparameters=final_params,
        tuning_config=tune_dict,
        tuning_result=cv_output["tuning_summary"],
        cv_folds=cv_output["cv_folds"],
        cv_metrics=cv_output["cv_metrics"],
        test_metrics=None,  # Strictly empty until explicit final evaluation!
        test_evaluated_at=None,
        duration_seconds=cv_output["duration_seconds"],
        feature_importances=insights["feature_importances"],
        aggregated_importances=insights["aggregated_importances"],
        coefficients=insights["coefficients"],
        tree_summary=insights["tree_summary"],
        warnings=unique_warnings,
        errors=[],
        artifact_id=f"art_{exp_id}",
        input_schema=input_schema,
        classes=classes,
        positive_label=pos_label_orig,
        is_baseline=is_baseline,
        is_recommended=is_recommended,
        is_champion=False,
        is_deployed=False,
        smote_enabled=smote_enabled,
        smote_ratio=float(smote_ratio),
        smote_summary=smote_summary,
    )

    wrapper = TrainedPipelineWrapper(
        pipeline=fitted_pipe,
        target_col=target_col,
        problem_type=problem_type,
        expected_columns=expected_cols,
        label_encoder=label_encoder,
        classes=classes,
    )
    return record, wrapper


def create_raw_baseline_experiment(
    project_id: str,
    train_raw_df: pd.DataFrame,
    test_raw_df: pd.DataFrame,
    target_col: str,
    problem_info: Dict[str, Any],
    algorithm_id: Optional[str] = None,
    primary_metric: Optional[str] = None,
    cv_folds: int = 5,
    split_config: Optional[Dict[str, Any]] = None,
    col_types: Optional[Dict[str, str]] = None,
    col_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    random_state: int = 42,
) -> Tuple[ExperimentRecord, TrainedPipelineWrapper]:
    """
    Fair minimal-preprocessing baseline:
    - Uses ONLY median/mode imputation and One-Hot encoding (required for sklearn to run)
    - No outlier clipping, no scaling (unless linear algorithm strictly requires it), no dropping IDs/skew transforms, no FE, no FS.
    - Uses the exact same Train/Test split, CV folds, and primary metric.
    """
    problem_type = problem_info["problem_type"]
    if algorithm_id is None:
        algorithm_id = "random_forest_classifier" if problem_type == "classification" else "random_forest_regressor"

    inferred_types = col_types or infer_column_types(train_raw_df, target_col=target_col)
    minimal_prep: Dict[str, Dict[str, Any]] = {}
    for col in train_raw_df.columns:
        if col == target_col:
            continue
        ctype = inferred_types.get(col, "categorical_nominal")
        if ctype.startswith("numeric"):
            minimal_prep[col] = {
                "feature": col,
                "type": ctype,
                "imputation": "median",
                "scaling": "none",
                "encoding": "none",
                "outliers": "none",
                "drop": False,
            }
        elif ctype == "datetime":
            minimal_prep[col] = {
                "feature": col,
                "type": ctype,
                "imputation": "drop_column",
                "scaling": "none",
                "encoding": "none",
                "outliers": "none",
                "drop": True,
            }
        else:
            minimal_prep[col] = {
                "feature": col,
                "type": ctype,
                "imputation": "mode",
                "scaling": "none",
                "encoding": "onehot",
                "outliers": "none",
                "drop": False,
            }

    return run_experiment(
        project_id=project_id,
        train_raw_df=train_raw_df,
        test_raw_df=test_raw_df,
        target_col=target_col,
        problem_info=problem_info,
        preprocessing_config=minimal_prep,
        algorithm_id=algorithm_id,
        hyperparameters=None,
        engineered_features=[],
        feature_selection_config={"mode": "keep_all"},
        tuning_config={"method": "none", "cv_folds": cv_folds, "random_state": random_state},
        primary_metric=primary_metric,
        name=f"Minimal-Preprocessing Baseline ({get_algorithm_spec(algorithm_id)['display_name']})",
        mode="baseline",
        split_config=split_config,
        col_types=inferred_types,
        col_stats=col_stats,
        is_baseline=True,
        is_recommended=False,
        random_state=random_state,
    )


def evaluate_experiment_on_test(
    experiment: ExperimentRecord,
    wrapper: TrainedPipelineWrapper,
    test_raw_df: pd.DataFrame,
) -> ExperimentRecord:
    """
    Explicit final evaluation on the untouched 20% Test partition.
    """
    target_col = experiment.target_col
    valid_mask = test_raw_df[target_col].notna()
    test_clean = test_raw_df.loc[valid_mask].copy()
    if len(test_clean) == 0:
        raise ValueError("Test partition contains no non-null target values for evaluation.")

    y_true = test_clean[target_col].values
    X_test = test_clean.drop(columns=[target_col])

    y_pred = wrapper.predict(X_test)
    if experiment.problem_type == "classification":
        y_proba = wrapper.predict_proba(X_test)
        # Ensure y_true matches class string/numeric type of wrapper.classes
        if wrapper.classes is not None and all(isinstance(c, str) for c in wrapper.classes):
            y_true_eval = np.array([str(v) for v in y_true])
            y_pred_eval = np.array([str(v) for v in y_pred])
        else:
            y_true_eval = y_true
            y_pred_eval = y_pred
        metrics = compute_classification_metrics(
            y_true=y_true_eval,
            y_pred=y_pred_eval,
            y_proba=y_proba,
            classes=wrapper.classes,
            pos_label=experiment.positive_label,
        )
    else:
        metrics = compute_regression_metrics(y_true=y_true.astype(float), y_pred=y_pred.astype(float))

    experiment.test_metrics = metrics
    experiment.test_evaluated_at = datetime.now(timezone.utc).isoformat()
    return experiment


def build_guided_plan(
    train_raw_df: pd.DataFrame,
    target_col: str,
    preprocessing_config: Dict[str, Dict[str, Any]],
    problem_info: Optional[Dict[str, Any]] = None,
    col_types: Optional[Dict[str, str]] = None,
    col_stats: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Produces a plain-language Guided Mode plan without training any models yet.
    """
    p_info = problem_info or detect_problem_type(train_raw_df, target_col=target_col)
    if not p_info.get("is_valid_for_training", False):
        return {
            "can_train": False,
            "problem_info": p_info,
            "reason": p_info.get("reason"),
        }

    inferred_types = col_types or infer_column_types(train_raw_df, target_col=target_col)
    stats_map = col_stats or compute_column_statistics(train_raw_df, inferred_types)

    dropped_cols = [
        c for c, cfg in preprocessing_config.items()
        if cfg.get("drop", False) or cfg.get("imputation") == "drop_column"
    ]
    fe_recs = recommend_guided_feature_engineering(
        train_df=train_raw_df,
        col_types=inferred_types,
        col_stats=stats_map,
        target_col=target_col,
        dropped_cols=dropped_cols,
    )

    n_rows, n_cols = train_raw_df.shape
    problem_type = p_info["problem_type"]

    # Conservative Feature Selection recommendation
    if n_cols + len(fe_recs) > 25:
        fs_rec = {
            "mode": "correlation_filter",
            "correlation_threshold": 0.92,
        }
        fs_reason = "Dataset has >25 prepared/engineered features; removing redundant highly correlated numeric features."
    else:
        fs_rec = {"mode": "keep_all"}
        fs_reason = "Feature count is compact; keeping all cleaned and engineered features to avoid discarding useful signal."

    if problem_type == "classification":
        candidates = [
            {
                "algorithm_id": "random_forest_classifier",
                "display_name": "Random Forest Classifier",
                "tuning": {"method": "grid", "n_iter": 4, "cv_folds": 5},
                "why": "Strong ensemble baseline for mixed tabular features with built-in feature importance (60 trees, compact grid).",
            },
            {
                "algorithm_id": "decision_tree_classifier",
                "display_name": "Decision Tree Classifier",
                "tuning": {"method": "grid", "n_iter": 6, "cv_folds": 5},
                "why": "Fast, transparent rule-based baseline to compare against ensemble complexity.",
            },
            {
                "algorithm_id": "logistic_regression",
                "display_name": "Logistic Regression",
                "tuning": {"method": "grid", "n_iter": 3, "cv_folds": 5},
                "why": "Regularized linear classifier testing whether linear feature combinations perform best.",
            },
        ]
    else:
        candidates = [
            {
                "algorithm_id": "random_forest_regressor",
                "display_name": "Random Forest Regressor",
                "tuning": {"method": "grid", "n_iter": 4, "cv_folds": 5},
                "why": "Captures non-linear relationships and interactions across tabular features (60 trees, compact grid).",
            },
            {
                "algorithm_id": "ridge_regressor",
                "display_name": "Ridge Regression (Regularized Linear)",
                "tuning": {"method": "grid", "n_iter": 3, "cv_folds": 5},
                "why": "Interpretable linear model with L2 regularization to stabilize correlated predictors.",
            },
            {
                "algorithm_id": "decision_tree_regressor",
                "display_name": "Decision Tree Regressor",
                "tuning": {"method": "grid", "n_iter": 6, "cv_folds": 5},
                "why": "Simple rule-based tree regressor providing an interpretable non-linear benchmark.",
            },
        ]

    cv_folds = 5
    # Baseline: 1 config * 5 folds + 1 final fit = 6 fits
    # Each tuned candidate: n_configs * 5 folds + 1 refit + 5 secondary CV fits
    baseline_fits = cv_folds + 1
    candidate_configs = sum(c["tuning"]["n_iter"] for c in candidates)
    candidate_fits = sum(c["tuning"]["n_iter"] * cv_folds + 1 + cv_folds for c in candidates)
    total_configs = 1 + candidate_configs
    total_fits = baseline_fits + candidate_fits

    effort = (
        f"Time varies with dataset and hardware "
        f"({total_configs} configs • {cv_folds}-fold CV • {total_fits} pipeline fits, single-threaded for stability)"
    )

    return {
        "can_train": True,
        "problem_info": p_info,
        "primary_metric": p_info["recommended_primary_metric"],
        "primary_metric_reason": p_info["primary_metric_reason"],
        "recommended_feature_engineering": fe_recs,
        "recommended_feature_selection": fs_rec,
        "feature_selection_reason": fs_reason,
        "candidates": candidates,
        "includes_raw_baseline": True,
        "work_summary": {
            "rows_train": n_rows,
            "cols_input": n_cols,
            "cv_folds": cv_folds,
            "total_configs": total_configs,
            "total_pipeline_fits": total_fits,
            "baseline_configs": 1,
            "candidate_configs": candidate_configs,
        },
        "tuning_level": f"Compact cross-validated grids ({total_configs} total configs across baseline + {len(candidates)} models)",
        "expected_effort": effort,
        "plain_language_summary": (
            f"CleanML will evaluate a minimal-preprocessing baseline plus {len(candidates)} cleaned candidate algorithms "
            f"({total_configs} configs, {total_fits} single-threaded pipeline fits) using {p_info['recommended_primary_metric'].upper()} "
            "via cross-validation strictly on the 80% Train split, then recommend the top performer as champion."
        ),
    }


def run_guided_candidates(
    project_id: str,
    train_raw_df: pd.DataFrame,
    test_raw_df: pd.DataFrame,
    target_col: str,
    preprocessing_config: Dict[str, Dict[str, Any]],
    problem_info: Optional[Dict[str, Any]] = None,
    split_config: Optional[Dict[str, Any]] = None,
    col_types: Optional[Dict[str, str]] = None,
    col_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes the Guided Mode plan:
    1. Trains the fair minimal-preprocessing baseline.
    2. Trains each cleaned candidate algorithm through the same experiment engine.
    3. Ranks candidates by CV primary metric (NOT Test!) and marks recommended champion.
    """
    plan = build_guided_plan(
        train_raw_df=train_raw_df,
        target_col=target_col,
        preprocessing_config=preprocessing_config,
        problem_info=problem_info,
        col_types=col_types,
        col_stats=col_stats,
    )
    if not plan["can_train"]:
        raise ValueError(plan.get("reason", "Cannot run guided training."))

    p_info = plan["problem_info"]
    primary_metric = plan["primary_metric"]
    higher_is_better = is_metric_higher_better(primary_metric)

    experiments: List[ExperimentRecord] = []
    wrappers: Dict[str, TrainedPipelineWrapper] = {}

    # 1. Raw/Minimal Baseline using primary candidate algorithm family (Random Forest)
    baseline_alg = plan["candidates"][0]["algorithm_id"]
    base_rec, base_wrap = create_raw_baseline_experiment(
        project_id=project_id,
        train_raw_df=train_raw_df,
        test_raw_df=test_raw_df,
        target_col=target_col,
        problem_info=p_info,
        algorithm_id=baseline_alg,
        primary_metric=primary_metric,
        cv_folds=5,
        split_config=split_config,
        col_types=col_types,
        col_stats=col_stats,
        random_state=random_state,
    )
    experiments.append(base_rec)
    wrappers[base_rec.experiment_id] = base_wrap

    # 2. Cleaned Guided Candidates
    for cand in plan["candidates"]:
        rec, wrap = run_experiment(
            project_id=project_id,
            train_raw_df=train_raw_df,
            test_raw_df=test_raw_df,
            target_col=target_col,
            problem_info=p_info,
            preprocessing_config=preprocessing_config,
            algorithm_id=cand["algorithm_id"],
            hyperparameters=None,
            engineered_features=plan["recommended_feature_engineering"],
            feature_selection_config=plan["recommended_feature_selection"],
            tuning_config=cand["tuning"],
            primary_metric=primary_metric,
            name=f"Guided: {cand['display_name']}",
            mode="guided",
            split_config=split_config,
            col_types=col_types,
            col_stats=col_stats,
            is_baseline=False,
            is_recommended=False,
            random_state=random_state,
        )
        experiments.append(rec)
        wrappers[rec.experiment_id] = wrap

    # Rank non-baseline candidates by CV primary metric
    cleaned_exps = [e for e in experiments if not e.is_baseline]
    def score_key(exp: ExperimentRecord) -> float:
        m = exp.cv_metrics.get(primary_metric, {})
        val = m.get("mean", float("-inf") if higher_is_better else float("inf"))
        return val if higher_is_better else -val

    best_exp = max(cleaned_exps, key=score_key)
    best_exp.is_recommended = True
    best_exp.is_champion = True

    return {
        "plan": plan,
        "experiments": experiments,
        "wrappers": wrappers,
        "recommended_experiment_id": best_exp.experiment_id,
    }


class TrainingJobRecord(BaseModel):
    job_id: str
    project_id: str
    job_type: str  # "single" | "guided"
    status: str  # "queued" | "running" | "completed" | "failed" | "cancelled"
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    elapsed_seconds: float = 0.0
    experiment_ids: List[str] = Field(default_factory=list)
    recommended_experiment_id: Optional[str] = None
    error: Optional[str] = None
    cancellation_supported: bool = False  # Honest flag: sklearn CV in worker thread cannot be safely mid-aborted


class TrainingJobManager:
    """
    Lightweight background training job manager supporting queued/running/completed/failed states
    and duplicate submission prevention per project.
    """

    def __init__(self, max_workers: int = 2):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._lock = threading.Lock()
        self._jobs: Dict[str, TrainingJobRecord] = {}
        self._start_times: Dict[str, float] = {}
        self._shutdown = False

    def has_active_job(self, project_id: str) -> bool:
        with self._lock:
            return any(
                j.project_id == project_id and j.status in ("queued", "running")
                for j in self._jobs.values()
            )

    def submit_job(self, project_id: str, job_type: str, fn, on_complete=None) -> TrainingJobRecord:
        with self._lock:
            if self._shutdown:
                raise RuntimeError("Training job manager is shutting down and cannot accept new jobs.")
            if any(j.project_id == project_id and j.status in ("queued", "running") for j in self._jobs.values()):
                raise RuntimeError("A training job is already running for this project. Wait for it to finish before submitting another.")
            job_id = f"job_{uuid.uuid4().hex[:10]}"
            rec = TrainingJobRecord(
                job_id=job_id,
                project_id=project_id,
                job_type=job_type,
                status="queued",
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            self._jobs[job_id] = rec

        def _runner():
            import time
            t0 = time.perf_counter()
            with self._lock:
                self._jobs[job_id].status = "running"
                self._jobs[job_id].started_at = datetime.now(timezone.utc).isoformat()
                self._start_times[job_id] = t0
            try:
                result = fn()
                if on_complete is not None:
                    on_complete(result)
                with self._lock:
                    job = self._jobs[job_id]
                    job.status = "completed"
                    job.finished_at = datetime.now(timezone.utc).isoformat()
                    job.elapsed_seconds = round(time.perf_counter() - t0, 3)
                    if isinstance(result, dict) and "experiments" in result:
                        job.experiment_ids = [e.experiment_id for e in result["experiments"]]
                        job.recommended_experiment_id = result.get("recommended_experiment_id")
                    elif isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], ExperimentRecord):
                        job.experiment_ids = [result[0].experiment_id]
            except Exception as exc:
                with self._lock:
                    job = self._jobs[job_id]
                    job.status = "failed"
                    job.finished_at = datetime.now(timezone.utc).isoformat()
                    job.elapsed_seconds = round(time.perf_counter() - t0, 3)
                    job.error = str(exc)

        self._executor.submit(_runner)
        return rec.model_copy()

    def get_job(self, job_id: str) -> Optional[TrainingJobRecord]:
        import time
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            copy = job.model_copy()
            if copy.status == "running" and job_id in self._start_times:
                copy.elapsed_seconds = round(time.perf_counter() - self._start_times[job_id], 3)
            return copy

    def shutdown(self, wait: bool = True, cancel_futures: bool = True) -> None:
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
            executor = self._executor
        executor.shutdown(wait=wait, cancel_futures=cancel_futures)


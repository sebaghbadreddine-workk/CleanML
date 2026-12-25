"""
tuning.py - Bounded Hyperparameter Tuning & Safe Cross-Validation
Ensures all CV folds refit the entire preprocessing + engineering + selection pipeline,
enforces candidate/fold caps, and adapts safely to small datasets or rare classes.
"""

import time
import itertools
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.model_selection import (
    StratifiedKFold,
    KFold,
    GridSearchCV,
    RandomizedSearchCV,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from core.metrics import get_sklearn_scorer, is_metric_higher_better
from core.algorithms import get_search_space, get_algorithm_spec


HARD_MAX_CANDIDATES_GUIDED = 20
HARD_MAX_CANDIDATES_ADVANCED = 50
HARD_MAX_CV_FOLDS = 10


class TuningConfig(BaseModel):
    method: str = "none"  # "none" | "grid" | "random"
    n_iter: int = Field(default=15, ge=1, le=50)
    cv_folds: int = Field(default=5, ge=2, le=10)
    random_state: int = 42
    time_budget_seconds: Optional[float] = Field(default=60.0, ge=5.0, le=300.0)


def determine_safe_cv(
    y: np.ndarray,
    problem_type: str,
    requested_folds: int = 5,
    random_state: int = 42,
) -> Tuple[Any, int, List[str]]:
    """
    Returns (cv_splitter, actual_folds, warnings) adapted safely for dataset size and rare classes.
    """
    warnings: List[str] = []
    n_samples = len(y)
    folds = max(2, min(int(requested_folds), HARD_MAX_CV_FOLDS))

    if n_samples < 4:
        raise ValueError(f"Dataset too small for cross-validation ({n_samples} labeled training rows). Need at least 4 rows.")

    if n_samples < folds:
        warnings.append(f"Requested {folds} CV folds, reduced to {n_samples} due to small training sample count ({n_samples}).")
        folds = n_samples

    if problem_type == "classification":
        _, counts = np.unique(y, return_counts=True)
        min_class_count = int(counts.min())
        if min_class_count < 2:
            warnings.append(
                f"Smallest class has only {min_class_count} sample in Train; falling back to non-stratified {folds}-fold CV."
            )
            return KFold(n_splits=folds, shuffle=True, random_state=random_state), folds, warnings

        if min_class_count < folds:
            warnings.append(
                f"Requested {folds} stratified CV folds, reduced to {min_class_count} because the smallest class has {min_class_count} samples."
            )
            folds = min_class_count

        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state), folds, warnings

    return KFold(n_splits=folds, shuffle=True, random_state=random_state), folds, warnings


def _build_scoring_dict(
    problem_type: str,
    primary_metric: str,
    is_binary: bool = False,
    pos_label_idx: int = 1,
    supports_proba: bool = True,
) -> Dict[str, Any]:
    if problem_type == "regression":
        metric_ids = ["rmse", "mae", "r2", "median_ae"]
    else:
        metric_ids = ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro"]
        if is_binary:
            metric_ids.extend(["f1_pos", "f2_pos"])
        if supports_proba:
            metric_ids.append("roc_auc")
            if is_binary:
                metric_ids.append("pr_auc")
            metric_ids.append("log_loss")

    if primary_metric not in metric_ids:
        metric_ids.append(primary_metric)

    return {
        mid: get_sklearn_scorer(mid, problem_type, pos_label=pos_label_idx, is_binary=is_binary)
        for mid in metric_ids
    }


def _normalize_cv_scores(cv_res: Dict[str, np.ndarray], metric_ids: List[str]) -> Dict[str, Dict[str, float]]:
    """
    Converts sklearn cross_validate output (where error metrics are negated) into clean mean/std stats.
    """
    summary: Dict[str, Dict[str, float]] = {}
    negated_metrics = {"rmse", "mae", "median_ae", "log_loss"}

    for mid in metric_ids:
        key = f"test_{mid}"
        if key not in cv_res:
            continue
        vals = np.asarray(cv_res[key], dtype=float)
        valid_vals = vals[~np.isnan(vals)]
        if len(valid_vals) == 0:
            continue
        if mid in negated_metrics:
            valid_vals = -valid_vals
        summary[mid] = {
            "mean": round(float(np.mean(valid_vals)), 4),
            "std": round(float(np.std(valid_vals)), 4),
        }
    return summary


def run_cv_and_tuning(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    algorithm_id: str,
    problem_type: str,
    primary_metric: str,
    tuning_config: TuningConfig,
    is_binary: bool = False,
    pos_label_idx: int = 1,
    guided: bool = False,
    custom_search_space: Optional[Dict[str, List[Any]]] = None,
) -> Dict[str, Any]:
    """
    Executes either direct CV + fit, or bounded GridSearchCV / RandomizedSearchCV + CV evaluation.
    Strictly operates on (X_train, y_train) only.
    """
    start_time = time.perf_counter()
    warnings: List[str] = []

    spec = get_algorithm_spec(algorithm_id)
    cv_splitter, actual_folds, cv_warnings = determine_safe_cv(
        y_train, problem_type, requested_folds=tuning_config.cv_folds, random_state=tuning_config.random_state
    )
    warnings.extend(cv_warnings)

    primary_scorer = get_sklearn_scorer(primary_metric, problem_type, pos_label=pos_label_idx, is_binary=is_binary)
    scoring_dict = _build_scoring_dict(
        problem_type=problem_type,
        primary_metric=primary_metric,
        is_binary=is_binary,
        pos_label_idx=pos_label_idx,
        supports_proba=spec["supports_proba"],
    )

    method = tuning_config.method
    max_cap = HARD_MAX_CANDIDATES_GUIDED if guided else HARD_MAX_CANDIDATES_ADVANCED
    raw_space = custom_search_space if custom_search_space is not None else get_search_space(algorithm_id, guided=guided)

    tuning_summary: Dict[str, Any] = {
        "method": method,
        "cv_folds": actual_folds,
        "search_space": raw_space if method != "none" else {},
        "candidates_evaluated": 1,
        "best_params": {},
        "best_cv_score": None,
        "search_duration_seconds": 0.0,
    }

    best_pipeline = pipeline

    if method in ("grid", "random") and len(raw_space) > 0:
        prefixed_space = {f"model__{k}": v for k, v in raw_space.items()}
        total_combos = 1
        for vals in prefixed_space.values():
            total_combos *= max(1, len(vals))

        effective_method = method
        n_iter = min(int(tuning_config.n_iter), max_cap, total_combos)

        if method == "grid" and total_combos > max_cap:
            warnings.append(
                f"Grid space has {total_combos} combinations (cap={max_cap}); switching to RandomizedSearchCV with n_iter={max_cap}."
            )
            effective_method = "random"
            n_iter = max_cap

        t_search_start = time.perf_counter()
        if effective_method == "grid":
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=prefixed_space,
                scoring=primary_scorer,
                cv=cv_splitter,
                n_jobs=1,
                refit=True,
                error_score=np.nan,
            )
            search.fit(X_train, y_train)
            n_evaluated = len(search.cv_results_["params"])
        else:
            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=prefixed_space,
                n_iter=n_iter,
                scoring=primary_scorer,
                cv=cv_splitter,
                random_state=tuning_config.random_state,
                n_jobs=1,
                refit=True,
                error_score=np.nan,
            )
            search.fit(X_train, y_train)
            n_evaluated = len(search.cv_results_["params"])

        search_dur = round(time.perf_counter() - t_search_start, 3)

        # Check for failed candidates
        mean_scores = np.asarray(search.cv_results_["mean_test_score"], dtype=float)
        n_failed = int(np.isnan(mean_scores).sum())
        if n_failed > 0:
            warnings.append(f"{n_failed}/{n_evaluated} hyperparameter candidates failed during search and were ignored.")
        if n_failed == n_evaluated:
            raise RuntimeError("All hyperparameter tuning candidates failed during cross-validation.")

        best_pipeline = search.best_estimator_
        clean_best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        best_score = float(search.best_score_)
        if primary_metric in ("rmse", "mae", "median_ae", "log_loss"):
            best_score = -best_score

        tuning_summary.update({
            "method": effective_method,
            "candidates_evaluated": n_evaluated,
            "best_params": clean_best_params,
            "best_cv_score": round(best_score, 4),
            "search_duration_seconds": search_dur,
        })

        # Compute full secondary CV metrics on the tuned best config (fresh cross_validate on train)
        # Clone un-fitted pipeline with best_params so CV evaluates clean refitted folds
        from sklearn.base import clone
        eval_pipe = clone(pipeline)
        eval_pipe.set_params(**search.best_params_)
        cv_res = cross_validate(
            eval_pipe,
            X_train,
            y_train,
            cv=cv_splitter,
            scoring=scoring_dict,
            n_jobs=1,
            error_score=np.nan,
        )
    else:
        if method in ("grid", "random") and len(raw_space) == 0:
            warnings.append(f"Algorithm '{spec['display_name']}' has no search space; ran default CV without tuning.")
            tuning_summary["method"] = "none"

        cv_res = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv_splitter,
            scoring=scoring_dict,
            n_jobs=1,
            error_score=np.nan,
        )
        best_pipeline.fit(X_train, y_train)

    cv_metrics = _normalize_cv_scores(cv_res, list(scoring_dict.keys()))
    total_duration = round(time.perf_counter() - start_time, 3)

    return {
        "fitted_pipeline": best_pipeline,
        "cv_metrics": cv_metrics,
        "cv_folds": actual_folds,
        "tuning_summary": tuning_summary,
        "duration_seconds": total_duration,
        "warnings": warnings,
    }

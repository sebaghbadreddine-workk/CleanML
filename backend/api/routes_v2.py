"""
routes_v2.py - FastAPI V2 REST Routes for CleanML V2
Covers projects, problem-type confirmation, algorithm registry, FE preview,
Guided Mode, Experiments & background jobs, final Test evaluation,
Champion deployment, and X-API-Key protected single & batch prediction.
"""

import io
from typing import Dict, Any, Optional, List
import pandas as pd
from fastapi import APIRouter, Header, UploadFile, File, Query, Request
from fastapi.responses import Response

from api.session import get_session, get_persistence_store, SESSIONS
from api.schemas import (
    ProblemTypeRequest,
    PreprocessingUpdateRequest,
    FeatureEngineeringPreviewRequest,
    CreateExperimentRequest,
    GuidedTrainRequest,
    SinglePredictRequest,
    BatchPredictRecordsRequest,
)
from core.algorithms import get_algorithms_for_problem_type, ALGORITHM_REGISTRY
from core.feature_engineering import preview_engineered_feature
from core.metrics import detect_problem_type, detect_leakage_and_data_warnings
from core.recommender import generate_all_recommendations
from core.experiment_engine import (
    run_experiment,
    create_raw_baseline_experiment,
    evaluate_experiment_on_test,
    build_guided_plan,
    run_guided_candidates,
    TrainingJobManager,
)
from core.model_registry import ModelRegistry
from core.prediction import PredictionService, PredictionValidationError

router_v2 = APIRouter(prefix="/api/v2")
JOB_MANAGER = TrainingJobManager(max_workers=2)


class CleanMLAPIError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}


def _require_project(project_id: str):
    try:
        session = get_session(project_id)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_PROJECT_ID", str(exc), status_code=400)
    if not session:
        raise CleanMLAPIError("PROJECT_NOT_FOUND", f"Project '{project_id}' not found.", status_code=404)
    return session


def _require_valid_api_key(model_id: str, x_api_key: Optional[str]):
    store = get_persistence_store()
    try:
        model_info = store.get_deployed_model_public(model_id)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_MODEL_ID", str(exc), status_code=400)
    if not model_info:
        raise CleanMLAPIError("MODEL_NOT_FOUND", f"Deployed model '{model_id}' not found.", status_code=404)
    if not x_api_key:
        raise CleanMLAPIError("MISSING_API_KEY", "Header 'X-API-Key' is required for prediction requests.", status_code=401)
    registry = ModelRegistry(store)
    if not registry.verify_api_key(model_id, x_api_key):
        raise CleanMLAPIError("INVALID_API_KEY", "The provided 'X-API-Key' is invalid.", status_code=401)


# ------------------------------------------------------------------
# Projects & Configuration
# ------------------------------------------------------------------
@router_v2.get("/projects")
def list_projects():
    store = get_persistence_store()
    return {"projects": store.list_projects()}


@router_v2.get("/projects/{project_id}")
def get_project_detail(project_id: str):
    session = _require_project(project_id)
    store = get_persistence_store()
    meta = store.get_project_metadata(project_id)
    warnings = detect_leakage_and_data_warnings(
        train_df=session.train_raw,
        test_df=session.test_raw,
        target_col=session.target_col,
        col_types=session.eda.get("column_types", {}),
    )
    return {
        "project_id": session.session_id,
        "name": session.name,
        "is_supervised": session.is_supervised,
        "target_col": session.target_col,
        "problem_info": session.problem_info,
        "split_config": session.split_config,
        "train_rows": len(session.train_raw),
        "test_rows": len(session.test_raw),
        "columns": list(session.train_raw.columns),
        "user_configs": session.user_configs,
        "leakage_warnings": warnings,
        "created_at": meta.get("created_at") if meta else None,
        "updated_at": meta.get("updated_at") if meta else None,
    }


@router_v2.post("/projects/{project_id}/problem-type")
def confirm_problem_type(project_id: str, payload: ProblemTypeRequest):
    session = _require_project(project_id)
    store = get_persistence_store()

    if payload.problem_type == "unsupervised" or payload.target_col is None:
        session.is_supervised = False
        session.target_col = None
        session.problem_info = detect_problem_type(session.train_raw, target_col=None)
    else:
        if payload.target_col not in session.train_raw.columns:
            raise CleanMLAPIError("INVALID_TARGET", f"Target column '{payload.target_col}' does not exist.", status_code=422)
        try:
            p_info = detect_problem_type(
                session.train_raw,
                target_col=payload.target_col,
                user_override=payload.problem_type,
                col_types=session.eda.get("column_types"),
            )
        except ValueError as exc:
            raise CleanMLAPIError("INVALID_PROBLEM_TYPE", str(exc), status_code=422)

        session.is_supervised = True
        session.target_col = payload.target_col
        session.problem_info = p_info

    # Refresh recommendations to respect updated target
    session.recommendations = generate_all_recommendations(
        col_stats=session.eda["column_stats"],
        anomalies=session.eda["anomalies"],
        target_col=session.target_col,
        is_supervised=session.is_supervised,
    )
    session.user_configs = {
        col: rec_info["recommendation"].copy()
        for col, rec_info in session.recommendations.items()
    }
    store.update_project_configs(
        project_id,
        user_configs=session.user_configs,
        target_col=session.target_col,
        is_supervised=session.is_supervised,
        problem_info=session.problem_info,
    )
    return {
        "project_id": project_id,
        "target_col": session.target_col,
        "is_supervised": session.is_supervised,
        "problem_info": session.problem_info,
    }


@router_v2.put("/projects/{project_id}/preprocessing")
def update_preprocessing_config(project_id: str, payload: PreprocessingUpdateRequest):
    session = _require_project(project_id)
    session.user_configs = payload.configurations
    get_persistence_store().update_project_configs(project_id, user_configs=payload.configurations)
    return {"status": "saved", "project_id": project_id}


@router_v2.delete("/projects/{project_id}")
def delete_project(project_id: str):
    try:
        deleted = get_persistence_store().delete_project(project_id)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_PROJECT_ID", str(exc), status_code=400)
    if not deleted:
        raise CleanMLAPIError("PROJECT_NOT_FOUND", f"Project '{project_id}' not found.", status_code=404)
    SESSIONS.pop(project_id, None)
    return {"status": "deleted", "project_id": project_id}


# ------------------------------------------------------------------
# Algorithms & Feature Engineering Preview
# ------------------------------------------------------------------
@router_v2.get("/algorithms")
def list_algorithms(problem_type: Optional[str] = Query(default=None)):
    if problem_type in ("classification", "regression"):
        return {"algorithms": get_algorithms_for_problem_type(problem_type)}
    return {"algorithms": list(ALGORITHM_REGISTRY.values())}


@router_v2.post("/projects/{project_id}/feature-engineering/preview")
def preview_fe(project_id: str, payload: FeatureEngineeringPreviewRequest):
    session = _require_project(project_id)
    try:
        result = preview_engineered_feature(
            train_df=session.train_raw,
            spec_dict=payload.model_dump(),
            col_types=session.eda.get("column_types"),
            target_col=session.target_col,
        )
        return result
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_FEATURE_ENGINEERING", str(exc), status_code=422)


# ------------------------------------------------------------------
# Guided Mode
# ------------------------------------------------------------------
@router_v2.get("/projects/{project_id}/guided-plan")
def get_guided_plan(project_id: str):
    session = _require_project(project_id)
    plan = build_guided_plan(
        train_raw_df=session.train_raw,
        target_col=session.target_col,
        preprocessing_config=session.user_configs,
        problem_info=session.problem_info,
        col_types=session.eda.get("column_types"),
        col_stats=session.eda.get("column_stats"),
    )
    return plan


@router_v2.post("/projects/{project_id}/guided-train")
def guided_train(project_id: str, payload: Optional[GuidedTrainRequest] = None):
    session = _require_project(project_id)
    if not session.problem_info.get("is_valid_for_training"):
        raise CleanMLAPIError(
            "TRAINING_DISABLED",
            session.problem_info.get("reason", "Select a valid target variable before training."),
            status_code=400,
        )

    store = get_persistence_store()
    async_job = payload.async_job if payload else False

    def _run_and_persist():
        res = run_guided_candidates(
            project_id=project_id,
            train_raw_df=session.train_raw,
            test_raw_df=session.test_raw,
            target_col=session.target_col,
            preprocessing_config=session.user_configs,
            problem_info=session.problem_info,
            split_config=session.split_config,
            col_types=session.eda.get("column_types"),
            col_stats=session.eda.get("column_stats"),
        )
        for exp in res["experiments"]:
            store.save_experiment(exp, wrapper=res["wrappers"][exp.experiment_id])
        store.select_champion_experiment(project_id, res["recommended_experiment_id"])
        return res

    if async_job:
        try:
            job = JOB_MANAGER.submit_job(project_id, "guided", _run_and_persist)
            return {"job": job.model_dump()}
        except RuntimeError as exc:
            raise CleanMLAPIError("JOB_ALREADY_RUNNING", str(exc), status_code=409)

    try:
        res = _run_and_persist()
        return {
            "experiments": [e.model_dump() for e in res["experiments"]],
            "recommended_experiment_id": res["recommended_experiment_id"],
        }
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_TRAINING_CONFIG", str(exc), status_code=422)


# ------------------------------------------------------------------
# Experiments & Jobs
# ------------------------------------------------------------------
@router_v2.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    job = JOB_MANAGER.get_job(job_id)
    if not job:
        raise CleanMLAPIError("JOB_NOT_FOUND", f"Job '{job_id}' not found.", status_code=404)
    return {"job": job.model_dump()}


@router_v2.post("/projects/{project_id}/experiments")
def create_experiment(project_id: str, payload: CreateExperimentRequest):
    session = _require_project(project_id)
    if not session.problem_info.get("is_valid_for_training"):
        raise CleanMLAPIError(
            "TRAINING_DISABLED",
            session.problem_info.get("reason", "Select a valid target variable before training."),
            status_code=400,
        )

    store = get_persistence_store()
    prep_cfg = payload.preprocessing_config if payload.preprocessing_config is not None else session.user_configs

    def _run_and_persist():
        created = []
        if payload.include_baseline:
            b_rec, b_wrap = create_raw_baseline_experiment(
                project_id=project_id,
                train_raw_df=session.train_raw,
                test_raw_df=session.test_raw,
                target_col=session.target_col,
                problem_info=session.problem_info,
                algorithm_id=payload.algorithm_id,
                primary_metric=payload.primary_metric,
                cv_folds=payload.tuning.cv_folds,
                split_config=session.split_config,
                col_types=session.eda.get("column_types"),
                col_stats=session.eda.get("column_stats"),
            )
            store.save_experiment(b_rec, wrapper=b_wrap)
            created.append(b_rec)

        rec, wrap = run_experiment(
            project_id=project_id,
            train_raw_df=session.train_raw,
            test_raw_df=session.test_raw,
            target_col=session.target_col,
            problem_info=session.problem_info,
            preprocessing_config=prep_cfg,
            algorithm_id=payload.algorithm_id,
            hyperparameters=payload.hyperparameters,
            engineered_features=payload.engineered_features,
            feature_selection_config=payload.feature_selection.model_dump(),
            tuning_config=payload.tuning.model_dump(),
            primary_metric=payload.primary_metric,
            name=payload.name,
            mode=payload.mode,
            split_config=session.split_config,
            col_types=session.eda.get("column_types"),
            col_stats=session.eda.get("column_stats"),
            smote_enabled=payload.smote_enabled,
            smote_ratio=payload.smote_ratio,
        )
        store.save_experiment(rec, wrapper=wrap)
        created.append(rec)
        return (rec, wrap) if len(created) == 1 else {"experiments": created, "recommended_experiment_id": rec.experiment_id}

    if payload.async_job:
        try:
            job = JOB_MANAGER.submit_job(project_id, "single", _run_and_persist)
            return {"job": job.model_dump()}
        except RuntimeError as exc:
            raise CleanMLAPIError("JOB_ALREADY_RUNNING", str(exc), status_code=409)

    try:
        out = _run_and_persist()
        if isinstance(out, dict):
            return {"experiments": [e.model_dump() for e in out["experiments"]], "experiment": out["experiments"][-1].model_dump()}
        return {"experiment": out[0].model_dump()}
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_EXPERIMENT_CONFIG", str(exc), status_code=422)


@router_v2.get("/projects/{project_id}/experiments")
def list_project_experiments(project_id: str):
    _require_project(project_id)
    exps = get_persistence_store().list_experiments(project_id)
    return {"experiments": [e.model_dump() for e in exps]}


@router_v2.get("/projects/{project_id}/experiments/{experiment_id}")
def get_experiment_detail(project_id: str, experiment_id: str):
    _require_project(project_id)
    try:
        exp = get_persistence_store().get_experiment(project_id, experiment_id)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_EXPERIMENT_ID", str(exc), status_code=400)
    if not exp:
        raise CleanMLAPIError("EXPERIMENT_NOT_FOUND", f"Experiment '{experiment_id}' not found.", status_code=404)
    return {"experiment": exp.model_dump()}


@router_v2.post("/projects/{project_id}/experiments/{experiment_id}/duplicate-config")
def duplicate_experiment_config(project_id: str, experiment_id: str):
    _require_project(project_id)
    try:
        exp = get_persistence_store().get_experiment(project_id, experiment_id)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_EXPERIMENT_ID", str(exc), status_code=400)
    if not exp:
        raise CleanMLAPIError("EXPERIMENT_NOT_FOUND", f"Experiment '{experiment_id}' not found.", status_code=404)
    return {
        "config": {
            "name": f"{exp.name} (Copy)",
            "mode": "advanced",
            "preprocessing_config": exp.preprocessing_config,
            "engineered_features": exp.engineered_features,
            "feature_selection": exp.feature_selection_config,
            "algorithm_id": exp.algorithm_id,
            "hyperparameters": exp.hyperparameters,
            "tuning": exp.tuning_config,
            "primary_metric": exp.primary_metric,
            "smote_enabled": exp.smote_enabled,
            "smote_ratio": exp.smote_ratio,
        }
    }


@router_v2.post("/projects/{project_id}/experiments/{experiment_id}/evaluate-test")
def evaluate_experiment_test(project_id: str, experiment_id: str):
    session = _require_project(project_id)
    store = get_persistence_store()
    try:
        exp = store.get_experiment(project_id, experiment_id)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_EXPERIMENT_ID", str(exc), status_code=400)
    if not exp:
        raise CleanMLAPIError("EXPERIMENT_NOT_FOUND", f"Experiment '{experiment_id}' not found.", status_code=404)

    wrapper = store.load_experiment_wrapper(project_id, experiment_id)
    updated = evaluate_experiment_on_test(exp, wrapper, session.test_raw)
    store.save_experiment(updated, wrapper=None)
    return {
        "experiment": updated.model_dump(),
        "notice": "Final Test evaluation recorded. Do not use Test metrics for iterative hyperparameter tuning.",
    }


@router_v2.post("/projects/{project_id}/experiments/{experiment_id}/select-champion")
def select_champion(project_id: str, experiment_id: str):
    _require_project(project_id)
    try:
        champ = get_persistence_store().select_champion_experiment(project_id, experiment_id)
        return {"experiment": champ.model_dump()}
    except KeyError as exc:
        raise CleanMLAPIError("EXPERIMENT_NOT_FOUND", str(exc), status_code=404)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_EXPERIMENT_ID", str(exc), status_code=400)


@router_v2.delete("/projects/{project_id}/experiments/{experiment_id}")
def delete_experiment(project_id: str, experiment_id: str):
    _require_project(project_id)
    try:
        deleted = get_persistence_store().delete_experiment(project_id, experiment_id)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_EXPERIMENT_ID", str(exc), status_code=400)
    if not deleted:
        raise CleanMLAPIError("EXPERIMENT_NOT_FOUND", f"Experiment '{experiment_id}' not found.", status_code=404)
    return {"status": "deleted", "experiment_id": experiment_id}


# ------------------------------------------------------------------
# Model Deployment & Prediction API
# ------------------------------------------------------------------
@router_v2.post("/projects/{project_id}/experiments/{experiment_id}/deploy")
def deploy_experiment(project_id: str, experiment_id: str):
    _require_project(project_id)
    registry = ModelRegistry(get_persistence_store())
    try:
        return registry.deploy_experiment(project_id, experiment_id)
    except KeyError as exc:
        raise CleanMLAPIError("EXPERIMENT_NOT_FOUND", str(exc), status_code=404)
    except ValueError as exc:
        raise CleanMLAPIError("DEPLOYMENT_INVALID", str(exc), status_code=400)


@router_v2.get("/projects/{project_id}/models")
def list_project_models(project_id: str):
    _require_project(project_id)
    return {"models": get_persistence_store().list_deployed_models(project_id=project_id)}


@router_v2.get("/models/{model_id}")
def get_model_detail(model_id: str):
    try:
        model = get_persistence_store().get_deployed_model_public(model_id)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_MODEL_ID", str(exc), status_code=400)
    if not model:
        raise CleanMLAPIError("MODEL_NOT_FOUND", f"Deployed model '{model_id}' not found.", status_code=404)
    return {"model": model}


@router_v2.get("/models/{model_id}/schema")
def get_model_schema(model_id: str):
    try:
        model = get_persistence_store().get_deployed_model_public(model_id)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_MODEL_ID", str(exc), status_code=400)
    if not model:
        raise CleanMLAPIError("MODEL_NOT_FOUND", f"Deployed model '{model_id}' not found.", status_code=404)
    return {
        "model_id": model["model_id"],
        "version": model["version"],
        "target_col": model["target_col"],
        "problem_type": model["problem_type"],
        "classes": model["classes"],
        "input_schema": model["input_schema"],
        "extra_fields_policy": "ignored_with_warning",
        "missing_values_policy": "imputed_by_pipeline_with_warning_unless_all_fields_missing",
    }


@router_v2.post("/models/{model_id}/rotate-api-key")
def rotate_model_api_key(model_id: str):
    registry = ModelRegistry(get_persistence_store())
    try:
        return registry.rotate_api_key(model_id)
    except KeyError as exc:
        raise CleanMLAPIError("MODEL_NOT_FOUND", str(exc), status_code=404)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_MODEL_ID", str(exc), status_code=400)


@router_v2.delete("/models/{model_id}")
def delete_model(model_id: str):
    try:
        deleted = get_persistence_store().delete_deployed_model(model_id)
    except ValueError as exc:
        raise CleanMLAPIError("INVALID_MODEL_ID", str(exc), status_code=400)
    if not deleted:
        raise CleanMLAPIError("MODEL_NOT_FOUND", f"Deployed model '{model_id}' not found.", status_code=404)
    return {"status": "deleted", "model_id": model_id}


@router_v2.post("/models/{model_id}/predict")
def predict_single(
    model_id: str,
    payload: SinglePredictRequest,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    _require_valid_api_key(model_id, x_api_key)
    service = PredictionService(get_persistence_store())
    return service.predict_single(model_id, payload.record)


@router_v2.post("/models/{model_id}/predict-batch")
async def predict_batch(
    model_id: str,
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    download: Optional[str] = Query(default=None),  # "csv" | "xlsx"
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    _require_valid_api_key(model_id, x_api_key)
    service = PredictionService(get_persistence_store())

    if file is not None:
        contents = await file.read()
        df_in = service.parse_batch_upload(file.filename or "batch.csv", contents)
    else:
        try:
            body = await request.json()
        except Exception:
            raise CleanMLAPIError("INVALID_BATCH_PAYLOAD", "Provide either a multipart CSV/Excel file or JSON {'records': [...]}.", status_code=400)
        parsed = BatchPredictRecordsRequest(**body)
        df_in = pd.DataFrame(parsed.records)

    out = service.predict_batch_dataframe(model_id, df_in)
    export_df: pd.DataFrame = out.pop("export_df")

    if download == "csv":
        buf = io.StringIO()
        export_df.to_csv(buf, index=False)
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{model_id}_predictions.csv"'},
        )
    if download == "xlsx":
        buf = io.BytesIO()
        export_df.to_excel(buf, index=False, engine="openpyxl")
        return Response(
            content=buf.getvalue(),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{model_id}_predictions.xlsx"'},
        )

    return out

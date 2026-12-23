"""
routes.py - FastAPI Application Routes
Modular REST endpoints powering all 4 functional modules.
"""

import os
import io
import pandas as pd
from typing import Dict, Any, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from api.session import create_session, get_session, get_persistence_store, SESSIONS
from core.analyzer import compute_distribution_chart_data
from core.pipeline import LeakageFreePipeline, preview_single_feature_transformation
from core.model_eval import run_benchmark
from core.excel_generator import generate_styled_excel_report

router = APIRouter(prefix="/api")

# Directory of preloaded datasets
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))


class PreviewRequest(BaseModel):
    feature: str
    config: Dict[str, Any]


class ApplyConfigRequest(BaseModel):
    configurations: Dict[str, Dict[str, Any]]


@router.get("/samples")
def get_sample_datasets():
    """
    Returns available pre-loaded sample datasets for one-click testing.
    """
    return [
        {
            "id": "bank_fraud",
            "name": "Bank Fraud Detection Dataset",
            "description": "TP1 benchmark dataset with 1,000 transactions, missing values in montant/lieu/moyen_paiement, and severe class imbalance.",
            "default_target": "is_fraud",
            "is_supervised": True,
            "filename": "bank_fraud.csv"
        },
        {
            "id": "customer_churn",
            "name": "Customer Churn & Financials (Mixed Formatting)",
            "description": "Validation dataset with currency symbols ($), spaces in numbers, percentages, extreme outliers, and missing values.",
            "default_target": "churn",
            "is_supervised": True,
            "filename": "customer_churn_mixed.csv"
        }
    ]


@router.post("/upload")
async def upload_dataset(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    is_supervised: bool = Form(True),
    target_col: Optional[str] = Form(None)
):
    """
    Ingests tabular dataset (.csv, .xlsx, .xls) or preloaded sample,
    enforces 80/20 anti-leakage partition, and initializes the session.
    """
    try:
        if sample_id:
            filename = f"{sample_id}.csv" if sample_id == "bank_fraud" else "customer_churn_mixed.csv"
            filepath = os.path.join(DATA_DIR, filename)
            if not os.path.exists(filepath):
                raise HTTPException(status_code=404, detail=f"Sample file {filename} not found.")
            df = pd.read_csv(filepath)
            dataset_name = sample_id.replace("_", " ").title()
        elif file:
            filename = (file.filename or "").lower()
            contents = await file.read()
            if len(contents) > 25 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="File exceeds 25 MB upload limit.")
            if filename.endswith(".csv"):
                # Try UTF-8 and latin-1 encodings
                try:
                    df = pd.read_csv(io.BytesIO(contents), encoding="utf-8")
                except Exception:
                    df = pd.read_csv(io.BytesIO(contents), encoding="latin-1")
            elif filename.endswith((".xlsx", ".xls")):
                df = pd.read_excel(io.BytesIO(contents))
            else:
                raise HTTPException(status_code=400, detail="Unsupported format. Please upload CSV or Excel.")
            dataset_name = file.filename
        else:
            raise HTTPException(status_code=400, detail="No file or sample dataset provided.")

        if df.empty or len(df.columns) < 2:
            raise HTTPException(status_code=400, detail="Dataset must contain at least 2 columns and multiple rows.")

        # Default target if supervised and not specified
        if is_supervised and (not target_col or target_col not in df.columns):
            # Try to pick a sensible target or last column
            for candidate in ["is_fraud", "churn", "target", "label", "class"]:
                if candidate in df.columns:
                    target_col = candidate
                    break
            if not target_col:
                target_col = df.columns[-1]

        session = create_session(
            name=dataset_name,
            raw_df=df,
            is_supervised=is_supervised,
            target_col=target_col if is_supervised else None
        )

        return {
            "session_id": session.session_id,
            "project_id": session.session_id,
            "name": session.name,
            "rows_total": len(df),
            "columns": list(df.columns),
            "train_rows": len(session.train_raw),
            "test_rows": len(session.test_raw),
            "is_supervised": session.is_supervised,
            "target_col": session.target_col,
            "problem_info": session.problem_info,
            "split_config": session.split_config,
            "dtype_conversions": session.dtype_conversions
        }

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Data ingestion error: {str(e)}")


@router.get("/session/{session_id}/eda")
def get_eda(session_id: str):
    """
    Returns full EDA diagnostics computed strictly on the training partition.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    return {
        "session_id": session.session_id,
        "name": session.name,
        "target_col": session.target_col,
        "is_supervised": session.is_supervised,
        "radar": session.eda["radar"],
        "column_types": session.eda["column_types"],
        "column_stats": session.eda["column_stats"],
        "anomalies": session.eda["anomalies"],
        "correlations": session.eda["correlations"]
    }


@router.get("/session/{session_id}/chart/{column_name}")
def get_column_chart(session_id: str, column_name: str):
    """
    Returns histogram distribution and boxplot data for a specific feature.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if column_name not in session.train_raw.columns:
        raise HTTPException(status_code=404, detail=f"Column {column_name} not found.")

    ctype = session.eda["column_types"].get(column_name, "numeric_continuous")
    chart_data = compute_distribution_chart_data(session.train_raw[column_name], ctype)
    return chart_data


@router.get("/session/{session_id}/recommendations")
def get_recommendations(session_id: str):
    """
    Returns automated recommendations and user choices for each feature.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    return {
        "session_id": session.session_id,
        "recommendations": session.recommendations,
        "user_configs": session.user_configs
    }


@router.post("/session/{session_id}/preview")
def preview_feature_transformation(session_id: str, payload: PreviewRequest):
    """
    Generates live before vs. after distribution comparison for a feature.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    feat = payload.feature
    if feat not in session.train_raw.columns:
        raise HTTPException(status_code=404, detail=f"Feature {feat} not found.")

    result = preview_single_feature_transformation(session.train_raw[feat], payload.config)
    return result


@router.post("/session/{session_id}/apply")
def apply_pipeline(session_id: str, payload: ApplyConfigRequest):
    """
    Applies the full preprocessing pipeline safely:
    fit_transform strictly on Train (80%), transform on Test (20%).
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    session.user_configs = payload.configurations
    try:
        get_persistence_store().update_project_configs(session_id, user_configs=session.user_configs)
    except Exception:
        pass

    pipeline = LeakageFreePipeline(
        config_by_feature=session.user_configs,
        target_col=session.target_col
    )

    train_tf, test_tf, audit = pipeline.fit_transform(
        train_df=session.train_raw,
        test_df=session.test_raw
    )

    session.train_transformed = train_tf
    session.test_transformed = test_tf
    session.pipeline_audit = audit

    return {
        "status": "success",
        "message": "Pipeline executed successfully without data leakage.",
        "train_shape": train_tf.shape,
        "test_shape": test_tf.shape,
        "features_after": list(train_tf.columns),
        "audit": audit
    }


@router.post("/session/{session_id}/benchmark")
def run_model_benchmark(session_id: str):
    """
    Trains baseline model on raw data (with SimpleImputer fallback)
    vs. transformed clean pipeline data to quantify technical/business lift.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if not session.target_col or session.target_col not in session.train_raw.columns:
        raise HTTPException(status_code=400, detail="Supervised benchmark requires a valid target variable.")

    # If pipeline hasn't been executed yet, run with default recommendations
    if session.train_transformed is None:
        pipeline = LeakageFreePipeline(
            config_by_feature=session.user_configs,
            target_col=session.target_col
        )
        train_tf, test_tf, audit = pipeline.fit_transform(
            train_df=session.train_raw,
            test_df=session.test_raw
        )
        session.train_transformed = train_tf
        session.test_transformed = test_tf
        session.pipeline_audit = audit

    bench = run_benchmark(
        raw_train_df=session.train_raw,
        raw_test_df=session.test_raw,
        clean_train_df=session.train_transformed,
        clean_test_df=session.test_transformed,
        target_col=session.target_col
    )

    session.benchmark_results = bench
    return bench


@router.get("/session/{session_id}/export/excel")
def export_excel_report(session_id: str):
    """
    Streams a professionally styled multi-sheet OpenPyXL audit workbook.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    excel_bytes = generate_styled_excel_report(
        dataset_name=session.name,
        radar_summary=session.eda["radar"],
        col_stats=session.eda["column_stats"],
        anomalies=session.eda["anomalies"],
        recommendations=session.recommendations,
        applied_actions=session.user_configs,
        benchmark_results=session.benchmark_results
    )

    return Response(
        content=excel_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": f'attachment; filename="Audit_Report_{session.name.replace(" ", "_")}.xlsx"'
        }
    )


@router.get("/session/{session_id}/export/data")
def export_cleaned_data(session_id: str, partition: str = "train", format: str = "csv"):
    """
    Exports cleaned train or test dataset in CSV or Excel format.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    df_export = session.train_transformed if partition == "train" else session.test_transformed
    if df_export is None:
        raise HTTPException(status_code=400, detail="Pipeline has not been executed yet.")

    filename_base = f"{session.name.replace(' ', '_')}_cleaned_{partition}"

    if format == "csv":
        csv_buffer = io.StringIO()
        df_export.to_csv(csv_buffer, index=False)
        return Response(
            content=csv_buffer.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename_base}.csv"'}
        )
    else:
        excel_buffer = io.BytesIO()
        df_export.to_excel(excel_buffer, index=False, engine="openpyxl")
        return Response(
            content=excel_buffer.getvalue(),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{filename_base}.xlsx"'}
        )


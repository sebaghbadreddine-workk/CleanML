"""
prediction.py - Unified Single & Batch Prediction Service for CleanML V2
Executes the complete fitted pipeline (coercion -> feature engineering -> preprocessing -> selection -> model).
Used identically by both the web UI and external REST API consumers.
"""

import io
import math
import re
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd

from core.persistence import PersistenceStore
from core.sklearn_pipeline import CURRENCY_SYMBOLS_REGEX

MAX_BATCH_ROWS = 10000
MAX_BATCH_BYTES = 10 * 1024 * 1024  # 10 MB


class PredictionValidationError(Exception):
    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None, status_code: int = 422):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
        self.status_code = status_code


def _try_parse_numeric(val: Any) -> Tuple[Optional[float], bool]:
    """
    Returns (parsed_float_or_None, is_valid).
    None/empty string -> (None, True) so pipeline imputer can handle missing values.
    Unparseable non-empty string -> (None, False).
    """
    if val is None:
        return None, True
    if isinstance(val, bool):
        return float(int(val)), True
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            return None, True
        return fval, True

    s = str(val).strip()
    if s == "" or s.lower() in ("nan", "none", "null", "na", "n/a"):
        return None, True
    cleaned = CURRENCY_SYMBOLS_REGEX.sub("", s)
    try:
        fval = float(cleaned)
        if math.isnan(fval) or math.isinf(fval):
            return None, False
        return fval, True
    except ValueError:
        return None, False


def _to_json_scalar(val: Any) -> Any:
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    return val


def _validate_and_prepare_single_row(
    record: Dict[str, Any],
    input_schema: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[str]]:
    if not isinstance(record, dict):
        raise PredictionValidationError("INVALID_PAYLOAD", "Record must be a JSON object.")

    schema_map = {f["name"]: f for f in input_schema}
    active_fields = [f["name"] for f in input_schema if f.get("used_by_model", True)]
    if not active_fields:
        active_fields = [f["name"] for f in input_schema]

    extra_fields = [k for k in record.keys() if k not in schema_map]
    overlapping_active = [k for k in active_fields if k in record and record[k] is not None and str(record[k]).strip() != ""]
    if len(overlapping_active) == 0:
        raise PredictionValidationError(
            code="NO_VALID_INPUT_FIELDS",
            message="No non-empty active input features were provided for prediction.",
            details={"expected_active_fields": active_fields},
        )

    warnings: List[str] = []
    if extra_fields:
        warnings.append(f"Ignored extra field(s) not in training schema: {extra_fields}")

    missing_active = [f for f in active_fields if f not in record or record[f] is None or str(record[f]).strip() == ""]
    if missing_active:
        warnings.append(f"Missing field(s) {missing_active} were imputed using training statistics.")

    prepared_row: Dict[str, Any] = {}
    field_errors: Dict[str, str] = {}

    for fname, fmeta in schema_map.items():
        raw_val = record.get(fname, None)
        if fmeta["input_kind"] == "number":
            parsed, is_ok = _try_parse_numeric(raw_val)
            if not is_ok:
                field_errors[fname] = f"Expected numeric value for '{fname}', got invalid value."
                continue
            prepared_row[fname] = parsed if parsed is not None else np.nan
            if parsed is not None and fmeta.get("used_by_model", True):
                min_v, max_v = fmeta.get("min"), fmeta.get("max")
                if min_v is not None and max_v is not None and (parsed < min_v or parsed > max_v):
                    warnings.append(
                        f"Value {parsed} for '{fname}' is outside the training range [{min_v}, {max_v}]."
                    )
        else:
            if raw_val is None or str(raw_val).strip() == "":
                prepared_row[fname] = np.nan
            else:
                s_val = str(raw_val)
                prepared_row[fname] = s_val
                allowed = fmeta.get("allowed_categories") or []
                total_cats = fmeta.get("total_categories", len(allowed))
                if fmeta.get("used_by_model", True) and total_cats <= len(allowed) and allowed and s_val not in allowed:
                    warnings.append(
                        f"Unseen category '{s_val}' for '{fname}' was handled using the fitted encoder's unknown-category policy."
                    )

    if field_errors:
        raise PredictionValidationError(
            code="INVALID_FIELD_TYPE",
            message="One or more fields have invalid data types.",
            details={"fields": field_errors},
        )

    return prepared_row, warnings


class PredictionService:
    def __init__(self, store: PersistenceStore):
        self.store = store

    def predict_single(self, model_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
        model_info = self.store.get_deployed_model_public(model_id)
        if not model_info:
            raise PredictionValidationError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", status_code=404)

        wrapper = self.store.load_deployed_model_wrapper(model_id)
        prepared_row, warnings = _validate_and_prepare_single_row(record, model_info["input_schema"])

        df_in = pd.DataFrame([prepared_row], columns=wrapper.expected_columns)
        pred_arr = wrapper.predict(df_in)
        pred_val = _to_json_scalar(pred_arr[0])

        response: Dict[str, Any] = {
            "model_id": model_id,
            "model_version": model_info["version"],
            "problem_type": model_info["problem_type"],
            "target_col": model_info["target_col"],
            "prediction": round(float(pred_val), 4) if model_info["problem_type"] == "regression" else pred_val,
            "warnings": warnings,
        }

        if model_info["problem_type"] == "classification":
            proba_arr = wrapper.predict_proba(df_in)
            if proba_arr is not None and wrapper.classes:
                probs = {
                    str(_to_json_scalar(cls_lbl)): round(float(p), 4)
                    for cls_lbl, p in zip(wrapper.classes, proba_arr[0])
                }
                top_prob = max(probs.values())
                response["probabilities"] = probs
                response["confidence_note"] = (
                    f"Estimated probability for '{pred_val}' is {top_prob * 100:.1f}% "
                    "(model probability estimate, not a certainty)."
                )
            else:
                response["probabilities"] = None
                response["confidence_note"] = "Class probabilities are unavailable for this model."

        return response

    def predict_batch_dataframe(self, model_id: str, df_input: pd.DataFrame) -> Dict[str, Any]:
        model_info = self.store.get_deployed_model_public(model_id)
        if not model_info:
            raise PredictionValidationError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", status_code=404)

        if df_input is None or df_input.empty:
            raise PredictionValidationError("EMPTY_BATCH", "Batch input contains zero rows.")
        if len(df_input) > MAX_BATCH_ROWS:
            raise PredictionValidationError(
                "BATCH_TOO_LARGE",
                f"Batch exceeds maximum allowed limit of {MAX_BATCH_ROWS} rows (got {len(df_input)}).",
                status_code=400,
            )

        schema = model_info["input_schema"]
        required_cols = [f["name"] for f in schema if f.get("used_by_model", True)]
        if not required_cols:
            required_cols = [f["name"] for f in schema]

        missing_req = [c for c in required_cols if c not in df_input.columns]
        if missing_req:
            raise PredictionValidationError(
                code="MISSING_REQUIRED_COLUMNS",
                message=f"Batch input is missing required model column(s): {missing_req}",
                details={"missing_columns": missing_req, "required_columns": required_cols},
            )

        wrapper = self.store.load_deployed_model_wrapper(model_id)
        schema_map = {f["name"]: f for f in schema}
        extra_cols = [c for c in df_input.columns if c not in schema_map]
        global_warnings: List[str] = []
        if extra_cols:
            global_warnings.append(f"Extra columns preserved in export but ignored by model: {extra_cols}")

        valid_rows: List[Tuple[int, Dict[str, Any], List[str]]] = []
        row_errors: Dict[int, str] = {}
        row_warnings_map: Dict[int, List[str]] = {}

        for row_idx, (_, raw_series) in enumerate(df_input.iterrows()):
            raw_dict = raw_series.to_dict()
            prepared: Dict[str, Any] = {}
            r_warns: List[str] = []
            bad_fields: List[str] = []

            for fname in wrapper.expected_columns:
                fmeta = schema_map.get(fname, {"input_kind": "text", "used_by_model": False})
                val = raw_dict.get(fname, None)
                if fmeta["input_kind"] == "number":
                    parsed, ok = _try_parse_numeric(val)
                    if not ok:
                        bad_fields.append(fname)
                    else:
                        prepared[fname] = parsed if parsed is not None else np.nan
                        if parsed is None and fmeta.get("used_by_model", True):
                            r_warns.append(f"'{fname}' imputed")
                else:
                    if pd.isna(val) or str(val).strip() == "":
                        prepared[fname] = np.nan
                        if fmeta.get("used_by_model", True):
                            r_warns.append(f"'{fname}' imputed")
                    else:
                        s_val = str(val)
                        prepared[fname] = s_val
                        allowed = fmeta.get("allowed_categories") or []
                        total_cats = fmeta.get("total_categories", len(allowed))
                        if fmeta.get("used_by_model", True) and total_cats <= len(allowed) and allowed and s_val not in allowed:
                            r_warns.append(f"unseen '{fname}'")

            if bad_fields:
                row_errors[row_idx] = f"Invalid numeric value(s) in field(s): {bad_fields}"
                row_warnings_map[row_idx] = r_warns
            else:
                valid_rows.append((row_idx, prepared, r_warns))

        # Run vectorized prediction on all valid rows in one call
        preds_by_idx: Dict[int, Any] = {}
        probs_by_idx: Dict[int, Dict[str, float]] = {}

        if valid_rows:
            valid_df = pd.DataFrame([r[1] for r in valid_rows], columns=wrapper.expected_columns)
            pred_arr = wrapper.predict(valid_df)
            proba_arr = wrapper.predict_proba(valid_df) if model_info["problem_type"] == "classification" else None

            for pos, (r_idx, _, r_warns) in enumerate(valid_rows):
                pv = _to_json_scalar(pred_arr[pos])
                preds_by_idx[r_idx] = round(float(pv), 4) if model_info["problem_type"] == "regression" else pv
                row_warnings_map[r_idx] = r_warns
                if proba_arr is not None and wrapper.classes:
                    probs_by_idx[r_idx] = {
                        str(_to_json_scalar(c)): round(float(p), 4)
                        for c, p in zip(wrapper.classes, proba_arr[pos])
                    }

        results = []
        for row_idx in range(len(df_input)):
            item: Dict[str, Any] = {
                "row_index": row_idx,
                "prediction": preds_by_idx.get(row_idx, None),
                "warnings": row_warnings_map.get(row_idx, []),
                "error": row_errors.get(row_idx, None),
            }
            if model_info["problem_type"] == "classification":
                item["probabilities"] = probs_by_idx.get(row_idx, None)
            results.append(item)

        # Build exportable DataFrame preserving original row order & count
        export_df = df_input.copy().reset_index(drop=True)
        export_df["prediction"] = [r["prediction"] for r in results]
        if model_info["problem_type"] == "classification" and wrapper.classes:
            for cls_lbl in wrapper.classes:
                cls_str = str(_to_json_scalar(cls_lbl))
                export_df[f"prob_{cls_str}"] = [
                    r["probabilities"].get(cls_str) if r.get("probabilities") else None
                    for r in results
                ]
        export_df["prediction_warnings"] = ["; ".join(r["warnings"]) if r["warnings"] else "" for r in results]
        export_df["prediction_error"] = [r["error"] or "" for r in results]

        return {
            "model_id": model_id,
            "model_version": model_info["version"],
            "problem_type": model_info["problem_type"],
            "total_rows": len(df_input),
            "succeeded_rows": len(valid_rows),
            "failed_rows": len(row_errors),
            "warnings": global_warnings,
            "results": results,
            "export_df": export_df,
        }

    def parse_batch_upload(self, filename: str, contents: bytes) -> pd.DataFrame:
        if len(contents) > MAX_BATCH_BYTES:
            raise PredictionValidationError(
                "FILE_TOO_LARGE",
                f"Uploaded file exceeds maximum allowed size of {MAX_BATCH_BYTES // (1024*1024)} MB.",
                status_code=400,
            )
        lower = (filename or "").lower()
        try:
            if lower.endswith(".csv"):
                try:
                    return pd.read_csv(io.BytesIO(contents), encoding="utf-8")
                except UnicodeDecodeError:
                    return pd.read_csv(io.BytesIO(contents), encoding="latin-1")
            elif lower.endswith((".xlsx", ".xls")):
                return pd.read_excel(io.BytesIO(contents))
            else:
                raise PredictionValidationError(
                    "UNSUPPORTED_FILE_TYPE",
                    "Unsupported file format for batch prediction. Please upload .csv, .xlsx, or .xls.",
                    status_code=400,
                )
        except PredictionValidationError:
            raise
        except Exception:
            raise PredictionValidationError(
                "FILE_PARSE_ERROR",
                "Could not parse uploaded batch file. Ensure it is a valid CSV or Excel file.",
                status_code=400,
            )

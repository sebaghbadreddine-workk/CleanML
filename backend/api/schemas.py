"""
schemas.py - Typed Pydantic Request & Response Models for CleanML V2 API
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class ProblemTypeRequest(BaseModel):
    target_col: Optional[str] = None
    problem_type: Optional[str] = None  # "classification" | "regression" | "unsupervised"


class PreprocessingUpdateRequest(BaseModel):
    configurations: Dict[str, Dict[str, Any]]


class FeatureEngineeringPreviewRequest(BaseModel):
    name: str
    operation: str
    source_columns: List[str]
    params: Dict[str, Any] = Field(default_factory=dict)


class FeatureSelectionPayload(BaseModel):
    mode: str = "keep_all"
    included_features: Optional[List[str]] = None
    variance_threshold: float = Field(default=0.01, ge=0.0, le=10.0)
    correlation_threshold: float = Field(default=0.90, ge=0.5, le=0.999)
    univariate_score_func: str = "mutual_info"
    k: Optional[int] = Field(default=None, ge=1)
    model_threshold: str = "median"


class TuningPayload(BaseModel):
    method: str = "none"  # "none" | "grid" | "random"
    n_iter: int = Field(default=15, ge=1, le=50)
    cv_folds: int = Field(default=5, ge=2, le=10)
    random_state: int = 42


class CreateExperimentRequest(BaseModel):
    name: Optional[str] = None
    mode: str = "advanced"
    preprocessing_config: Optional[Dict[str, Dict[str, Any]]] = None
    engineered_features: List[Dict[str, Any]] = Field(default_factory=list)
    feature_selection: FeatureSelectionPayload = Field(default_factory=FeatureSelectionPayload)
    algorithm_id: str
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    tuning: TuningPayload = Field(default_factory=TuningPayload)
    primary_metric: Optional[str] = None
    include_baseline: bool = False
    async_job: bool = False
    smote_enabled: bool = False
    smote_ratio: float = Field(default=0.3, gt=0.0, le=1.0)


class GuidedTrainRequest(BaseModel):
    async_job: bool = False


class SinglePredictRequest(BaseModel):
    record: Dict[str, Any]


class BatchPredictRecordsRequest(BaseModel):
    records: List[Dict[str, Any]]

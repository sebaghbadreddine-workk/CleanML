"""
session.py - In-Memory State Manager for Preprocessing & Cleaning Workflows
Enforces strict anti-data leakage splits (80/20) at initialization.
"""

import uuid
import pandas as pd
from typing import Dict, Any, Optional
from sklearn.model_selection import train_test_split
from core.analyzer import preprocess_and_clean_dtypes, full_eda_diagnostics
from core.recommender import generate_all_recommendations


class DatasetSession:
    def __init__(
        self,
        session_id: str,
        name: str,
        raw_df: pd.DataFrame,
        is_supervised: bool = True,
        target_col: Optional[str] = None
    ):
        self.session_id = session_id
        self.name = name
        self.is_supervised = is_supervised
        self.target_col = target_col

        # Clean string currency/spaces before type inference
        self.cleaned_raw_df, self.dtype_conversions = preprocess_and_clean_dtypes(raw_df)

        # Enforce anti-data leakage split immediately
        if self.is_supervised and self.target_col and self.target_col in self.cleaned_raw_df.columns:
            # Check if classification for stratified split
            target_series = self.cleaned_raw_df[self.target_col]
            stratify = None
            if target_series.nunique() <= 10 and target_series.value_counts().min() >= 2:
                stratify = target_series

            try:
                self.train_raw, self.test_raw = train_test_split(
                    self.cleaned_raw_df, test_size=0.20, random_state=42, stratify=stratify
                )
            except Exception:
                self.train_raw, self.test_raw = train_test_split(
                    self.cleaned_raw_df, test_size=0.20, random_state=42
                )
        else:
            # Unsupervised or no target
            self.train_raw, self.test_raw = train_test_split(
                self.cleaned_raw_df, test_size=0.20, random_state=42
            )

        # Compute EDA diagnostics STRICTLY on the training partition to prevent leakage!
        self.eda = full_eda_diagnostics(self.train_raw, target_col=self.target_col)
        
        # Initial automated recommendations
        self.recommendations = generate_all_recommendations(
            col_stats=self.eda["column_stats"],
            anomalies=self.eda["anomalies"],
            target_col=self.target_col,
            is_supervised=self.is_supervised
        )

        # Active user configurations (defaulting to recommendations)
        self.user_configs = {
            col: rec_info["recommendation"].copy()
            for col, rec_info in self.recommendations.items()
        }

        # Transformed partitions (populated on execution)
        self.train_transformed: Optional[pd.DataFrame] = None
        self.test_transformed: Optional[pd.DataFrame] = None
        self.pipeline_audit: Optional[Dict[str, Any]] = None
        self.benchmark_results: Optional[Dict[str, Any]] = None


# Session Registry
SESSIONS: Dict[str, DatasetSession] = {}


def create_session(
    name: str,
    raw_df: pd.DataFrame,
    is_supervised: bool = True,
    target_col: Optional[str] = None
) -> DatasetSession:
    sess_id = str(uuid.uuid4())[:8]
    session = DatasetSession(
        session_id=sess_id,
        name=name,
        raw_df=raw_df,
        is_supervised=is_supervised,
        target_col=target_col
    )
    SESSIONS[sess_id] = session
    return session


def get_session(session_id: str) -> Optional[DatasetSession]:
    return SESSIONS.get(session_id)


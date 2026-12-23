"""
session.py - Session & Project State Manager for CleanML V1/V2
Enforces strict anti-data leakage splits (80/20) at initialization and syncs
project snapshots and metadata to PersistenceStore (SQLite + CSV snapshots).
"""

import uuid
from typing import Dict, Any, Optional
import pandas as pd
from sklearn.model_selection import train_test_split

from core.analyzer import preprocess_and_clean_dtypes, full_eda_diagnostics
from core.recommender import generate_all_recommendations
from core.metrics import detect_problem_type
from core.persistence import PersistenceStore


_PERSISTENCE_STORE: Optional[PersistenceStore] = None


def get_persistence_store() -> PersistenceStore:
    global _PERSISTENCE_STORE
    if _PERSISTENCE_STORE is None:
        _PERSISTENCE_STORE = PersistenceStore()
    return _PERSISTENCE_STORE


def reset_persistence_store(runtime_dir: Optional[str] = None) -> PersistenceStore:
    """Used by tests or startup to bind/reset the PersistenceStore and clear in-memory caches."""
    global _PERSISTENCE_STORE
    SESSIONS.clear()
    _PERSISTENCE_STORE = PersistenceStore(runtime_dir=runtime_dir)
    return _PERSISTENCE_STORE


class DatasetSession:
    def __init__(
        self,
        session_id: str,
        name: str,
        raw_df: Optional[pd.DataFrame] = None,
        is_supervised: bool = True,
        target_col: Optional[str] = None,
        split_seed: int = 42,
        from_persisted: Optional[Dict[str, Any]] = None,
        train_raw_df: Optional[pd.DataFrame] = None,
        test_raw_df: Optional[pd.DataFrame] = None,
    ):
        self.session_id = session_id
        self.name = name
        self.is_supervised = is_supervised
        self.target_col = target_col
        self.split_seed = split_seed

        if from_persisted is not None and train_raw_df is not None and test_raw_df is not None:
            self.train_raw = train_raw_df
            self.test_raw = test_raw_df
            self.cleaned_raw_df = pd.concat([train_raw_df, test_raw_df], ignore_index=True)
            self.dtype_conversions = from_persisted.get("dtype_conversions", {})
            self.split_config = from_persisted.get("split_config", {"test_size": 0.20, "random_state": split_seed, "stratified": False})
            self.eda = from_persisted.get("eda") or full_eda_diagnostics(self.train_raw, target_col=self.target_col)
            self.recommendations = from_persisted.get("recommendations") or generate_all_recommendations(
                col_stats=self.eda["column_stats"],
                anomalies=self.eda["anomalies"],
                target_col=self.target_col,
                is_supervised=self.is_supervised,
            )
            self.user_configs = from_persisted.get("user_configs") or {
                col: rec_info["recommendation"].copy()
                for col, rec_info in self.recommendations.items()
            }
            self.problem_info = from_persisted.get("problem_info") or self._compute_problem_info()
        else:
            if raw_df is None or len(raw_df) < 6:
                raise ValueError("Dataset must contain at least 6 rows for safe Train/Test splitting.")

            # Clean string currency/spaces before type inference
            self.cleaned_raw_df, self.dtype_conversions = preprocess_and_clean_dtypes(raw_df)

            if self.is_supervised and self.target_col:
                if self.target_col not in self.cleaned_raw_df.columns:
                    raise ValueError(f"Selected target column '{self.target_col}' not found in dataset.")
                t_non_null = self.cleaned_raw_df[self.target_col].dropna()
                if len(t_non_null) < 6 or t_non_null.nunique() < 2:
                    raise ValueError(
                        f"Target column '{self.target_col}' is constant or has too few labeled rows ({t_non_null.nunique()} unique values)."
                    )

            # Enforce anti-data leakage split immediately
            stratified_used = False
            test_size = 0.20
            if len(self.cleaned_raw_df) < 10:
                test_size = 0.25

            if self.is_supervised and self.target_col and self.target_col in self.cleaned_raw_df.columns:
                target_series = self.cleaned_raw_df[self.target_col]
                stratify = None
                if (
                    target_series.isna().sum() == 0
                    and target_series.nunique() <= 15
                    and target_series.value_counts().min() >= 2
                ):
                    stratify = target_series

                try:
                    self.train_raw, self.test_raw = train_test_split(
                        self.cleaned_raw_df, test_size=test_size, random_state=split_seed, stratify=stratify
                    )
                    stratified_used = stratify is not None
                except Exception:
                    self.train_raw, self.test_raw = train_test_split(
                        self.cleaned_raw_df, test_size=test_size, random_state=split_seed
                    )
            else:
                self.train_raw, self.test_raw = train_test_split(
                    self.cleaned_raw_df, test_size=test_size, random_state=split_seed
                )

            self.split_config = {
                "test_size": test_size,
                "random_state": split_seed,
                "stratified": stratified_used,
            }

            # Compute EDA diagnostics STRICTLY on the training partition to prevent leakage!
            self.eda = full_eda_diagnostics(self.train_raw, target_col=self.target_col)

            # Initial automated recommendations
            self.recommendations = generate_all_recommendations(
                col_stats=self.eda["column_stats"],
                anomalies=self.eda["anomalies"],
                target_col=self.target_col,
                is_supervised=self.is_supervised,
            )

            # Active user configurations (defaulting to recommendations)
            self.user_configs = {
                col: rec_info["recommendation"].copy()
                for col, rec_info in self.recommendations.items()
            }

            self.problem_info = self._compute_problem_info()

        # Transformed partitions (populated on V1 execution)
        self.train_transformed: Optional[pd.DataFrame] = None
        self.test_transformed: Optional[pd.DataFrame] = None
        self.pipeline_audit: Optional[Dict[str, Any]] = None
        self.benchmark_results: Optional[Dict[str, Any]] = None

    def _compute_problem_info(self, user_override: Optional[str] = None) -> Dict[str, Any]:
        if not self.is_supervised or not self.target_col:
            return detect_problem_type(self.train_raw, target_col=None)
        try:
            return detect_problem_type(
                self.train_raw,
                target_col=self.target_col,
                user_override=user_override,
                col_types=self.eda.get("column_types"),
            )
        except ValueError as exc:
            return {
                "problem_type": "unsupervised",
                "target_col": self.target_col,
                "is_valid_for_training": False,
                "reason": str(exc),
                "warnings": [{"code": "invalid_target", "severity": "critical", "message": str(exc)}],
            }


# Session Registry (in-memory hot cache backed by SQLite PersistenceStore)
SESSIONS: Dict[str, DatasetSession] = {}


def create_session(
    name: str,
    raw_df: pd.DataFrame,
    is_supervised: bool = True,
    target_col: Optional[str] = None,
    persist: bool = True,
) -> DatasetSession:
    sess_id = f"proj_{uuid.uuid4().hex[:8]}"
    session = DatasetSession(
        session_id=sess_id,
        name=name,
        raw_df=raw_df,
        is_supervised=is_supervised,
        target_col=target_col,
    )
    SESSIONS[sess_id] = session
    if persist:
        store = get_persistence_store()
        store.save_project(
            project_id=sess_id,
            name=session.name,
            is_supervised=session.is_supervised,
            target_col=session.target_col,
            problem_info=session.problem_info,
            split_config=session.split_config,
            dtype_conversions=session.dtype_conversions,
            train_df=session.train_raw,
            test_df=session.test_raw,
            eda=session.eda,
            recommendations=session.recommendations,
            user_configs=session.user_configs,
        )
    return session


def get_session(session_id: str) -> Optional[DatasetSession]:
    if session_id in SESSIONS:
        return SESSIONS[session_id]
    try:
        store = get_persistence_store()
        meta = store.get_project_metadata(session_id)
        if not meta:
            return None
        train_df, test_df = store.load_project_splits(session_id)
        restored = DatasetSession(
            session_id=session_id,
            name=meta["name"],
            is_supervised=meta["is_supervised"],
            target_col=meta["target_col"],
            split_seed=meta.get("split_config", {}).get("random_state", 42),
            from_persisted=meta,
            train_raw_df=train_df,
            test_raw_df=test_df,
        )
        SESSIONS[session_id] = restored
        return restored
    except Exception:
        return None

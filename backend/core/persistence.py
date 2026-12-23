"""
persistence.py - SQLite Metadata & Controlled Artifact Storage for CleanML V2
Persists projects, dataset snapshots (CSV), immutable experiment records,
fitted pipeline artifacts (joblib in a controlled directory), and deployed models.
Enforces strict ID validation, path-traversal protection, and hashed API keys.
"""

import os
import re
import json
import shutil
import sqlite3
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple
import joblib
import pandas as pd

from core.experiment_engine import ExperimentRecord, TrainedPipelineWrapper

logger = logging.getLogger("cleanml.persistence")

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,80}$")
DEFAULT_RUNTIME_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "runtime"))


def validate_safe_id(identifier: str, label: str = "identifier") -> str:
    if not identifier or not isinstance(identifier, str) or not SAFE_ID_RE.fullmatch(identifier):
        raise ValueError(f"Invalid {label}: must contain only alphanumeric characters, '-', or '_' (3-80 chars).")
    return identifier


def safe_resolve_child(base_dir: str, *parts: str) -> str:
    real_base = os.path.realpath(base_dir)
    candidate = os.path.realpath(os.path.join(real_base, *parts))
    if candidate != real_base and not candidate.startswith(real_base + os.sep):
        raise ValueError("Path traversal attempt detected.")
    return candidate


class PersistenceStore:
    def __init__(self, runtime_dir: Optional[str] = None):
        self.runtime_dir = os.path.abspath(
            runtime_dir or os.environ.get("CLEANML_RUNTIME_DIR") or DEFAULT_RUNTIME_DIR
        )
        self.artifacts_dir = os.path.join(self.runtime_dir, "artifacts")
        self.datasets_dir = os.path.join(self.runtime_dir, "datasets")
        self.db_path = os.path.join(self.runtime_dir, "cleanml.db")
        os.makedirs(self.artifacts_dir, exist_ok=True)
        os.makedirs(self.datasets_dir, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    is_supervised INTEGER NOT NULL,
                    target_col TEXT,
                    problem_info_json TEXT,
                    split_config_json TEXT,
                    dtype_conversions_json TEXT,
                    rows_total INTEGER NOT NULL,
                    train_rows INTEGER NOT NULL,
                    test_rows INTEGER NOT NULL,
                    columns_json TEXT NOT NULL,
                    eda_json TEXT,
                    recommendations_json TEXT,
                    user_configs_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    is_baseline INTEGER NOT NULL DEFAULT 0,
                    is_recommended INTEGER NOT NULL DEFAULT 0,
                    is_champion INTEGER NOT NULL DEFAULT 0,
                    is_deployed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    artifact_rel_path TEXT,
                    FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS deployed_models (
                    model_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    experiment_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    algorithm_id TEXT NOT NULL,
                    algorithm_name TEXT NOT NULL,
                    target_col TEXT NOT NULL,
                    problem_type TEXT NOT NULL,
                    primary_metric TEXT NOT NULL,
                    cv_primary_score REAL,
                    test_primary_score REAL,
                    input_schema_json TEXT NOT NULL,
                    classes_json TEXT,
                    positive_label_json TEXT,
                    artifact_rel_path TEXT NOT NULL,
                    api_key_hash TEXT NOT NULL,
                    api_key_prefix TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
                );
                """
            )

    # ------------------------------------------------------------------
    # Projects & Dataset Snapshots
    # ------------------------------------------------------------------
    def save_project(
        self,
        project_id: str,
        name: str,
        is_supervised: bool,
        target_col: Optional[str],
        problem_info: Dict[str, Any],
        split_config: Dict[str, Any],
        dtype_conversions: Dict[str, str],
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        eda: Dict[str, Any],
        recommendations: Dict[str, Any],
        user_configs: Dict[str, Any],
    ) -> None:
        validate_safe_id(project_id, "project_id")
        proj_dir = safe_resolve_child(self.datasets_dir, project_id)
        os.makedirs(proj_dir, exist_ok=True)
        train_path = safe_resolve_child(proj_dir, "train_raw.csv")
        test_path = safe_resolve_child(proj_dir, "test_raw.csv")

        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        now = datetime.now(timezone.utc).isoformat()
        rows_total = int(len(train_df) + len(test_df))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (
                    project_id, name, is_supervised, target_col, problem_info_json,
                    split_config_json, dtype_conversions_json, rows_total,
                    train_rows, test_rows, columns_json, eda_json,
                    recommendations_json, user_configs_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    name=excluded.name,
                    is_supervised=excluded.is_supervised,
                    target_col=excluded.target_col,
                    problem_info_json=excluded.problem_info_json,
                    split_config_json=excluded.split_config_json,
                    eda_json=excluded.eda_json,
                    recommendations_json=excluded.recommendations_json,
                    user_configs_json=excluded.user_configs_json,
                    updated_at=excluded.updated_at
                """,
                (
                    project_id,
                    name,
                    1 if is_supervised else 0,
                    target_col,
                    json.dumps(problem_info, default=str),
                    json.dumps(split_config, default=str),
                    json.dumps(dtype_conversions, default=str),
                    rows_total,
                    int(len(train_df)),
                    int(len(test_df)),
                    json.dumps(list(train_df.columns)),
                    json.dumps(eda, default=str),
                    json.dumps(recommendations, default=str),
                    json.dumps(user_configs, default=str),
                    now,
                    now,
                ),
            )

    def update_project_configs(
        self,
        project_id: str,
        user_configs: Optional[Dict[str, Any]] = None,
        target_col: Optional[str] = None,
        is_supervised: Optional[bool] = None,
        problem_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        validate_safe_id(project_id, "project_id")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
            if not row:
                raise KeyError(f"Project '{project_id}' not found.")
            new_configs = json.dumps(user_configs, default=str) if user_configs is not None else row["user_configs_json"]
            new_target = target_col if target_col is not None else row["target_col"]
            new_sup = (1 if is_supervised else 0) if is_supervised is not None else row["is_supervised"]
            new_pinfo = json.dumps(problem_info, default=str) if problem_info is not None else row["problem_info_json"]
            conn.execute(
                """
                UPDATE projects
                SET user_configs_json = ?, target_col = ?, is_supervised = ?, problem_info_json = ?, updated_at = ?
                WHERE project_id = ?
                """,
                (new_configs, new_target, new_sup, new_pinfo, now, project_id),
            )

    def get_project_metadata(self, project_id: str) -> Optional[Dict[str, Any]]:
        validate_safe_id(project_id, "project_id")
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
            if not row:
                return None
            return {
                "project_id": row["project_id"],
                "name": row["name"],
                "is_supervised": bool(row["is_supervised"]),
                "target_col": row["target_col"],
                "problem_info": json.loads(row["problem_info_json"]) if row["problem_info_json"] else {},
                "split_config": json.loads(row["split_config_json"]) if row["split_config_json"] else {},
                "dtype_conversions": json.loads(row["dtype_conversions_json"]) if row["dtype_conversions_json"] else {},
                "rows_total": row["rows_total"],
                "train_rows": row["train_rows"],
                "test_rows": row["test_rows"],
                "columns": json.loads(row["columns_json"]),
                "eda": json.loads(row["eda_json"]) if row["eda_json"] else {},
                "recommendations": json.loads(row["recommendations_json"]) if row["recommendations_json"] else {},
                "user_configs": json.loads(row["user_configs_json"]) if row["user_configs_json"] else {},
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

    def load_project_splits(self, project_id: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        validate_safe_id(project_id, "project_id")
        proj_dir = safe_resolve_child(self.datasets_dir, project_id)
        train_path = safe_resolve_child(proj_dir, "train_raw.csv")
        test_path = safe_resolve_child(proj_dir, "test_raw.csv")
        if not os.path.exists(train_path) or not os.path.exists(test_path):
            raise FileNotFoundError(f"Dataset snapshots missing for project '{project_id}'.")
        return pd.read_csv(train_path), pd.read_csv(test_path)

    def list_projects(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.project_id, p.name, p.is_supervised, p.target_col, p.rows_total,
                       p.train_rows, p.test_rows, p.created_at, p.updated_at, p.problem_info_json,
                       (SELECT COUNT(*) FROM experiments e WHERE e.project_id = p.project_id) AS experiment_count,
                       (SELECT COUNT(*) FROM deployed_models m WHERE m.project_id = p.project_id) AS model_count
                FROM projects p
                ORDER BY p.updated_at DESC
                """
            ).fetchall()
            out = []
            for r in rows:
                pinfo = json.loads(r["problem_info_json"]) if r["problem_info_json"] else {}
                out.append({
                    "project_id": r["project_id"],
                    "name": r["name"],
                    "is_supervised": bool(r["is_supervised"]),
                    "target_col": r["target_col"],
                    "problem_type": pinfo.get("problem_type", "unsupervised"),
                    "rows_total": r["rows_total"],
                    "train_rows": r["train_rows"],
                    "test_rows": r["test_rows"],
                    "experiment_count": r["experiment_count"],
                    "model_count": r["model_count"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                })
            return out

    def delete_project(self, project_id: str) -> bool:
        validate_safe_id(project_id, "project_id")
        with self._connect() as conn:
            exp_rows = conn.execute(
                "SELECT artifact_rel_path FROM experiments WHERE project_id = ?", (project_id,)
            ).fetchall()
            mod_rows = conn.execute(
                "SELECT artifact_rel_path FROM deployed_models WHERE project_id = ?", (project_id,)
            ).fetchall()
            cur = conn.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
            if cur.rowcount == 0:
                return False

        for r in list(exp_rows) + list(mod_rows):
            rel = r["artifact_rel_path"]
            if rel:
                self._delete_artifact_rel(rel)

        proj_dir = safe_resolve_child(self.datasets_dir, project_id)
        if os.path.exists(proj_dir):
            shutil.rmtree(proj_dir, ignore_errors=True)
        return True

    # ------------------------------------------------------------------
    # Controlled Joblib Artifacts (Never load untrusted files)
    # ------------------------------------------------------------------
    def _save_artifact(self, artifact_id: str, wrapper: TrainedPipelineWrapper) -> str:
        validate_safe_id(artifact_id, "artifact_id")
        rel_name = f"{artifact_id}.joblib"
        abs_path = safe_resolve_child(self.artifacts_dir, rel_name)
        joblib.dump(wrapper, abs_path, compress=3)
        return rel_name

    def _load_artifact_rel(self, rel_path: str) -> TrainedPipelineWrapper:
        if not rel_path or os.path.isabs(rel_path) or ".." in rel_path or "/" in rel_path or "\\" in rel_path:
            raise ValueError("Invalid artifact reference.")
        abs_path = safe_resolve_child(self.artifacts_dir, rel_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError("Model artifact is missing from controlled storage.")
        obj = joblib.load(abs_path)
        if not isinstance(obj, TrainedPipelineWrapper):
            raise ValueError("Artifact integrity check failed.")
        return obj

    def _delete_artifact_rel(self, rel_path: str) -> None:
        try:
            if rel_path and not os.path.isabs(rel_path) and ".." not in rel_path:
                abs_path = safe_resolve_child(self.artifacts_dir, rel_path)
                if os.path.exists(abs_path):
                    os.remove(abs_path)
        except Exception as exc:
            logger.warning("Failed deleting artifact: %s", type(exc).__name__)

    # ------------------------------------------------------------------
    # Experiments
    # ------------------------------------------------------------------
    def save_experiment(self, record: ExperimentRecord, wrapper: Optional[TrainedPipelineWrapper] = None) -> None:
        validate_safe_id(record.experiment_id, "experiment_id")
        validate_safe_id(record.project_id, "project_id")

        rel_path = None
        if wrapper is not None:
            art_id = record.artifact_id or f"art_{record.experiment_id}"
            rel_path = self._save_artifact(art_id, wrapper)
            record.artifact_id = art_id

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT artifact_rel_path FROM experiments WHERE experiment_id = ?", (record.experiment_id,)
            ).fetchone()
            if rel_path is None and existing:
                rel_path = existing["artifact_rel_path"]

            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, project_id, name, mode, status, algorithm_id,
                    is_baseline, is_recommended, is_champion, is_deployed, created_at,
                    record_json, artifact_rel_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id) DO UPDATE SET
                    status=excluded.status,
                    is_recommended=excluded.is_recommended,
                    is_champion=excluded.is_champion,
                    is_deployed=excluded.is_deployed,
                    record_json=excluded.record_json,
                    artifact_rel_path=COALESCE(excluded.artifact_rel_path, experiments.artifact_rel_path)
                """,
                (
                    record.experiment_id,
                    record.project_id,
                    record.name,
                    record.mode,
                    record.status,
                    record.algorithm_id,
                    1 if record.is_baseline else 0,
                    1 if record.is_recommended else 0,
                    1 if record.is_champion else 0,
                    1 if record.is_deployed else 0,
                    record.created_at,
                    record.model_dump_json(),
                    rel_path,
                ),
            )

    def get_experiment(self, project_id: str, experiment_id: str) -> Optional[ExperimentRecord]:
        validate_safe_id(project_id, "project_id")
        validate_safe_id(experiment_id, "experiment_id")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT record_json FROM experiments WHERE project_id = ? AND experiment_id = ?",
                (project_id, experiment_id),
            ).fetchone()
            if not row:
                return None
            return ExperimentRecord.model_validate_json(row["record_json"])

    def list_experiments(self, project_id: str) -> List[ExperimentRecord]:
        validate_safe_id(project_id, "project_id")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT record_json FROM experiments WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
            return [ExperimentRecord.model_validate_json(r["record_json"]) for r in rows]

    def load_experiment_wrapper(self, project_id: str, experiment_id: str) -> TrainedPipelineWrapper:
        validate_safe_id(project_id, "project_id")
        validate_safe_id(experiment_id, "experiment_id")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT artifact_rel_path FROM experiments WHERE project_id = ? AND experiment_id = ?",
                (project_id, experiment_id),
            ).fetchone()
            if not row or not row["artifact_rel_path"]:
                raise FileNotFoundError("Experiment artifact not found.")
            return self._load_artifact_rel(row["artifact_rel_path"])

    def select_champion_experiment(self, project_id: str, experiment_id: str) -> ExperimentRecord:
        validate_safe_id(project_id, "project_id")
        validate_safe_id(experiment_id, "experiment_id")
        exps = self.list_experiments(project_id)
        target_rec = None
        for exp in exps:
            if exp.experiment_id == experiment_id:
                exp.is_champion = True
                target_rec = exp
            else:
                exp.is_champion = False
            self.save_experiment(exp, wrapper=None)
        if not target_rec:
            raise KeyError(f"Experiment '{experiment_id}' not found in project '{project_id}'.")
        return target_rec

    def delete_experiment(self, project_id: str, experiment_id: str) -> bool:
        validate_safe_id(project_id, "project_id")
        validate_safe_id(experiment_id, "experiment_id")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT artifact_rel_path FROM experiments WHERE project_id = ? AND experiment_id = ?",
                (project_id, experiment_id),
            ).fetchone()
            if not row:
                return False
            # Do not delete artifact if an immutable deployed model still points to it
            used_by_model = conn.execute(
                "SELECT COUNT(*) AS cnt FROM deployed_models WHERE artifact_rel_path = ?",
                (row["artifact_rel_path"],),
            ).fetchone()["cnt"]
            conn.execute(
                "DELETE FROM experiments WHERE project_id = ? AND experiment_id = ?",
                (project_id, experiment_id),
            )
        if row["artifact_rel_path"] and used_by_model == 0:
            self._delete_artifact_rel(row["artifact_rel_path"])
        return True

    # ------------------------------------------------------------------
    # Deployed Models (Immutable Versions + Hashed API Keys)
    # ------------------------------------------------------------------
    def next_model_version(self, project_id: str) -> int:
        validate_safe_id(project_id, "project_id")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM deployed_models WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            return int(row["max_v"]) + 1

    def save_deployed_model(
        self,
        model_id: str,
        project_id: str,
        experiment_id: str,
        version: int,
        name: str,
        algorithm_id: str,
        algorithm_name: str,
        target_col: str,
        problem_type: str,
        primary_metric: str,
        cv_primary_score: Optional[float],
        test_primary_score: Optional[float],
        input_schema: List[Dict[str, Any]],
        classes: Optional[List[Any]],
        positive_label: Optional[Any],
        wrapper: TrainedPipelineWrapper,
        api_key_hash: str,
        api_key_prefix: str,
    ) -> Dict[str, Any]:
        validate_safe_id(model_id, "model_id")
        validate_safe_id(project_id, "project_id")
        validate_safe_id(experiment_id, "experiment_id")

        # Save an immutable copy of the pipeline artifact dedicated to this deployed model
        art_rel = self._save_artifact(f"deploy_{model_id}", wrapper)
        created_at = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO deployed_models (
                    model_id, project_id, experiment_id, version, name,
                    algorithm_id, algorithm_name, target_col, problem_type,
                    primary_metric, cv_primary_score, test_primary_score,
                    input_schema_json, classes_json, positive_label_json,
                    artifact_rel_path, api_key_hash, api_key_prefix, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    model_id,
                    project_id,
                    experiment_id,
                    version,
                    name,
                    algorithm_id,
                    algorithm_name,
                    target_col,
                    problem_type,
                    primary_metric,
                    cv_primary_score,
                    test_primary_score,
                    json.dumps(input_schema),
                    json.dumps(classes) if classes is not None else None,
                    json.dumps(positive_label) if positive_label is not None else None,
                    art_rel,
                    api_key_hash,
                    api_key_prefix,
                    created_at,
                ),
            )
        return self.get_deployed_model_public(model_id)

    def _row_to_public_model(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "model_id": row["model_id"],
            "project_id": row["project_id"],
            "experiment_id": row["experiment_id"],
            "version": row["version"],
            "name": row["name"],
            "algorithm_id": row["algorithm_id"],
            "algorithm_name": row["algorithm_name"],
            "target_col": row["target_col"],
            "problem_type": row["problem_type"],
            "primary_metric": row["primary_metric"],
            "cv_primary_score": row["cv_primary_score"],
            "test_primary_score": row["test_primary_score"],
            "input_schema": json.loads(row["input_schema_json"]),
            "classes": json.loads(row["classes_json"]) if row["classes_json"] else None,
            "positive_label": json.loads(row["positive_label_json"]) if row["positive_label_json"] else None,
            "api_key_prefix": row["api_key_prefix"],
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"],
        }

    def get_deployed_model_public(self, model_id: str) -> Optional[Dict[str, Any]]:
        validate_safe_id(model_id, "model_id")
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM deployed_models WHERE model_id = ?", (model_id,)).fetchone()
            if not row:
                return None
            return self._row_to_public_model(row)

    def list_deployed_models(self, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if project_id:
                validate_safe_id(project_id, "project_id")
                rows = conn.execute(
                    "SELECT * FROM deployed_models WHERE project_id = ? ORDER BY version DESC",
                    (project_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM deployed_models ORDER BY created_at DESC").fetchall()
            return [self._row_to_public_model(r) for r in rows]

    def get_model_auth_and_artifact(self, model_id: str) -> Optional[Dict[str, Any]]:
        validate_safe_id(model_id, "model_id")
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM deployed_models WHERE model_id = ?", (model_id,)).fetchone()
            if not row:
                return None
            pub = self._row_to_public_model(row)
            pub["api_key_hash"] = row["api_key_hash"]
            pub["artifact_rel_path"] = row["artifact_rel_path"]
            return pub

    def load_deployed_model_wrapper(self, model_id: str) -> TrainedPipelineWrapper:
        info = self.get_model_auth_and_artifact(model_id)
        if not info:
            raise KeyError(f"Deployed model '{model_id}' not found.")
        return self._load_artifact_rel(info["artifact_rel_path"])

    def update_model_api_key(self, model_id: str, new_hash: str, new_prefix: str) -> bool:
        validate_safe_id(model_id, "model_id")
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE deployed_models SET api_key_hash = ?, api_key_prefix = ? WHERE model_id = ?",
                (new_hash, new_prefix, model_id),
            )
            return cur.rowcount > 0

    def delete_deployed_model(self, model_id: str) -> bool:
        validate_safe_id(model_id, "model_id")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT artifact_rel_path FROM deployed_models WHERE model_id = ?", (model_id,)
            ).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM deployed_models WHERE model_id = ?", (model_id,))
        self._delete_artifact_rel(row["artifact_rel_path"])
        return True

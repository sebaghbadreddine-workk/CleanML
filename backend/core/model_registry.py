"""
model_registry.py - Deployed Model Lifecycle & API Key Management
Handles immutable model deployments, hashed API keys (SHA-256), and constant-time verification.
"""

import uuid
import hmac
import hashlib
import secrets
from typing import Dict, Any, Tuple, Optional

from core.persistence import PersistenceStore


def generate_api_key() -> Tuple[str, str, str]:
    """
    Generates (plaintext_key, sha256_hash, safe_prefix).
    Plaintext is shown once on deploy/rotate and never persisted.
    """
    raw_token = secrets.token_urlsafe(24)
    plaintext = f"cml_{raw_token}"
    key_hash = hashlib.sha256(plaintext.encode("utf-8")).hexdigest()
    prefix = f"{plaintext[:10]}..."
    return plaintext, key_hash, prefix


def hash_api_key(plaintext: str) -> str:
    return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()


class ModelRegistry:
    def __init__(self, store: PersistenceStore):
        self.store = store

    def deploy_experiment(self, project_id: str, experiment_id: str) -> Dict[str, Any]:
        exp = self.store.get_experiment(project_id, experiment_id)
        if not exp:
            raise KeyError(f"Experiment '{experiment_id}' not found in project '{project_id}'.")
        if exp.status != "completed":
            raise ValueError(f"Cannot deploy experiment '{experiment_id}' with status '{exp.status}'.")

        wrapper = self.store.load_experiment_wrapper(project_id, experiment_id)
        version = self.store.next_model_version(project_id)
        model_id = f"model_{uuid.uuid4().hex[:10]}"
        plaintext_key, key_hash, key_prefix = generate_api_key()

        cv_primary = exp.cv_metrics.get(exp.primary_metric, {}).get("mean")
        test_primary = None
        if exp.test_metrics and exp.primary_metric in exp.test_metrics:
            test_primary = exp.test_metrics[exp.primary_metric]

        # Enrich input_schema with active/required-for-batch flag (non-dropped features)
        prep_cfg = exp.preprocessing_config or {}
        enriched_schema = []
        for field in exp.input_schema:
            f_copy = dict(field)
            col_cfg = prep_cfg.get(field["name"], {})
            is_dropped = bool(
                col_cfg.get("drop", False)
                or col_cfg.get("imputation") == "drop_column"
                or col_cfg.get("action_type") == "drop"
            )
            f_copy["used_by_model"] = not is_dropped
            enriched_schema.append(f_copy)

        model_info = self.store.save_deployed_model(
            model_id=model_id,
            project_id=project_id,
            experiment_id=experiment_id,
            version=version,
            name=f"{exp.name} (v{version})",
            algorithm_id=exp.algorithm_id,
            algorithm_name=exp.algorithm_name,
            target_col=exp.target_col,
            problem_type=exp.problem_type,
            primary_metric=exp.primary_metric,
            cv_primary_score=cv_primary,
            test_primary_score=test_primary,
            input_schema=enriched_schema,
            classes=exp.classes,
            positive_label=exp.positive_label,
            wrapper=wrapper,
            api_key_hash=key_hash,
            api_key_prefix=key_prefix,
        )

        # Mark experiment as deployed & champion (without mutating its configs/metrics)
        exp.is_deployed = True
        exp.is_champion = True
        self.store.select_champion_experiment(project_id, experiment_id)
        self.store.save_experiment(exp, wrapper=None)

        return {
            "model": model_info,
            "api_key": plaintext_key,
            "notice": "Save this API key now. It is stored only as a cryptographic hash and will not be displayed again.",
        }

    def verify_api_key(self, model_id: str, provided_key: Optional[str]) -> bool:
        if not provided_key:
            return False
        info = self.store.get_model_auth_and_artifact(model_id)
        if not info or not info.get("is_active", True):
            return False
        provided_hash = hash_api_key(provided_key.strip())
        return hmac.compare_digest(provided_hash, info["api_key_hash"])

    def rotate_api_key(self, model_id: str) -> Dict[str, Any]:
        existing = self.store.get_deployed_model_public(model_id)
        if not existing:
            raise KeyError(f"Deployed model '{model_id}' not found.")
        plaintext_key, key_hash, key_prefix = generate_api_key()
        self.store.update_model_api_key(model_id, key_hash, key_prefix)
        return {
            "model_id": model_id,
            "api_key": plaintext_key,
            "api_key_prefix": key_prefix,
            "notice": "API key rotated. Previous key is immediately invalid.",
        }

"""
test_phase2_persistence_and_prediction.py
Tests Target Encoding cross-fitting leakage safety, SQLite + joblib persistence,
path-traversal & artifact security, API key hashing/rotation, single & batch prediction,
structured API errors, and backend restart recovery.
"""

import os
import sys
import io
import json
import time
import asyncio
import tempfile
import shutil
import joblib
import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from main import app
from api.session import reset_persistence_store, get_persistence_store
from api.routes_v2 import JOB_MANAGER
from core.sklearn_pipeline import ColumnPreprocessorTransformer
from core.persistence import PersistenceStore, validate_safe_id, safe_resolve_child


def test_target_encoding_cross_fitting_no_leakage():
    """
    Proves TargetEncoder inside ColumnPreprocessorTransformer uses cross-fitting on Train
    so row i's own target y_i NEVER leaks into row i's encoded value.
    """
    # Each category ('c0'..'c9') appears twice: once with y=0, once with y=1.
    # If full-fit transform leaked, every row would get ~0.5.
    # With true out-of-fold cross-fitting, when row (cat='c0', y=1) is encoded using only
    # the other rows (which has (cat='c0', y=0)), its value MUST differ from its partner (cat='c0', y=0)!
    cats = [f"c{i}" for i in range(10) for _ in range(2)]
    y = np.array([1, 0] * 10)
    df = pd.DataFrame({"cat": cats})

    prep = ColumnPreprocessorTransformer(
        preprocessing_config={"cat": {"imputation": "mode", "encoding": "target", "drop": False}}
    )
    out_train = prep.fit_transform(df, y)
    vals = out_train["cat"].values
    # Every pair (vals[2*i], vals[2*i+1]) has identical category c_i but opposite y ->
    # cross-fitting must NOT give identical leakage values across all pairs when smoothed/folded.
    # Specifically, verify at least some pairs differ (row with y=1 sees lower mean than row with y=0)!
    pair_diffs = [abs(vals[2 * i] - vals[2 * i + 1]) for i in range(10)]
    assert max(pair_diffs) > 0.05, f"Target encoding appears to leak full-train fit instead of cross-fitting: {vals}"

    # Verify unseen category on Test does not crash and produces global target prior (~0.5)
    test_df = pd.DataFrame({"cat": ["UNSEEN_CAT", "c0"]})
    out_test = prep.transform(test_df)
    assert np.isfinite(out_test["cat"].values).all()
    print("[PASS] test_target_encoding_cross_fitting_no_leakage")


def test_persistence_security_and_path_traversal():
    tmp_dir = tempfile.mkdtemp(prefix="cleanml_sec_")
    try:
        store = PersistenceStore(runtime_dir=tmp_dir)

        # Path traversal IDs rejected
        for bad_id in ["../evil", "a/b", "proj\\x", "x", "..", "id;drop"]:
            try:
                validate_safe_id(bad_id, "project_id")
                raise AssertionError(f"Should have rejected unsafe id: {bad_id}")
            except ValueError:
                pass

        try:
            safe_resolve_child(store.artifacts_dir, "..", "secret.txt")
            raise AssertionError("Should have blocked path traversal")
        except ValueError:
            pass

        # Arbitrary non-wrapper joblib artifact rejected
        bad_file = os.path.join(store.artifacts_dir, "evil_art.joblib")
        joblib.dump({"arbitrary": "payload"}, bad_file)
        try:
            store._load_artifact_rel("evil_art.joblib")
            raise AssertionError("Should have rejected non-TrainedPipelineWrapper artifact")
        except ValueError:
            pass
        print("[PASS] test_persistence_security_and_path_traversal")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


async def run_api_and_restart_tests():
    tmp_dir = tempfile.mkdtemp(prefix="cleanml_p2_")
    try:
        reset_persistence_store(runtime_dir=tmp_dir)
        transport = httpx.ASGITransport(app=app)

        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Ingest Bank Fraud via V1 upload -> synced to SQLite V2 project
            res = await client.post("/api/upload", data={"sample_id": "bank_fraud", "is_supervised": "true", "target_col": "is_fraud"})
            assert res.status_code == 200, res.text
            up = res.json()
            project_id = up["project_id"]

            # Verify project listing & detail
            res = await client.get("/api/v2/projects")
            assert res.status_code == 200 and any(p["project_id"] == project_id for p in res.json()["projects"])

            res = await client.get(f"/api/v2/projects/{project_id}")
            assert res.status_code == 200
            assert res.json()["problem_info"]["problem_type"] == "classification"

            # 2. Guided plan + async guided train with polling
            res = await client.get(f"/api/v2/projects/{project_id}/guided-plan")
            assert res.status_code == 200 and res.json()["can_train"] is True

            res = await client.post(f"/api/v2/projects/{project_id}/guided-train", json={"async_job": True})
            assert res.status_code == 200, res.text
            job_id = res.json()["job"]["job_id"]

            deadline = time.monotonic() + 180.0
            final_job = None
            while time.monotonic() < deadline:
                j_res = await client.get(f"/api/v2/jobs/{job_id}")
                assert j_res.status_code == 200, j_res.text
                final_job = j_res.json()["job"]
                if final_job["status"] in ("completed", "failed", "cancelled"):
                    break
                await asyncio.sleep(0.2)

            if final_job is None or final_job["status"] != "completed":
                exp_res = await client.get(f"/api/v2/projects/{project_id}/experiments")
                exps_found = exp_res.json().get("experiments", []) if exp_res.status_code == 200 else []
                raise AssertionError(
                    f"Guided-train job did not complete cleanly. "
                    f"status={final_job['status'] if final_job else 'unknown'}, "
                    f"error={final_job.get('error') if final_job else None}, "
                    f"experiments_found={len(exps_found)} "
                    f"({[e.get('experiment_id') for e in exps_found]})"
                )

            # 3. List experiments & verify Test metrics are empty before explicit evaluation
            res = await client.get(f"/api/v2/projects/{project_id}/experiments")
            assert res.status_code == 200
            exps = res.json()["experiments"]
            assert len(exps) == 4
            for e in exps:
                assert e["test_metrics"] is None

            champ = next(e for e in exps if e["is_champion"])
            champ_id = champ["experiment_id"]

            # Duplicate config check
            res = await client.post(f"/api/v2/projects/{project_id}/experiments/{champ_id}/duplicate-config")
            assert res.status_code == 200
            assert res.json()["config"]["algorithm_id"] == champ["algorithm_id"]

            # Explicit final Test evaluation
            res = await client.post(f"/api/v2/projects/{project_id}/experiments/{champ_id}/evaluate-test")
            assert res.status_code == 200
            assert res.json()["experiment"]["test_metrics"] is not None

            # 4. Deploy Champion -> receive API key once
            res = await client.post(f"/api/v2/projects/{project_id}/experiments/{champ_id}/deploy")
            assert res.status_code == 200, res.text
            deploy_data = res.json()
            model_id = deploy_data["model"]["model_id"]
            api_key = deploy_data["api_key"]
            assert api_key.startswith("cml_")

            # Verify public model & schema endpoints NEVER expose API key or internal artifact path
            m_res = await client.get(f"/api/v2/models/{model_id}")
            assert m_res.status_code == 200
            m_text = json.dumps(m_res.json())
            assert api_key not in m_text
            assert "api_key_hash" not in m_text
            assert "artifact_rel_path" not in m_text
            assert ".joblib" not in m_text

            s_res = await client.get(f"/api/v2/models/{model_id}/schema")
            assert s_res.status_code == 200
            assert len(s_res.json()["input_schema"]) == 13

            # 5. API Key enforcement
            valid_record = {
                "transaction_id": "T999999",
                "client_id": "C9999",
                "date": "05/07/2025",
                "heure": "14:20:00",
                "montant": "$1,250.50",  # currency string coercion test
                "devise": "MAD",
                "type_transaction": "paiement en ligne",
                "lieu": "UNSEEN_CITY",  # unseen category test
                "canal": "en ligne",
                "moyen_paiement": "Visa",
                "categorie_commerce": "voyage",
                "device_utilise": "Android",
                "score_risque_client": 8,
                "extra_unknown_field": "ignored_me",  # extra field warning test
            }

            # Missing API key -> 401
            r_no_key = await client.post(f"/api/v2/models/{model_id}/predict", json={"record": valid_record})
            assert r_no_key.status_code == 401 and r_no_key.json()["error"]["code"] == "MISSING_API_KEY"

            # Wrong API key -> 401
            r_bad_key = await client.post(
                f"/api/v2/models/{model_id}/predict",
                json={"record": valid_record},
                headers={"X-API-Key": "cml_wrong_key"},
            )
            assert r_bad_key.status_code == 401 and r_bad_key.json()["error"]["code"] == "INVALID_API_KEY"

            # Valid API key -> 200 with unseen category + extra field warnings
            r_ok = await client.post(
                f"/api/v2/models/{model_id}/predict",
                json={"record": valid_record},
                headers={"X-API-Key": api_key},
            )
            assert r_ok.status_code == 200, r_ok.text
            pred_json = r_ok.json()
            assert pred_json["prediction"] in (0, 1)
            assert pred_json["probabilities"] is not None
            assert any("extra field" in w.lower() for w in pred_json["warnings"])
            assert any("unseen category" in w.lower() for w in pred_json["warnings"])

            # Missing optional field -> imputed with warning
            partial_rec = dict(valid_record)
            partial_rec.pop("montant")
            r_miss = await client.post(
                f"/api/v2/models/{model_id}/predict",
                json={"record": partial_rec},
                headers={"X-API-Key": api_key},
            )
            assert r_miss.status_code == 200
            assert any("missing field" in w.lower() for w in r_miss.json()["warnings"])

            # All fields missing -> structured 422 error
            r_empty = await client.post(
                f"/api/v2/models/{model_id}/predict",
                json={"record": {}},
                headers={"X-API-Key": api_key},
            )
            assert r_empty.status_code == 422 and r_empty.json()["error"]["code"] == "NO_VALID_INPUT_FIELDS"

            # Invalid numeric string -> structured 422 field-level error
            bad_num = dict(valid_record)
            bad_num["montant"] = "not_a_number"
            r_bad_num = await client.post(
                f"/api/v2/models/{model_id}/predict",
                json={"record": bad_num},
                headers={"X-API-Key": api_key},
            )
            assert r_bad_num.status_code == 422 and r_bad_num.json()["error"]["code"] == "INVALID_FIELD_TYPE"
            assert "montant" in r_bad_num.json()["error"]["details"]["fields"]

            # 6. Batch prediction (CSV upload preserving row order, count, and partial row error)
            batch_df = pd.DataFrame([
                {**valid_record, "montant": "500.0"},
                {**valid_record, "montant": "bad_value"},
                {**valid_record, "montant": "2500.0"},
            ])
            csv_bytes = batch_df.to_csv(index=False).encode("utf-8")
            r_batch = await client.post(
                f"/api/v2/models/{model_id}/predict-batch",
                files={"file": ("batch.csv", io.BytesIO(csv_bytes), "text/csv")},
                headers={"X-API-Key": api_key},
            )
            assert r_batch.status_code == 200, r_batch.text
            b_data = r_batch.json()
            assert b_data["total_rows"] == 3
            assert b_data["succeeded_rows"] == 2
            assert b_data["failed_rows"] == 1
            assert [r["row_index"] for r in b_data["results"]] == [0, 1, 2]
            assert b_data["results"][0]["prediction"] is not None
            assert b_data["results"][1]["error"] is not None
            assert b_data["results"][2]["prediction"] is not None

            # Batch downloadable CSV
            r_batch_csv = await client.post(
                f"/api/v2/models/{model_id}/predict-batch?download=csv",
                files={"file": ("batch.csv", io.BytesIO(csv_bytes), "text/csv")},
                headers={"X-API-Key": api_key},
            )
            assert r_batch_csv.status_code == 200 and "prediction" in r_batch_csv.text

            # Batch missing required column -> structured 422 error
            bad_batch_csv = pd.DataFrame([{"unknown_col": 1}]).to_csv(index=False).encode("utf-8")
            r_missing_col = await client.post(
                f"/api/v2/models/{model_id}/predict-batch",
                files={"file": ("bad_batch.csv", io.BytesIO(bad_batch_csv), "text/csv")},
                headers={"X-API-Key": api_key},
            )
            assert r_missing_col.status_code == 422 and r_missing_col.json()["error"]["code"] == "MISSING_REQUIRED_COLUMNS"

            # 7. API Key Rotation
            r_rot = await client.post(f"/api/v2/models/{model_id}/rotate-api-key")
            assert r_rot.status_code == 200
            new_api_key = r_rot.json()["api_key"]
            assert new_api_key != api_key

            # Old key fails, new key works
            r_old = await client.post(
                f"/api/v2/models/{model_id}/predict",
                json={"record": valid_record},
                headers={"X-API-Key": api_key},
            )
            assert r_old.status_code == 401
            r_new = await client.post(
                f"/api/v2/models/{model_id}/predict",
                json={"record": valid_record},
                headers={"X-API-Key": new_api_key},
            )
            assert r_new.status_code == 200

        # ------------------------------------------------------------------
        # 8. RESTART RECOVERY TEST: clear all in-memory state and rebind PersistenceStore
        # ------------------------------------------------------------------
        reset_persistence_store(runtime_dir=tmp_dir)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client2:
            # Project & experiments survive restart
            p_res = await client2.get(f"/api/v2/projects/{project_id}")
            assert p_res.status_code == 200

            e_res = await client2.get(f"/api/v2/projects/{project_id}/experiments")
            assert e_res.status_code == 200 and len(e_res.json()["experiments"]) == 4

            # Deployed model & schema survive restart, and prediction works with rotated API key!
            m2_res = await client2.get(f"/api/v2/models/{model_id}")
            assert m2_res.status_code == 200

            pred_after_restart = await client2.post(
                f"/api/v2/models/{model_id}/predict",
                json={"record": valid_record},
                headers={"X-API-Key": new_api_key},
            )
            assert pred_after_restart.status_code == 200, pred_after_restart.text
            assert pred_after_restart.json()["prediction"] in (0, 1)

            # Cleanup deletion tests
            del_m = await client2.delete(f"/api/v2/models/{model_id}")
            assert del_m.status_code == 200
            del_p = await client2.delete(f"/api/v2/projects/{project_id}")
            assert del_p.status_code == 200

        print("[PASS] run_api_and_restart_tests")
    finally:
        JOB_MANAGER.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        reset_persistence_store()


if __name__ == "__main__":
    test_target_encoding_cross_fitting_no_leakage()
    test_persistence_security_and_path_traversal()
    asyncio.run(run_api_and_restart_tests())
    print("=" * 70)
    print(">>> ALL PHASE 2 PERSISTENCE & PREDICTION TESTS PASSED!")
    print("=" * 70)

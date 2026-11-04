"""
test_api_endpoints.py - Integration Testing for FastAPI Endpoints
Tests all API endpoints using httpx Client with ASGITransport.
"""

import sys
import os
import asyncio
import httpx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from main import app


async def main():
    print("=" * 70)
    print("[TEST] Testing FastAPI REST Endpoints")
    print("=" * 70)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Health check
        res = await client.get("/")
        assert res.status_code == 200
        print("1. Root / endpoint: OK")

        # 2. Samples endpoint
        res = await client.get("/api/samples")
        assert res.status_code == 200
        samples = res.json()
        assert len(samples) >= 2
        print(f"2. Samples endpoint: OK ({len(samples)} samples available)")

        # 3. Upload / Select Sample
        res = await client.post("/api/upload", data={"sample_id": "bank_fraud", "is_supervised": "true", "target_col": "is_fraud"})
        assert res.status_code == 200, res.text
        upload_data = res.json()
        session_id = upload_data["session_id"]
        print(f"3. Upload Sample (Bank Fraud): OK, session_id={session_id}")
        print(f"   Train samples={upload_data['train_rows']}, Test samples={upload_data['test_rows']}")

        # 4. EDA Diagnostics
        res = await client.get(f"/api/session/{session_id}/eda")
        assert res.status_code == 200
        eda_data = res.json()
        print("4. EDA endpoint: OK")
        print(f"   Total cols={eda_data['radar']['total_columns']}, Outlier features={eda_data['radar']['features_with_outliers']}")

        # 5. Chart endpoint
        res = await client.get(f"/api/session/{session_id}/chart/montant")
        assert res.status_code == 200
        chart_data = res.json()
        assert chart_data["type"] == "numeric"
        print("5. Feature Chart endpoint (/chart/montant): OK")

        # 6. Recommendations
        res = await client.get(f"/api/session/{session_id}/recommendations")
        assert res.status_code == 200
        recs = res.json()["recommendations"]
        print(f"6. Recommendations endpoint: OK ({len(recs)} features)")

        # 7. Live Preview
        preview_payload = {
            "feature": "montant",
            "config": recs["montant"]["recommendation"]
        }
        res = await client.post(f"/api/session/{session_id}/preview", json=preview_payload)
        assert res.status_code == 200
        preview_data = res.json()
        assert preview_data["after_stats"]["missing_count"] == 0
        print("7. Feature Live Preview endpoint: OK")

        # 8. Apply Pipeline
        user_configs = {col: r["recommendation"] for col, r in recs.items()}
        res = await client.post(f"/api/session/{session_id}/apply", json={"configurations": user_configs})
        assert res.status_code == 200
        apply_data = res.json()
        print(f"8. Apply Pipeline endpoint: OK, Train shape after={apply_data['train_shape']}")

        # 9. Model Benchmark
        res = await client.post(f"/api/session/{session_id}/benchmark")
        assert res.status_code == 200
        bench_data = res.json()
        print(f"9. Benchmark endpoint: OK, Headline: {bench_data['headline_improvement']}")

        # 10. Export Excel
        res = await client.get(f"/api/session/{session_id}/export/excel")
        assert res.status_code == 200
        assert len(res.content) > 2000
        print(f"10. Export Styled Excel Report endpoint: OK ({len(res.content)} bytes)")

        print("=" * 70)
        print(">>> SUCCESS: ALL FASTAPI API ENDPOINTS VERIFIED & WORKING!")
        print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())

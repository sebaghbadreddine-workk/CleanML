"""
main.py - FastAPI Application Entry Point
Generic Data Preprocessing, Cleaning & ML Evaluation Web Application (V1 + V2).
"""

import os
import sys

# Ensure backend directory is in sys.path when executed directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.routes import router
from api.routes_v2 import router_v2, CleanMLAPIError, JOB_MANAGER
from core.prediction import PredictionValidationError


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        yield
    finally:
        JOB_MANAGER.shutdown(wait=True, cancel_futures=True)


app = FastAPI(
    title="CleanML Studio API (V1 + V2)",
    description="Generic, domain-agnostic automated EDA, preprocessing pipeline, ML experiment engine & prediction API.",
    version="2.0.0",
    lifespan=lifespan,
)

# Deliberate local SaaS CORS policy (no wildcard with credentials)
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Accept"],
)


@app.exception_handler(CleanMLAPIError)
async def cleanml_api_error_handler(_request: Request, exc: CleanMLAPIError):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            }
        },
    )


@app.exception_handler(PredictionValidationError)
async def prediction_validation_error_handler(_request: Request, exc: PredictionValidationError):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            }
        },
    )


# Register V1 and V2 API Routers
app.include_router(router)
app.include_router(router_v2)

# Mount frontend build if available for seamless unified web deployment
dist_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))
if os.path.exists(dist_path):
    app.mount("/", StaticFiles(directory=dist_path, html=True), name="static")
else:
    @app.get("/")
    def root():
        return {
            "status": "online",
            "service": "CleanML Studio API",
            "version": "2.0.0",
            "docs_url": "/docs",
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)

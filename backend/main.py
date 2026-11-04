"""
main.py - FastAPI Application Entry Point
Generic Data Preprocessing, Cleaning & ML Evaluation Web Application.
"""

import os
import sys

# Ensure backend directory is in sys.path when executed directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from api.routes import router

app = FastAPI(
    title="Data Preprocessing, Cleaning & ML Evaluation API",
    description="Generic, domain-agnostic automated EDA, preprocessing pipeline & ML benchmarking system.",
    version="1.0.0"
)

# Configure CORS for local development and Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Router
app.include_router(router)

# Mount frontend build if available for seamless unified web deployment
dist_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))
if os.path.exists(dist_path):
    app.mount("/", StaticFiles(directory=dist_path, html=True), name="static")
else:
    @app.get("/")
    def root():
        return {
            "status": "online",
            "service": "Data Preprocessing, Cleaning & ML Evaluation API",
            "version": "1.0.0",
            "docs_url": "/docs"
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)


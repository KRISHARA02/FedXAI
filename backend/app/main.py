"""FastAPI Backend Application Entry Point for FedXAI."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.api.routes import (
    datasets_router,
    explainability_router,
    federated_router,
    health_router,
    models_router,
    status_router,
    training_router,
)
from backend.app.core import settings

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Privacy-Preserving Multimodal Deep Learning for Alzheimer's Disease Diagnosis REST API",
)

# Configure CORS Middleware for Vite Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Routers
app.include_router(health_router, prefix=settings.API_PREFIX, tags=["Health"])
app.include_router(models_router, prefix=settings.API_PREFIX, tags=["Models"])
app.include_router(datasets_router, prefix=settings.API_PREFIX, tags=["Datasets"])
app.include_router(status_router, prefix=settings.API_PREFIX, tags=["Status"])
app.include_router(training_router, prefix=f"{settings.API_PREFIX}/training", tags=["Training"])
app.include_router(federated_router, prefix=f"{settings.API_PREFIX}/federated", tags=["Federated Learning"])
app.include_router(explainability_router, prefix=f"{settings.API_PREFIX}/explainability", tags=["Explainability"])


@app.get("/")
def root() -> dict:
    """Root endpoint redirecting to docs or health check."""
    return {
        "message": "Welcome to FedXAI API",
        "docs": "/docs",
        "health": f"{settings.API_PREFIX}/health",
    }

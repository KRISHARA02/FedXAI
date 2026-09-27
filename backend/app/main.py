import math
import time
from contextlib import asynccontextmanager
from typing import Dict, List
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from backend.app.api.routes import (
    audit_router,
    auth_router,
    clinical_router,
    consortium_router,
    model_versions_router,
    overview_router,
    datasets_router,
    explainability_router,
    federated_router,
    health_router,
    models_router,
    status_router,
    training_router,
)
from backend.app.core import settings
from backend.app.core.seed import seed_demo_data

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the node database and, on first start, the demo accounts and synthetic patients."""
    seed_demo_data()
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=(
        "FedXAI clinical node API: structured-feature assessment of MCI progression risk with SHAP "
        "explanations, federated training across hospitals, model registry and audit log. "
        "The /training, /federated, /explainability, /models, /datasets and /status endpoints belong "
        "to the earlier 3D-MRI research prototype and are not used by the clinical interface."
    ),
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Sanitize RequestValidationError details to prevent json.dumps crashes on NaN/Inf floats."""
    errors = []
    for err in exc.errors():
        err_copy = dict(err)
        if "input" in err_copy:
            inp = err_copy["input"]
            if isinstance(inp, float) and (math.isnan(inp) or math.isinf(inp)):
                err_copy["input"] = str(inp)
        errors.append(err_copy)
    return JSONResponse(
        status_code=422,
        content={"detail": errors},
    )


# 1. Rate Limiting Middleware (Sliding Window per IP)
_rate_limit_store: Dict[str, List[float]] = {}


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    client_ip = request.client.host if request.client else "127.0.0.1"
    now = time.time()
    window = 60.0

    if client_ip not in _rate_limit_store:
        _rate_limit_store[client_ip] = []

    # Filter timestamps within sliding window
    _rate_limit_store[client_ip] = [t for t in _rate_limit_store[client_ip] if now - t < window]

    if len(_rate_limit_store[client_ip]) >= settings.RATE_LIMIT_PER_MINUTE:
        return JSONResponse(
            status_code=429,
            content={"detail": "Too many requests. Rate limit exceeded."},
            headers={"Retry-After": "60"},
        )

    _rate_limit_store[client_ip].append(now)
    return await call_next(request)


# 2. Maximum Payload Size Protection Middleware
@app.middleware("http")
async def enforce_max_body_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > settings.MAX_REQUEST_SIZE_BYTES:
        return JSONResponse(
            status_code=413,
            content={"detail": "Request payload exceeds maximum allowed size."},
        )
    return await call_next(request)


# 3. HTTP Security Headers Middleware
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if request.url.scheme == "https":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


# Configure Restricted CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=settings.CORS_ALLOW_METHODS,
    allow_headers=settings.CORS_ALLOW_HEADERS,
)

# Clinical node (PRD v2.2 workflow)
app.include_router(overview_router, prefix=settings.API_PREFIX, tags=["Overview"])
app.include_router(clinical_router, prefix=settings.API_PREFIX, tags=["Patients and assessments"])
app.include_router(consortium_router, prefix=f"{settings.API_PREFIX}/consortium", tags=["Consortium training"])
app.include_router(model_versions_router, prefix=f"{settings.API_PREFIX}/model-versions", tags=["Model registry"])
app.include_router(audit_router, prefix=f"{settings.API_PREFIX}/audit", tags=["Audit log"])

# Earlier research prototype (3D MRI multimodal pipeline)
app.include_router(health_router, prefix=settings.API_PREFIX, tags=["Health"])
app.include_router(auth_router, prefix=settings.API_PREFIX, tags=["Authentication"])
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


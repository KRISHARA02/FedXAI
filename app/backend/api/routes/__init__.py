"""API Routes Package."""

from backend.api.routes.audit_log import router as audit_router
from backend.api.routes.auth import router as auth_router
from backend.api.routes.clinical import router as clinical_router
from backend.api.routes.consortium import router as consortium_router
from backend.api.routes.federation import router as federation_router
from backend.api.routes.health import router as health_router
from backend.api.routes.model_versions import router as model_versions_router
from backend.api.routes.overview import router as overview_router
from backend.api.routes.reports import router as reports_router
from backend.api.routes.users import router as users_router

__all__ = [
    "audit_router",
    "auth_router",
    "clinical_router",
    "consortium_router",
    "federation_router",
    "health_router",
    "model_versions_router",
    "overview_router",
    "reports_router",
    "users_router",
]

"""API Routes Package."""

from backend.app.api.routes.audit_log import router as audit_router
from backend.app.api.routes.auth import router as auth_router
from backend.app.api.routes.clinical import router as clinical_router
from backend.app.api.routes.consortium import router as consortium_router
from backend.app.api.routes.model_versions import router as model_versions_router
from backend.app.api.routes.overview import router as overview_router
from backend.app.api.routes.datasets import router as datasets_router
from backend.app.api.routes.explainability import router as explainability_router
from backend.app.api.routes.federated import router as federated_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.models import router as models_router
from backend.app.api.routes.status import router as status_router
from backend.app.api.routes.training import router as training_router

__all__ = [
    "audit_router",
    "clinical_router",
    "consortium_router",
    "model_versions_router",
    "overview_router",
    "auth_router",
    "health_router",
    "models_router",
    "datasets_router",
    "status_router",
    "training_router",
    "federated_router",
    "explainability_router",
]

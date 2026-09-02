"""API Routes Package."""

from backend.app.api.routes.auth import router as auth_router
from backend.app.api.routes.datasets import router as datasets_router
from backend.app.api.routes.explainability import router as explainability_router
from backend.app.api.routes.federated import router as federated_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.models import router as models_router
from backend.app.api.routes.status import router as status_router
from backend.app.api.routes.training import router as training_router

__all__ = [
    "auth_router",
    "health_router",
    "models_router",
    "datasets_router",
    "status_router",
    "training_router",
    "federated_router",
    "explainability_router",
]

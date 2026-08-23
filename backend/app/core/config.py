"""Backend Core Settings for FedXAI."""

import os
from typing import List
from pydantic import BaseModel


class Settings(BaseModel):
    """Application settings with environment variable support."""

    PROJECT_NAME: str = "FedXAI API"
    VERSION: str = "0.1.0"
    API_PREFIX: str = "/api"
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ]


settings = Settings()

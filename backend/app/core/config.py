"""Backend Core Settings for FedXAI."""

import json
import os
from typing import Dict, List, Optional
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass


def _parse_list_env(env_var: str, default: List[str]) -> List[str]:
    val = os.getenv(env_var)
    if not val:
        return default
    return [item.strip() for item in val.split(",") if item.strip()]


def _parse_dict_env(env_var: str, default: Dict[str, str]) -> Dict[str, str]:
    val = os.getenv(env_var)
    if not val:
        return default
    try:
        parsed = json.loads(val)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return default


class Settings(BaseModel):
    """Application settings with environment variable support."""

    PROJECT_NAME: str = "FedXAI API"
    VERSION: str = "0.1.0"
    API_PREFIX: str = "/api"
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")

    # Security & Auth Settings
    REQUIRE_AUTH: bool = os.getenv("REQUIRE_AUTH", "false").lower() in ("true", "1", "yes")
    API_SECRET_KEYS: List[str] = _parse_list_env(
        "API_SECRET_KEYS",
        ["fedxai_demo_key_2026", "fedxai_admin_token_sec99"],
    )
    CLIENT_TOKENS: Dict[str, str] = _parse_dict_env(
        "CLIENT_TOKENS_JSON",
        {
            "client_1": "token_hosp_a_89f1",
            "client_2": "token_hosp_b_32a4",
            "client_3": "token_hosp_c_77e9",
            "client_4": "token_hosp_d_14b2",
            "client_5": "token_hosp_e_99c3",
        },
    )

    # CORS Settings
    CORS_ORIGINS: List[str] = _parse_list_env(
        "CORS_ORIGINS",
        ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"],
    )
    CORS_ALLOW_METHODS: List[str] = ["GET", "POST", "PUT", "OPTIONS", "DELETE"]
    CORS_ALLOW_HEADERS: List[str] = ["Authorization", "Content-Type", "Accept"]

    # Protection & Limits
    RATE_LIMIT_PER_MINUTE: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "100"))
    MAX_REQUEST_SIZE_BYTES: int = int(os.getenv("MAX_REQUEST_SIZE_BYTES", str(10 * 1024 * 1024)))  # 10MB

    # Clinical node settings (PRD workflow)
    DATA_DIR: str = os.getenv("FEDXAI_DATA_DIR", "data")
    NODE_SITE_ID: str = os.getenv("FEDXAI_NODE_SITE_ID", "hospital_a")
    SESSION_HOURS: int = int(os.getenv("FEDXAI_SESSION_HOURS", "8"))
    # Password given to the seeded demo accounts on first start (development only).
    DEMO_PASSWORD: str = os.getenv("FEDXAI_DEMO_PASSWORD", "fedxai-demo")

    # SMTP Email Settings
    SMTP_HOST: str = os.getenv("SMTP_HOST", "")
    SMTP_PORT: int = int(os.getenv("SMTP_PORT", "587"))
    SMTP_USER: str = os.getenv("SMTP_USER", "")
    SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "")
    SMTP_FROM_EMAIL: str = os.getenv("SMTP_FROM_EMAIL", "FedXAI Security <noreply@fedxai.health>")
    SMTP_USE_TLS: bool = os.getenv("SMTP_USE_TLS", "true").lower() in ("true", "1", "yes")


settings = Settings()


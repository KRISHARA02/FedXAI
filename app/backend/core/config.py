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

    # Hospital client tokens for the gRPC federation transport. Only from the environment, never in
    # the code (security register SEC-04): CLIENT_TOKENS_JSON={"client_1": "<long random token>"}.
    CLIENT_TOKENS: Dict[str, str] = _parse_dict_env("CLIENT_TOKENS_JSON", {})
    # Site Agent service identities: one token per hospital, from the environment only, e.g.
    # FEDXAI_AGENT_TOKENS_JSON={"hospital_b": "<long random token>"}. An agent can report only for its
    # own hospital. Agents simulated in this process report directly and need no token.
    AGENT_TOKENS: Dict[str, str] = _parse_dict_env("FEDXAI_AGENT_TOKENS_JSON", {})
    # How often the in-process Site Agents check their hospital and send a heartbeat (0 = never).
    AGENT_INTERVAL_S: int = int(os.getenv("FEDXAI_AGENT_INTERVAL_S", "300"))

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
    # A zipped DICOM upload of one visit's MRI scans (only POST .../scans may be this large).
    MAX_SCAN_UPLOAD_BYTES: int = int(os.getenv("MAX_SCAN_UPLOAD_BYTES", str(500 * 1024 * 1024)))
    # How to run FastSurfer for brain volumes; {args} is replaced with its arguments. On Windows it
    # runs inside WSL (set up in ~/fastsurfer-env and ~/FastSurfer, see README).
    FASTSURFER_CMD: str = os.getenv("FEDXAI_FASTSURFER_CMD", (
        'wsl -e bash -lc "source ~/fastsurfer-env/bin/activate && ~/FastSurfer/run_fastsurfer.sh {args}"'
        if os.name == "nt" else "~/FastSurfer/run_fastsurfer.sh {args}"))

    # Clinical node settings (PRD workflow)
    DATA_DIR: str = os.getenv("FEDXAI_DATA_DIR", "data")
    NODE_SITE_ID: str = os.getenv("FEDXAI_NODE_SITE_ID", "hospital_a")
    SESSION_HOURS: int = int(os.getenv("FEDXAI_SESSION_HOURS", "8"))
    # Monthly retraining on the 30th (see consortium_service.next_cycle); the result is activated if
    # it passes the release gate. 0 turns scheduled retraining off; any other value turns it on.
    RETRAIN_DAYS: int = int(os.getenv("FEDXAI_RETRAIN_DAYS", "30"))
    # The hospital's FHIR R4 server (patient register, vitals, lab results, test scores, MRI measurements),
    # read-only. Empty: the simulated hospital with synthetic patients, in development only.
    HOSPITAL_FHIR_URL: str = os.getenv("FEDXAI_HOSPITAL_FHIR_URL", "")
    HOSPITAL_FHIR_TOKEN: str = os.getenv("FEDXAI_HOSPITAL_FHIR_TOKEN", "")
    # Password of the demo accounts, created on first start in development only (SEC-07).
    DEMO_PASSWORD: str = os.getenv("FEDXAI_DEMO_PASSWORD", "fedxai-demo")

    def production_problems(self) -> List[str]:
        """Development defaults that must not reach a real deployment (security register SEC-06/07/18)."""
        if self.ENVIRONMENT != "production":
            return []
        problems = []
        if not os.getenv("FEDXAI_SIGNING_KEY"):
            problems.append("FEDXAI_SIGNING_KEY is not set (model files would be signed with the public development key)")
        if any("localhost" in o or "127.0.0.1" in o for o in self.CORS_ORIGINS):
            problems.append("CORS_ORIGINS still lists localhost; set the hospital's own address")
        if not any(o.startswith("https://") for o in self.CORS_ORIGINS):
            problems.append("CORS_ORIGINS has no https:// address; serve the app over HTTPS")
        return problems


settings = Settings()


"""Site administrator endpoints: participating sites and federated training runs."""

from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, status
from pydantic import BaseModel, Field

from backend.app.core.sessions import current_user, require_admin
from backend.app.services.consortium_service import consortium
from ml.federated.federation import FederationConfig

router = APIRouter()
RUN_ID = Path(..., pattern=r"^run-\d{8}-\d{6}(_\d+)?$")


class RunIn(BaseModel):
    task: Literal["progression", "staging"] = "progression"
    algorithm: Literal["scaffold", "fedavg", "fedprox"] = "scaffold"
    site_ids: List[str] = Field(default_factory=lambda: ["hospital_a", "hospital_b", "hospital_c"], min_length=2)
    rounds: int = Field(default=10, ge=1, le=50)
    local_epochs: int = Field(default=1, ge=1, le=5)
    batch_size: int = Field(default=16, ge=4, le=128)
    learning_rate: float = Field(default=0.1, gt=0, le=1)
    dp_enabled: bool = True
    noise_multiplier: float = Field(default=1.8, ge=0.3, le=10)
    clip_norm: float = Field(default=1.0, gt=0, le=10)
    seed: Optional[int] = Field(default=42, ge=0)


@router.get("/sites")
def list_sites(user: dict = Depends(current_user)):
    return consortium.sites()


@router.get("/runs")
def list_runs(user: dict = Depends(current_user)):
    return consortium.list_runs()


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED)
def start_run(body: RunIn, user: dict = Depends(require_admin)):
    known = {s["site_id"] for s in consortium.sites()}
    unknown = set(body.site_ids) - known
    if unknown:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown sites: {', '.join(sorted(unknown))}")
    cfg = FederationConfig(**{k: v for k, v in body.model_dump().items() if v is not None})
    try:
        return consortium.start(cfg, user)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))


@router.get("/runs/{run_id}")
def get_run(run_id: str = RUN_ID, user: dict = Depends(current_user)):
    run = consortium.get_run(run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Run {run_id} not found")
    return run


@router.post("/runs/{run_id}/stop")
def stop_run(run_id: str = RUN_ID, user: dict = Depends(require_admin)):
    try:
        return consortium.stop(run_id, user)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))

"""Site administrator endpoints: participating sites and federated training runs."""

from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Path, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.core.sessions import current_user, require_admin
from backend.services import remote_service
from backend.services.consortium_service import consortium
from ml.federated.federation import FederationConfig

router = APIRouter()
RUN_ID = Path(..., pattern=r"^run-\d{8}-\d{6}(_\d+)?$")
SITE_ID = Path(..., pattern=r"^hospital_[a-z]$")
CYCLE_ID = Path(..., pattern=r"^cycle-\d{8}-\d{6}$")


class RunIn(BaseModel):
    task: Literal["progression", "staging"] = "progression"
    algorithm: Literal["scaffold", "fedavg", "fedprox"] = "fedavg"
    site_ids: List[str] = Field(default_factory=lambda: ["hospital_a", "hospital_b", "hospital_c"], min_length=2)
    rounds: int = Field(default=10, ge=1, le=50)
    local_epochs: int = Field(default=1, ge=1, le=5)
    batch_size: int = Field(default=16, ge=4, le=128)
    learning_rate: float = Field(default=0.05, gt=0, le=1)
    dp_enabled: bool = True
    noise_multiplier: float = Field(default=1.8, ge=0.3, le=10)
    clip_norm: float = Field(default=2.0, gt=0, le=10)
    seed: Optional[int] = Field(default=42, ge=0)


class HospitalIn(BaseModel):
    name: str = Field(min_length=2, max_length=60)
    location: str = Field(default="", max_length=60)
    num_patients: int = Field(default=400, ge=100, le=3000)


@router.get("/sites")
def list_sites(user: dict = Depends(current_user)):
    return consortium.sites()


@router.get("/sites/removed")
def list_removed_sites(user: dict = Depends(require_admin)):
    return consortium.removed()


@router.post("/sites", status_code=status.HTTP_201_CREATED)
def add_site(body: HospitalIn, user: dict = Depends(require_admin)):
    try:
        return consortium.add_hospital(body.name.strip(), body.location.strip(), body.num_patients, user)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))


@router.delete("/sites/{site_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_site(site_id: str = SITE_ID, user: dict = Depends(require_admin)):
    try:
        consortium.remove_hospital(site_id, user)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))


@router.post("/sites/{site_id}/restore", status_code=status.HTTP_204_NO_CONTENT)
def restore_site(site_id: str = SITE_ID, user: dict = Depends(require_admin)):
    try:
        consortium.restore_hospital(site_id, user)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))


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


# --- remote training cycles (team members / real hospitals, exchanged as files) ----------

def _remote(fn, *args):
    try:
        return fn(*args)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))


@router.get("/remote-cycles")
def list_remote_cycles(user: dict = Depends(require_admin)):
    return remote_service.list_cycles()


@router.post("/remote-cycles", status_code=status.HTTP_201_CREATED)
def create_remote_cycle(user: dict = Depends(require_admin)):
    return _remote(remote_service.create_cycle, user)


@router.get("/remote-cycles/{cycle_id}/package")
def remote_package(cycle_id: str = CYCLE_ID, user: dict = Depends(require_admin)):
    """The model package to send to each site (a JSON file)."""
    content = _remote(remote_service.package, cycle_id, user)
    return JSONResponse(content, headers={"Content-Disposition": f'attachment; filename="fedxai-{cycle_id}-model.json"'})


@router.post("/remote-cycles/{cycle_id}/updates")
def upload_remote_update(cycle_id: str = CYCLE_ID, file: UploadFile = File(..., description="A site's update file"),
                         user: dict = Depends(require_admin)):
    return _remote(remote_service.add_update, cycle_id, file.file, user)


@router.post("/remote-cycles/{cycle_id}/run")
def run_remote_cycle(cycle_id: str = CYCLE_ID, user: dict = Depends(require_admin)):
    return _remote(remote_service.run_cycle, cycle_id, user)

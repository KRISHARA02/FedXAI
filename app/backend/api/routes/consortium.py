"""Federation endpoints: hospitals (sites), their Site Agents and participation, and training runs.

Scope comes from the signed-in account (backend.core.permissions): the super administrator sees every
hospital and starts federated training; a hospital administrator sees and operates only their own
hospital (Site Agent automation, training participation, readiness); a clinician sees only their own
hospital's summary. Nothing here returns patient records: only counts, statuses and aggregate metrics.
"""

from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Path, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.core.permissions import has, require, scope_site, visible_site
from backend.core.sessions import current_user, require_admin
from backend.services import remote_service
from backend.services.consortium_service import consortium
from backend.services.federation_service import federation
from backend.services.site_agent_service import agents
from ml.federated.federation import FederationConfig

router = APIRouter()
RUN_ID = Path(..., pattern=r"^run-\d{8}-\d{6}(_\d+)?$")
SITE_ID = Path(..., pattern=r"^hospital_[a-z]$")
CYCLE_ID = Path(..., pattern=r"^cycle-\d{8}-\d{6}$")


class RunIn(BaseModel):
    task: Literal["unified", "progression", "staging"] = "progression"
    algorithm: Literal["scaffold", "fedavg", "fedprox", "fedprox_scaffold", "adaptive"] = "fedavg"
    site_ids: List[str] = Field(default_factory=lambda: ["hospital_a", "hospital_b", "hospital_c"], min_length=2)
    rounds: Optional[int] = Field(default=None, ge=1, le=50)  # None: the task's default (federation.TASK_DEFAULTS)
    local_epochs: int = Field(default=1, ge=1, le=5)
    batch_size: int = Field(default=16, ge=4, le=128)
    learning_rate: float = Field(default=0.05, gt=0, le=1)
    dp_enabled: bool = True
    noise_multiplier: Optional[float] = Field(default=None, ge=0.3, le=10)
    clip_norm: float = Field(default=2.0, gt=0, le=10)
    seed: Optional[int] = Field(default=42, ge=0)


class HospitalIn(BaseModel):
    name: str = Field(min_length=2, max_length=60)
    location: str = Field(default="", max_length=60)
    num_patients: int = Field(default=400, ge=100, le=3000)


def _with_operations(site: dict) -> dict:
    """Federation view of a hospital: its operational state and its Site Agent's latest heartbeat."""
    state = consortium.hospital_state(site["site_id"])
    return {**site, "code": site["site_id"].upper().replace("_", "-"), "status": "active",
            "participation": state["participation"], "skip_next_round": state["skip_next_round"],
            "automation_enabled": state["automation_enabled"], "last_training": state["last_training"],
            "last_successful_training": state["last_successful_training"], "region_id": state["region_id"],
            "agent": federation.agent_status(site["site_id"])}


@router.get("/sites")
def list_sites(user: dict = Depends(current_user)):
    """Every member hospital for the super administrator; only their own hospital for anyone else."""
    own = visible_site(user)
    sites = consortium.sites() if own is None else [s for s in consortium.sites() if s["site_id"] == own]
    if has(user, "hospital:view_all") or has(user, "hospital:view_self"):
        return [_with_operations(s) for s in sites]
    return sites


class ParticipationIn(BaseModel):
    action: Literal["participate", "skip", "pause", "resume"]
    reason: str = Field(default="", max_length=300)


@router.post("/sites/{site_id}/participation")
def set_participation(body: ParticipationIn, site_id: str = SITE_ID,
                      user: dict = Depends(require("training:participate_self", "training:pause_self"))):
    scope_site(user, site_id, manage=True)
    try:
        return consortium.set_participation(site_id, body.action, body.reason.strip(), user)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))


class AutomationIn(BaseModel):
    enabled: bool
    reason: str = Field(default="", max_length=300)


@router.post("/sites/{site_id}/automation")
def set_automation(body: AutomationIn, site_id: str = SITE_ID, user: dict = Depends(require("agent:manage_self"))):
    scope_site(user, site_id, manage=True)
    try:
        return consortium.set_automation(site_id, body.enabled, body.reason.strip(), user)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))


@router.post("/sites/{site_id}/agent/check")
def run_agent_check(site_id: str = SITE_ID, user: dict = Depends(require("agent:manage_self"))):
    """Run the Site Agent's readiness and drift checks now and send its heartbeat."""
    scope_site(user, site_id, manage=True)
    try:
        consortium._member(site_id)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))
    agents.run(site_id)
    return agents.local_status(site_id)


@router.post("/sites/{site_id}/readiness/confirm-records")
def confirm_record_count(site_id: str = SITE_ID, user: dict = Depends(require("agent:manage_self"))):
    """The administrator confirms that a change in the number of local records is genuine."""
    scope_site(user, site_id, manage=True)
    status_ = agents.check(site_id)
    count = status_["readiness"]["record_count"]
    if count is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "The hospital's records could not be read")
    try:
        consortium.acknowledge_records(site_id, count, user)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))
    agents.run(site_id)
    return agents.local_status(site_id)


@router.get("/sites/removed")
def list_removed_sites(user: dict = Depends(require("hospital:view_all"))):
    return consortium.removed()


@router.post("/sites", status_code=status.HTTP_201_CREATED)
def add_site(body: HospitalIn, user: dict = Depends(require("hospital:create"))):
    try:
        return consortium.add_hospital(body.name.strip(), body.location.strip(), body.num_patients, user)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))


@router.delete("/sites/{site_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_site(site_id: str = SITE_ID, user: dict = Depends(require("hospital:disable"))):
    try:
        consortium.remove_hospital(site_id, user)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))


@router.post("/sites/{site_id}/restore", status_code=status.HTTP_204_NO_CONTENT)
def restore_site(site_id: str = SITE_ID, user: dict = Depends(require("hospital:disable"))):
    try:
        consortium.restore_hospital(site_id, user)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))


@router.get("/sites/{site_id}")
def site_detail(site_id: str = SITE_ID, user: dict = Depends(require("hospital:view_all", "hospital:view_self"))):
    """One hospital. Its administrator also gets the Site Agent's detailed local checks, which stay at the hospital."""
    scope_site(user, site_id)
    site = next((s for s in consortium.sites() if s["site_id"] == site_id), None)
    if site is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Hospital {site_id} is not an active member")
    detail = _with_operations(site)
    if user.get("hospital_id") == site_id and has(user, "agent:view_self"):
        detail["local_checks"] = agents.local_status(site_id)
    return detail


def _scope_run(run: dict, user: dict) -> dict:
    """A hospital administrator sees a run through their own hospital: its own results, the consortium
    summary and the release-gate outcome, but not other hospitals' local results."""
    if has(user, "training:view_all"):
        return run
    own = user.get("hospital_id")
    mine = lambda d: {k: v for k, v in (d or {}).items() if k == own}  # noqa: E731
    scoped = {**run, "sites": mine(run.get("sites")), "egress": mine(run.get("egress")),
              "participation": mine(run.get("participation")),
              "rounds": [{**r, "sites": [s for s in r.get("sites", []) if s.get("site_id") == own]} for r in run.get("rounds", [])]}
    if run.get("gate"):
        scoped["gate"] = {**run["gate"], "checks": [c for c in run["gate"]["checks"]
                                                    if c["check"].startswith(own or "-") or c["check"].startswith("privacy")]}
    return scoped


def _run_visible(run: dict, user: dict) -> bool:
    if has(user, "training:view_all"):
        return True
    own = user.get("hospital_id")
    return own in run["config"]["site_ids"] or own in (run.get("participation") or {})


@router.get("/runs")
def list_runs(user: dict = Depends(require("training:view_all", "training:view_self"))):
    return [_scope_run(r, user) for r in consortium.list_runs() if _run_visible(r, user)]


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED)
def start_run(body: RunIn, user: dict = Depends(require("training:start"))):
    known = {s["site_id"] for s in consortium.sites()}
    unknown = set(body.site_ids) - known
    if unknown:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown sites: {', '.join(sorted(unknown))}")
    cfg = FederationConfig.for_task(body.task, **{k: v for k, v in body.model_dump().items() if v is not None and k != "task"})
    try:
        return consortium.start(cfg, user)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))


@router.get("/runs/{run_id}")
def get_run(run_id: str = RUN_ID, user: dict = Depends(require("training:view_all", "training:view_self"))):
    run = consortium.get_run(run_id)
    if run is None or not _run_visible(run, user):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Run {run_id} not found")
    return _scope_run(run, user)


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

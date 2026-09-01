"""Federated Learning Service for FedXAI Phase 9 with gRPC Distributed Support."""

from datetime import datetime, timezone
import json
import os
import threading
from typing import Any, Dict, List, Optional
import yaml

from backend.app.schemas.federated import (
    ClientRoundMetrics,
    FederatedJobStatusResponse,
    FederatedRoundMetrics,
    FederatedStartRequest,
)
from ml.federated.coordinator import FederatedCoordinator
from ml.utils.logger import setup_logger
from ml.utils.security_logger import get_security_logger


class FederatedJobRecord:
    """Thread-safe data container representing a federated learning job."""

    def __init__(self, job_id: str, request: FederatedStartRequest, exp_dir: str):
        self.job_id = job_id
        self.status = "queued"  # 'queued', 'running', 'completed', 'failed', 'cancelled'
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.started_at: Optional[str] = None
        self.completed_at: Optional[str] = None
        self.current_round = 0
        self.total_rounds = request.num_rounds
        self.request_config = request.model_dump()
        self.latest_round_metrics: Optional[FederatedRoundMetrics] = None
        self.best_global_f1: float = 0.0
        self.privacy_accounting: Optional[Dict[str, Any]] = None
        self.rounds_history: List[FederatedRoundMetrics] = []
        self.experiment_dir = exp_dir
        self.error_message: Optional[str] = None
        self.is_cancelled = False
        self.lock = threading.Lock()

    def to_status_response(self) -> FederatedJobStatusResponse:
        """Convert job record to Pydantic response model."""
        with self.lock:
            return FederatedJobStatusResponse(
                job_id=self.job_id,
                status=self.status,
                created_at=self.created_at,
                started_at=self.started_at,
                completed_at=self.completed_at,
                current_round=self.current_round,
                total_rounds=self.total_rounds,
                configuration=self.request_config,
                latest_round_metrics=self.latest_round_metrics,
                best_global_f1=self.best_global_f1,
                privacy_accounting=self.privacy_accounting,
                experiment_dir=self.experiment_dir,
                error_message=self.error_message,
            )


class FederatedService:
    """Singleton service managing background federated learning jobs."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(FederatedService, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.jobs: Dict[str, FederatedJobRecord] = {}
        self._initialized = True

    def validate_request(self, request: FederatedStartRequest) -> None:
        """Validate federated learning configuration parameters."""
        if request.num_clients <= 0:
            raise ValueError("Number of clients must be greater than 0.")
        if request.clients_per_round <= 0 or request.clients_per_round > request.num_clients:
            raise ValueError("Clients per round must be between 1 and total num_clients.")
        if request.num_rounds <= 0 or request.num_rounds > 100:
            raise ValueError("Number of rounds must be between 1 and 100.")
        if request.local_epochs <= 0 or request.local_epochs > 20:
            raise ValueError("Local epochs must be between 1 and 20.")
        if request.algorithm.lower() != "fedavg":
            raise ValueError(f"Unsupported aggregation algorithm: '{request.algorithm}'. Baseline is 'fedavg'.")
        if request.fl_mode.lower() not in ["simulated", "distributed"]:
            raise ValueError(f"Unsupported FL mode: '{request.fl_mode}'. Expected 'simulated' or 'distributed'.")

    def start_federated_job(self, request: FederatedStartRequest) -> str:
        """Validate configuration, initialize FL experiment directory, and launch background FL simulation/gRPC execution."""
        self.validate_request(request)

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"fl_exp_{timestamp_str}_{len(self.jobs) + 1:03d}"
        exp_dir = os.path.join("experiments", exp_name)
        os.makedirs(os.path.join(exp_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "logs"), exist_ok=True)

        job_id = f"fl_job_{exp_name}"
        job_record = FederatedJobRecord(job_id=job_id, request=request, exp_dir=exp_dir)

        config_path = os.path.join(exp_dir, "config.yaml")
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(
                {
                    "job_id": job_id,
                    "created_at": job_record.created_at,
                    "request": request.model_dump(),
                },
                f,
                default_flow_style=False,
            )

        with self._lock:
            self.jobs[job_id] = job_record

        thread = threading.Thread(
            target=self._execute_federated_background,
            args=(job_record,),
            daemon=True,
        )
        thread.start()

        return job_id

    def _execute_federated_background(self, job: FederatedJobRecord) -> None:
        """Background thread executing FL round simulation."""
        logger = setup_logger(
            f"FLJob_{job.job_id}",
            log_file=os.path.join(job.experiment_dir, "logs", "fl_execution.log"),
        )
        sec_logger = get_security_logger()

        with job.lock:
            if job.is_cancelled or job.status == "cancelled":
                job.status = "cancelled"
                if not job.completed_at:
                    job.completed_at = datetime.now(timezone.utc).isoformat()
                logger.info("FL Job marked as CANCELLED before thread execution.")
                self._save_fl_experiment_artifacts(job)
                return
            job.status = "running"
            job.started_at = datetime.now(timezone.utc).isoformat()


        logger.info(f"Background Federated Job {job.job_id} Started ({job.request_config.get('fl_mode', 'simulated').upper()} Mode).")
        sec_logger.info(
            f"[SECURITY] Launched Federated Job {job.job_id} | "
            f"Mode: {job.request_config.get('fl_mode')} | "
            f"DP Enabled: {job.request_config.get('dp_enabled', False)}"
        )

        try:
            def round_callback(round_data: Dict[str, Any]) -> None:
                client_updates = [
                    ClientRoundMetrics(
                        client_id=str(up["client_id"]),
                        client_name=str(up["client_name"]),
                        num_samples=int(up["num_samples"]),
                        status=str(up["status"]),
                        metrics={k: float(v) for k, v in up["metrics"].items()},
                        privacy_meta=up.get("privacy_meta"),
                    )
                    for up in round_data["client_updates"]
                ]

                round_metrics = FederatedRoundMetrics(
                    round=int(round_data["round"]),
                    selected_clients=list(round_data["selected_clients"]),
                    client_updates=client_updates,
                    global_metrics={k: float(v) for k, v in round_data["global_metrics"].items() if isinstance(v, (int, float))},
                    privacy_accounting=round_data.get("privacy_accounting"),
                    checkpoint_path=str(round_data["checkpoint_path"]),
                )

                with job.lock:
                    job.current_round = round_metrics.round
                    job.latest_round_metrics = round_metrics
                    job.privacy_accounting = round_data.get("privacy_accounting")
                    job.rounds_history.append(round_metrics)

                    g_f1 = round_metrics.global_metrics.get("f1_score", 0.0)
                    if g_f1 > job.best_global_f1:
                        job.best_global_f1 = g_f1

            def check_cancellation() -> bool:
                return job.is_cancelled

            coordinator = FederatedCoordinator(
                num_clients=job.request_config.get("num_clients", 3),
                clients_per_round=job.request_config.get("clients_per_round", 3),
                num_rounds=job.request_config.get("num_rounds", 5),
                local_epochs=job.request_config.get("local_epochs", 2),
                learning_rate=job.request_config.get("learning_rate", 0.001),
                partition_strategy=job.request_config.get("partition_strategy", "iid"),
                model_type=job.request_config.get("model", "multimodal"),
                dp_enabled=job.request_config.get("dp_enabled", False),
                dp_clip_norm=job.request_config.get("dp_clip_norm", 1.0),
                dp_noise_multiplier=job.request_config.get("dp_noise_multiplier", 1.1),
                dp_delta=job.request_config.get("dp_delta", 1e-5),
                fl_mode=job.request_config.get("fl_mode", "simulated"),
                grpc_port=job.request_config.get("grpc_port", 50051),
                seed=job.request_config.get("seed", 42),
                save_dir=job.experiment_dir,
                logger=logger,
                round_callback=round_callback,
                cancellation_token=check_cancellation,
            )

            coordinator.run_federated_simulation()

            with job.lock:
                if job.is_cancelled:
                    job.status = "cancelled"
                else:
                    job.status = "completed"
                    job.completed_at = datetime.now(timezone.utc).isoformat()

            self._save_fl_experiment_artifacts(job)

        except Exception as e:
            logger.error(f"Error during FL job execution: {e}", exc_info=True)
            with job.lock:
                job.status = "failed"
                job.completed_at = datetime.now(timezone.utc).isoformat()
                job.error_message = str(e)

    def _save_fl_experiment_artifacts(self, job: FederatedJobRecord) -> None:
        """Save round_metrics.json and summary.json."""
        try:
            metrics_path = os.path.join(job.experiment_dir, "round_metrics.json")
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump([r.model_dump() for r in job.rounds_history], f, indent=2)

            summary_path = os.path.join(job.experiment_dir, "summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "job_id": job.job_id,
                        "status": job.status,
                        "created_at": job.created_at,
                        "completed_at": job.completed_at,
                        "best_global_f1": job.best_global_f1,
                        "privacy_accounting": job.privacy_accounting,
                        "fl_mode": job.request_config.get("fl_mode"),
                    },
                    f,
                    indent=2,
                )
        except Exception as e:
            print(f"Error writing FL experiment artifacts: {e}")

    def list_jobs(self) -> List[FederatedJobStatusResponse]:
        with self._lock:
            return [j.to_status_response() for j in self.jobs.values()]

    def get_job_status(self, job_id: str) -> Optional[FederatedJobStatusResponse]:
        with self._lock:
            job = self.jobs.get(job_id)
            return job.to_status_response() if job else None

    def stop_job(self, job_id: str) -> bool:
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                return False
            with job.lock:
                job.is_cancelled = True
                if job.status == "queued":
                    job.status = "cancelled"
            return True

    def get_job_rounds(self, job_id: str) -> Optional[List[FederatedRoundMetrics]]:
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            with job.lock:
                return list(job.rounds_history)

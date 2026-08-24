"""Centralized Training Service for FedXAI Phase 5.

Decouples PyTorch training loops from FastAPI HTTP route functions, executing
training jobs in asynchronous background threads with full status monitoring,
metric tracking, and experiment checkpointing.
"""

from datetime import datetime, timezone
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional
import yaml

from backend.app.schemas.training import (
    CheckpointMetadata,
    EpochMetrics,
    TrainingJobStatusResponse,
    TrainingStartRequest,
)
from ml.config import load_config
from ml.data import MockADNIDataset, create_dataloaders, split_dataset_by_subject
from ml.models import ClinicalNetwork, MRINetwork, MultimodalFusionModel
from ml.training import ClinicalTrainer, MRITrainer, MultimodalTrainer
from ml.utils.logger import setup_logger
from ml.utils.seed import set_seed


class TrainingJobRecord:
    """Internal thread-safe data container representing a training job."""

    def __init__(self, job_id: str, request: TrainingStartRequest, exp_dir: str):
        self.job_id = job_id
        self.status = "queued"  # 'queued', 'running', 'completed', 'failed', 'cancelled'
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.started_at: Optional[str] = None
        self.completed_at: Optional[str] = None
        self.model_name = request.model
        self.request_config = request.model_dump()
        self.current_epoch = 0
        self.total_epochs = request.epochs
        self.latest_metrics: Optional[EpochMetrics] = None
        self.best_metrics: Optional[EpochMetrics] = None
        self.metrics_history: List[EpochMetrics] = []
        self.checkpoint_path: Optional[str] = None
        self.experiment_dir = exp_dir
        self.error_message: Optional[str] = None
        self.is_cancelled = False
        self.lock = threading.Lock()

    def to_status_response(self) -> TrainingJobStatusResponse:
        """Convert job record to Pydantic response model."""
        with self.lock:
            return TrainingJobStatusResponse(
                job_id=self.job_id,
                status=self.status,
                created_at=self.created_at,
                started_at=self.started_at,
                completed_at=self.completed_at,
                model=self.model_name,
                configuration=self.request_config,
                current_epoch=self.current_epoch,
                total_epochs=self.total_epochs,
                latest_metrics=self.latest_metrics,
                best_metrics=self.best_metrics,
                checkpoint_path=self.checkpoint_path,
                experiment_dir=self.experiment_dir,
                error_message=self.error_message,
            )


class TrainingService:
    """Singleton service managing background training jobs and experiment tracking."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(TrainingService, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.jobs: Dict[str, TrainingJobRecord] = {}
        self.storage_dir = os.path.join("data", "jobs")
        os.makedirs(self.storage_dir, exist_ok=True)
        self._initialized = True

    def validate_request(self, request: TrainingStartRequest) -> None:
        """Validate training job configuration parameters."""
        if request.model not in ("multimodal", "mri", "clinical"):
            raise ValueError(
                f"Unsupported model type: '{request.model}'. Must be 'multimodal', 'mri', or 'clinical'."
            )

        if not (1 <= request.epochs <= 100):
            raise ValueError("Epochs must be between 1 and 100.")

        if not (1 <= request.batch_size <= 128):
            raise ValueError("Batch size must be between 1 and 128.")

        if not (0.0 < request.learning_rate <= 1.0):
            raise ValueError("Learning rate must be greater than 0 and <= 1.0.")

    def start_training_job(self, request: TrainingStartRequest) -> str:
        """Validate configuration, initialize experiment folder, and launch background training thread.

        Returns:
            job_id: Unique string identifier for the spawned training job.
        """
        self.validate_request(request)

        # Generate unique experiment folder name: exp_YYYYMMDD_HHMMSS_XXX
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"exp_{timestamp_str}_{len(self.jobs) + 1:03d}"
        exp_dir = os.path.join("experiments", exp_name)
        os.makedirs(os.path.join(exp_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "logs"), exist_ok=True)

        job_id = f"job_{exp_name}"
        job_record = TrainingJobRecord(job_id=job_id, request=request, exp_dir=exp_dir)

        # Save initial config.yaml inside experiment folder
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

        # Spawn asynchronous background thread
        thread = threading.Thread(
            target=self._execute_training_background,
            args=(job_record,),
            daemon=True,
        )
        thread.start()

        return job_id

    def _execute_training_background(self, job: TrainingJobRecord) -> None:
        """Background thread target executing PyTorch training loop."""
        logger = setup_logger(
            f"Job_{job.job_id}",
            log_file=os.path.join(job.experiment_dir, "logs", "execution.log"),
        )

        with job.lock:
            if job.is_cancelled or job.status == "cancelled":
                job.status = "cancelled"
                if not job.completed_at:
                    job.completed_at = datetime.now(timezone.utc).isoformat()
                logger.info("Job marked as CANCELLED before starting background thread.")
                self._save_experiment_artifacts(job)
                return
            job.status = "running"
            job.started_at = datetime.now(timezone.utc).isoformat()

        logger.info(f"Background Training Job {job.job_id} Started.")

        def _check_early_cancellation() -> bool:
            """Check if job has been cancelled during initialization phases."""
            with job.lock:
                if job.is_cancelled or job.status == "cancelled":
                    job.status = "cancelled"
                    if not job.completed_at:
                        job.completed_at = datetime.now(timezone.utc).isoformat()
                    logger.info("Job marked as CANCELLED during initialization.")
                    return True
            return False

        try:
            config = load_config()
            seed = job.request_config.get("seed", 42)
            set_seed(seed)

            if _check_early_cancellation():
                self._save_experiment_artifacts(job)
                return

            # 1. Dataset setup
            dataset_cfg = config.dataset
            mri_shape = tuple(dataset_cfg.get("mri", {}).get("image_shape", [1, 32, 32, 32]))
            dataset = MockADNIDataset(
                num_subjects=dataset_cfg.get("num_subjects", 60),
                visits_per_subject=dataset_cfg.get("visits_per_subject", ["m00", "m06", "m12"]),
                mri_shape=mri_shape,
                seed=seed,
            )

            if _check_early_cancellation():
                self._save_experiment_artifacts(job)
                return

            train_ds, val_ds, _ = split_dataset_by_subject(
                dataset,
                train_ratio=dataset_cfg.get("train_split", 0.70),
                val_ratio=dataset_cfg.get("val_split", 0.15),
                test_ratio=dataset_cfg.get("test_split", 0.15),
                seed=seed,
            )

            if _check_early_cancellation():
                self._save_experiment_artifacts(job)
                return

            batch_size = job.request_config.get("batch_size", 16)
            train_loader, val_loader, _ = create_dataloaders(
                train_ds, val_ds, val_ds, batch_size=batch_size, shuffle_train=True
            )

            if _check_early_cancellation():
                self._save_experiment_artifacts(job)
                return

            num_classes = dataset_cfg.get("target", {}).get("num_classes", 3)
            num_epochs = job.request_config.get("epochs", 5)

            # 2. Per-epoch callback function
            def per_epoch_callback(epoch_data: Dict[str, float]) -> None:
                metric = EpochMetrics(
                    epoch=int(epoch_data["epoch"]),
                    train_loss=float(epoch_data["train_loss"]),
                    train_acc=float(epoch_data["train_acc"]),
                    val_loss=float(epoch_data["val_loss"]),
                    accuracy=float(epoch_data["accuracy"]),
                    precision=float(epoch_data["precision"]),
                    recall=float(epoch_data["recall"]),
                    f1=float(epoch_data["f1"]),
                    roc_auc=float(epoch_data["roc_auc"]),
                )
                with job.lock:
                    job.current_epoch = metric.epoch
                    job.latest_metrics = metric
                    job.metrics_history.append(metric)

                    if (
                        job.best_metrics is None
                        or metric.f1 > job.best_metrics.f1
                    ):
                        job.best_metrics = metric
                        job.checkpoint_path = os.path.join(
                            job.experiment_dir, "checkpoints", "best.pt"
                        )

            def check_cancellation() -> bool:
                return job.is_cancelled or job.status == "cancelled"

            # 3. Instantiate model & trainer
            if job.model_name == "multimodal":
                model = MultimodalFusionModel(
                    mri_in_channels=config.model.get("mri_encoder", {}).get("in_channels", 1),
                    mri_feature_dim=config.model.get("mri_encoder", {}).get("feature_dim", 128),
                    clinical_in_features=config.model.get("clinical_net", {}).get("in_features", 7),
                    clinical_feature_dim=config.model.get("clinical_net", {}).get("feature_dim", 32),
                    fusion_hidden_dims=config.model.get("fusion", {}).get("fusion_hidden_dims", [64, 32]),
                    num_classes=num_classes,
                )
                trainer = MultimodalTrainer(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    save_dir=job.experiment_dir,
                    logger=logger,
                    epoch_callback=per_epoch_callback,
                    cancellation_token=check_cancellation,
                )
            elif job.model_name == "mri":
                model = MRINetwork(
                    in_channels=config.model.get("mri_encoder", {}).get("in_channels", 1),
                    feature_dim=config.model.get("mri_encoder", {}).get("feature_dim", 128),
                    num_classes=num_classes,
                )
                trainer = MRITrainer(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    save_dir=job.experiment_dir,
                    logger=logger,
                )
            else:  # clinical
                model = ClinicalNetwork(
                    in_features=config.model.get("clinical_net", {}).get("in_features", 7),
                    feature_dim=config.model.get("clinical_net", {}).get("feature_dim", 32),
                    num_classes=num_classes,
                )
                trainer = ClinicalTrainer(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    save_dir=job.experiment_dir,
                    logger=logger,
                )

            if _check_early_cancellation():
                self._save_experiment_artifacts(job)
                return

            # 4. Fit model
            trainer.fit(num_epochs=num_epochs)

            # 5. Finalize job state
            with job.lock:
                if job.is_cancelled or job.status == "cancelled":
                    job.status = "cancelled"
                    if not job.completed_at:
                        job.completed_at = datetime.now(timezone.utc).isoformat()
                    logger.info("Job marked as CANCELLED.")
                else:
                    job.status = "completed"
                    job.completed_at = datetime.now(timezone.utc).isoformat()
                    logger.info("Job COMPLETED successfully.")

            # Save metrics.json and summary.json
            self._save_experiment_artifacts(job)

        except Exception as e:
            logger.error(f"Error during training execution: {e}", exc_info=True)
            with job.lock:
                job.status = "failed"
                job.completed_at = datetime.now(timezone.utc).isoformat()
                job.error_message = str(e)

    def _save_experiment_artifacts(self, job: TrainingJobRecord) -> None:
        """Write metrics.json and summary.json to experiment directory."""
        try:
            metrics_json_path = os.path.join(job.experiment_dir, "metrics.json")
            with open(metrics_json_path, "w", encoding="utf-8") as f:
                json.dump([m.model_dump() for m in job.metrics_history], f, indent=2)

            summary_json_path = os.path.join(job.experiment_dir, "summary.json")
            with open(summary_json_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "job_id": job.job_id,
                        "status": job.status,
                        "created_at": job.created_at,
                        "completed_at": job.completed_at,
                        "best_metrics": job.best_metrics.model_dump() if job.best_metrics else None,
                        "checkpoint_path": job.checkpoint_path,
                    },
                    f,
                    indent=2,
                )
        except Exception as e:
            print(f"Error writing experiment artifacts for {job.job_id}: {e}")

    def list_jobs(self) -> List[TrainingJobStatusResponse]:
        """Return list of all recent training jobs."""
        with self._lock:
            return [j.to_status_response() for j in self.jobs.values()]

    def get_job_status(self, job_id: str) -> Optional[TrainingJobStatusResponse]:
        """Get status response for specific job ID."""
        with self._lock:
            job = self.jobs.get(job_id)
            return job.to_status_response() if job else None

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a running training job.

        Returns:
            True if job was cancelled or set to cancel, False if job not found.
        """
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                return False
            with job.lock:
                job.is_cancelled = True
                job.status = "cancelled"
                if not job.completed_at:
                    job.completed_at = datetime.now(timezone.utc).isoformat()
            return True

    def get_job_metrics(self, job_id: str) -> Optional[List[EpochMetrics]]:
        """Return epoch-by-epoch metrics history for job ID."""
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            with job.lock:
                return list(job.metrics_history)

    def get_job_checkpoint_metadata(self, job_id: str) -> Optional[CheckpointMetadata]:
        """Return checkpoint metadata for job ID without exposing arbitrary filesystem access."""
        with self._lock:
            job = self.jobs.get(job_id)
            if not job or not job.checkpoint_path or not os.path.exists(job.checkpoint_path):
                return None

            file_size = os.path.getsize(job.checkpoint_path)
            best_f1 = job.best_metrics.f1 if job.best_metrics else 0.0
            best_roc_auc = job.best_metrics.roc_auc if job.best_metrics else 0.0
            best_epoch = job.best_metrics.epoch if job.best_metrics else 0

            return CheckpointMetadata(
                job_id=job.job_id,
                model=job.model_name,
                best_epoch=best_epoch,
                best_f1=best_f1,
                best_roc_auc=best_roc_auc,
                checkpoint_path=job.checkpoint_path,
                file_size_bytes=file_size,
            )
